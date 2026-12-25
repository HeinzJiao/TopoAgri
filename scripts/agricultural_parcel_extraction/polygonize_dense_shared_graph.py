#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export unsimplified parcel faces from dense shared graph JSON files.

The V2 prediction format stores the exterior first, followed by any hole rings.
Example: python polygonize_dense_shared_graph.py --graph-dir /path/to/graphs
    --parcel-mask-dir /path/to/masks --coco-gt /path/to/test.json --output /path/to/pred.json
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from tqdm import tqdm

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path[:0] = [str(TOOLS / "agricultural_parcel_extraction" / "v2_vertex_guided_polygonize"), str(TOOLS)]
from parcel_graph import (
    face_support_ratio,
    flatten_ring,
    load_image_id_map,
    load_parcel_mask,
    resolve_image_id,
    resolve_parcel_mask_path,
)
from polygonize_utils import bbox_from_xy, polygon_from_face, polygonize_from_segments


def parcel_faces(graph_path, mask, image_id, category_id, score):
    with graph_path.open(encoding="utf-8") as stream:
        edges = json.load(stream)
    if not isinstance(edges, list):
        raise ValueError(f"Expected a list of grid edges in {graph_path}")
    if not edges:
        return
    grid = np.asarray(edges)
    height, width = mask.shape
    if (grid.ndim != 3 or grid.shape[1:] != (2, 2) or not np.issubdtype(grid.dtype, np.integer)
            or (grid < 0).any() or (grid > [width, height]).any()
            or not np.all(np.abs(grid[:, 0] - grid[:, 1]).sum(axis=1) == 1)):
        raise ValueError(f"Expected unit grid edges within the parcel mask extent in {graph_path}")

    for face in polygonize_from_segments(edges):
        if face_support_ratio(face, mask) < 0.5:
            continue
        rings = polygon_from_face(face)
        exterior = rings["exterior"]
        yield {
            "image_id": image_id, "category_id": category_id, "score": score,
            "segmentation": [flatten_ring(exterior)] + [flatten_ring(hole) for hole in rings["interiors"]],
            "bbox": bbox_from_xy(exterior), "area": float(face.area),
            "source_file_name": graph_path.with_suffix(".npy").name, "source_stem": graph_path.stem,
        }


def encode_patch(task, mask_dir, category_id, score):
    path, image_id = task
    mask = load_parcel_mask(resolve_parcel_mask_path(mask_dir, path.stem))
    records = [json.dumps(instance, separators=(",", ":"), allow_nan=False)
               for instance in parcel_faces(path, mask, image_id, category_id, score)]
    return len(records), ",\n".join(records)


def main():
    parser = argparse.ArgumentParser(description="Polygonize dense shared graph edges with V2 parcel-mask voting.")
    parser.add_argument("--graph-dir", type=Path, required=True, help="Directory of per-image dense edge lists.")
    parser.add_argument("--parcel-mask-dir", type=Path, required=True, help="Directory of matching parcel masks.")
    parser.add_argument("--coco-gt", type=Path, required=True, help="COCO annotations for image-ID lookup.")
    parser.add_argument("--output", type=Path, required=True, help="Output COCO predictions JSON.")
    parser.add_argument("--category-id", type=int, default=100)
    parser.add_argument("--score", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=1, help="Number of CPU processes for patch polygonization.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    files = sorted(args.graph_dir.glob("*.json"))
    if not files:
        parser.error(f"No graph JSON files in {args.graph_dir}")
    if args.output.resolve().parent == args.graph_dir.resolve() or args.output.resolve() == args.coco_gt.resolve():
        parser.error("Choose an output path separate from the graph directory and GT file.")
    file_ids, stem_ids = load_image_id_map(args.coco_gt)
    tasks = [(path, resolve_image_id(path.name, file_ids, stem_ids)) for path in files]
    encode = partial(encode_patch, mask_dir=args.parcel_mask_dir, category_id=args.category_id, score=args.score)
    workers = min(args.workers, len(tasks))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(mode="w", dir=args.output.parent, encoding="utf-8", delete=False)
    temporary_path = Path(output.name)
    count = 0
    try:
        with output, (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool, \
                tqdm(total=len(tasks), desc="Polygonizing dense graphs", unit="img") as progress:
            output.write("[")
            # Bound buffered dense polygons while writing patches in filename order.
            batch_size = 2 * workers
            for start in range(0, len(tasks), batch_size):
                batch = tasks[start:start + batch_size]
                results = pool.map(encode, batch) if pool else map(encode, batch)
                for patch_count, records in results:
                    if patch_count:
                        if count:
                            output.write(",\n")
                        output.write(records)
                        count += patch_count
                    progress.update()
            output.write("]\n")
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {count} parcels from {len(files)} images to {args.output}")


if __name__ == "__main__":
    main()
