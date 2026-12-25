#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trace a saved tile graph and export mask-supported faces with float coordinates.

Example:
    python tools/agricultural_parcel_extraction/v2_vertex_guided_polygonize/diagnostics/replay_simplified_graph.py --graph graphs/tile.json --parcel-mask masks/tile.png \
        --coco-gt-json gt/tile.json --output results/tile/pred.json
"""

import argparse
import sys
import json
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parcel_graph import (
    face_support_ratio,
    float_face_geometry,
    load_image_id_map,
    load_parcel_mask,
    resolve_image_id,
)
from polygonize_utils import polygonize_from_segments


def face_prediction(face, stem, image_id):
    geometry = float_face_geometry(face)
    return {
        "image_id": image_id,
        "category_id": 100,
        "segmentation": geometry["segmentation"],
        "score": 1.0,
        "area": geometry["area"],
        "bbox": geometry["bbox"],
        "source_file_name": stem + ".npy",
        "source_stem": stem,
    }


def main():
    parser = argparse.ArgumentParser(description="Replay a simplified tile graph with float COCO export.")
    parser.add_argument("--graph", type=Path, required=True, help="Saved JSON segment list.")
    parser.add_argument("--parcel-mask", type=Path, required=True, help="Original stitched parcel mask.")
    parser.add_argument("--coco-gt-json", type=Path, required=True, help="Tile COCO catalog for image ID lookup.")
    parser.add_argument("--output", type=Path, required=True, help="New prediction JSON path.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    stem = args.graph.stem
    if args.parcel_mask.stem != stem:
        parser.error(f"Graph and mask tile names differ: {stem}, {args.parcel_mask.stem}")
    image_id = resolve_image_id(stem + ".npy", *load_image_id_map(args.coco_gt_json))
    mask = load_parcel_mask(str(args.parcel_mask))
    with args.graph.open(encoding="utf-8") as file:
        faces = polygonize_from_segments(json.load(file))
    predictions = [
        face_prediction(face, stem, image_id)
        for face in tqdm(faces, desc=f"Filtering {stem}")
        if face_support_ratio(face, mask) >= 0.5
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(predictions, file, allow_nan=False)
    print(f"{stem}: kept {len(predictions)} of {len(faces)} faces -> {args.output}")


if __name__ == "__main__":
    main()
