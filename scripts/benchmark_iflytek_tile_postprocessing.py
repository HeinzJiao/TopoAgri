#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Time one iFLYTEK tile from saved M5 patch predictions to float COCO polygons.

Run from the repository root, for example:
    python scripts/benchmark_iflytek_tile_postprocessing.py --output-dir /path/to/new_run
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter


ROOT = Path("outputs/iflytek_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8/test_overlap_512_256")
TOOLS = Path(__file__).resolve().parents[1] / "tools"
PARCEL = TOOLS / "agricultural_parcel_extraction"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Patch prediction root containing ddim and parcel_mask_viz.")
    parser.add_argument("--tile", default="CGJC_22", help="Tile name without the _offset suffix.")
    parser.add_argument("--gt-dir", type=Path, default=Path("../iFLYTEK/whole_Json"), help="COCO image metadata directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this benchmark run.")
    parser.add_argument("--workers", type=int, default=8, help="Workers for chain simplification and face filtering.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    sys.path[:0] = [str(TOOLS), str(PARCEL), str(PARCEL / "v2_vertex_guided_polygonize")]
    import numpy as np
    from stitch_patch_predictions_to_tile_overlapavg import stitch_one_tile as stitch_edge
    from stitch_patch_predictions_to_tile_validcrop import stitch_one_tile as stitch_valid
    from extract_vertices_from_heatmap import extract_vertices
    from edge_prob_watershed_region_label import build_full_coverage_labels, load_prob_map
    from edge_prob_watershed_chain_pslg_polygonize import process_one_label_map
    from parcel_graph import load_image_id_map, load_parcel_mask, resolve_image_id

    stem = args.tile + "_offset"
    edge_input = args.root / "ddim/edge_mask_recon" / stem
    heat_input = args.root / "ddim/vertex_heatmap_recon" / stem
    mask_input = args.root / "parcel_mask_viz" / stem
    run = args.output_dir
    run.mkdir(parents=True, exist_ok=False)
    edge = run / "edge_mask_recon" / (stem + ".npy")
    heat = run / "vertex_heatmap_recon" / (stem + ".npy")
    mask = run / "parcel_mask_viz" / (stem + ".png")
    vertices = run / (stem + ".json")
    prediction = run / "pred" / (args.tile + ".json")
    prediction.parent.mkdir()

    start = perf_counter()
    stitch_valid(mask_input, mask, ".png", margin=128)
    stitch_edge(edge_input, edge, ".npy", mask_patch_boundary_px=2)
    stitch_valid(heat_input, heat, ".npy", margin=128)
    stitched = perf_counter()

    points = extract_vertices(np.load(heat), threshold=0.5, topk=None, kernel_size=3)
    with vertices.open("w", encoding="utf-8") as file:
        json.dump(points, file)
    extracted = perf_counter()

    labels = build_full_coverage_labels(
        edge_prob=load_prob_map(str(edge)), parcel_mask=load_parcel_mask(str(mask)),
        gaussian_sigma=1.0, seed_threshold=0.1, min_seed_area=1000,
        background_seed_min_area=16, seed_parcel_threshold=0.5,
    )[0]
    partitioned = perf_counter()

    image_id = resolve_image_id(edge.name, *load_image_id_map(args.gt_dir / (args.tile + ".json")))
    instances, stats = process_one_label_map(
        labels, str(vertices), str(mask), dist_thresh=5.0, angle_thresh_deg=0.1,
        corner_eps=2.0, snap_mode="global", allow_dense_fallback=False,
        workers=args.workers, export_float=True,
    )
    predictions = [
        dict(image_id=image_id, category_id=100, segmentation=obj["segmentation"],
             score=1.0, area=float(obj["area"]), bbox=[float(v) for v in obj["bbox"]],
             source_file_name=edge.name, source_stem=stem)
        for obj in instances
    ]
    with prediction.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, ensure_ascii=False)
    finished = perf_counter()

    seconds = {
        "primitive_stitching": stitched - start,
        "vertex_extraction": extracted - stitched,
        "watershed_partitioning": partitioned - extracted,
        "polygon_reconstruction": finished - partitioned,
        "total_postprocessing": finished - start,
    }
    report = {
        "tile": args.tile, "shape_hw": list(labels.shape), "workers": args.workers,
        "hostname": platform.node(), "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "input_root": str(args.root.resolve()), "prediction": str(prediction.resolve()),
        "vertex_count": len(points), "polygon_count": len(predictions),
        "graph_stats": stats, "wall_clock_seconds": seconds,
    }
    with (run / "benchmark.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    for stage, elapsed in seconds.items():
        print(f"{stage}: {elapsed:.3f} s/tile")


if __name__ == "__main__":
    main()
