#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute shared edge recall for patch-level COCO polygon predictions.

This is a patch-level CLI wrapper around `eval_shared_edge_recall.py`. It keeps
the same metric implementation and changes only the input interface to match
the patch-level COCO evaluation scripts:

- GT: one COCO annotation file via `--gt-file`
- prediction: one COCO results list or full COCO-like dict via `--dt-file`

The metric is object-aware: a GT shared edge is recalled only when the two
adjacent GT parcels are matched to two distinct predicted parcels and both
predicted boundaries lie near the GT shared edge.

Example:
    PYTHONPATH=./:$PYTHONPATH python scripts/agricultural_parcel_extraction/eval_shared_edge_recall_patch_coco.py \
        --gt-file ../AI4SmallFarms/annotations/test.json \
        --dt-file ./outputs/ai4smallfarms_M5/ddim/v2_vertex_guided_polygonize/independent_contours/pred.json
"""

import argparse
import json
import os

from eval_shared_edge_recall import evaluate_prediction_file


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute shared edge recall for patch-level COCO polygon predictions."
    )
    parser.add_argument("--gt-file", required=True, help="Path to patch-level COCO ground-truth JSON.")
    parser.add_argument("--dt-file", required=True, help="Path to patch-level COCO prediction JSON.")
    parser.add_argument(
        "--score-thresh",
        type=float,
        default=0.0,
        help="Filter predictions with score below this threshold.",
    )
    parser.add_argument(
        "--category-id",
        type=int,
        default=None,
        help="Optional category id to evaluate.",
    )
    parser.add_argument(
        "--iou-thresh",
        type=float,
        default=0.5,
        help="IoU threshold for greedy one-to-one GT-to-pred matching.",
    )
    parser.add_argument(
        "--min-shared-len",
        type=float,
        default=5.0,
        help="Minimum GT shared edge length to evaluate.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=2.0,
        help="Distance tolerance in pixels for matching predicted boundaries to GT shared edges.",
    )
    parser.add_argument("--output", default=None, help="Optional path to save a JSON report.")
    return parser.parse_args()


def main():
    args = parse_args()

    report = evaluate_prediction_file(
        gt_path=args.gt_file,
        pred_path=args.dt_file,
        score_thresh=args.score_thresh,
        category_id=args.category_id,
        iou_thresh=args.iou_thresh,
        min_shared_len=args.min_shared_len,
        tolerance=args.tolerance,
    )

    summary = {
        "metric_name": "shared_edge_recall",
        "description": "Length-weighted recall of GT shared parcel edges recovered by two distinct matched predicted polygons.",
        "gt_file": args.gt_file,
        "dt_file": args.dt_file,
        "num_images": report["num_images"],
        "num_gt_shared_edges": report["num_gt_shared_edges"],
        "num_recalled_shared_edges": report["num_recalled_shared_edges"],
        "total_shared_edge_length": report["total_shared_edge_length"],
        "recalled_shared_edge_length": report["recalled_shared_edge_length"],
        "shared_edge_recall": report["shared_edge_recall"],
        "shared_edge_recall_macro": report["shared_edge_recall_macro"],
        "score_thresh": args.score_thresh,
        "category_id": args.category_id,
        "iou_thresh": args.iou_thresh,
        "min_shared_len": args.min_shared_len,
        "tolerance": args.tolerance,
    }

    print("\n== Patch-Level Shared Edge Recall ==")
    print(f"GT: {args.gt_file}")
    print(f"DT: {args.dt_file}")
    print(f"images                    : {summary['num_images']}")
    print(f"shared_edge_recall        : {summary['shared_edge_recall']:.6f}")
    print(f"shared_edge_recall_macro  : {summary['shared_edge_recall_macro']:.6f}")
    print(f"gt_shared_edges           : {summary['num_gt_shared_edges']}")
    print(f"recalled_shared_edges     : {summary['num_recalled_shared_edges']}")
    print(f"total_shared_edge_length  : {summary['total_shared_edge_length']:.2f}")
    print(f"recalled_shared_edge_len  : {summary['recalled_shared_edge_length']:.2f}")
    print(f"iou_thresh                : {summary['iou_thresh']:.2f}")
    print(f"min_shared_len            : {summary['min_shared_len']:.2f}")
    print(f"tolerance                 : {summary['tolerance']:.2f}")

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "images": report["images"]}, f, indent=2)
        print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
