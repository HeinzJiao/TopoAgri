#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute intrusion ratio for patch-level COCO polygon predictions.

This is a patch-level CLI wrapper around `eval_intrusion_rate.py`. It keeps the
same metric implementation and changes only the input interface to match the
patch-level COCO evaluation scripts:

- GT: one COCO annotation file via `--gt-file`
- prediction: one COCO results list or full COCO-like dict via `--dt-file`

GT geometry is not used by this metric except for image ids, heights, and
widths. The metric is computed from overlaps among predicted parcel interiors.

Example:
    PYTHONPATH=./:$PYTHONPATH python scripts/agricultural_parcel_extraction/eval_intrusion_rate_patch_coco.py \
        --gt-file ../AI4SmallFarms/annotations/test.json \
        --dt-file ./outputs/ai4smallfarms_M5/ddim/v3_vertex_guided_polygonize/base/pred.json
"""

import argparse
import json
import os

from eval_intrusion_rate import evaluate_prediction_file


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute intrusion ratio for patch-level COCO polygon predictions."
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
        "--line-thickness",
        type=int,
        default=1,
        help="Polyline thickness for shared-boundary exclusion.",
    )
    parser.add_argument(
        "--boundary-buffer",
        type=int,
        default=1,
        help="Dilation iterations applied to shared-boundary pixels before exclusion.",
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
        line_thickness=args.line_thickness,
        boundary_buffer=args.boundary_buffer,
    )

    summary = {
        "metric_name": "intrusion_ratio",
        "description": "Excess predicted parcel coverage normalized by predicted union area, excluding shared boundary pixels.",
        "gt_file": args.gt_file,
        "dt_file": args.dt_file,
        "num_images": report["num_images"],
        "num_instances": report["num_instances"],
        "union_pixels": report["union_pixels"],
        "intrusion_pixels": report["intrusion_pixels"],
        "binary_intrusion_pixels": report["binary_intrusion_pixels"],
        "intrusion_ratio": report["intrusion_ratio"],
        "intrusion_ratio_macro": report["intrusion_ratio_macro"],
        "binary_intrusion_rate": report["binary_intrusion_rate"],
        "binary_intrusion_rate_macro": report["binary_intrusion_rate_macro"],
        "score_thresh": args.score_thresh,
        "category_id": args.category_id,
        "line_thickness": args.line_thickness,
        "boundary_buffer": args.boundary_buffer,
    }

    print("\n== Patch-Level Intrusion Ratio ==")
    print(f"GT: {args.gt_file}")
    print(f"DT: {args.dt_file}")
    print(f"images                     : {summary['num_images']}")
    print(f"instances                  : {summary['num_instances']}")
    print(f"intrusion_ratio             : {summary['intrusion_ratio']:.6f}")
    print(f"intrusion_ratio_macro       : {summary['intrusion_ratio_macro']:.6f}")
    print(f"binary_intrusion_rate       : {summary['binary_intrusion_rate']:.6f}")
    print(f"binary_intrusion_rate_macro : {summary['binary_intrusion_rate_macro']:.6f}")
    print(f"intrusion_pixels            : {summary['intrusion_pixels']}")
    print(f"binary_intrusion_pixels     : {summary['binary_intrusion_pixels']}")
    print(f"union_pixels                : {summary['union_pixels']}")

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "images": report["images"]}, f, indent=2)
        print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
