#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute prediction-only inter-parcel intrusion ratio for COCO polygon outputs.

The main metric is an excess-coverage ratio:

    intrusion_ratio = sum(max(cover_count - 1, 0)) / union_area

It is not bounded by 1. Multi-way overlaps receive a larger penalty, while
shared boundary pixels are excluded so that adjacent parcels with the same
boundary are not counted as intrusions. The script also reports
binary_intrusion_rate as the 0-1 area fraction covered by two or more predicted
parcel interiors.

Inputs:
- A single GT/prediction pair via --gt-json and --pred-json, or
- Directories named <place>.json via --gt-dir, --pred-dir, and --places.

Predictions can be either a COCO results list or a COCO dict with "annotations".
Image ids, heights, and widths are always read from the GT COCO annotations.
GT geometry is not used by this metric except for image metadata.

Example:
    python scripts/agricultural_parcel_extraction/eval_intrusion_rate.py \
        --gt-dir /path/to/gt_dir \
        --pred-dir /path/to/pred_dir \
        --places place_a place_b
"""

import argparse
import json
import multiprocessing
import os
from collections import defaultdict

import cv2
import numpy as np


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_pred_data(pred_obj):
    if isinstance(pred_obj, dict):
        return pred_obj
    return {"annotations": pred_obj}


def gt_image_size_map(gt_data):
    sizes = {}
    for image in gt_data.get("images", []):
        sizes[image["id"]] = (int(image["height"]), int(image["width"]))
    if not sizes:
        raise ValueError("GT COCO file must contain images with id, height, and width.")
    return sizes


def group_annotations_by_image(coco_like, score_thresh=0.0, category_id=None):
    grouped = defaultdict(list)
    for ann in coco_like.get("annotations", []):
        if category_id is not None and ann.get("category_id") != category_id:
            continue
        if "score" in ann and ann["score"] < score_thresh:
            continue
        grouped[ann["image_id"]].append(ann)
    return grouped


def flat_ring_to_points(flat_ring, width, height):
    if not isinstance(flat_ring, list) or len(flat_ring) < 6 or len(flat_ring) % 2 != 0:
        return None
    pts = np.asarray(flat_ring, dtype=np.float32).reshape(-1, 2)
    pts = np.rint(pts).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
    if pts.shape[0] < 3:
        return None
    return pts


def segmentation_to_rings(segmentation, height, width):
    if not isinstance(segmentation, list) or not segmentation:
        return []

    rings = []
    for ring in segmentation:
        pts = flat_ring_to_points(ring, width, height)
        if pts is not None:
            rings.append(pts)
    return rings


def shifted_ring(ring, min_x, min_y):
    shifted = ring.copy()
    shifted[:, 0] -= min_x
    shifted[:, 1] -= min_y
    return shifted.reshape(-1, 1, 2)


def accumulate_instance(segmentation, cover_count, boundary_count, height, width, line_thickness):
    rings = segmentation_to_rings(segmentation, height, width)
    if not rings:
        return False

    all_pts = np.vstack(rings)
    min_x = int(all_pts[:, 0].min())
    min_y = int(all_pts[:, 1].min())
    max_x = int(all_pts[:, 0].max())
    max_y = int(all_pts[:, 1].max())

    pad = max(1, int(line_thickness))
    x0 = max(0, min_x - pad)
    y0 = max(0, min_y - pad)
    x1 = min(width - 1, max_x + pad)
    y1 = min(height - 1, max_y + pad)
    crop_w = x1 - x0 + 1
    crop_h = y1 - y0 + 1

    inst_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    boundary_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)

    outer = shifted_ring(rings[0], x0, y0)
    cv2.fillPoly(inst_mask, [outer], 1, lineType=cv2.LINE_8)
    cv2.polylines(boundary_mask, [outer], True, 1, thickness=line_thickness, lineType=cv2.LINE_8)

    for ring in rings[1:]:
        hole = shifted_ring(ring, x0, y0)
        cv2.fillPoly(inst_mask, [hole], 0, lineType=cv2.LINE_8)
        cv2.polylines(boundary_mask, [hole], True, 1, thickness=line_thickness, lineType=cv2.LINE_8)

    if int(inst_mask.sum()) == 0:
        return False

    crop = np.s_[y0:y1 + 1, x0:x1 + 1]
    cover_count[crop] += inst_mask.astype(np.uint16)
    boundary_count[crop] += boundary_mask.astype(np.uint16)
    return True


def evaluate_image(annotations, height, width, line_thickness=1, boundary_buffer=1):
    cover_count = np.zeros((height, width), dtype=np.uint16)
    boundary_count = np.zeros((height, width), dtype=np.uint16)

    valid_instances = 0
    for ann in annotations:
        ok = accumulate_instance(
            ann.get("segmentation", []),
            cover_count=cover_count,
            boundary_count=boundary_count,
            height=height,
            width=width,
            line_thickness=line_thickness,
        )
        if ok:
            valid_instances += 1

    union_mask = cover_count >= 1
    raw_excess = np.maximum(cover_count.astype(np.int32) - 1, 0)
    raw_binary_intrusion = cover_count >= 2
    shared_boundary = boundary_count >= 2

    if boundary_buffer > 0:
        kernel = np.ones((3, 3), dtype=np.uint8)
        shared_boundary = cv2.dilate(
            shared_boundary.astype(np.uint8),
            kernel,
            iterations=boundary_buffer,
        ).astype(bool)

    raw_excess[shared_boundary] = 0
    binary_intrusion_mask = raw_binary_intrusion & (~shared_boundary)

    union_pixels = int(union_mask.sum())
    intrusion_pixels = int(raw_excess.sum())
    binary_intrusion_pixels = int(binary_intrusion_mask.sum())

    intrusion_ratio = intrusion_pixels / union_pixels if union_pixels > 0 else 0.0
    binary_intrusion_rate = binary_intrusion_pixels / union_pixels if union_pixels > 0 else 0.0

    return {
        "num_instances": valid_instances,
        "union_pixels": union_pixels,
        "intrusion_pixels": intrusion_pixels,
        "binary_intrusion_pixels": binary_intrusion_pixels,
        "intrusion_ratio": intrusion_ratio,
        "binary_intrusion_rate": binary_intrusion_rate,
    }


def evaluate_prediction_file(gt_path, pred_path, score_thresh=0.0, category_id=None,
                             line_thickness=1, boundary_buffer=1):
    gt_data = load_json(gt_path)
    pred_data = normalize_pred_data(load_json(pred_path))
    sizes = gt_image_size_map(gt_data)
    grouped = group_annotations_by_image(pred_data, score_thresh=score_thresh, category_id=category_id)

    unknown_image_ids = sorted(set(grouped.keys()) - set(sizes.keys()))
    if unknown_image_ids:
        raise ValueError(f"Predictions contain image ids not found in GT: {unknown_image_ids[:10]}")

    image_results = []
    total_union_pixels = 0
    total_intrusion_pixels = 0
    total_binary_intrusion_pixels = 0
    total_instances = 0

    for image_id in sorted(sizes.keys()):
        h, w = sizes[image_id]
        result = evaluate_image(
            grouped.get(image_id, []),
            height=h,
            width=w,
            line_thickness=line_thickness,
            boundary_buffer=boundary_buffer,
        )
        result["image_id"] = image_id
        image_results.append(result)
        total_union_pixels += result["union_pixels"]
        total_intrusion_pixels += result["intrusion_pixels"]
        total_binary_intrusion_pixels += result["binary_intrusion_pixels"]
        total_instances += result["num_instances"]

    micro_ratio = total_intrusion_pixels / total_union_pixels if total_union_pixels > 0 else 0.0
    macro_ratio = float(np.mean([r["intrusion_ratio"] for r in image_results])) if image_results else 0.0
    binary_micro_rate = total_binary_intrusion_pixels / total_union_pixels if total_union_pixels > 0 else 0.0
    binary_macro_rate = float(np.mean([r["binary_intrusion_rate"] for r in image_results])) if image_results else 0.0

    return {
        "gt_path": gt_path,
        "pred_path": pred_path,
        "num_images": len(image_results),
        "num_instances": total_instances,
        "union_pixels": total_union_pixels,
        "intrusion_pixels": total_intrusion_pixels,
        "binary_intrusion_pixels": total_binary_intrusion_pixels,
        "intrusion_ratio": micro_ratio,
        "intrusion_ratio_macro": macro_ratio,
        "binary_intrusion_rate": binary_micro_rate,
        "binary_intrusion_rate_macro": binary_macro_rate,
        "images": image_results,
    }


def evaluate_file_pair(task):
    gt_path, pred_path, args_dict = task
    return evaluate_prediction_file(
        gt_path=gt_path,
        pred_path=pred_path,
        score_thresh=args_dict["score_thresh"],
        category_id=args_dict["category_id"],
        line_thickness=args_dict["line_thickness"],
        boundary_buffer=args_dict["boundary_buffer"],
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute prediction-only inter-parcel intrusion ratio for COCO polygon outputs."
    )
    parser.add_argument("--gt-json", help="Single GT COCO JSON file.")
    parser.add_argument("--pred-json", help="Single prediction JSON file.")
    parser.add_argument("--gt-dir", help="Directory containing GT COCO JSON files named <place>.json.")
    parser.add_argument("--pred-dir", help="Directory containing prediction JSON files named <place>.json.")
    parser.add_argument("--places", nargs="+", default=None,
                        help="Place names to evaluate when --gt-dir and --pred-dir are used.")
    parser.add_argument("--score-thresh", type=float, default=0.0,
                        help="Filter predictions with score below this threshold.")
    parser.add_argument("--category-id", type=int, default=None,
                        help="Optional category id to evaluate.")
    parser.add_argument("--line-thickness", type=int, default=1,
                        help="Polyline thickness for shared-boundary exclusion.")
    parser.add_argument("--boundary-buffer", type=int, default=1,
                        help="Dilation iterations applied to shared-boundary pixels before exclusion.")
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of worker processes for evaluating multiple files.")
    parser.add_argument("--output", default=None,
                        help="Optional path to save a JSON report.")
    return parser.parse_args()


def main():
    args = parse_args()

    single_mode = args.gt_json is not None or args.pred_json is not None
    dir_mode = args.gt_dir is not None or args.pred_dir is not None or args.places is not None

    if single_mode and dir_mode:
        raise ValueError("Use either --gt-json/--pred-json or --gt-dir/--pred-dir/--places, not both.")

    if single_mode:
        if not args.gt_json or not args.pred_json:
            raise ValueError("--gt-json and --pred-json must be used together.")
        file_pairs = [(args.gt_json, args.pred_json)]
    else:
        if not args.gt_dir or not args.pred_dir or not args.places:
            raise ValueError("--gt-dir, --pred-dir, and --places are required in directory mode.")
        file_pairs = [
            (
                os.path.join(args.gt_dir, f"{place}.json"),
                os.path.join(args.pred_dir, f"{place}.json"),
            )
            for place in args.places
        ]

    reports = []
    missing = []

    existing_pairs = []
    for gt_path, pred_path in file_pairs:
        if not os.path.exists(gt_path):
            print(f"[WARN] GT not found: {gt_path}")
            missing.append({"gt_path": gt_path, "pred_path": pred_path, "missing": "gt"})
            continue
        if not os.path.exists(pred_path):
            print(f"[WARN] Prediction not found: {pred_path}")
            missing.append({"gt_path": gt_path, "pred_path": pred_path, "missing": "pred"})
            continue
        existing_pairs.append((gt_path, pred_path))

    worker_args = {
        "score_thresh": args.score_thresh,
        "category_id": args.category_id,
        "line_thickness": args.line_thickness,
        "boundary_buffer": args.boundary_buffer,
    }
    tasks = [(gt_path, pred_path, worker_args) for gt_path, pred_path in existing_pairs]

    if args.workers and args.workers > 0 and len(tasks) > 1:
        with multiprocessing.Pool(processes=args.workers) as pool:
            reports = list(pool.imap(evaluate_file_pair, tasks))
    else:
        reports = [evaluate_file_pair(task) for task in tasks]

    for report in reports:
        print(
            f"{os.path.basename(report['pred_path'])}: "
            f"intrusion_ratio={report['intrusion_ratio']:.6f}, "
            f"binary_intrusion_rate={report['binary_intrusion_rate']:.6f}, "
            f"intrusion_pixels={report['intrusion_pixels']}, "
            f"union_pixels={report['union_pixels']}, "
            f"instances={report['num_instances']}"
        )

    total_union_pixels = sum(r["union_pixels"] for r in reports)
    total_intrusion_pixels = sum(r["intrusion_pixels"] for r in reports)
    total_binary_intrusion_pixels = sum(r["binary_intrusion_pixels"] for r in reports)
    global_ratio = total_intrusion_pixels / total_union_pixels if total_union_pixels > 0 else 0.0
    macro_ratio = float(np.mean([r["intrusion_ratio"] for r in reports])) if reports else 0.0
    binary_global_rate = total_binary_intrusion_pixels / total_union_pixels if total_union_pixels > 0 else 0.0
    binary_macro_rate = float(np.mean([r["binary_intrusion_rate"] for r in reports])) if reports else 0.0

    summary = {
        "metric_name": "intrusion_ratio",
        "description": "Excess predicted parcel coverage normalized by predicted union area, excluding shared boundary pixels.",
        "num_files": len(reports),
        "missing": missing,
        "union_pixels": total_union_pixels,
        "intrusion_pixels": total_intrusion_pixels,
        "binary_intrusion_pixels": total_binary_intrusion_pixels,
        "intrusion_ratio": global_ratio,
        "intrusion_ratio_macro": macro_ratio,
        "binary_intrusion_rate": binary_global_rate,
        "binary_intrusion_rate_macro": binary_macro_rate,
        "score_thresh": args.score_thresh,
        "category_id": args.category_id,
        "line_thickness": args.line_thickness,
        "boundary_buffer": args.boundary_buffer,
    }

    print("\n== Global Intrusion Ratio ==")
    print(f"intrusion_ratio             : {summary['intrusion_ratio']:.6f}")
    print(f"intrusion_ratio_macro       : {summary['intrusion_ratio_macro']:.6f}")
    print(f"binary_intrusion_rate       : {summary['binary_intrusion_rate']:.6f}")
    print(f"binary_intrusion_rate_macro : {summary['binary_intrusion_rate_macro']:.6f}")
    print(f"intrusion_pixels            : {summary['intrusion_pixels']}")
    print(f"binary_intrusion_pixels     : {summary['binary_intrusion_pixels']}")
    print(f"union_pixels                : {summary['union_pixels']}")
    print(f"files_evaluated             : {summary['num_files']}")

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "files": reports}, f, indent=2)
        print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
