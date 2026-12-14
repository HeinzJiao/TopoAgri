#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate edge probability maps with ODS and OIS metrics.

The script compares predicted edge maps against a fixed edge ground-truth
definition using BSDS-style tolerance matching and reports ODS/OIS scores.

What this script does:
1. Threshold predicted edge probability maps with a list of candidate thresholds.
2. Optionally skeletonize the thresholded prediction and/or the GT edge mask.
3. Match predicted and GT edge pixels with a tolerance, instead of requiring
   exact pixel overlap:
   - a predicted edge pixel is treated as matched if it is within the
     tolerance radius of any GT edge pixel;
   - a GT edge pixel is treated as matched if it is within the tolerance
     radius of any predicted edge pixel.

What ODS and OIS mean:
- ODS (Optimal Dataset Scale): scan thresholds globally and select one single
  threshold for the whole dataset; this reflects how well the model works with
  a fixed operating point.
- OIS (Optimal Image Scale): select the best threshold for each image
  separately and then average the per-image results; this reflects the upper
  bound the model can reach when thresholding is tuned per image.

What "BSDS-style" means here:
- It follows a tolerance-based edge matching protocol inspired by BSDS edge
  detection benchmarks.
- It does not require exact pixel-wise overlap between prediction and GT.
- A predicted edge can still be counted as correct if it is close enough to
  the GT edge under the chosen tolerance.

Example:
    python scripts/agricultural_parcel_extraction/eval_edge_ods_ois.py \
        --pred_dir /path/to/pred_edge_maps \
        --gt_dir /path/to/gt_edge_masks
"""

import os
import json
import argparse
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize


# -----------------------------------------------------------------------------
# Purpose of this script
# -----------------------------------------------------------------------------
# This script evaluates predicted edge probability maps against a FIXED edge
# ground-truth definition using ODS / OIS under a BSDS-style tolerance match.
#
# It is intended for:
#   1) comparing different models trained for the SAME edge target definition;
#   2) comparing different inference variants / losses / branches under the SAME
#      reference edge annotation protocol.
#
# Typical fair-use examples:
#   - model A (trained on w1 GT) vs model B (trained on w1 GT), both evaluated
#     against w1 GT;
#   - single-task edge model vs dualseg model, if both are evaluated against the
#     same GT definition.
# -----------------------------------------------------------------------------

EPS = 1e-8


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate edge probability maps with ODS/OIS using BSDS-style tolerance matching."
    )
    parser.add_argument("--pred_dir", type=str, required=True,
                        help="Folder of predicted edge probability maps (.npy/.png/.jpg/.tif)")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="Folder of GT edge masks (.png/.jpg/.tif/.npy). This GT defines the reference edge protocol.")
    parser.add_argument("--pred_channel", type=int, default=1,
                        help="If prediction .npy is (C,H,W), use this channel as edge probability (default: 1)")
    parser.add_argument("--thresholds", type=str, default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95",
                        help="Comma-separated thresholds to scan for ODS/OIS under the chosen reference GT")
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="Pixel tolerance for edge matching (default: 1.0)")
    parser.add_argument("--skeletonize_pred", action="store_true",
                        help="Skeletonize thresholded predictions before evaluation. Useful when you want to compare 1-pixel edge centerlines.")
    parser.add_argument("--skeletonize_gt", action="store_true",
                        help="Skeletonize GT masks before evaluation. Useful when the chosen reference should be treated as thin edges.")
    parser.add_argument("--save_json", type=str, default="",
                        help="Optional path to save metrics JSON")
    return parser.parse_args()


def parse_thresholds(threshold_text: str) -> List[float]:
    thresholds = [float(x.strip()) for x in threshold_text.split(",") if x.strip()]
    if not thresholds:
        raise ValueError("No valid thresholds were provided.")
    for th in thresholds:
        if not (0.0 <= th <= 1.0):
            raise ValueError(f"Threshold must be in [0,1], got {th}")
    return thresholds


def load_prob_map(path: str, pred_channel: int) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
        if arr.ndim == 3:
            if pred_channel < 0 or pred_channel >= arr.shape[0]:
                raise ValueError(f"pred_channel={pred_channel} out of range for {path} with shape {arr.shape}")
            arr = arr[pred_channel]
        arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D prediction after squeeze, got {arr.shape} for {path}")
        prob = arr.astype(np.float32)
    else:
        prob = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if prob is None:
            raise ValueError(f"Failed to read prediction: {path}")
        if prob.ndim == 3:
            prob = cv2.cvtColor(prob, cv2.COLOR_BGR2GRAY)
        prob = prob.astype(np.float32)

        if prob.max() > 1.0:
            prob = prob / 255.0
    
    return np.clip(prob, 0.0, 1.0)


def load_binary_mask(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        mask = np.load(path)
        mask = np.squeeze(mask)
    else:
        mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise ValueError(f"Failed to read GT mask: {path}")
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    if mask.ndim != 2:
        raise ValueError(f"Expected 2D GT mask, got {mask.shape} for {path}")
    return mask > 0


def maybe_skeletonize(mask01: np.ndarray, enabled: bool) -> np.ndarray:
    return skeletonize(mask01) if enabled else mask01


def edge_match_counts(pred01: np.ndarray, gt01: np.ndarray, tolerance: float) -> Tuple[int, int, int, int]:
    pred01 = pred01.astype(bool)
    gt01 = gt01.astype(bool)

    pred_count = int(pred01.sum())
    gt_count = int(gt01.sum())

    if pred_count == 0 or gt_count == 0:
        return 0, pred_count, 0, gt_count

    gt_dist = distance_transform_edt(~gt01)
    pred_dist = distance_transform_edt(~pred01)

    matched_pred = pred01 & (gt_dist <= tolerance)
    matched_gt = gt01 & (pred_dist <= tolerance)

    return int(matched_pred.sum()), pred_count, int(matched_gt.sum()), gt_count


def prf_from_match_counts(
    matched_pred: int,
    pred_count: int,
    matched_gt: int,
    gt_count: int,
) -> Tuple[float, float, float]:
    precision = matched_pred / (pred_count + EPS)
    recall = matched_gt / (gt_count + EPS)
    f1 = 2.0 * precision * recall / (precision + recall + EPS)
    return precision, recall, f1


def collect_pairs(pred_dir: str, gt_dir: str) -> List[Tuple[str, str, str]]:
    pred_files = {
        os.path.splitext(f)[0]: os.path.join(pred_dir, f)
        for f in os.listdir(pred_dir)
        if os.path.isfile(os.path.join(pred_dir, f))
    }
    gt_files = {
        os.path.splitext(f)[0]: os.path.join(gt_dir, f)
        for f in os.listdir(gt_dir)
        if os.path.isfile(os.path.join(gt_dir, f))
    }

    common_keys = sorted(set(pred_files) & set(gt_files))
    if not common_keys:
        raise ValueError("No matched filenames found between pred_dir and gt_dir.")

    missing_pred = sorted(set(gt_files) - set(pred_files))
    missing_gt = sorted(set(pred_files) - set(gt_files))
    if missing_pred:
        print(f"[Warn] Missing predictions for {len(missing_pred)} GT files.")
    if missing_gt:
        print(f"[Warn] Missing GT masks for {len(missing_gt)} prediction files.")

    return [(key, pred_files[key], gt_files[key]) for key in common_keys]


def evaluate_threshold(
    pairs: List[Tuple[str, str, str]],
    threshold: float,
    pred_channel: int,
    tolerance: float,
    skeletonize_pred: bool,
    skeletonize_gt: bool,
) -> Dict[str, object]:
    per_image = []
    total_matched_pred = total_pred_count = 0
    total_matched_gt = total_gt_count = 0

    pair_iter = tqdm(
        pairs,
        desc=f"Threshold {threshold:.2f}",
        leave=False,
    )
    for stem, pred_path, gt_path in pair_iter:
        prob = load_prob_map(pred_path, pred_channel)
        gt01 = maybe_skeletonize(load_binary_mask(gt_path), skeletonize_gt)
        pred01 = maybe_skeletonize(prob >= threshold, skeletonize_pred)

        if pred01.shape != gt01.shape:
            raise ValueError(f"Shape mismatch for {stem}: pred {pred01.shape}, gt {gt01.shape}")

        matched_pred, pred_count, matched_gt, gt_count = edge_match_counts(pred01, gt01, tolerance)
        precision, recall, f1 = prf_from_match_counts(
            matched_pred,
            pred_count,
            matched_gt,
            gt_count,
        )
        per_image.append({
            "stem": stem,
            "matched_pred": matched_pred,
            "pred_count": pred_count,
            "matched_gt": matched_gt,
            "gt_count": gt_count,
            "fp": pred_count - matched_pred,
            "fn": gt_count - matched_gt,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

        total_matched_pred += matched_pred
        total_pred_count += pred_count
        total_matched_gt += matched_gt
        total_gt_count += gt_count

    precision, recall, f1 = prf_from_match_counts(
        total_matched_pred,
        total_pred_count,
        total_matched_gt,
        total_gt_count,
    )
    return {
        "threshold": threshold,
        "matched_pred": total_matched_pred,
        "pred_count": total_pred_count,
        "matched_gt": total_matched_gt,
        "gt_count": total_gt_count,
        "fp": total_pred_count - total_matched_pred,
        "fn": total_gt_count - total_matched_gt,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_image": per_image,
    }


def main():
    args = parse_args()
    thresholds = parse_thresholds(args.thresholds)
    pairs = collect_pairs(args.pred_dir, args.gt_dir)

    # ODS: scan thresholds globally and pick one fixed threshold for all images.
    # OIS: scan thresholds per image and average the best per-image scores.

    threshold_results = []
    for th in tqdm(thresholds, desc="Scanning thresholds"):
        threshold_results.append(
            evaluate_threshold(
                pairs=pairs,
                threshold=th,
                pred_channel=args.pred_channel,
                tolerance=args.tolerance,
                skeletonize_pred=args.skeletonize_pred,
                skeletonize_gt=args.skeletonize_gt,
            )
        )

    ods = max(threshold_results, key=lambda x: x["f1"])

    best_per_image = []
    for stem, _, _ in pairs:
        candidates = []
        for res in threshold_results:
            item = next(x for x in res["per_image"] if x["stem"] == stem)
            candidates.append((res["threshold"], item))
        best_th, best_item = max(candidates, key=lambda x: x[1]["f1"])
        best_per_image.append({
            "stem": stem,
            "best_threshold": best_th,
            **best_item,
        })

    ois_precision = float(np.mean([x["precision"] for x in best_per_image]))
    ois_recall = float(np.mean([x["recall"] for x in best_per_image]))
    ois_f1 = float(np.mean([x["f1"] for x in best_per_image]))

    summary = {
        "num_images": len(pairs),
        "tolerance": args.tolerance,
        "skeletonize_pred": args.skeletonize_pred,
        "skeletonize_gt": args.skeletonize_gt,
        "ODS": {
            "best_threshold": ods["threshold"],
            "precision": ods["precision"],
            "recall": ods["recall"],
            "f1": ods["f1"],
        },
        "OIS": {
            "precision": ois_precision,
            "recall": ois_recall,
            "f1": ois_f1,
        },
    }

    print("=== Edge ODS/OIS Evaluation ===")
    print(f"Images:        {summary['num_images']}")
    print(f"Tolerance:     {summary['tolerance']:.2f}px")
    print(f"ODS threshold: {summary['ODS']['best_threshold']:.4f}")
    print(f"ODS matched pred / pred pixels: {ods['matched_pred']} / {ods['pred_count']}")
    print(f"ODS matched GT / GT pixels:     {ods['matched_gt']} / {ods['gt_count']}")
    print(f"ODS FP / FN: {ods['fp']} / {ods['fn']}")
    print(f"ODS Precision: {summary['ODS']['precision']:.4f}")
    print(f"ODS Recall:    {summary['ODS']['recall']:.4f}")
    print(f"ODS F1:        {summary['ODS']['f1']:.4f}")
    print(f"OIS Precision: {summary['OIS']['precision']:.4f}")
    print(f"OIS Recall:    {summary['OIS']['recall']:.4f}")
    print(f"OIS F1:        {summary['OIS']['f1']:.4f}")

    if args.save_json:
        save_dir = os.path.dirname(args.save_json)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": summary,
                    "threshold_results": [
                        {k: v for k, v in item.items() if k != "per_image"}
                        for item in threshold_results
                    ],
                    "ois_per_image": best_per_image,
                },
                f,
                indent=2,
            )
        print(f"Saved JSON to: {args.save_json}")


if __name__ == "__main__":
    main()
