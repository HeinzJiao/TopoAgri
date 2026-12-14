#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate edge maps with exact pixel-level segmentation metrics.

The script accepts the same main inputs as `eval_edge_ods_ois.py`, but computes
exact pixel-level precision, recall, F1, and IoU after thresholding predicted
edge probability maps. Unlike ODS/OIS edge matching, this script does not use a
spatial tolerance: a predicted edge pixel is correct only when the same pixel is
positive in the GT mask.

Example:
    python scripts/agricultural_parcel_extraction/eval_edge_pixel_metrics.py \
        --pred_dir /path/to/pred_edge_maps \
        --gt_dir /path/to/gt_edge_masks
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.morphology import skeletonize
from tqdm import tqdm


EPS = 1e-8


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate edge probability maps with exact pixel-level precision, recall, F1, and IoU."
    )
    parser.add_argument("--pred_dir", type=str, required=True,
                        help="Folder of predicted edge probability maps (.npy/.png/.jpg/.tif)")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="Folder of GT edge masks (.png/.jpg/.tif/.npy)")
    parser.add_argument("--pred_channel", type=int, default=1,
                        help="If prediction .npy is (C,H,W), use this channel as edge probability (default: 1)")
    parser.add_argument("--thresholds", type=str, default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95",
                        help="Comma-separated thresholds to scan")
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="Accepted for compatibility with eval_edge_ods_ois.py; not used for exact pixel metrics")
    parser.add_argument("--skeletonize_pred", action="store_true",
                        help="Skeletonize thresholded predictions before evaluation")
    parser.add_argument("--skeletonize_gt", action="store_true",
                        help="Skeletonize GT masks before evaluation")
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


def pixel_counts(pred01: np.ndarray, gt01: np.ndarray) -> Tuple[int, int, int, int]:
    pred01 = pred01.astype(bool)
    gt01 = gt01.astype(bool)

    tp = int(np.logical_and(pred01, gt01).sum())
    fp = int(np.logical_and(pred01, ~gt01).sum())
    fn = int(np.logical_and(~pred01, gt01).sum())
    tn = int(np.logical_and(~pred01, ~gt01).sum())
    return tp, fp, fn, tn


def metrics_from_counts(tp: int, fp: int, fn: int) -> Tuple[float, float, float, float]:
    precision = tp / (tp + fp + EPS)
    recall = tp / (tp + fn + EPS)
    f1 = 2.0 * precision * recall / (precision + recall + EPS)
    iou = tp / (tp + fp + fn + EPS)
    return precision, recall, f1, iou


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
    skeletonize_pred: bool,
    skeletonize_gt: bool,
) -> Dict[str, object]:
    per_image = []
    total_tp = total_fp = total_fn = total_tn = 0

    for stem, pred_path, gt_path in tqdm(pairs, desc=f"Threshold {threshold:.2f}", leave=False):
        prob = load_prob_map(pred_path, pred_channel)
        gt01 = maybe_skeletonize(load_binary_mask(gt_path), skeletonize_gt)
        pred01 = maybe_skeletonize(prob >= threshold, skeletonize_pred)

        if pred01.shape != gt01.shape:
            raise ValueError(f"Shape mismatch for {stem}: pred {pred01.shape}, gt {gt01.shape}")

        tp, fp, fn, tn = pixel_counts(pred01, gt01)
        precision, recall, f1, iou = metrics_from_counts(tp, fp, fn)
        per_image.append({
            "stem": stem,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
        })

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

    precision, recall, f1, iou = metrics_from_counts(total_tp, total_fp, total_fn)
    return {
        "threshold": threshold,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "tn": total_tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "per_image": per_image,
    }


def main():
    args = parse_args()
    thresholds = parse_thresholds(args.thresholds)
    pairs = collect_pairs(args.pred_dir, args.gt_dir)

    threshold_results = []
    for th in tqdm(thresholds, desc="Scanning thresholds"):
        threshold_results.append(
            evaluate_threshold(
                pairs=pairs,
                threshold=th,
                pred_channel=args.pred_channel,
                skeletonize_pred=args.skeletonize_pred,
                skeletonize_gt=args.skeletonize_gt,
            )
        )

    best = max(threshold_results, key=lambda x: x["f1"])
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
    ois_iou = float(np.mean([x["iou"] for x in best_per_image]))

    summary = {
        "num_images": len(pairs),
        "tolerance": "not_used_pixel_exact",
        "skeletonize_pred": args.skeletonize_pred,
        "skeletonize_gt": args.skeletonize_gt,
        "best_dataset_threshold": {
            "threshold": best["threshold"],
            "tp": best["tp"],
            "fp": best["fp"],
            "fn": best["fn"],
            "tn": best["tn"],
            "precision": best["precision"],
            "recall": best["recall"],
            "f1": best["f1"],
            "iou": best["iou"],
        },
        "best_per_image_average": {
            "precision": ois_precision,
            "recall": ois_recall,
            "f1": ois_f1,
            "iou": ois_iou,
        },
    }

    print("=== Pixel-Level Edge Evaluation ===")
    print(f"Images:          {summary['num_images']}")
    print("Tolerance:       not used (exact pixel matching)")
    print(f"Best threshold:  {best['threshold']:.4f}")
    print(f"TP / FP / FN / TN: {best['tp']} / {best['fp']} / {best['fn']} / {best['tn']}")
    print(f"Precision:       {best['precision']:.4f}")
    print(f"Recall:          {best['recall']:.4f}")
    print(f"F1:              {best['f1']:.4f}")
    print(f"IoU:             {best['iou']:.4f}")
    print(f"Per-image best Precision: {ois_precision:.4f}")
    print(f"Per-image best Recall:    {ois_recall:.4f}")
    print(f"Per-image best F1:        {ois_f1:.4f}")
    print(f"Per-image best IoU:       {ois_iou:.4f}")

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
                    "best_per_image": best_per_image,
                },
                f,
                indent=2,
            )
        print(f"Saved JSON to: {args.save_json}")


if __name__ == "__main__":
    main()
