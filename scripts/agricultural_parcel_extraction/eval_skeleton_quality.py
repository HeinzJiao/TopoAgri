#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate skeleton masks against thin edge references.

This script measures centerline fidelity, geometric deviation, topology-aware
quality, and fragmentation statistics for predicted skeleton masks.

Example:
    python tools/agricultural_parcel/metrics/eval_skeleton_quality.py \
        --pred_dir /path/to/pred_skeletons \
        --gt_dir /path/to/gt_thin_edges
"""

import os
import json
import argparse
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt, convolve
from skimage.morphology import skeletonize


# -----------------------------------------------------------------------------
# Purpose of this script
# -----------------------------------------------------------------------------
# This script evaluates binary skeleton masks against a thin edge reference.
#
# Intended use:
#   - compare skeleton quality after a fixed post-processing pipeline
#     (for example: probability map -> threshold + skeletonize);
#   - compare whether different training targets (e.g. w1 / w2) produce
#     skeletons that are:
#       1) close to the true centerline,
#       2) less fragmented,
#       3) better suited for downstream polygonization.
#
# Recommended interpretation of outputs:
#   - tol_precision / tol_recall / tol_f1:
#       centerline fidelity under a tolerance radius.
#   - chamfer distances:
#       geometric closeness to the GT centerline. Lower is better.
#   - clDice:
#       a published topology-aware metric commonly used for centerline /
#       tubular-structure evaluation. Higher is better.
#   - num_components / num_endpoints:
#       practical structural indicators of fragmentation and loose ends.
#       For polygonization, fewer excess components / endpoints usually
#       indicate a more stable skeleton graph.
# -----------------------------------------------------------------------------

EPS = 1e-8


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate binary skeleton masks against thin GT edges."
    )
    parser.add_argument("--pred_dir", type=str, required=True,
                        help="Folder containing predicted skeleton masks (.png/.jpg/.tif/.npy)")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="Folder containing GT thin edge masks (.png/.jpg/.tif/.npy)")
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="Pixel tolerance for centerline matching (default: 1.0)")
    parser.add_argument("--skeletonize_pred", action="store_true",
                        help="Skeletonize predicted masks before evaluation")
    parser.add_argument("--skeletonize_gt", action="store_true",
                        help="Skeletonize GT masks before evaluation")
    parser.add_argument("--connectivity", type=int, default=8, choices=[4, 8],
                        help="Connectivity for connected components (default: 8)")
    parser.add_argument("--save_json", type=str, default="",
                        help="Optional path to save per-image and summary metrics as JSON")
    return parser.parse_args()


def load_binary_mask(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
        arr = np.squeeze(arr)
    else:
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"Failed to read mask: {path}")
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got {arr.shape} for {path}")
    return arr > 0


def maybe_skeletonize(mask01: np.ndarray, enabled: bool) -> np.ndarray:
    return skeletonize(mask01) if enabled else mask01.astype(bool)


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

    common = sorted(set(pred_files) & set(gt_files))
    if not common:
        raise ValueError("No matched filenames found between pred_dir and gt_dir.")

    missing_pred = sorted(set(gt_files) - set(pred_files))
    missing_gt = sorted(set(pred_files) - set(gt_files))
    if missing_pred:
        print(f"[Warn] Missing predictions for {len(missing_pred)} GT files.")
    if missing_gt:
        print(f"[Warn] Missing GT masks for {len(missing_gt)} prediction files.")

    return [(key, pred_files[key], gt_files[key]) for key in common]


def tol_prf(pred01: np.ndarray, gt01: np.ndarray, tolerance: float) -> Tuple[int, int, int, float, float, float]:
    pred_count = int(pred01.sum())
    gt_count = int(gt01.sum())

    if pred_count == 0 and gt_count == 0:
        return 0, 0, 0, 1.0, 1.0, 1.0
    if pred_count == 0:
        return 0, 0, gt_count, 0.0, 0.0, 0.0
    if gt_count == 0:
        return 0, pred_count, 0, 0.0, 0.0, 0.0

    gt_dist = distance_transform_edt(~gt01)
    pred_dist = distance_transform_edt(~pred01)

    matched_pred = pred01 & (gt_dist <= tolerance)
    matched_gt = gt01 & (pred_dist <= tolerance)

    tp = int(matched_pred.sum())
    fp = pred_count - tp
    fn = gt_count - int(matched_gt.sum())

    precision = tp / (tp + fp + EPS)
    recall = tp / (tp + fn + EPS)
    f1 = 2.0 * precision * recall / (precision + recall + EPS)
    return tp, fp, fn, precision, recall, f1


def chamfer_metrics(pred01: np.ndarray, gt01: np.ndarray) -> Tuple[float, float, float, float]:
    pred_count = int(pred01.sum())
    gt_count = int(gt01.sum())

    if pred_count == 0 and gt_count == 0:
        return 0.0, 0.0, 0.0, 0.0
    if pred_count == 0 or gt_count == 0:
        return float("inf"), float("inf"), float("inf"), float("inf")

    gt_dist = distance_transform_edt(~gt01)
    pred_dist = distance_transform_edt(~pred01)

    pred_to_gt = gt_dist[pred01]
    gt_to_pred = pred_dist[gt01]

    chamfer_mean = float(pred_to_gt.mean() + gt_to_pred.mean()) / 2.0
    chamfer_max = float(max(pred_to_gt.max(), gt_to_pred.max()))
    chamfer_p95 = float(max(np.percentile(pred_to_gt, 95), np.percentile(gt_to_pred, 95)))
    assd = float(pred_to_gt.sum() + gt_to_pred.sum()) / float(pred_count + gt_count)
    return chamfer_mean, chamfer_p95, chamfer_max, assd


def cldice_score(pred01: np.ndarray, gt01: np.ndarray) -> float:
    pred_count = int(pred01.sum())
    gt_count = int(gt01.sum())

    if pred_count == 0 and gt_count == 0:
        return 1.0
    if pred_count == 0 or gt_count == 0:
        return 0.0

    tprec = float((pred01 & gt01).sum()) / float(pred_count + EPS)
    tsens = float((gt01 & pred01).sum()) / float(gt_count + EPS)
    return 2.0 * tprec * tsens / (tprec + tsens + EPS)


def count_components(mask01: np.ndarray, connectivity: int) -> int:
    conn = 8 if connectivity == 8 else 4
    num_labels, _ = cv2.connectedComponents(mask01.astype(np.uint8), connectivity=conn)
    return int(num_labels - 1)


def count_endpoints(mask01: np.ndarray) -> int:
    # Count 8-neighborhood degree for each skeleton pixel.
    kernel = np.array([[1, 1, 1],
                       [1, 10, 1],
                       [1, 1, 1]], dtype=np.uint8)
    coded = convolve(mask01.astype(np.uint8), kernel, mode="constant", cval=0)
    # A skeleton endpoint has value 11 = center(10) + exactly one neighbor.
    return int(np.sum(coded == 11))


def evaluate_one(pred01: np.ndarray, gt01: np.ndarray, tolerance: float, connectivity: int) -> Dict[str, float]:
    tp, fp, fn, precision, recall, f1 = tol_prf(pred01, gt01, tolerance)
    chamfer_mean, chamfer_p95, chamfer_max, assd = chamfer_metrics(pred01, gt01)
    cldice = cldice_score(pred01, gt01)

    pred_components = count_components(pred01, connectivity)
    gt_components = count_components(gt01, connectivity)
    pred_endpoints = count_endpoints(pred01)
    gt_endpoints = count_endpoints(gt01)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tol_precision": precision,
        "tol_recall": recall,
        "tol_f1": f1,
        "cldice": cldice,
        "chamfer_mean": chamfer_mean,
        "chamfer_p95": chamfer_p95,
        "chamfer_max": chamfer_max,
        "assd": assd,
        "pred_components": pred_components,
        "gt_components": gt_components,
        "pred_endpoints": pred_endpoints,
        "gt_endpoints": gt_endpoints,
        "component_diff": pred_components - gt_components,
        "endpoint_diff": pred_endpoints - gt_endpoints,
    }


def summarize(per_image: List[Dict[str, float]]) -> Dict[str, float]:
    total_tp = sum(x["tp"] for x in per_image)
    total_fp = sum(x["fp"] for x in per_image)
    total_fn = sum(x["fn"] for x in per_image)
    tol_precision = total_tp / (total_tp + total_fp + EPS)
    tol_recall = total_tp / (total_tp + total_fn + EPS)
    tol_f1 = 2.0 * tol_precision * tol_recall / (tol_precision + tol_recall + EPS)

    mean_keys = [
        "cldice", "chamfer_mean", "chamfer_p95", "chamfer_max", "assd",
        "pred_components", "gt_components", "pred_endpoints", "gt_endpoints",
        "component_diff", "endpoint_diff",
    ]
    summary = {
        "tol_precision": float(tol_precision),
        "tol_recall": float(tol_recall),
        "tol_f1": float(tol_f1),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
    }
    for key in mean_keys:
        vals = [x[key] for x in per_image]
        summary[f"mean_{key}"] = float(np.mean(vals))
    return summary


def round_for_json(value):
    if isinstance(value, dict):
        return {k: round_for_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [round_for_json(v) for v in value]
    if isinstance(value, float):
        if np.isinf(value) or np.isnan(value):
            return value
        return round(value, 4)
    return value


def main():
    args = parse_args()
    pairs = collect_pairs(args.pred_dir, args.gt_dir)

    per_image = []
    for stem, pred_path, gt_path in tqdm(pairs, desc="Evaluating skeletons"):
        pred01 = maybe_skeletonize(load_binary_mask(pred_path), args.skeletonize_pred)
        gt01 = maybe_skeletonize(load_binary_mask(gt_path), args.skeletonize_gt)

        if pred01.shape != gt01.shape:
            raise ValueError(f"Shape mismatch for {stem}: pred {pred01.shape}, gt {gt01.shape}")

        metrics = evaluate_one(pred01, gt01, args.tolerance, args.connectivity)
        metrics["stem"] = stem
        per_image.append(metrics)

    summary = summarize(per_image)

    print("=== Skeleton-Level Evaluation ===")
    print(f"Images:               {len(per_image)}")
    print(f"Tolerance:            {args.tolerance:.2f}px")
    print(f"Tolerance Precision:  {summary['tol_precision']:.4f}")
    print(f"Tolerance Recall:     {summary['tol_recall']:.4f}")
    print(f"Tolerance F1:         {summary['tol_f1']:.4f}")
    print(f"Mean clDice:          {summary['mean_cldice']:.4f}")
    print(f"Mean Chamfer:         {summary['mean_chamfer_mean']:.4f}")
    print(f"Mean Chamfer@95:      {summary['mean_chamfer_p95']:.4f}")
    print(f"Mean ASSD:            {summary['mean_assd']:.4f}")
    print(f"Mean Pred Components: {summary['mean_pred_components']:.2f}")
    print(f"Mean GT Components:   {summary['mean_gt_components']:.2f}")
    print(f"Mean Pred Endpoints:  {summary['mean_pred_endpoints']:.2f}")
    print(f"Mean GT Endpoints:    {summary['mean_gt_endpoints']:.2f}")
    print(f"Mean Component Diff:  {summary['mean_component_diff']:.2f}")
    print(f"Mean Endpoint Diff:   {summary['mean_endpoint_diff']:.2f}")

    if args.save_json:
        save_dir = os.path.dirname(args.save_json)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": round_for_json(summary),
                    "per_image": round_for_json(per_image),
                },
                f,
                indent=2,
            )
        print(f"Saved JSON to: {args.save_json}")


if __name__ == "__main__":
    main()

    """
    Usage (example):
    python tools/agricultural_parcel/metrics/eval_skeleton_quality.py \
        --pred_dir ./outputs/ai4smallfarms_vmamba-s_m_vh-ldm_dualseg_kl4_b2_w2_edge-wbce_parcel-ce/edge_thresh-0.5_skel \
        --gt_dir ../../agricultural_parcel_extraction/AI4SmallFarms_split_0.05/test/edge_masks_w1 \
        --tolerance 1.0 \
        --save_json ./outputs/ai4smallfarms_vmamba-s_m_vh-ldm_dualseg_kl4_b2_w2_edge-wbce_parcel-ce/skeleton_eval.json

    If the GT is not yet a strict 1-pixel thin reference, you can also add:
    --skeletonize_gt

    If the prediction input is still a binary edge mask rather than an
    already-skeletonized result, you can also add:
    --skeletonize_pred

    How to interpret the outputs:
    Higher tol_f1: the skeleton is closer to the true centerline.
    Higher clDice: the topology is more consistent.
    Lower chamfer/assd: the geometric offset is smaller.
    Higher pred_components and pred_endpoints: the prediction is usually more
    fragmented and less suitable for closed-region extraction.
    
    When comparing w1 and w2, it is usually most informative to check:
    Which model has higher tol_f1 / clDice.
    Which model has lower chamfer / assd.
    Which model has fewer components / endpoints and stays closer to GT.
    """

    """
    "After skeletonization, which model gives an edge graph that is close to
    the centerline, sufficiently connected, and still usable for downstream
    closed-region extraction?"
    ai4smallfarms_vmamba-s_m_vh-ldm_kl4_b2_w1-wbce
    "tol_precision": 0.5653,
    "tol_recall": 0.5494,
    "tol_f1": 0.5572,
    "tp": 612682,
    "fp": 471182,
    "fn": 502459,
    "mean_cldice": 0.2242,
    "mean_chamfer_mean": Infinity,
    "mean_chamfer_p95": Infinity,
    "mean_chamfer_max": Infinity,
    "mean_assd": Infinity,
    "mean_pred_components": 11.8302,
    "mean_gt_components": 3.9057,
    "mean_pred_endpoints": 30.5377,
    "mean_gt_endpoints": 0.4858,
    "mean_component_diff": 7.9245,
    "mean_endpoint_diff": 30.0519

    ai4smallfarms_vmamba-s_m_vh-ldm_kl4_b2_w2-wbce
    "tol_precision": 0.5598,
    "tol_recall": 0.5472,
    "tol_f1": 0.5534,
    "tp": 610791,
    "fp": 480358,
    "fn": 505418,
    "mean_cldice": 0.2178,
    "mean_chamfer_mean": Infinity,
    "mean_chamfer_p95": Infinity,
    "mean_chamfer_max": Infinity,
    "mean_assd": Infinity,
    "mean_pred_components": 6.1038,
    "mean_gt_components": 3.9057,
    "mean_pred_endpoints": 16.3726,
    "mean_gt_endpoints": 0.4858,
    "mean_component_diff": 2.1981,
    "mean_endpoint_diff": 15.8868

    ai4smallfarms_vmamba-s_m_vh-ldm_dualseg_kl4_b2_w2_edge-wbce_parcel-ce
    "tol_precision": 0.5521,
    "tol_recall": 0.5475,
    "tol_f1": 0.5498,
    "tp": 611098,
    "fp": 495727,
    "fn": 505150,
    "mean_cldice": 0.2177,
    "mean_chamfer_mean": Infinity,
    "mean_chamfer_p95": Infinity,
    "mean_chamfer_max": Infinity,
    "mean_assd": Infinity,
    "mean_pred_components": 5.7642,
    "mean_gt_components": 3.9057,
    "mean_pred_endpoints": 15.4575,
    "mean_gt_endpoints": 0.4858,
    "mean_component_diff": 1.8585,
    "mean_endpoint_diff": 14.9717

    A possible interpretation is that w1 learns a skeleton closer to the thin
    GT target but remains too fragmented, while w2 and dualseg+w2 learn a
    skeleton that is more suitable for graph construction and closed-region
    extraction, with dualseg+w2 showing the most stable structure.
    """
