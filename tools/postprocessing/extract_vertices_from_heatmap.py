#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract vertex coordinates from predicted heatmaps.

This script reads vertex heatmaps stored as `.npy`, applies NMS and thresholding,
and saves the extracted vertex coordinates as `.json`. It can process a whole
directory or a single heatmap selected by name.

Example:
    python tools/postprocessing/extract_vertices_from_heatmap.py \
        --input_dir /path/to/heatmaps \
        --save_dir /path/to/vertices_json \
        --threshold 0.1
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract vertices from predicted vertex heatmaps."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing predicted vertex heatmaps (.npy).",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="Directory for extracted vertex JSON files.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional heatmap name to process once, with or without the .npy suffix.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Score threshold for vertex candidates.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=None,
        help="Optional maximum number of vertices per heatmap.",
    )
    parser.add_argument(
        "--kernel_size",
        type=int,
        default=3,
        help="Odd kernel size used for NMS.",
    )
    parser.add_argument(
        "--gt_dir",
        type=str,
        default=None,
        help="Optional directory containing ground-truth vertex JSON files.",
    )
    parser.add_argument(
        "--dist_thresh",
        type=float,
        default=5.0,
        help="Matching distance used during evaluation.",
    )
    return parser.parse_args()


def non_maximum_suppression(heatmap, kernel_size=3):
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be an odd integer.")

    pad = kernel_size // 2
    pooled = F.max_pool2d(heatmap, kernel_size, stride=1, padding=pad)
    return heatmap * (heatmap == pooled).float()


def extract_vertices(prob_map, threshold, topk, kernel_size):
    if prob_map.ndim == 3 and prob_map.shape[0] == 3:
        prob_map = prob_map.mean(axis=0)
        prob_map = (prob_map + 1.0) / 2.0
    elif prob_map.ndim != 2:
        raise ValueError(f"Unsupported shape {prob_map.shape}, expected (H, W) or (3, H, W).")

    tensor_map = torch.from_numpy(prob_map).unsqueeze(0).float()
    nms_map = non_maximum_suppression(tensor_map, kernel_size=kernel_size).squeeze(0)

    flat = nms_map.flatten()
    if topk is None:
        indices = torch.nonzero(flat > threshold, as_tuple=False).squeeze(1)
        if indices.numel() == 0:
            return []
        scores = flat[indices]
        indices = indices[torch.argsort(scores, descending=True)]
    else:
        k = min(int(topk), flat.numel())
        scores, indices = torch.topk(flat, k=k)
        indices = indices[scores > threshold]

    width = prob_map.shape[1]
    y = indices // width
    x = indices % width
    return [[int(x_), int(y_)] for x_, y_ in zip(x.tolist(), y.tolist())]


def load_gt_vertices(json_path):
    if not os.path.exists(json_path):
        return []

    with open(json_path, "r", encoding="utf-8") as f:
        return [[int(x), int(y)] for x, y, *_ in json.load(f)]


def match_vertices(preds, gts, dist_thresh):
    if len(preds) == 0 or len(gts) == 0:
        return 0, len(preds), len(gts)

    tree = cKDTree(np.array(gts))
    matched_gt = set()
    tp = 0

    for pred in preds:
        dist, idx = tree.query(pred, distance_upper_bound=dist_thresh)
        if dist != np.inf and idx not in matched_gt:
            tp += 1
            matched_gt.add(idx)

    fp = len(preds) - tp
    fn = len(gts) - tp
    return tp, fp, fn


def collect_filenames(input_dir, name=None):
    if name is not None:
        filename = name if name.endswith(".npy") else f"{name}.npy"
        path = os.path.join(input_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Heatmap not found: {path}")
        return [filename]

    return sorted(f for f in os.listdir(input_dir) if f.endswith(".npy"))


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    filenames = collect_filenames(args.input_dir, args.name)
    all_tp = 0
    all_fp = 0
    all_fn = 0

    for filename in tqdm(filenames, desc="Processing"):
        name = os.path.splitext(filename)[0]
        heatmap_path = os.path.join(args.input_dir, filename)
        prob_map = np.load(heatmap_path)
        vertices = extract_vertices(
            prob_map,
            threshold=args.threshold,
            topk=args.topk,
            kernel_size=args.kernel_size,
        )

        save_path = os.path.join(args.save_dir, f"{name}.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(vertices, f)
        print(f"[OK] {name}: extracted {len(vertices)} vertices")

        if args.gt_dir:
            gt_path = os.path.join(args.gt_dir, f"{name}.json")
            gt_vertices = load_gt_vertices(gt_path)
            tp, fp, fn = match_vertices(vertices, gt_vertices, dist_thresh=args.dist_thresh)
            all_tp += tp
            all_fp += fp
            all_fn += fn

    if args.gt_dir:
        precision = all_tp / (all_tp + all_fp + 1e-8)
        recall = all_tp / (all_tp + all_fn + 1e-8)
        print("\n=== Evaluation Summary ===")
        print(f"TP: {all_tp} | FP: {all_fp} | FN: {all_fn}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")


if __name__ == "__main__":
    main()
