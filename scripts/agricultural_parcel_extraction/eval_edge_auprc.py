#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute dataset-wide pixel edge AUPRC from score maps and binary edge masks.

Example: python eval_edge_auprc.py --pred_dir /path/to/scores --gt_dir /path/to/masks
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def read_target(path):
    if path.suffix.lower() == ".npy":
        mask = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L"))
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D ground truth: {path}, shape={mask.shape}")
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return mask > 127
    if not np.isin(mask, [0, 1, 255]).all():
        raise ValueError(f"Expected a binary ground truth: {path}")
    return mask > 0


def image_counts(gt_path, pred_dir, input_format):
    target = read_target(gt_path)
    if input_format == "prob-png":
        path = pred_dir / f"{gt_path.stem}_prob_1.png"
        with Image.open(path) as image:
            if image.mode != "L":
                raise ValueError(f"Expected an 8-bit grayscale probability PNG: {path}")
            scores = np.asarray(image, dtype=np.float32) / 255.0
    else:
        path = pred_dir / f"{gt_path.stem}.npy"
        scores = np.load(path, allow_pickle=False)
        if input_format == "ldm-recon" and scores.shape == (3, *target.shape):
            scores = scores.mean(axis=0, dtype=np.float32)
        if scores.shape != target.shape or not np.isfinite(scores).all():
            raise ValueError(f"Invalid scores: {path}, shape={scores.shape}, GT={target.shape}")
        if input_format == "ldm-recon":
            scores = (np.clip(scores, -1.0, 1.0) + 1.0) / 2.0
    if scores.shape != target.shape:
        raise ValueError(f"Shape mismatch: {path}, shape={scores.shape}, GT={target.shape}")

    levels, inverse, total = np.unique(scores.ravel(), return_inverse=True, return_counts=True)
    positive = np.bincount(inverse.ravel()[target.ravel()], minlength=len(levels))
    return levels, positive, total


def merge_counts(left, right):
    levels = np.union1d(left[0], right[0])
    positive = np.zeros(len(levels), dtype=np.int64)
    total = np.zeros_like(positive)
    for scores, edges, pixels in (left, right):
        indices = np.searchsorted(levels, scores)
        positive[indices] += edges
        total[indices] += pixels
    return levels, positive, total


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pred_dir", type=Path, required=True)
    parser.add_argument("--gt_dir", type=Path, required=True)
    parser.add_argument("--input-format", choices=["npy", "ldm-recon", "prob-png"], default="npy",
                        help="2D continuous NPY (default), decoded LDM NPY, or edge-class probability PNG.")
    parser.add_argument("--workers", type=int, default=4, help="Number of CPU worker threads.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}
    files = sorted(p for p in args.gt_dir.iterdir() if p.is_file() and p.suffix.lower() in suffixes)
    if not files or len({p.stem for p in files}) != len(files):
        parser.error("Expected a nonempty GT directory with unique filename stems.")

    evaluate = partial(image_counts, pred_dir=args.pred_dir, input_format=args.input_format)
    # Merge equal-sized groups of images to avoid repeatedly sorting the entire dataset.
    groups = {}
    with ThreadPoolExecutor(args.workers) as pool, tqdm(total=len(files), unit="img") as progress:
        for start in range(0, len(files), args.workers):
            for counts in pool.map(evaluate, files[start:start + args.workers]):
                size = 1
                while size in groups:
                    counts = merge_counts(groups.pop(size), counts)
                    size *= 2
                groups[size] = counts
                progress.update()
    counts = groups.pop(min(groups))
    for size in sorted(groups):
        counts = merge_counts(counts, groups.pop(size))

    _, positives, totals = counts
    if positives.sum() == 0:
        parser.error("Edge AUPRC is undefined because the dataset contains no positive GT pixels.")
    precision = np.cumsum(positives[::-1]) / np.cumsum(totals[::-1])
    previous_precision = np.r_[1.0, precision[:-1]]
    delta_recall = positives[::-1] / positives.sum()
    area = np.sum(delta_recall * (previous_precision + precision) / 2)
    print(f"Images: {len(files)} | Pixels: {totals.sum()} | GT edge pixels: {positives.sum()}")
    print(f"Pixel Edge AUPRC (trapezoidal): {area:.6f}")


if __name__ == "__main__":
    main()
