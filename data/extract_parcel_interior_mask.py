#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract parcel interior masks from parcel masks and edge masks.

The script computes:
    parcel_interior_mask = parcel_mask - edge_mask

Both inputs are expected to be binary masks with values in {0, 1}. The output
is also saved as a binary mask with values in {0, 1}.

Usage example:
  python data/extract_parcel_interior_mask.py \
    --parcel_mask_dir /path/to/parcel_masks \
    --edge_mask_dir /path/to/edge_masks \
    --output_dir /path/to/parcel_interior_masks
"""

import argparse
import os
from os import path as osp

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract parcel interior masks by subtracting edge masks from parcel masks."
    )
    parser.add_argument("--parcel_mask_dir", required=True, help="Directory of parcel masks.")
    parser.add_argument("--edge_mask_dir", required=True, help="Directory of edge masks.")
    parser.add_argument("--output_dir", required=True, help="Directory to save parcel interior masks.")
    parser.add_argument(
        "--exts",
        default="png,jpg,jpeg,tif,tiff,bmp",
        help="Comma-separated image extensions to process.",
    )
    return parser.parse_args()


def is_image_file(path, exts):
    return osp.isfile(path) and osp.splitext(path)[1][1:].lower() in exts


def load_binary_mask(path):
    arr = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    uniq = set(np.unique(arr).tolist())
    if not uniq.issubset({0, 1}):
        raise ValueError(f"Mask is not binary 0/1: {path}, unique values={sorted(uniq)}")
    return arr


def save_binary_mask(path, arr):
    os.makedirs(osp.dirname(path), exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def main():
    args = parse_args()
    exts = {e.strip().lower() for e in args.exts.split(",") if e.strip()}
    os.makedirs(args.output_dir, exist_ok=True)

    total = 0
    clipped = 0

    for dirpath, _, filenames in os.walk(args.parcel_mask_dir):
        for fn in filenames:
            parcel_path = osp.join(dirpath, fn)
            if not is_image_file(parcel_path, exts):
                continue

            rel_path = osp.relpath(parcel_path, args.parcel_mask_dir)
            edge_path = osp.join(args.edge_mask_dir, rel_path)
            out_path = osp.splitext(osp.join(args.output_dir, rel_path))[0] + ".png"

            if not osp.isfile(edge_path):
                raise FileNotFoundError(f"Missing matching edge mask: {edge_path}")

            parcel_mask = load_binary_mask(parcel_path).astype(np.int16)
            edge_mask = load_binary_mask(edge_path).astype(np.int16)

            if parcel_mask.shape != edge_mask.shape:
                raise ValueError(
                    f"Shape mismatch for {rel_path}: parcel={parcel_mask.shape}, edge={edge_mask.shape}"
                )

            interior = parcel_mask - edge_mask
            if np.any(interior < 0):
                clipped += 1
                print(f"[WARN] edge_mask has foreground outside parcel_mask, clipping negatives: {rel_path}")

            interior = np.clip(interior, 0, 1).astype(np.uint8)
            save_binary_mask(out_path, interior)

            total += 1
            print(f"[OK] {rel_path}")

    print("\n== Done ==")
    print(f"Processed: {total}")
    print(f"Saved to: {args.output_dir}")
    print(f"Clipped negatives: {clipped}")


if __name__ == "__main__":
    main()

    """
    python data/extract_parcel_interior_mask.py \
      --parcel_mask_dir ../AI4SmallFarms/train/parcel_masks \
      --edge_mask_dir ../AI4SmallFarms/train/masks \
      --output_dir ../AI4SmallFarms/train/parcel_interior_masks
    """
