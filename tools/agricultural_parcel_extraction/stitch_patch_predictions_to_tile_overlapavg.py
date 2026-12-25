#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stitch patch-level raster predictions by full-overlap averaging.

This script is the direct-overlap averaging counterpart to
`stitch_patch_predictions_to_tile_validcrop.py`.

Unlike the valid-region stitching variant, this script does not crop each
patch to a center valid region. Every patch is placed back to tile-global
coordinates using the `_Sx_/_Sy_/_Ex_/_Ey_` fields encoded in the file name,
and all covered pixels contribute to the final tile prediction. In overlap
areas, the pixel values are averaged directly.

This variant is intended for continuous raster outputs such as parcel masks,
edge probability maps, and vertex heatmaps, where using the full overlap may
help reduce hard seam transitions between neighboring patches.

It supports grayscale `.png` masks and `.npy` probability maps. The output
format matches the input format for the selected files.

Example:
    python tools/agricultural_parcel_extraction/stitch_patch_predictions_to_tile_overlapavg.py \
        --input-dir /path/to/patch_predictions \
        --output-path /path/to/stitched_tile.npy \
        --suffix .npy
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stitch patch predictions back into one tile by full-overlap averaging."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory that contains patch prediction files for one tile.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Path to save the stitched tile prediction. When --tile_names is used, this is treated as the output directory.",
    )
    parser.add_argument(
        "--tile_names",
        nargs="+",
        default=None,
        help="Optional tile names to process sequentially. When provided, input-dir is treated as the parent directory of per-tile patch folders.",
    )
    parser.add_argument(
        "--suffix",
        choices=[".png", ".npy"],
        required=True,
        help="File type to read from the input directory.",
    )
    parser.add_argument(
        "--mask_patch_boundary_px",
        type=int,
        default=0,
        help="Optional width in pixels used to suppress internal patch-boundary responses before stitching. Use 0 to disable.",
    )
    return parser.parse_args()


def parse_tile_position(file_name: str):
    split_sx = file_name.find("_Sx_")
    split_sy = file_name.find("_Sy_")
    split_ex = file_name.find("_Ex_")
    split_ey = file_name.find("_Ey_")

    if split_sx == -1 or split_sy == -1 or split_ex == -1 or split_ey == -1:
        raise ValueError(f"Invalid patch file name: {file_name}")

    sx = int(file_name[split_sx + 4: split_sy])
    sy = int(file_name[split_sy + 4: split_ex])
    ex = int(file_name[split_ex + 4: split_ey])
    ey = int(file_name[split_ey + 4: file_name.rfind(".")])
    return sx, sy, ex, ey


def load_patch(file_path: Path):
    if file_path.suffix == ".npy":
        array = np.load(file_path)
        if array.ndim == 3:
            array = array.astype(np.float32).mean(axis=0)
        array = np.clip(array, 0.0, 1.0)
    else:
        array = np.array(Image.open(file_path).convert("L"))

    if array.ndim != 2:
        raise ValueError(f"Only 2D patch arrays are supported: {file_path}, got shape={array.shape}")

    return array


def mask_patch_boundary(patch, sx, sy, ex, ey, tile_w, tile_h, width):
    if width <= 0:
        return patch

    masked = patch.copy()
    patch_h, patch_w = masked.shape
    w = int(width)

    if sx > 0:
        masked[:, :min(w, patch_w)] = 0.0
    if ex < tile_w:
        masked[:, max(0, patch_w - w):patch_w] = 0.0
    if sy > 0:
        masked[:min(w, patch_h), :] = 0.0
    if ey < tile_h:
        masked[max(0, patch_h - w):patch_h, :] = 0.0

    return masked


def save_output(output_path: Path, array: np.ndarray):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".npy":
        np.save(output_path, array)
    elif output_path.suffix == ".png":
        Image.fromarray(array).save(output_path)
    else:
        raise ValueError(f"Unsupported output file type: {output_path.suffix}")


def cast_like_reference(array: np.ndarray, dtype: np.dtype):
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        array = np.rint(array)
        array = np.clip(array, info.min, info.max)
        return array.astype(dtype)

    return array.astype(dtype)


def stitch_one_tile(input_dir: Path, output_path: Path, suffix: str, mask_patch_boundary_px: int):
    patch_paths = sorted(path for path in input_dir.glob(f"*{suffix}") if path.is_file())
    if not patch_paths:
        raise FileNotFoundError(f"No {suffix} files found in {input_dir}")

    if output_path.suffix != suffix:
        raise ValueError("The output file suffix must match the selected input suffix.")

    positions = [parse_tile_position(path.name) for path in patch_paths]
    tile_w = max(ex for _, _, ex, _ in positions)
    tile_h = max(ey for _, _, _, ey in positions)

    first_patch = load_patch(patch_paths[0])
    reference_dtype = first_patch.dtype

    value_sum = np.zeros((tile_h, tile_w), dtype=np.float32)
    count_sum = np.zeros((tile_h, tile_w), dtype=np.float32)

    for patch_path, (sx, sy, ex, ey) in zip(patch_paths, positions):
        patch = load_patch(patch_path)
        patch_h = ey - sy
        patch_w = ex - sx
        patch = patch[:patch_h, :patch_w].astype(np.float32)
        patch = mask_patch_boundary(
            patch,
            sx=sx,
            sy=sy,
            ex=ex,
            ey=ey,
            tile_w=tile_w,
            tile_h=tile_h,
            width=mask_patch_boundary_px,
        )

        value_sum[sy:ey, sx:ex] += patch
        count_sum[sy:ey, sx:ex] += 1.0

    if count_sum.min() == 0:
        print("Warning: some pixels were not covered. Check patch coordinates.")

    stitched = value_sum / np.maximum(count_sum, 1e-6)
    stitched = cast_like_reference(stitched, reference_dtype)
    save_output(output_path, stitched)

    print(f"Patched files: {len(patch_paths)}")
    print(f"Tile size: H={tile_h}, W={tile_w}")
    print("Fusion: full-overlap averaging")
    print(f"Mask internal patch boundary width: {mask_patch_boundary_px}")
    print(f"Saved to: {output_path}")


def main():
    args = parse_args()

    if args.tile_names is None:
        stitch_one_tile(
            input_dir=args.input_dir,
            output_path=args.output_path,
            suffix=args.suffix,
            mask_patch_boundary_px=args.mask_patch_boundary_px,
        )
        return

    args.output_path.mkdir(parents=True, exist_ok=True)
    for tile_name in args.tile_names:
        print(f"\n================ Stitching {tile_name} ================")
        input_dir = args.input_dir / tile_name
        output_path = args.output_path / f"{tile_name}{args.suffix}"
        stitch_one_tile(
            input_dir=input_dir,
            output_path=output_path,
            suffix=args.suffix,
            mask_patch_boundary_px=args.mask_patch_boundary_px,
        )


if __name__ == "__main__":
    main()
