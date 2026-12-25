#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Stitch patch-level predictions back into one tile.

Overall idea
------------
This script follows a raster-style valid-region stitching strategy that is
similar in spirit to the overlap-tile fusion rule in [20]:
`The Winning Solution to the iFLYTEK Challenge 2021 Cultivated Land
Extraction from High-Resolution Remote Sensing Images`.

Each patch prediction is first placed back to its tile-global coordinates using
the `_Sx_/_Sy_/_Ex_/_Ey_` fields encoded in the file name, such as
``xxx_Sx_0_Sy_0_Ex_512_Ey_512.png`` or ``.npy``. Instead of using the full
patch content, the script only keeps one valid region from each patch:

- for non-edge patches, only the center region is kept;
- for tile-boundary patches, the valid region is expanded toward the outer tile
  border;
- in the ideal regular case, the valid regions of all patches should tile the
  full image seamlessly without overlap;
- near irregular tile borders, when the tile size is not an exact multiple of
  the patch layout, a small amount of residual overlap can still remain.

For each patch, the valid-region crop is copied back to the tile canvas. When
small residual overlaps remain near tile borders, the overlapping raster values
 are averaged.

Difference from [20]
--------------------
The rule in [20] is designed for object detection / instance segmentation. It
uses single ownership: an instance is kept only when the upper-left corner of
its detection box falls inside the target area of one patch.

This script is different. It does not keep or drop whole instances. Instead,
it directly crops the raster prediction by valid region and stitches the kept
pixel values back to the tile.

2x2 example
-----------
Assume:

- patch size = 512
- stride = 256
- four half-overlap patches form one 2x2 tile layout

Then the patch extents are:

- top-left:     `x 0-512,   y 0-512`
- top-right:    `x 256-768, y 0-512`
- bottom-left:  `x 0-512,   y 256-768`
- bottom-right: `x 256-768, y 256-768`

With `margin = 128`, the valid regions become:

- top-left patch:     `x 0-384,   y 0-384`
- top-right patch:    `x 384-768, y 0-384`
- bottom-left patch:  `x 0-384,   y 384-768`
- bottom-right patch: `x 384-768, y 384-768`

In this regular 2x2 example, these four valid regions exactly tile the full
`768 x 768` image. In more general edge cases, slight residual overlap can
appear near the last row or last column, and is then handled by averaging.

It supports grayscale ``.png`` masks and ``.npy`` probability maps. The output
format matches the input format for the selected files.

Example:
    python outputs/stitch_patch_predictions_to_tile.py \
        --input-dir /path/to/patch_predictions \
        --output-path /path/to/stitched_tile.npy \
        --suffix .npy \
        --margin 128
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stitch patch predictions back into one tile."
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
        "--margin",
        type=int,
        default=128,
        help="Border width removed from each non-edge patch before stitching.",
    )
    return parser.parse_args()


def parse_tile_position(file_name: str):
    split_sx = file_name.find("_Sx_")
    split_sy = file_name.find("_Sy_")
    split_ex = file_name.find("_Ex_")
    split_ey = file_name.find("_Ey_")

    if split_sx == -1 or split_sy == -1 or split_ex == -1 or split_ey == -1:
        raise ValueError(f"Invalid patch file name: {file_name}")

    sx = int(file_name[split_sx + 4 : split_sy])
    sy = int(file_name[split_sy + 4 : split_ex])
    ex = int(file_name[split_ex + 4 : split_ey])
    ey = int(file_name[split_ey + 4 : file_name.rfind(".")])
    return sx, sy, ex, ey


def get_valid_region(sx, sy, ex, ey, tile_w, tile_h, margin):
    patch_w = ex - sx
    patch_h = ey - sy

    local_x1 = margin
    local_y1 = margin
    local_x2 = patch_w - margin
    local_y2 = patch_h - margin

    if sx == 0:
        local_x1 = 0
    if sy == 0:
        local_y1 = 0
    if ex == tile_w:
        local_x2 = patch_w
    if ey == tile_h:
        local_y2 = patch_h

    local_x1 = max(0, local_x1)
    local_y1 = max(0, local_y1)
    local_x2 = min(patch_w, local_x2)
    local_y2 = min(patch_h, local_y2)

    if local_x2 <= local_x1:
        local_x1, local_x2 = 0, patch_w
    if local_y2 <= local_y1:
        local_y1, local_y2 = 0, patch_h

    global_x1 = sx + local_x1
    global_y1 = sy + local_y1
    global_x2 = sx + local_x2
    global_y2 = sy + local_y2

    return local_x1, local_y1, local_x2, local_y2, global_x1, global_y1, global_x2, global_y2


def load_patch(file_path: Path):
    if file_path.suffix == ".npy":
        array = np.load(file_path)
        if array.ndim == 3:  # (2, 512, 512)
            array = array[1, :, :]  # channel 0: background, channel 1: edge
    else:
        array = np.array(Image.open(file_path).convert("L"))

    if array.ndim != 2:
        raise ValueError(f"Only 2D patch arrays are supported: {file_path}, got shape={array.shape}")

    return array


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


def stitch_one_tile(input_dir: Path, output_path: Path, suffix: str, margin: int):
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

        lx1, ly1, lx2, ly2, gx1, gy1, gx2, gy2 = get_valid_region(
            sx, sy, ex, ey, tile_w, tile_h, margin
        )

        value_sum[gy1:gy2, gx1:gx2] += patch[ly1:ly2, lx1:lx2]
        count_sum[gy1:gy2, gx1:gx2] += 1.0

    if count_sum.min() == 0:
        print("Warning: some pixels were not covered. Check patch coordinates and margin.")

    stitched = value_sum / np.maximum(count_sum, 1e-6)
    stitched = cast_like_reference(stitched, reference_dtype)
    save_output(output_path, stitched)

    print(f"Patched files: {len(patch_paths)}")
    print(f"Tile size: H={tile_h}, W={tile_w}")
    print(f"Margin: {margin}")
    print(f"Saved to: {output_path}")


def main():
    args = parse_args()

    if args.tile_names is None:
        stitch_one_tile(
            input_dir=args.input_dir,
            output_path=args.output_path,
            suffix=args.suffix,
            margin=args.margin,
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
            margin=args.margin,
        )


if __name__ == "__main__":
    main()

    """
    python outputs/stitch_patch_predictions_to_tile.py \
        --input-dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/test_overlap_512_256/prob_map_npy/8_cambodia \
        --output-path ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/test_overlap_512_256/prob_map_8_cambodia.npy \
        --suffix .npy \
        --margin 128
    """
