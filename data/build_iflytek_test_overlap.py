#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build overlapping iFLYTEK GeoTIFF patches from four-band tiles.

Example:
    python build_iflytek_test_overlap.py --input-dir /path/to/whole_tif --output-dir /path/to/patches
"""

import argparse
from pathlib import Path

import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[2] / "iFLYTEK"
SIZE = 512
STRIDE = 256


def starts(length):
    # Anchor the final window to the edge without duplicating aligned windows.
    return [*range(0, length - SIZE, STRIDE), length - SIZE]


def write_tile(path, folder):
    count = 0
    with rasterio.open(path) as src:
        if src.count != 4 or src.dtypes[0] != "uint8" or min(src.shape) < SIZE:
            raise ValueError(f"Expected a four-band uint8 tile of at least {SIZE} pixels: {path}")
        for y in starts(src.height):
            for x in starts(src.width):
                name = f"{path.stem}_Sx_{x}_Sy_{y}_Ex_{x+SIZE}_Ey_{y+SIZE}.tif"
                count += 1
                window = Window(x, y, SIZE, SIZE)
                # Match the original channel swap and five-row GeoTIFF strips.
                pixels = src.read([3, 2, 1], window=window)
                with rasterio.open(
                    folder / name, "w", driver="GTiff", width=SIZE, height=SIZE,
                    count=3, dtype="uint8", crs=src.crs,
                    transform=src.window_transform(window), blockysize=5,
                ) as dst:
                    dst.write(pixels)
    return count


def main():
    parser = argparse.ArgumentParser(description="Generate overlapping patches for the 15 iFLYTEK test tiles.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "whole_tif", help="Four-band test GeoTIFFs.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "test_overlap_512_256",
                        help="New directory for overlapping patches.")
    args = parser.parse_args()
    regions = """CGDZ_8 CGDZ_10 CGHA_20 CGHA_21 CGHE_12 CGJC_22 CGJN_15 CGJQ_14
                 CGLY_17 CGMY_8 CGSG_18 CGSH_12 CGWH_17 CGZJ_21 CGZY_23""".split()
    tiles = [args.input_dir / f"{region}_offset.tif" for region in regions]
    missing = [p.name for p in tiles if not p.is_file()]
    if missing:
        parser.error("Missing test tiles: " + ", ".join(missing))
    if args.output_dir.exists():
        parser.error("Choose a new output directory to avoid overwriting existing patches.")
    args.output_dir.mkdir(parents=True)
    for tile in tiles:
        folder = args.output_dir / tile.stem
        folder.mkdir()
        count = write_tile(tile, folder)
        print(f"{tile.stem}: {count} patches", flush=True)


if __name__ == "__main__":
    main()
