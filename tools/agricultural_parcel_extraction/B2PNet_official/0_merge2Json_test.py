#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Collect patch-level polygon predictions into whole-tile COCO JSON files.

This is the first step of the B2PNet official-style patch polygon stitching
pipeline. It reads one patch-level prediction JSON per tile, converts patch
coordinates to tile coordinates using the Sx/Sy fields in patch file names, and
writes `{place}_whole_all.json` files for the following filtering step.

Example:
    python tools/agricultural_parcel_extraction/B2PNet_official/0_merge2Json_test.py \
        --patch-pred-root /path/to/patch_pred \
        --tile-gt-root /path/to/whole_Json \
        --out-root /path/to/whole_Json_out \
        --places 8_cambodia 12_cambodia
"""

import argparse
import json
import os

import numpy as np
from shapely.geometry import Polygon


DEFAULT_PLACES = [
    "8_cambodia", "12_cambodia", "16_cambodia", "21_cambodia", "26_vietnam",
    "27_vietnam", "30_vietnam", "46_vietnam", "56_vietnam", "58_cambodia",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Lift patch-level polygon predictions into tile coordinates."
    )
    parser.add_argument(
        "--patch-pred-root",
        default="./outputs/ai4smallfarms_M5/test_overlap_512_256/ddim/v2_vertex_guided_polygonize/gs1.0_st0.25_msa16/dt5_ce2_at0.1/pred",
        help="Directory containing patch-level prediction JSON files named <place>.json.",
    )
    parser.add_argument(
        "--tile-gt-root",
        default="../AI4SmallFarms/whole_Json",
        help="Directory containing whole-tile COCO GT JSON files named <place>.json.",
    )
    parser.add_argument(
        "--patch-image-root",
        default="../AI4SmallFarms/test_overlap_512_256",
        help="Directory containing patch image folders named <place>; used when prediction JSON lacks image file names.",
    )
    parser.add_argument(
        "--out-root",
        default="./outputs/ai4smallfarms_M5/test_overlap_512_256/ddim/B2PNet_official/whole_Json",
        help="Output directory for lifted whole-tile JSON files.",
    )
    parser.add_argument(
        "--places",
        nargs="+",
        default=DEFAULT_PLACES,
        help="Tile names to process.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=512,
        help="Patch size used to clip local polygon coordinates.",
    )
    parser.add_argument(
        "--select-mode",
        choices=["all", "aligned_plus_edge", "non_aligned"],
        default="all",
        help="Patch selection mode from the original B2PNet script.",
    )
    parser.add_argument(
        "--category-id",
        type=int,
        default=0,
        help="Category id used in exported tile COCO annotations.",
    )
    return parser.parse_args()


def parse_xymin_from_fname(fname):
    sx = int(fname.split("_Sx_")[1].split("_")[0])
    sy = int(fname.split("_Sy_")[1].split("_")[0])
    return sx, sy


def load_tile_info(tile_gt_json):
    with open(tile_gt_json, "r", encoding="utf-8") as f:
        coco = json.load(f)
    img = coco["images"][0]
    return {
        "id": 0,
        "file_name": img.get("file_name", os.path.basename(tile_gt_json)),
        "height": int(img["height"]),
        "width": int(img["width"]),
    }


def load_patch_predictions(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        id_to_file = {int(img["id"]): img["file_name"] for img in data.get("images", [])}
        anns = data.get("annotations", [])
    else:
        id_to_file = {}
        anns = data
    return anns, id_to_file


def build_id_to_file_from_patch_folder(patch_folder, anns):
    image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    names = [
        name for name in sorted(os.listdir(patch_folder))
        if os.path.splitext(name)[1].lower() in image_exts
    ]
    if not names:
        return {}

    image_ids = [int(ann["image_id"]) for ann in anns if "image_id" in ann]
    start_id = 0 if image_ids and min(image_ids) == 0 else 1
    return {idx + start_id: name for idx, name in enumerate(names)}


def annotation_to_points(ann):
    if "seg_coord" in ann:
        pts = np.asarray(ann["seg_coord"], dtype=np.float64)
    else:
        seg = ann.get("segmentation")
        if not isinstance(seg, list) or not seg:
            return None
        pts = np.asarray(seg[0], dtype=np.float64).reshape(-1, 2)

    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return None
    return pts


def keep_patch(fname, sx, sy, tile_width, tile_height, patch_size, select_mode):
    if select_mode == "all":
        return True

    aligned = (sx % patch_size == 0) and (sy % patch_size == 0)
    edge_br = (sx + patch_size >= tile_width) or (sy + patch_size >= tile_height)

    if select_mode == "aligned_plus_edge":
        return aligned or edge_br
    if select_mode == "non_aligned":
        return not aligned
    return True


def collect_one_tile(args, place):
    pred_path = os.path.join(args.patch_pred_root, f"{place}.json")
    tile_gt_json = os.path.join(args.tile_gt_root, f"{place}.json")
    out_path = os.path.join(args.out_root, f"{place}_whole_{args.select_mode}.json")

    anns, id_to_file = load_patch_predictions(pred_path)
    if not id_to_file:
        patch_folder = os.path.join(args.patch_image_root, place)
        id_to_file = build_id_to_file_from_patch_folder(patch_folder, anns)

    img_info = load_tile_info(tile_gt_json)
    tile_width = img_info["width"]
    tile_height = img_info["height"]

    items = []
    for ann in anns:
        image_id = int(ann["image_id"])
        fname = id_to_file.get(image_id, ann.get("file_name"))
        if fname is None:
            raise ValueError(
                f"Patch file name is unavailable for image_id={image_id} in {pred_path}"
            )

        sx, sy = parse_xymin_from_fname(fname)
        if not keep_patch(fname, sx, sy, tile_width, tile_height, args.patch_size, args.select_mode):
            continue

        poly = annotation_to_points(ann)
        if poly is None:
            continue

        poly[:, 0] = np.clip(poly[:, 0], 0, args.patch_size)
        poly[:, 1] = np.clip(poly[:, 1], 0, args.patch_size)
        abs_poly = poly + np.array([sx, sy], dtype=np.float64)

        x0, y0 = abs_poly.min(axis=0)
        x1, y1 = abs_poly.max(axis=0)
        if (x1 - x0) <= 0 or (y1 - y0) <= 0:
            continue

        geom = Polygon(abs_poly)
        if geom.is_empty or geom.area <= 0:
            continue
        items.append({"poly": abs_poly, "box": [float(x0), float(y0), float(x1), float(y1)], "area": float(geom.area)})

    out = {
        "images": [img_info],
        "type": "instance",
        "categories": [{"supercategory": "none", "id": args.category_id, "name": "CultivatedLand"}],
        "annotations": [],
    }

    for ann_id, item in enumerate(items):
        x0, y0, x1, y1 = item["box"]
        out["annotations"].append({
            "segmentation": [item["poly"].flatten().tolist()],
            "area": item["area"],
            "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
            "category_id": args.category_id,
            "id": ann_id,
            "iscrowd": 0,
            "ignore": 0,
            "image_id": img_info["id"],
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[{place}] collected {len(out['annotations'])} polygons -> {out_path}")


def main():
    args = parse_args()
    for place in args.places:
        collect_one_tile(args, place)


if __name__ == "__main__":
    main()
