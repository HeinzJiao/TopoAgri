#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pycocotools.coco import COCO
from pycocotools import mask as cocomask
import numpy as np
import json
import argparse
from tqdm import tqdm
import os
import cv2
from collections import defaultdict


def mask_to_boundary(mask, dilation_ratio=0.02):
    """将二值掩码转为“边界掩码”"""
    h, w = mask.shape
    img_diag = np.sqrt(h ** 2 + w ** 2)
    dilation = int(round(dilation_ratio * img_diag))
    if dilation < 1:
        dilation = 1

    new_mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    new_mask_erode = cv2.erode(new_mask, kernel, iterations=dilation)
    mask_erode = new_mask_erode[1:h + 1, 1:w + 1]
    return mask - mask_erode


def calc_IoU(a, b):
    """逐像素 IoU（用于边界 IoU 计算）"""
    i = np.logical_and(a, b)
    u = np.logical_or(a, b)
    I = int(i.sum())
    U = int(u.sum())
    if U == 0:
        return 1.0
    return I / (U + 1e-9)


def compute_n_ratio(pred_vertices, gt_vertices):
    if gt_vertices == 0:
        return 1 if pred_vertices == 0 else float('NaN')
    return pred_vertices / gt_vertices


def polygon_with_holes_to_rle(seg, h, w):
    """
    Convert one polygon instance in the convention
    [outer_ring, hole_1, hole_2, ...] to a single RLE.
    """
    if len(seg) == 0:
        empty = np.zeros((h, w), dtype=np.uint8, order="F")
        return cocomask.encode(empty)

    outer_rles = cocomask.frPyObjects([seg[0]], h, w)
    outer_rle = cocomask.merge(outer_rles) if isinstance(outer_rles, list) else outer_rles
    outer_mask = cocomask.decode(outer_rle).astype(bool)

    if len(seg) == 1:
        final_mask = outer_mask
    else:
        hole_rles = cocomask.frPyObjects(seg[1:], h, w)
        hole_rle = cocomask.merge(hole_rles) if isinstance(hole_rles, list) else hole_rles
        hole_mask = cocomask.decode(hole_rle).astype(bool)
        final_mask = np.logical_and(outer_mask, np.logical_not(hole_mask))

    final_mask = np.asfortranarray(final_mask.astype(np.uint8))
    return cocomask.encode(final_mask)


def polygon_seg_to_rle(seg, h, w):
    """
    Fast path for single-ring polygons, hole-aware path only when needed.
    Convention:
    - len(seg) == 1: one outer ring, no holes
    - len(seg) > 1: first ring is outer, remaining rings are holes
    """
    if len(seg) <= 1:
        rle = cocomask.frPyObjects(seg, h, w)
        return cocomask.merge(rle) if isinstance(rle, list) else rle
    return polygon_with_holes_to_rle(seg, h, w)


def anns_to_union_rle_and_N(anns, h, w):
    """
    将一个 image 的所有标注合并为 1 个 RLE；同时统计 polygon 的顶点总数 N。
    对 polygon segmentation 采用 [outer, holes...] 的口径。
    """
    rles = []
    N_vertices = 0
    for ann in anns:
        seg = ann.get('segmentation', [])
        if isinstance(seg, list):  # polygon(s) with first ring as outer and the rest as holes
            rles.append(polygon_seg_to_rle(seg, h, w))
            N_vertices += sum(len(poly) // 2 for poly in seg)
        elif isinstance(seg, dict):  # RLE
            rle = dict(seg)
            if isinstance(rle.get('counts'), str):
                rle['counts'] = rle['counts'].encode('utf-8')
            rles.append(rle)
    if not rles:
        empty = np.zeros((h, w), dtype=np.uint8, order="F")
        return cocomask.encode(empty), 0
    return cocomask.merge(rles), N_vertices


def compute_IoU_cIoU(input_json, gti_annotations, output_dir=None, quiet=False):
    """
    对一个 GT JSON 和一个 Pred JSON（完整 COCO 字典或仅 annotations 列表）计算：
    IoU / Boundary-IoU / C-IoU / n_ratio 的均值（跨该 JSON 中的所有 image_id）。
    返回一个 metrics 字典。
    """
    coco_gt = COCO(gti_annotations)

    with open(input_json, "r") as f:
        subm = json.load(f)

    if isinstance(subm, dict):
        coco_dt = COCO()
        coco_dt.dataset = subm
        coco_dt.createIndex()
        pred_list_for_cache = subm.get("annotations", [])
    elif isinstance(subm, list):
        coco_dt = coco_gt.loadRes(subm)
        pred_list_for_cache = subm
    else:
        raise ValueError("Prediction file must be a COCO dict or a list of result dicts.")

    all_image_ids = coco_gt.getImgIds()
    pred_image_ids = set(coco_dt.getImgIds())
    if not pred_image_ids.issubset(all_image_ids):
        missing_ids = pred_image_ids - set(all_image_ids)
        raise ValueError(f"Error: Predictions contain image IDs not in GT: {missing_ids}")

    gt_by_img = defaultdict(list)
    for ann in coco_gt.dataset["annotations"]:
        gt_by_img[ann["image_id"]].append(ann)
    dt_by_img = defaultdict(list)
    for ann in pred_list_for_cache:
        dt_by_img[ann["image_id"]].append(ann)

    results = []
    list_iou, list_ciou = [], []
    list_n_ratio, list_boundary_iou = [], []

    iterator = all_image_ids if quiet else tqdm(all_image_ids)
    for image_id in iterator:
        img = coco_gt.imgs[image_id]
        H, W = img["height"], img["width"]
        image_name = os.path.basename(img["file_name"])

        gt_rle, N_GT = anns_to_union_rle_and_N(gt_by_img.get(image_id, []), H, W)
        dt_rle, N = anns_to_union_rle_and_N(dt_by_img.get(image_id, []), H, W)

        iou = float(cocomask.iou([dt_rle], [gt_rle], [0])[0, 0])

        mask_gt = cocomask.decode(gt_rle)
        mask_dt = cocomask.decode(dt_rle)
        boundary_iou = calc_IoU(
            mask_to_boundary(mask_dt, dilation_ratio=0.02),
            mask_to_boundary(mask_gt, dilation_ratio=0.02)
        )

        ps = 1 - np.abs(N - N_GT) / (N + N_GT + 1e-9)
        c_iou = iou * ps
        n_ratio = compute_n_ratio(N, N_GT)

        list_iou.append(iou)
        list_boundary_iou.append(boundary_iou)
        list_ciou.append(c_iou)
        list_n_ratio.append(n_ratio)

        results.append({
            "image_name": image_name,
            "n_ratio": float(np.round(n_ratio, 4)) if not np.isnan(n_ratio) else float('nan'),
            "iou": float(np.round(iou, 4)),
            "c_iou": float(np.round(c_iou, 4)),
            "boundary_iou": float(np.round(boundary_iou, 4)),
        })

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        annotation_name = os.path.splitext(os.path.basename(input_json))[0]
        out_file = os.path.join(output_dir, annotation_name + "_iou_biou_ciou_n-ratio.jsonl")
        with open(out_file, "w") as f:
            for r in sorted(results, key=lambda x: x["image_name"]):
                json.dump(r, f, ensure_ascii=False)
                f.write("\n")

    metrics = {
        "Mean IoU": float(np.mean(list_iou)),
        "Mean Boundary IoU": float(np.mean(list_boundary_iou)),
        "Mean C-IoU": float(np.mean(list_ciou)),
        "Mean n_ratio": float(np.nanmean(list_n_ratio))
    }
    return metrics


def evaluate_from_places(places, gt_fmt, pred_fmt, out_dir=None):
    all_keys = [
        "Mean IoU", "Mean Boundary IoU", "Mean C-IoU", "Mean n_ratio"
    ]
    bag = {k: [] for k in all_keys}

    for place in places:
        gt_file = gt_fmt.format(place=place)
        dt_file = pred_fmt.format(place=place)
        if not os.path.exists(gt_file):
            print(f"[WARN] GT not found: {gt_file} (skip)")
            continue
        if not os.path.exists(dt_file):
            print(f"[WARN] Pred not found: {dt_file} (skip)")
            continue

        print(f"\n==> Evaluating {place}")
        m = compute_IoU_cIoU(
            input_json=dt_file,
            gti_annotations=gt_file,
            output_dir=out_dir,
            quiet=True
        )
        for k in all_keys:
            bag[k].append(m[k])
        print("  " + ", ".join([f"{k}={m[k]:.4f}" for k in all_keys]))

    print("\n=== Final Average over all images ===")
    final = {}
    for k, vals in bag.items():
        v = float(np.nanmean(vals)) if len(vals) else float('nan')
        final[k] = v
        print(f"{k}: {v:.6f}")
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-dir", required=True, help="Directory containing GT COCO JSON files named as <place>.json.")
    parser.add_argument("--pred-dir", required=True, help="Directory containing prediction COCO JSON files named as <place>.json.")
    parser.add_argument("--places", nargs="+", required=True, help="Tile / place names to evaluate, e.g. 8_cambodia 12_cambodia.")
    parser.add_argument("--out-dir", default=None, help="Optional directory for per-image JSONL outputs.")
    args = parser.parse_args()
    gt_fmt = os.path.join(args.gt_dir, "{place}.json")
    pred_fmt = os.path.join(args.pred_dir, "{place}.json")

    evaluate_from_places(
        places=args.places,
        gt_fmt=gt_fmt,
        pred_fmt=pred_fmt,
        out_dir=args.out_dir
    )
