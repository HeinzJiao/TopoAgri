#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute patch-level COCO polygon Precision / Recall / F1.

This is the patch-level counterpart of
`evaluation4Farms/eval_coco_Json/eval_PRF1_whole_coco.py`.

Supported prediction formats:
- COCO results list:
  [{"image_id": ..., "category_id": ..., "segmentation": ..., "score": ...}, ...]
- Full COCO-like dict:
  {"images": [...], "annotations": [...], "categories": [...]}

The matching protocol is the same as the whole-image script:
for each image and IoU threshold, predictions are matched greedily to unmatched
GT instances in descending score order, then TP / FP / FN are accumulated.

Example:
    PYTHONPATH=./:$PYTHONPATH python scripts/agricultural_parcel_extraction/eval_PRF1_patch_coco.py \
        --gt-file ../AI4SmallFarms/annotations/test.json \
        --dt-file ./outputs/model/ddim/v2_vertex_guided_polygonize/.../pred.json \
        --iou-thrs 0.5 0.75 0.9 \
        --score-thrs 0.0
"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as maskUtils


Counts = List[int]
TotalsByThr = Dict[float, Counts]


def normalize_rle(rle, height: int, width: int):
    if isinstance(rle, list):
        rle = maskUtils.frPyObjects(rle, height, width)
        if isinstance(rle, list):
            rle = maskUtils.merge(rle)
        return rle

    if isinstance(rle, dict):
        counts = rle.get("counts")
        if isinstance(counts, list):
            converted = maskUtils.frPyObjects(rle, height, width)
            if isinstance(converted, list):
                converted = maskUtils.merge(converted)
            return converted
        if isinstance(counts, bytes):
            counts = counts.decode("utf-8")
        return {"counts": counts, "size": rle.get("size", [height, width])}

    raise ValueError(f"Unsupported segmentation type: {type(rle)}")


def encode_segmentation(segmentation, height: int, width: int):
    return normalize_rle(segmentation, height, width)


def load_prediction_annotations(dt_file: str) -> List[dict]:
    with open(dt_file, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        return obj.get("annotations", [])
    raise ValueError("Prediction JSON must be a COCO results list or full COCO-like dict.")


def coerce_predictions(
    dt_file: str,
    image_infos: Dict[int, Tuple[int, int]],
    category_id: Optional[int],
) -> Tuple[Dict[int, List[Tuple[Optional[float], object]]], bool, int, int]:
    raw_annotations = load_prediction_annotations(dt_file)
    has_score = any("score" in ann and ann["score"] is not None for ann in raw_annotations)

    preds_by_img: Dict[int, List[Tuple[Optional[float], object]]] = {}
    kept = 0
    skipped = 0
    for ann in raw_annotations:
        if "image_id" not in ann or "segmentation" not in ann:
            skipped += 1
            continue
        if category_id is not None and ann.get("category_id") != category_id:
            skipped += 1
            continue

        image_id = ann["image_id"]
        if image_id not in image_infos:
            skipped += 1
            continue

        height, width = image_infos[image_id]
        rle = encode_segmentation(ann["segmentation"], height, width)
        preds_by_img.setdefault(image_id, []).append((ann.get("score"), rle))
        kept += 1

    return preds_by_img, has_score, kept, skipped


def build_gt_rles(
    coco_gt: COCO,
    image_ids: Sequence[int],
    image_infos: Dict[int, Tuple[int, int]],
    category_id: Optional[int],
) -> Dict[int, List[object]]:
    gt_rles = {}
    for image_id in image_ids:
        height, width = image_infos[image_id]
        ann_ids = coco_gt.getAnnIds(
            imgIds=[image_id],
            catIds=[category_id] if category_id is not None else [],
        )
        anns = coco_gt.loadAnns(ann_ids)
        gt_rles[image_id] = [
            encode_segmentation(ann["segmentation"], height, width)
            for ann in anns
            if "segmentation" in ann
        ]
    return gt_rles


def metrics_from_counts(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def match_image(gt_rles: List[object], pred_rles: List[object], iou_thrs: Iterable[float]) -> TotalsByThr:
    totals = {thr: [0, 0, 0] for thr in iou_thrs}

    if not pred_rles:
        for thr in iou_thrs:
            totals[thr][2] = len(gt_rles)
        return totals

    if not gt_rles:
        for thr in iou_thrs:
            totals[thr][1] = len(pred_rles)
        return totals

    iou_mat = maskUtils.iou(pred_rles, gt_rles, [0] * len(gt_rles))
    for thr in iou_thrs:
        tp = 0
        fp = 0
        matched = np.zeros(len(gt_rles), dtype=bool)
        for pred_idx in range(len(pred_rles)):
            row = iou_mat[pred_idx].copy()
            row[matched] = -1.0
            gt_idx = int(row.argmax())
            if gt_idx >= 0 and row[gt_idx] >= thr:
                tp += 1
                matched[gt_idx] = True
            else:
                fp += 1
        totals[thr] = [tp, fp, int((~matched).sum())]

    return totals


def eval_batch(task):
    image_ids, gt_rles_by_img, pred_rles_by_img, iou_thrs = task
    total = {thr: [0, 0, 0] for thr in iou_thrs}
    per_image = {}

    for image_id in image_ids:
        image_total = match_image(
            gt_rles_by_img.get(image_id, []),
            pred_rles_by_img.get(image_id, []),
            iou_thrs,
        )
        per_image[image_id] = image_total
        for thr, counts in image_total.items():
            total[thr][0] += counts[0]
            total[thr][1] += counts[1]
            total[thr][2] += counts[2]

    return total, per_image


def filter_predictions_by_score(
    preds_by_img: Dict[int, List[Tuple[Optional[float], object]]],
    score_thr: float,
    has_score: bool,
) -> Dict[int, List[object]]:
    pred_rles = {}
    for image_id, items in preds_by_img.items():
        if has_score:
            kept_items = [
                rle
                for score, rle in sorted(
                    items,
                    key=lambda item: item[0] if item[0] is not None else -1.0,
                    reverse=True,
                )
                if score is not None and score >= score_thr
            ]
        else:
            kept_items = [rle for _, rle in items]
        if kept_items:
            pred_rles[image_id] = kept_items
    return pred_rles


def evaluate_prf1(
    gt_file: str,
    dt_file: str,
    iou_thrs: Sequence[float],
    score_thrs: Sequence[float],
    category_id: Optional[int] = None,
    batch_size: int = 50,
    nthreads: Optional[int] = None,
):
    if nthreads is None:
        nthreads = multiprocessing.cpu_count()

    coco_gt = COCO(gt_file)
    image_ids = coco_gt.getImgIds()
    images = coco_gt.loadImgs(image_ids)
    image_infos = {img["id"]: (img["height"], img["width"]) for img in images}

    gt_rles = build_gt_rles(coco_gt, image_ids, image_infos, category_id)
    preds_by_img, has_score, kept_pred_count, skipped_pred_count = coerce_predictions(
        dt_file,
        image_infos,
        category_id,
    )
    effective_score_thrs = tuple(score_thrs) if has_score else (0.0,)

    results = {
        "gt_file": gt_file,
        "dt_file": dt_file,
        "num_images": len(image_ids),
        "num_gt_instances": sum(len(v) for v in gt_rles.values()),
        "num_pred_instances": kept_pred_count,
        "num_skipped_predictions": skipped_pred_count,
        "category_id": category_id,
        "has_score": has_score,
        "score_thresholds": list(effective_score_thrs),
        "iou_thresholds": list(iou_thrs),
        "score_results": {},
    }

    batches = [image_ids[i:i + batch_size] for i in range(0, len(image_ids), batch_size)]

    for score_thr in effective_score_thrs:
        pred_rles = filter_predictions_by_score(preds_by_img, score_thr, has_score)
        total = {thr: [0, 0, 0] for thr in iou_thrs}
        per_image_totals = {}
        tasks = [(batch, gt_rles, pred_rles, tuple(iou_thrs)) for batch in batches]

        with ThreadPoolExecutor(max_workers=nthreads) as executor:
            for batch_total, batch_per_image in executor.map(eval_batch, tasks, chunksize=8):
                per_image_totals.update(batch_per_image)
                for thr, counts in batch_total.items():
                    total[thr][0] += counts[0]
                    total[thr][1] += counts[1]
                    total[thr][2] += counts[2]

        micro_by_iou = {}
        macro_by_iou = {}
        for thr in iou_thrs:
            tp, fp, fn = total[thr]
            precision, recall, f1 = metrics_from_counts(tp, fp, fn)
            micro_by_iou[str(thr)] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }

            patch_metrics = [
                metrics_from_counts(*per_image_totals[image_id][thr])
                for image_id in image_ids
            ]
            macro_by_iou[str(thr)] = {
                "precision": float(np.mean([x[0] for x in patch_metrics])) if patch_metrics else 0.0,
                "recall": float(np.mean([x[1] for x in patch_metrics])) if patch_metrics else 0.0,
                "f1": float(np.mean([x[2] for x in patch_metrics])) if patch_metrics else 0.0,
            }

        results["score_results"][str(score_thr)] = {
            "micro": micro_by_iou,
            "macro_over_images": macro_by_iou,
        }

    return results


def print_table(title: str, metrics_by_iou: Dict[str, dict], iou_thrs: Sequence[float]):
    print(title)
    print("IoU\tPrecision\tRecall\tF1")
    ps, rs, f1s = [], [], []
    for thr in iou_thrs:
        item = metrics_by_iou[str(thr)]
        ps.append(item["precision"])
        rs.append(item["recall"])
        f1s.append(item["f1"])
        print(f"{thr:.2f}\t{item['precision']:.4f}\t\t{item['recall']:.4f}\t{item['f1']:.4f}")
    print(f"Mean over IoUs\n{np.mean(ps):.4f}\n{np.mean(rs):.4f}\n{np.mean(f1s):.4f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate patch-level COCO polygon predictions with PR/F1 metrics."
    )
    parser.add_argument("--gt-file", required=True, help="Path to patch-level COCO ground-truth JSON.")
    parser.add_argument("--dt-file", required=True, help="Path to patch-level COCO prediction JSON.")
    parser.add_argument("--iou-thrs", type=float, nargs="+", default=[0.5, 0.75, 0.9])
    parser.add_argument("--score-thrs", type=float, nargs="+", default=[0.0])
    parser.add_argument("--category-id", type=int, default=None, help="Optional category id to evaluate.")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--nthreads", type=int, default=multiprocessing.cpu_count())
    parser.add_argument("--output", default=None, help="Optional path to save JSON metrics.")
    return parser.parse_args()


def main():
    args = parse_args()
    results = evaluate_prf1(
        gt_file=args.gt_file,
        dt_file=args.dt_file,
        iou_thrs=tuple(args.iou_thrs),
        score_thrs=tuple(args.score_thrs),
        category_id=args.category_id,
        batch_size=args.batch_size,
        nthreads=args.nthreads,
    )

    print("\n================ PATCH-LEVEL COCO PR/F1 ================")
    print(f"GT: {results['gt_file']}")
    print(f"DT: {results['dt_file']}")
    print(f"Images: {results['num_images']}")
    print(f"GT instances: {results['num_gt_instances']}")
    print(f"Prediction instances used before score filtering: {results['num_pred_instances']}")
    if results["num_skipped_predictions"]:
        print(f"Skipped predictions: {results['num_skipped_predictions']}")

    for score_thr in results["score_thresholds"]:
        score_key = str(score_thr)
        score_result = results["score_results"][score_key]
        title = f"\n--- Micro over all patches | score >= {score_thr} ---"
        if not results["has_score"]:
            title = "\n--- Micro over all patches | no-score (all used) ---"
        print_table(title, score_result["micro"], args.iou_thrs)
        print_table("\n--- Macro over patch images ---", score_result["macro_over_images"], args.iou_thrs)

    print("========================================================")

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved JSON to: {args.output}")


if __name__ == "__main__":
    main()
