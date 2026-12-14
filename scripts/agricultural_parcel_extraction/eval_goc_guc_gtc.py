#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute GOC, GUC, and GTC between COCO-format polygon predictions and ground truth.

The metric follows the object-level formulation used in the SEANet and EEDNet
papers for parcel delineation/vectorization:
1. For each predicted polygon S_i, find the GT polygon O_i with the largest
   overlap area.
2. Compute object-level over-segmentation OC(S_i), under-segmentation UC(S_i),
   and total classification TC(S_i).
3. Compute global GOC, GUC, and GTC as area-weighted averages over predictions.

Assumptions:
- GT is a COCO annotation dict with "images" and "annotations".
- Predictions are either a COCO results list or a dict with "annotations".
- Each annotation stores polygons in "segmentation" as a list of rings:
  [outer, hole1, hole2, ...], where each ring is [x1, y1, x2, y2, ...].
- If a prediction contains a "score" field, it can be filtered by --score_thresh.

Example:
    python scripts/eval_goc_guc_gtc.py \
        --gt_json /path/to/gt.json \
        --pred_json /path/to/pred.json
"""

import argparse
import json
import math
import multiprocessing
from collections import defaultdict
from numbers import Integral

from shapely.geometry import Polygon
from shapely.strtree import STRtree


def load_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_pred_data(pred_raw):
    if isinstance(pred_raw, dict):
        return pred_raw
    return {"annotations": pred_raw}


def build_image_name_map(gt_data):
    image_name_map = {}
    for image in gt_data.get("images", []):
        image_name_map[image["id"]] = image.get("file_name", str(image["id"]))
    return image_name_map


def group_annotations_by_image(coco_like, score_thresh=0.0, category_id=None):
    grouped = defaultdict(list)
    annotations = coco_like.get("annotations", coco_like if isinstance(coco_like, list) else [])

    for ann in annotations:
        if category_id is not None and ann.get("category_id") != category_id:
            continue
        if "score" in ann and ann["score"] < score_thresh:
            continue
        grouped[ann["image_id"]].append(ann)

    return grouped


def close_ring_if_needed(coords):
    if len(coords) < 3:
        return coords
    if coords[0] != coords[-1]:
        coords = coords + [coords[0]]
    return coords


def ring_from_flat_list(flat_ring):
    if len(flat_ring) < 6 or len(flat_ring) % 2 != 0:
        return None
    coords = [(float(flat_ring[i]), float(flat_ring[i + 1])) for i in range(0, len(flat_ring), 2)]
    coords = close_ring_if_needed(coords)
    if len(coords) < 4:
        return None
    return coords


def segmentation_to_geometry(segmentation):
    if not segmentation:
        return None

    outer = ring_from_flat_list(segmentation[0])
    if outer is None:
        return None

    holes = []
    for hole_ring in segmentation[1:]:
        hole = ring_from_flat_list(hole_ring)
        if hole is not None:
            holes.append(hole)

    geom = Polygon(shell=outer, holes=holes)
    if geom.is_empty:
        return None
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return None
    return geom


def annotation_to_geometry(annotation):
    segmentation = annotation.get("segmentation", [])
    if not isinstance(segmentation, list) or not segmentation:
        return None
    return segmentation_to_geometry(segmentation)


def prepare_instances(grouped_annotations):
    grouped_instances = defaultdict(list)

    for image_id, annotations in grouped_annotations.items():
        for ann in annotations:
            geom = annotation_to_geometry(ann)
            if geom is None:
                continue
            area = float(geom.area)
            if area <= 0:
                continue
            grouped_instances[image_id].append(
                {
                    "annotation": ann,
                    "geometry": geom,
                    "area": area,
                    "id": ann.get("id"),
                    "category_id": ann.get("category_id"),
                    "score": ann.get("score"),
                }
            )

    return grouped_instances


def bounds_intersect(bounds_a, bounds_b):
    minx_a, miny_a, maxx_a, maxy_a = bounds_a
    minx_b, miny_b, maxx_b, maxy_b = bounds_b
    return not (
        maxx_a < minx_b
        or maxx_b < minx_a
        or maxy_a < miny_b
        or maxy_b < miny_a
    )


def build_gt_spatial_index(gt_instances):
    if not gt_instances:
        return None

    gt_geometries = [gt_instance["geometry"] for gt_instance in gt_instances]
    tree = STRtree(gt_geometries)
    tree_geometries = getattr(tree, "geometries", None)
    if tree_geometries is None:
        geom_id_to_instance = {id(geom): gt_instance for geom, gt_instance in zip(gt_geometries, gt_instances)}
    else:
        geom_id_to_instance = None

    return {
        "tree": tree,
        "tree_geometries": tree_geometries,
        "gt_instances": gt_instances,
        "geom_id_to_instance": geom_id_to_instance,
    }


def query_gt_candidates(pred_geom, gt_index):
    if gt_index is None:
        return []

    query_result = gt_index["tree"].query(pred_geom)
    if len(query_result) == 0:
        return []

    first_item = query_result[0]
    if isinstance(first_item, Integral):
        tree_geometries = gt_index["tree_geometries"]
        gt_instances = gt_index["gt_instances"]
        candidates = []
        for idx in query_result:
            idx = int(idx)
            if tree_geometries is not None and not bounds_intersect(pred_geom.bounds, tree_geometries[idx].bounds):
                continue
            candidates.append(gt_instances[idx])
        return candidates

    geom_id_to_instance = gt_index["geom_id_to_instance"]
    candidates = []
    for geom in query_result:
        if not bounds_intersect(pred_geom.bounds, geom.bounds):
            continue
        gt_instance = geom_id_to_instance.get(id(geom))
        if gt_instance is not None:
            candidates.append(gt_instance)
    if candidates:
        return candidates
    return [
        gt_instance
        for gt_instance in gt_index["gt_instances"]
        if bounds_intersect(pred_geom.bounds, gt_instance["geometry"].bounds)
    ]


def find_best_gt_match(pred_geom, gt_instances, gt_index=None):
    best_gt = None
    best_intersection_area = 0.0

    candidate_gt_instances = query_gt_candidates(pred_geom, gt_index)
    if not candidate_gt_instances and gt_index is None:
        candidate_gt_instances = gt_instances

    for gt_instance in candidate_gt_instances:
        intersection_area = float(pred_geom.intersection(gt_instance["geometry"]).area)
        if intersection_area > best_intersection_area:
            best_intersection_area = intersection_area
            best_gt = gt_instance

    return best_gt, best_intersection_area


def compute_object_errors(pred_instance, gt_instances, gt_index=None):
    pred_geom = pred_instance["geometry"]
    pred_area = pred_instance["area"]
    best_gt, overlap_area = find_best_gt_match(pred_geom, gt_instances, gt_index=gt_index)

    if best_gt is None or overlap_area <= 0.0:
        oc = 1.0
        uc = 1.0
        tc = 1.0
        gt_area = 0.0
        gt_id = None
    else:
        gt_area = best_gt["area"]
        oc = 1.0 - (overlap_area / gt_area)
        uc = 1.0 - (overlap_area / pred_area)
        tc = math.sqrt((oc ** 2 + uc ** 2) / 2.0)
        gt_id = best_gt["id"]

    return {
        "pred_id": pred_instance["id"],
        "gt_id": gt_id,
        "category_id": pred_instance["category_id"],
        "score": pred_instance["score"],
        "pred_area": pred_area,
        "matched_gt_area": gt_area,
        "overlap_area": overlap_area,
        "OC": oc,
        "UC": uc,
        "TC": tc,
    }


def evaluate_single_image(task):
    image_id = task["image_id"]
    file_name = task["file_name"]
    gt_annotations = task["gt_annotations"]
    pred_annotations = task["pred_annotations"]

    gt_instances = prepare_instances({image_id: gt_annotations}).get(image_id, [])
    pred_instances = prepare_instances({image_id: pred_annotations}).get(image_id, [])
    gt_index = build_gt_spatial_index(gt_instances)

    image_results = []
    image_total_pred_area = 0.0
    for pred_instance in pred_instances:
        result = compute_object_errors(pred_instance, gt_instances, gt_index=gt_index)
        result["image_id"] = image_id
        result["file_name"] = file_name
        image_results.append(result)
        image_total_pred_area += result["pred_area"]

    return {
        "image_id": image_id,
        "results": image_results,
        "total_pred_area": image_total_pred_area,
        "num_gt_instances": len(gt_instances),
        "num_pred_instances": len(pred_instances),
    }


def evaluate_goc_guc_gtc(gt_data, pred_data, score_thresh=0.0, category_id=None, workers=0):
    image_name_map = build_image_name_map(gt_data)
    gt_grouped = group_annotations_by_image(gt_data, score_thresh=0.0, category_id=category_id)
    pred_grouped = group_annotations_by_image(pred_data, score_thresh=score_thresh, category_id=category_id)

    all_results = []
    total_pred_area = 0.0
    total_gt_instances = 0
    total_pred_instances = 0

    image_ids = sorted(set(gt_grouped.keys()) | set(pred_grouped.keys()))
    tasks = []
    for image_id in image_ids:
        tasks.append(
            {
                "image_id": image_id,
                "file_name": image_name_map.get(image_id, str(image_id)),
                "gt_annotations": gt_grouped.get(image_id, []),
                "pred_annotations": pred_grouped.get(image_id, []),
            }
        )

    if workers and workers > 0:
        with multiprocessing.Pool(processes=workers) as pool:
            image_outputs = pool.imap(evaluate_single_image, tasks)
            for image_output in image_outputs:
                all_results.extend(image_output["results"])
                total_pred_area += image_output["total_pred_area"]
                total_gt_instances += image_output["num_gt_instances"]
                total_pred_instances += image_output["num_pred_instances"]
    else:
        for image_output in map(evaluate_single_image, tasks):
            all_results.extend(image_output["results"])
            total_pred_area += image_output["total_pred_area"]
            total_gt_instances += image_output["num_gt_instances"]
            total_pred_instances += image_output["num_pred_instances"]

    if total_pred_area <= 0.0:
        summary = {
            "GOC": 0.0,
            "GUC": 0.0,
            "GTC": 0.0,
            "num_images": len(image_name_map),
            "num_gt_instances": total_gt_instances,
            "num_pred_instances": 0,
            "score_thresh": score_thresh,
            "note": "No valid prediction polygons were found after filtering.",
        }
        return summary, {}

    goc = sum(r["OC"] * r["pred_area"] for r in all_results) / total_pred_area
    guc = sum(r["UC"] * r["pred_area"] for r in all_results) / total_pred_area
    gtc = sum(r["TC"] * r["pred_area"] for r in all_results) / total_pred_area

    per_image = {}
    grouped_results = defaultdict(list)
    for result in all_results:
        grouped_results[result["image_id"]].append(result)

    for image_id, results in grouped_results.items():
        image_total_area = sum(r["pred_area"] for r in results)
        per_image[str(image_id)] = {
            "file_name": image_name_map.get(image_id, str(image_id)),
            "num_pred_instances": len(results),
            "GOC": sum(r["OC"] * r["pred_area"] for r in results) / image_total_area,
            "GUC": sum(r["UC"] * r["pred_area"] for r in results) / image_total_area,
            "GTC": sum(r["TC"] * r["pred_area"] for r in results) / image_total_area,
            "details": results,
        }

    summary = {
        "GOC": goc,
        "GUC": guc,
        "GTC": gtc,
        "num_images": len(image_name_map),
        "num_gt_instances": total_gt_instances,
        "num_pred_instances": total_pred_instances,
        "score_thresh": score_thresh,
        "category_id": category_id,
        "formula": {
            "OC": "1 - overlap_area / matched_gt_area",
            "UC": "1 - overlap_area / pred_area",
            "TC": "sqrt((OC^2 + UC^2) / 2)",
            "global": "area-weighted mean over predicted instances",
        },
    }
    return summary, per_image


def main():
    parser = argparse.ArgumentParser(
        description="Compute GOC, GUC, and GTC between COCO GT and prediction polygons."
    )
    parser.add_argument(
        "--gt-file",
        required=True,
        help="Path to COCO GT JSON (must contain images and annotations).",
    )
    parser.add_argument(
        "--dt-file",
        required=True,
        help="Path to COCO prediction JSON (COCO results list or dict with annotations).",
    )
    parser.add_argument(
        "--score_thresh",
        type=float,
        default=0.0,
        help="Score threshold for predictions when a score field is present.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save a JSON report with summary and per-image details.",
    )
    parser.add_argument(
        "--category_id",
        type=int,
        default=None,
        help="Optional category id to evaluate. If omitted, all annotations are used.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Optional number of worker processes. Use 0 to run serially.",
    )
    args = parser.parse_args()

    gt_data = load_json(args.gt_file)
    pred_data = normalize_pred_data(load_json(args.dt_file))
    summary, per_image = evaluate_goc_guc_gtc(
        gt_data,
        pred_data,
        score_thresh=args.score_thresh,
        category_id=args.category_id,
        workers=args.workers,
    )

    print("== GOC / GUC / GTC ==")
    print(f"GOC: {summary['GOC']:.6f}")
    print(f"GUC: {summary['GUC']:.6f}")
    print(f"GTC: {summary['GTC']:.6f}")
    print(f"GT instances:   {summary['num_gt_instances']}")
    print(f"Pred instances: {summary['num_pred_instances']}")
    print(f"Images:         {summary['num_images']}")

    if args.output:
        report = {"summary": summary, "per_image": per_image}
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
