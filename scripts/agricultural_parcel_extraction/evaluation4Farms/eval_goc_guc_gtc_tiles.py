#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute GOC, GUC, and GTC for AI4SmallFarms tile-level COCO polygon results.

This script follows the tile organization used in evaluation4Farms:
- GT files are stored as `<gt_dir>/<place>.json`
- prediction files are stored as `<pred_dir>/<place>.json`
- `place` is a tile or region name such as `8_cambodia`

For each predicted polygon, the script finds the GT polygon with the largest
overlap in the same tile image, computes OC / UC / TC, and then aggregates all
predicted polygons across all selected places with prediction-area weighting.

Example:
    python scripts/agricultural_parcel_extraction/evaluation4Farms/eval_goc_guc_gtc_tiles.py \
        --gt-dir /path/to/gt_tiles \
        --pred-dir /path/to/pred_tiles \
        --places 8_cambodia 12_cambodia \
        --output /path/to/goc_guc_gtc_tiles.json
"""

import argparse
import json
import math
import multiprocessing
import os
from collections import defaultdict
from numbers import Integral

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_pred_data(pred_obj):
    if isinstance(pred_obj, dict):
        return pred_obj
    return {"annotations": pred_obj}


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
    if len(coords) >= 3 and coords[0] != coords[-1]:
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
    if not isinstance(segmentation, list) or not segmentation:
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
    return segmentation_to_geometry(annotation.get("segmentation", []))


def prepare_instances(grouped_annotations):
    grouped_instances = defaultdict(list)
    for image_id, annotations in grouped_annotations.items():
        for ann in annotations:
            geom = annotation_to_geometry(ann)
            if geom is None:
                continue
            area = float(geom.area)
            if area <= 0.0:
                continue
            grouped_instances[image_id].append(
                {
                    "id": ann.get("id"),
                    "category_id": ann.get("category_id"),
                    "score": ann.get("score"),
                    "geometry": geom,
                    "area": area,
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
    best_overlap = 0.0

    candidate_gt_instances = query_gt_candidates(pred_geom, gt_index)
    if not candidate_gt_instances and gt_index is None:
        candidate_gt_instances = gt_instances

    for gt_instance in candidate_gt_instances:
        overlap = float(pred_geom.intersection(gt_instance["geometry"]).area)
        if overlap > best_overlap:
            best_overlap = overlap
            best_gt = gt_instance

    return best_gt, best_overlap


def evaluate_single_image(task):
    place = task["place"]
    image_id = task["image_id"]
    file_name = task["file_name"]
    gt_annotations = task["gt_annotations"]
    pred_annotations = task["pred_annotations"]

    gt_instances = prepare_instances({image_id: gt_annotations}).get(image_id, [])
    pred_instances = prepare_instances({image_id: pred_annotations}).get(image_id, [])
    gt_index = build_gt_spatial_index(gt_instances)

    details = []
    total_pred_area = 0.0
    for pred_instance in pred_instances:
        best_gt, overlap = find_best_gt_match(pred_instance["geometry"], gt_instances, gt_index=gt_index)

        if best_gt is None or overlap <= 0.0:
            oc = 1.0
            uc = 1.0
            tc = 1.0
            matched_gt_area = 0.0
            matched_gt_id = None
        else:
            matched_gt_area = best_gt["area"]
            oc = 1.0 - (overlap / matched_gt_area)
            uc = 1.0 - (overlap / pred_instance["area"])
            tc = math.sqrt((oc ** 2 + uc ** 2) / 2.0)
            matched_gt_id = best_gt["id"]

        details.append(
            {
                "place": place,
                "image_id": image_id,
                "file_name": file_name,
                "pred_id": pred_instance["id"],
                "gt_id": matched_gt_id,
                "category_id": pred_instance["category_id"],
                "score": pred_instance["score"],
                "pred_area": pred_instance["area"],
                "matched_gt_area": matched_gt_area,
                "overlap_area": overlap,
                "OC": oc,
                "UC": uc,
                "TC": tc,
            }
        )
        total_pred_area += pred_instance["area"]

    return {
        "details": details,
        "total_pred_area": total_pred_area,
        "num_gt_instances": len(gt_instances),
        "num_pred_instances": len(pred_instances),
    }


def compute_metrics_for_place(place, gt_path, pred_path, score_thresh=0.0, category_id=None, workers=0):
    gt_data = load_json(gt_path)
    pred_data = normalize_pred_data(load_json(pred_path))

    image_name_map = build_image_name_map(gt_data)
    gt_grouped = group_annotations_by_image(gt_data, score_thresh=0.0, category_id=category_id)
    pred_grouped = group_annotations_by_image(pred_data, score_thresh=score_thresh, category_id=category_id)

    details = []
    total_pred_area = 0.0
    total_gt_instances = 0
    total_pred_instances = 0

    image_ids = sorted(set(gt_grouped.keys()) | set(pred_grouped.keys()))
    tasks = []
    for image_id in image_ids:
        tasks.append(
            {
                "place": place,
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
                details.extend(image_output["details"])
                total_pred_area += image_output["total_pred_area"]
                total_gt_instances += image_output["num_gt_instances"]
                total_pred_instances += image_output["num_pred_instances"]
    else:
        for image_output in map(evaluate_single_image, tasks):
            details.extend(image_output["details"])
            total_pred_area += image_output["total_pred_area"]
            total_gt_instances += image_output["num_gt_instances"]
            total_pred_instances += image_output["num_pred_instances"]

    place_summary = {
        "place": place,
        "gt_path": gt_path,
        "pred_path": pred_path,
        "num_images": len(image_name_map),
        "num_gt_instances": total_gt_instances,
        "num_pred_instances": total_pred_instances,
        "total_pred_area": total_pred_area,
    }

    if total_pred_area > 0.0:
        place_summary["GOC"] = sum(d["OC"] * d["pred_area"] for d in details) / total_pred_area
        place_summary["GUC"] = sum(d["UC"] * d["pred_area"] for d in details) / total_pred_area
        place_summary["GTC"] = sum(d["TC"] * d["pred_area"] for d in details) / total_pred_area
    else:
        place_summary["GOC"] = 0.0
        place_summary["GUC"] = 0.0
        place_summary["GTC"] = 0.0

    return place_summary, details


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute GOC, GUC, and GTC across AI4SmallFarms tile COCO JSON files."
    )
    parser.add_argument(
        "--gt-dir",
        required=True,
        help="Directory containing GT COCO JSON files named as <place>.json.",
    )
    parser.add_argument(
        "--pred-dir",
        required=True,
        help="Directory containing prediction COCO JSON files named as <place>.json.",
    )
    parser.add_argument(
        "--places",
        nargs="+",
        required=True,
        help="Tile or place names to evaluate, for example 8_cambodia 12_cambodia.",
    )
    parser.add_argument(
        "--score-thresh",
        type=float,
        default=0.0,
        help="Score threshold for predictions when a score field is present.",
    )
    parser.add_argument(
        "--category-id",
        type=int,
        default=None,
        help="Optional category id to evaluate. If omitted, all annotations are used.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save a JSON report.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Optional number of worker processes per place. Use 0 to run serially.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    all_details = []
    per_place = []
    missing = []

    for place in args.places:
        gt_path = os.path.join(args.gt_dir, f"{place}.json")
        pred_path = os.path.join(args.pred_dir, f"{place}.json")

        if not os.path.exists(gt_path):
            print(f"[WARN] GT not found: {gt_path} (skip)")
            missing.append({"place": place, "missing": "gt", "path": gt_path})
            continue
        if not os.path.exists(pred_path):
            print(f"[WARN] Pred not found: {pred_path} (skip)")
            missing.append({"place": place, "missing": "pred", "path": pred_path})
            continue

        place_summary, place_details = compute_metrics_for_place(
            place=place,
            gt_path=gt_path,
            pred_path=pred_path,
            score_thresh=args.score_thresh,
            category_id=args.category_id,
            workers=args.workers,
        )
        per_place.append(place_summary)
        all_details.extend(place_details)

        print(
            f"{place}: "
            f"GOC={place_summary['GOC']:.6f}, "
            f"GUC={place_summary['GUC']:.6f}, "
            f"GTC={place_summary['GTC']:.6f}, "
            f"pred_instances={place_summary['num_pred_instances']}"
        )

    total_pred_area = sum(d["pred_area"] for d in all_details)
    if total_pred_area > 0.0:
        goc = sum(d["OC"] * d["pred_area"] for d in all_details) / total_pred_area
        guc = sum(d["UC"] * d["pred_area"] for d in all_details) / total_pred_area
        gtc = sum(d["TC"] * d["pred_area"] for d in all_details) / total_pred_area
    else:
        goc = 0.0
        guc = 0.0
        gtc = 0.0

    summary = {
        "GOC": goc,
        "GUC": guc,
        "GTC": gtc,
        "num_places_requested": len(args.places),
        "num_places_evaluated": len(per_place),
        "num_pred_instances": len(all_details),
        "total_pred_area": total_pred_area,
        "score_thresh": args.score_thresh,
        "category_id": args.category_id,
        "global_aggregation": "prediction-area-weighted over all predicted polygons across all selected places",
    }

    print("\n== Global GOC / GUC / GTC Across Tiles ==")
    print(f"GOC: {summary['GOC']:.6f}")
    print(f"GUC: {summary['GUC']:.6f}")
    print(f"GTC: {summary['GTC']:.6f}")
    print(f"Places evaluated: {summary['num_places_evaluated']} / {summary['num_places_requested']}")
    print(f"Pred instances:   {summary['num_pred_instances']}")

    if args.output:
        report = {
            "summary": summary,
            "per_place": per_place,
            "missing": missing,
            "details": all_details,
        }
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
