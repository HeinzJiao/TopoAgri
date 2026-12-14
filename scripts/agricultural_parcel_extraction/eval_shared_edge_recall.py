#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute object-aware shared edge recall for COCO polygon predictions.

The metric evaluates whether GT-adjacent parcels are recovered as two distinct
predicted parcels with a common boundary near the GT shared edge. GT and
prediction instances are matched with greedy one-to-one IoU matching. A GT
shared edge contributes recall only when both adjacent GT parcels match two
different predicted parcels.

The reported shared_edge_recall is length-weighted:

    shared_edge_recall = recalled_gt_shared_edge_length / total_gt_shared_edge_length

Inputs:
- A single GT/prediction pair via --gt-json and --pred-json, or
- Directories named <place>.json via --gt-dir, --pred-dir, and --places.

Predictions can be either a COCO results list or a COCO dict with "annotations".

Example:
    python scripts/agricultural_parcel_extraction/eval_shared_edge_recall.py \
        --gt-dir /path/to/gt_dir \
        --pred-dir /path/to/pred_dir \
        --places place_a place_b \
        --workers 8
"""

import argparse
import json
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
    if not isinstance(flat_ring, list) or len(flat_ring) < 6 or len(flat_ring) % 2 != 0:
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


def prepare_instances(grouped_annotations):
    grouped_instances = defaultdict(list)

    for image_id, annotations in grouped_annotations.items():
        for local_idx, ann in enumerate(annotations):
            geom = segmentation_to_geometry(ann.get("segmentation", []))
            if geom is None:
                continue
            area = float(geom.area)
            if area <= 0.0:
                continue
            grouped_instances[image_id].append(
                {
                    "local_idx": local_idx,
                    "id": ann.get("id", local_idx),
                    "geometry": geom,
                    "area": area,
                    "boundary": geom.boundary,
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


def build_spatial_index(instances):
    if not instances:
        return None

    geometries = [inst["geometry"] for inst in instances]
    tree = STRtree(geometries)
    tree_geometries = getattr(tree, "geometries", None)
    geom_id_to_instance = None
    if tree_geometries is None:
        geom_id_to_instance = {id(geom): inst for geom, inst in zip(geometries, instances)}

    return {
        "tree": tree,
        "tree_geometries": tree_geometries,
        "instances": instances,
        "geom_id_to_instance": geom_id_to_instance,
    }


def query_candidates(geom, spatial_index):
    if spatial_index is None:
        return []

    query_result = spatial_index["tree"].query(geom)
    if len(query_result) == 0:
        return []

    first_item = query_result[0]
    if isinstance(first_item, Integral):
        instances = spatial_index["instances"]
        geometries = spatial_index["tree_geometries"]
        candidates = []
        for idx in query_result:
            idx = int(idx)
            if geometries is not None and not bounds_intersect(geom.bounds, geometries[idx].bounds):
                continue
            candidates.append(instances[idx])
        return candidates

    geom_id_to_instance = spatial_index["geom_id_to_instance"]
    candidates = []
    for candidate_geom in query_result:
        if not bounds_intersect(geom.bounds, candidate_geom.bounds):
            continue
        inst = geom_id_to_instance.get(id(candidate_geom))
        if inst is not None:
            candidates.append(inst)
    return candidates


def match_gt_to_pred(gt_instances, pred_instances, iou_thresh):
    pred_index = build_spatial_index(pred_instances)
    candidate_matches = []

    for gt_idx, gt in enumerate(gt_instances):
        for pred in query_candidates(gt["geometry"], pred_index):
            inter_area = float(gt["geometry"].intersection(pred["geometry"]).area)
            if inter_area <= 0.0:
                continue
            union_area = gt["area"] + pred["area"] - inter_area
            iou = inter_area / union_area if union_area > 0.0 else 0.0
            if iou >= iou_thresh:
                candidate_matches.append((iou, gt_idx, pred["local_idx"]))

    candidate_matches.sort(reverse=True)
    gt_to_pred = {}
    used_gt = set()
    used_pred = set()

    for iou, gt_idx, pred_idx in candidate_matches:
        if gt_idx in used_gt or pred_idx in used_pred:
            continue
        gt_to_pred[gt_idx] = pred_idx
        used_gt.add(gt_idx)
        used_pred.add(pred_idx)

    return gt_to_pred


def extract_gt_shared_edges(gt_instances, min_shared_len):
    gt_index = build_spatial_index(gt_instances)
    shared_edges = []
    instance_id_to_index = {id(inst): idx for idx, inst in enumerate(gt_instances)}
    seen = set()

    for i, gt in enumerate(gt_instances):
        for candidate in query_candidates(gt["geometry"], gt_index):
            j = instance_id_to_index[id(candidate)]
            if i >= j or (i, j) in seen:
                continue
            seen.add((i, j))

            shared = gt["boundary"].intersection(candidate["boundary"])
            shared_len = float(shared.length)
            if shared_len >= min_shared_len:
                shared_edges.append(
                    {
                        "gt_i": i,
                        "gt_j": j,
                        "geometry": shared,
                        "length": shared_len,
                    }
                )

    return shared_edges


def evaluate_shared_edge(shared_edge, gt_to_pred, pred_by_local_idx, tolerance):
    gt_i = shared_edge["gt_i"]
    gt_j = shared_edge["gt_j"]
    edge_len = shared_edge["length"]

    pred_i_idx = gt_to_pred.get(gt_i)
    pred_j_idx = gt_to_pred.get(gt_j)
    if pred_i_idx is None or pred_j_idx is None or pred_i_idx == pred_j_idx:
        return 0.0, edge_len, 0.0

    pred_i = pred_by_local_idx[pred_i_idx]
    pred_j = pred_by_local_idx[pred_j_idx]
    edge_geom = shared_edge["geometry"]

    boundary_i = pred_i["boundary"].buffer(tolerance) if tolerance > 0.0 else pred_i["boundary"]
    boundary_j = pred_j["boundary"].buffer(tolerance) if tolerance > 0.0 else pred_j["boundary"]
    near_i = edge_geom.intersection(boundary_i)
    near_both = near_i.intersection(boundary_j)
    recalled_len = min(float(near_both.length), edge_len)
    score = recalled_len / edge_len if edge_len > 0.0 else 0.0
    return score, edge_len, recalled_len


def evaluate_image(gt_annotations, pred_annotations, iou_thresh, min_shared_len, tolerance):
    gt_instances = prepare_instances({0: gt_annotations}).get(0, [])
    pred_instances = prepare_instances({0: pred_annotations}).get(0, [])

    shared_edges = extract_gt_shared_edges(gt_instances, min_shared_len)
    gt_to_pred = match_gt_to_pred(gt_instances, pred_instances, iou_thresh)
    pred_by_local_idx = {inst["local_idx"]: inst for inst in pred_instances}

    total_shared_len = 0.0
    recalled_shared_len = 0.0
    recalled_edges = 0
    edge_scores = []

    for shared_edge in shared_edges:
        score, edge_len, recalled_len = evaluate_shared_edge(
            shared_edge=shared_edge,
            gt_to_pred=gt_to_pred,
            pred_by_local_idx=pred_by_local_idx,
            tolerance=tolerance,
        )
        total_shared_len += edge_len
        recalled_shared_len += recalled_len
        edge_scores.append(score)
        if score > 0.0:
            recalled_edges += 1

    shared_edge_recall = recalled_shared_len / total_shared_len if total_shared_len > 0.0 else 0.0
    mean_edge_score = float(np.mean(edge_scores)) if edge_scores else 0.0

    return {
        "num_gt_instances": len(gt_instances),
        "num_pred_instances": len(pred_instances),
        "num_gt_shared_edges": len(shared_edges),
        "num_recalled_shared_edges": recalled_edges,
        "total_shared_edge_length": total_shared_len,
        "recalled_shared_edge_length": recalled_shared_len,
        "shared_edge_recall": shared_edge_recall,
        "mean_shared_edge_score": mean_edge_score,
    }


def evaluate_prediction_file(gt_path, pred_path, score_thresh, category_id, iou_thresh, min_shared_len, tolerance):
    gt_data = load_json(gt_path)
    pred_data = normalize_pred_data(load_json(pred_path))

    gt_grouped = group_annotations_by_image(gt_data, score_thresh=0.0, category_id=category_id)
    pred_grouped = group_annotations_by_image(pred_data, score_thresh=score_thresh, category_id=category_id)

    image_ids = sorted({img["id"] for img in gt_data.get("images", [])})
    if not image_ids:
        image_ids = sorted(set(gt_grouped.keys()))

    image_results = []
    total_shared_len = 0.0
    recalled_shared_len = 0.0
    total_shared_edges = 0
    recalled_shared_edges = 0

    for image_id in image_ids:
        result = evaluate_image(
            gt_annotations=gt_grouped.get(image_id, []),
            pred_annotations=pred_grouped.get(image_id, []),
            iou_thresh=iou_thresh,
            min_shared_len=min_shared_len,
            tolerance=tolerance,
        )
        result["image_id"] = image_id
        image_results.append(result)

        total_shared_len += result["total_shared_edge_length"]
        recalled_shared_len += result["recalled_shared_edge_length"]
        total_shared_edges += result["num_gt_shared_edges"]
        recalled_shared_edges += result["num_recalled_shared_edges"]

    shared_edge_recall = recalled_shared_len / total_shared_len if total_shared_len > 0.0 else 0.0
    macro_recall = float(np.mean([r["shared_edge_recall"] for r in image_results])) if image_results else 0.0

    return {
        "gt_path": gt_path,
        "pred_path": pred_path,
        "num_images": len(image_results),
        "num_gt_shared_edges": total_shared_edges,
        "num_recalled_shared_edges": recalled_shared_edges,
        "total_shared_edge_length": total_shared_len,
        "recalled_shared_edge_length": recalled_shared_len,
        "shared_edge_recall": shared_edge_recall,
        "shared_edge_recall_macro": macro_recall,
        "images": image_results,
    }


def evaluate_file_pair(task):
    gt_path, pred_path, args_dict = task
    return evaluate_prediction_file(
        gt_path=gt_path,
        pred_path=pred_path,
        score_thresh=args_dict["score_thresh"],
        category_id=args_dict["category_id"],
        iou_thresh=args_dict["iou_thresh"],
        min_shared_len=args_dict["min_shared_len"],
        tolerance=args_dict["tolerance"],
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute object-aware shared edge recall for COCO polygon predictions."
    )
    parser.add_argument("--gt-json", help="Single GT COCO JSON file.")
    parser.add_argument("--pred-json", help="Single prediction JSON file.")
    parser.add_argument("--gt-dir", help="Directory containing GT COCO JSON files named <place>.json.")
    parser.add_argument("--pred-dir", help="Directory containing prediction JSON files named <place>.json.")
    parser.add_argument("--places", nargs="+", default=None,
                        help="Place names to evaluate when --gt-dir and --pred-dir are used.")
    parser.add_argument("--score-thresh", type=float, default=0.0,
                        help="Filter predictions with score below this threshold.")
    parser.add_argument("--category-id", type=int, default=None,
                        help="Optional category id to evaluate.")
    parser.add_argument("--iou-thresh", type=float, default=0.5,
                        help="IoU threshold for greedy one-to-one GT-to-pred matching.")
    parser.add_argument("--min-shared-len", type=float, default=5.0,
                        help="Minimum GT shared edge length to evaluate.")
    parser.add_argument("--tolerance", type=float, default=2.0,
                        help="Distance tolerance in pixels for matching predicted boundaries to GT shared edges.")
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of worker processes for evaluating multiple files.")
    parser.add_argument("--output", default=None,
                        help="Optional path to save a JSON report.")
    return parser.parse_args()


def build_file_pairs(args):
    single_mode = args.gt_json is not None or args.pred_json is not None
    dir_mode = args.gt_dir is not None or args.pred_dir is not None or args.places is not None

    if single_mode and dir_mode:
        raise ValueError("Use either --gt-json/--pred-json or --gt-dir/--pred-dir/--places, not both.")

    if single_mode:
        if not args.gt_json or not args.pred_json:
            raise ValueError("--gt-json and --pred-json must be used together.")
        return [(args.gt_json, args.pred_json)]

    if not args.gt_dir or not args.pred_dir or not args.places:
        raise ValueError("--gt-dir, --pred-dir, and --places are required in directory mode.")
    return [
        (
            os.path.join(args.gt_dir, f"{place}.json"),
            os.path.join(args.pred_dir, f"{place}.json"),
        )
        for place in args.places
    ]


def main():
    args = parse_args()
    file_pairs = build_file_pairs(args)

    missing = []
    existing_pairs = []
    for gt_path, pred_path in file_pairs:
        if not os.path.exists(gt_path):
            print(f"[WARN] GT not found: {gt_path}")
            missing.append({"gt_path": gt_path, "pred_path": pred_path, "missing": "gt"})
            continue
        if not os.path.exists(pred_path):
            print(f"[WARN] Prediction not found: {pred_path}")
            missing.append({"gt_path": gt_path, "pred_path": pred_path, "missing": "pred"})
            continue
        existing_pairs.append((gt_path, pred_path))

    worker_args = {
        "score_thresh": args.score_thresh,
        "category_id": args.category_id,
        "iou_thresh": args.iou_thresh,
        "min_shared_len": args.min_shared_len,
        "tolerance": args.tolerance,
    }
    tasks = [(gt_path, pred_path, worker_args) for gt_path, pred_path in existing_pairs]

    if args.workers and args.workers > 0 and len(tasks) > 1:
        with multiprocessing.Pool(processes=args.workers) as pool:
            reports = list(pool.imap(evaluate_file_pair, tasks))
    else:
        reports = [evaluate_file_pair(task) for task in tasks]

    for report in reports:
        print(
            f"{os.path.basename(report['pred_path'])}: "
            f"shared_edge_recall={report['shared_edge_recall']:.6f}, "
            f"shared_edges={report['num_gt_shared_edges']}, "
            f"recalled_edges={report['num_recalled_shared_edges']}"
        )

    total_shared_len = sum(r["total_shared_edge_length"] for r in reports)
    recalled_shared_len = sum(r["recalled_shared_edge_length"] for r in reports)
    shared_edge_recall = recalled_shared_len / total_shared_len if total_shared_len > 0.0 else 0.0
    macro_recall = float(np.mean([r["shared_edge_recall"] for r in reports])) if reports else 0.0

    summary = {
        "metric_name": "shared_edge_recall",
        "description": "Length-weighted recall of GT shared parcel edges recovered by two distinct matched predicted polygons.",
        "num_files": len(reports),
        "missing": missing,
        "num_gt_shared_edges": sum(r["num_gt_shared_edges"] for r in reports),
        "num_recalled_shared_edges": sum(r["num_recalled_shared_edges"] for r in reports),
        "total_shared_edge_length": total_shared_len,
        "recalled_shared_edge_length": recalled_shared_len,
        "shared_edge_recall": shared_edge_recall,
        "shared_edge_recall_macro": macro_recall,
        "score_thresh": args.score_thresh,
        "category_id": args.category_id,
        "iou_thresh": args.iou_thresh,
        "min_shared_len": args.min_shared_len,
        "tolerance": args.tolerance,
    }

    print("\n== Global Shared Edge Recall ==")
    print(f"shared_edge_recall       : {summary['shared_edge_recall']:.6f}")
    print(f"shared_edge_recall_macro : {summary['shared_edge_recall_macro']:.6f}")
    print(f"gt_shared_edges          : {summary['num_gt_shared_edges']}")
    print(f"recalled_shared_edges    : {summary['num_recalled_shared_edges']}")
    print(f"total_shared_edge_length : {summary['total_shared_edge_length']:.2f}")
    print(f"files_evaluated          : {summary['num_files']}")

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "files": reports}, f, indent=2)
        print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
