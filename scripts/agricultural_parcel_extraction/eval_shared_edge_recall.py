#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure length-weighted recovery of actual shared polygon boundaries.

    python eval_shared_edge_recall.py --gt-file gt.json --dt-file pred.json --output report
    python eval_shared_edge_recall.py --gt-dir gt --pred-dir pred --workers 12 --output report

The first ring is the exterior and subsequent rings are holes. Invalid instances
are excluded before matching. Percentages with a zero denominator are JSON null.
"""

import argparse
import json
import math
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from multiprocessing import Pool
from numbers import Integral
from pathlib import Path

from shapely.geometry import LinearRing, MultiLineString, Polygon
from shapely.strtree import STRtree
from tqdm import tqdm

try:
    from shapely import is_valid_reason
except ImportError:  # Shapely 1.x
    from shapely.validation import explain_validity as is_valid_reason


POLYGON_FIELDS = ("image_id", "polygon_id", "annotation_index", "valid", "reason",
                  "self_intersection", "degenerate", "ring_issues", "valid_area",
                  "coverage_invalid_edges", "invalid_view", "coverage_view")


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


def evaluate_legacy_edge(shared_edge, gt_to_pred, pred_by_local_idx, tolerance):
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


def inspect_polygon(image_id, index, annotation):
    rings = annotation.get("segmentation")
    row = dict.fromkeys(POLYGON_FIELDS)
    row.update(image_id=image_id, polygon_id=annotation.get("id", index),
               annotation_index=index, valid=False, self_intersection=False,
               degenerate=False, ring_issues=[])
    outlines, geom = [], None
    if not isinstance(rings, list) or not rings:
        row["reason"] = "Missing or non-polygon segmentation"
        row["degenerate"] = rings == []
        return row, geom, outlines

    for i, flat in enumerate(rings):
        issues = []
        coords = None
        if isinstance(flat, list) and all(type(v) in (float, int) and math.isfinite(v) for v in flat):
            coords = ring_from_flat_list(flat)
        if coords is None:
            issues.append("Expected at least three finite numeric xy pairs")
            if isinstance(flat, list) and len(flat) < 6:
                row["degenerate"] = True
        else:
            outlines.append(coords)
            ring = LinearRing(coords)
            if not ring.is_valid:
                reason = is_valid_reason(ring)
                issues.append(reason)
                row["self_intersection"] |= "self-intersection" in reason.lower()
            if len(set(coords)) < 3 or Polygon(ring).area == 0:
                issues.append("Collapsed or zero-area ring")
                row["degenerate"] = True
        if issues:
            row["ring_issues"].append({"ring_index": i, "reasons": issues})

    if len(outlines) == len(rings):
        geom = Polygon(outlines[0], outlines[1:])
        row["reason"] = is_valid_reason(geom)
        row["self_intersection"] |= "self-intersection" in row["reason"].lower()
        row["degenerate"] |= geom.is_empty or geom.area == 0
        row["valid"] = geom.is_valid and not row["degenerate"] and not row["ring_issues"]
    else:
        row["reason"] = "Polygon cannot be constructed from all exported rings"
    return row, geom, outlines


def instances(annotations, side, excluded):
    result = []
    for index, ann in enumerate(annotations):
        row, geom, _ = inspect_polygon(ann["image_id"], index, ann)
        if not row["valid"]:
            excluded.append(dict(side=side, id=row["polygon_id"], local_idx=index,
                                 reason=row["reason"], ring_issues=row["ring_issues"]))
            continue
        result.append(dict(id=row["polygon_id"], local_idx=index, geometry=geom,
                           area=geom.area, boundary=geom.boundary))
    return result


def line_parts(geom):
    if geom.geom_type == "LineString" and geom.length > 0:
        yield geom
    elif geom.geom_type in ("MultiLineString", "GeometryCollection"):
        for part in geom.geoms:
            yield from line_parts(part)


def metrics(counts):
    gt, matched, recalled = (counts[k] for k in ("gt_length", "matched_length", "recalled_length"))
    coverage = matched / gt if gt else None
    conditional = recalled / matched if matched else None
    strict = recalled / gt if gt else None
    identity = None
    if conditional is not None:
        identity = math.isclose(strict, coverage * conditional, rel_tol=1e-12, abs_tol=1e-15)
        if not identity:
            raise ArithmeticError("SER factorization failed")
    ratios = dict(MBLR=coverage, SER_matched=conditional, SER=strict)
    if "legacy_recalled_length" in counts:
        ratios["legacy_ser"] = counts["legacy_recalled_length"] / gt if gt else None
    return {**{k + "_pct": 100 * v if v is not None else None for k, v in ratios.items()},
            "identity_verified": identity}


def empty_counts(compare_legacy):
    counts = dict(gt_instances=0, pred_instances=0, excluded_gt=0, excluded_pred=0,
                  gt_edges=0, gt_length=0.0, matched_length=0.0, recalled_length=0.0)
    if compare_legacy:
        counts["legacy_recalled_length"] = 0.0
    return counts


def evaluate_image(task, *, iou_thresh=0.5, min_shared_len=5.0, tolerance=2.0, compare_legacy=False):
    tile, image_id, gt_anns, pred_anns = task
    excluded = []
    gt = instances(gt_anns, "gt", excluded)
    pred = instances(pred_anns, "pred", excluded)
    matches = match_gt_to_pred(gt, pred, iou_thresh)
    by_index = {p["local_idx"]: p for p in pred}
    counts = empty_counts(compare_legacy)
    counts.update(gt_instances=len(gt), pred_instances=len(pred),
                  excluded_gt=len(gt_anns) - len(gt), excluded_pred=len(pred_anns) - len(pred))
    edges = []
    for edge in extract_gt_shared_edges(gt, min_shared_len):
        length = edge["length"]
        if length == 0:
            continue
        i, j = edge["gt_i"], edge["gt_j"]
        a = by_index.get(matches.get(i))
        b = by_index.get(matches.get(j))
        matched = a is not None and b is not None
        recalled, pred_length, reason = 0.0, None, "unmatched"
        gt_line = MultiLineString(list(line_parts(edge["geometry"])))
        if matched:
            counts["matched_length"] += length
            shared = a["boundary"].intersection(b["boundary"])
            pred_line = MultiLineString(list(line_parts(shared)))
            pred_length = pred_line.length
            reason = "no predicted shared edge"
            if pred_length > 0:
                target = pred_line.buffer(tolerance) if tolerance else pred_line
                recalled = min(gt_line.intersection(target).length, length)
                reason = "misalignment" if recalled < length else None
        row = dict(gt_id_i=gt[i]["id"], gt_id_j=gt[j]["id"],
                   pred_id_i=a["id"] if a is not None else None,
                   pred_id_j=b["id"] if b is not None else None,
                   gt_length=length, both_matched=matched, pred_shared_length=pred_length,
                   recalled_length=recalled, failure_reason=reason)
        if compare_legacy:
            _, _, legacy = evaluate_legacy_edge(edge, matches, by_index, tolerance)
            row["legacy_recalled_length"] = legacy
            counts["legacy_recalled_length"] += legacy
        counts["gt_edges"] += 1
        counts["gt_length"] += length
        counts["recalled_length"] += recalled
        edges.append(row)
    return dict(tile=tile, image_id=image_id), counts, edges, excluded


def image_tasks(pairs, args):
    for tile, gt_path, pred_path in pairs:
        gt = load_json(gt_path)
        pred = normalize_pred_data(load_json(pred_path))
        g = group_annotations_by_image(gt, 0.0, args.category_id)
        p = group_annotations_by_image(pred, args.score_thresh, args.category_id)
        ids = [im["id"] for im in gt.get("images", [])]
        if not ids:
            ids = sorted(set(g) | set(p))
        if len(set(ids)) != len(ids) or (set(g) | set(p)) - set(ids):
            raise ValueError(f"{gt_path}: duplicate or unknown image IDs")
        for image_id in ids:
            yield tile, image_id, g[image_id], p[image_id]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gt-json", "--gt-file", type=Path)
    group.add_argument("--gt-dir", type=Path)
    parser.add_argument("--pred-json", "--dt-file", type=Path)
    parser.add_argument("--pred-dir", type=Path)
    parser.add_argument("--places", nargs="+")
    parser.add_argument("--score-thresh", type=float, default=0.0)
    parser.add_argument("--category-id", type=int)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--min-shared-len", type=float, default=5.0)
    parser.add_argument("--tolerance", type=float, default=2.0)
    parser.add_argument("--compare-legacy", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path, help="New or empty report directory.")
    args = parser.parse_args()
    if (args.workers < 1 or not 0 <= args.iou_thresh <= 1 or
            not all(math.isfinite(v) and v >= 0 for v in (args.tolerance, args.min_shared_len))):
        parser.error("Check worker count, IoU threshold and spatial thresholds")
    if args.gt_json:
        if not args.pred_json or args.pred_dir or args.places:
            parser.error("Pair --gt-json with --pred-json for patch evaluation")
        pairs = [(None, args.gt_json, args.pred_json)]
    else:
        if not args.pred_dir or args.pred_json:
            parser.error("Pair --gt-dir with --pred-dir for tile evaluation")
        places = args.places or sorted(path.stem for path in args.gt_dir.glob("*.json"))
        if not places or len(places) != len(set(places)):
            parser.error("Expected a nonempty list of distinct places")
        pairs = [(t, args.gt_dir / f"{t}.json", args.pred_dir / f"{t}.json") for t in places]
    for _, gt, pred in pairs:
        for path in (gt, pred):
            if not path.is_file():
                parser.error(f"Missing input: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory")

    measure = partial(evaluate_image, iou_thresh=args.iou_thresh, min_shared_len=args.min_shared_len,
                      tolerance=args.tolerance, compare_legacy=args.compare_legacy)
    totals = empty_counts(args.compare_legacy)
    num_images = 0
    with ExitStack() as stack:
        def table(name):
            return stack.enter_context((args.output / name).open("x", encoding="utf-8"))

        images = table("per_image.jsonl")
        edge_file = table("per_edge.jsonl")
        excluded_file = table("excluded_instances.jsonl")
        tasks = image_tasks(pairs, args)
        pool = stack.enter_context(Pool(args.workers)) if args.workers > 1 else None
        results = pool.imap(measure, tasks) if pool else map(measure, tasks)
        for key, counts, edges, excluded in tqdm(results, desc="Evaluating shared edges", unit="image"):
            num_images += 1
            for field in totals:
                totals[field] += counts[field]
            print(json.dumps({**key, **counts, **metrics(counts)}, allow_nan=False), file=images)
            for rows, dest in ((edges, edge_file), (excluded, excluded_file)):
                for row in rows:
                    print(json.dumps({**key, **row}, allow_nan=False), file=dest)
    summary = dict(images=num_images, iou_thresh=args.iou_thresh, tolerance=args.tolerance,
                   min_shared_len=args.min_shared_len, category_id=args.category_id, score_thresh=args.score_thresh,
                   invalid_policy="exclude entire invalid instance before matching; no repairs",
                   undefined="null", id_fallback="zero-based index within filtered image annotations",
                   **totals, **metrics(totals))
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
