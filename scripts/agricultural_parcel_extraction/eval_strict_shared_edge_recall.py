#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure length-weighted recovery of actual shared polygon boundaries.

    python eval_strict_shared_edge_recall.py --gt-file gt.json --dt-file pred.json --output report
    python eval_strict_shared_edge_recall.py --gt-dir gt --pred-dir pred --workers 12 --output report

The first ring is the exterior and subsequent rings are holes. Invalid instances
are excluded before matching. Percentages with a zero denominator are JSON null.
"""

import argparse
import json
import math
from contextlib import ExitStack
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from shapely.geometry import MultiLineString
from tqdm import tqdm

if __package__:
    from . import eval_shared_edge_recall as ser
    from .audit_vector_topology import inspect_polygon
else:
    import eval_shared_edge_recall as ser
    from audit_vector_topology import inspect_polygon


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
            raise ArithmeticError("Strict SER factorization failed")
    ratios = dict(matched_pair_coverage=coverage, conditional_ser=conditional, strict_ser=strict)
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
    matches = ser.match_gt_to_pred(gt, pred, iou_thresh)
    by_index = {p["local_idx"]: p for p in pred}
    counts = empty_counts(compare_legacy)
    counts.update(gt_instances=len(gt), pred_instances=len(pred),
                  excluded_gt=len(gt_anns) - len(gt), excluded_pred=len(pred_anns) - len(pred))
    edges = []
    for edge in ser.extract_gt_shared_edges(gt, min_shared_len):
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
            _, _, legacy = ser.evaluate_shared_edge(edge, matches, by_index, tolerance)
            row["legacy_recalled_length"] = legacy
            counts["legacy_recalled_length"] += legacy
        counts["gt_edges"] += 1
        counts["gt_length"] += length
        counts["recalled_length"] += recalled
        edges.append(row)
    return dict(tile=tile, image_id=image_id), counts, edges, excluded


def image_tasks(pairs, args):
    for tile, gt_path, pred_path in pairs:
        gt = ser.load_json(gt_path)
        pred = ser.normalize_pred_data(ser.load_json(pred_path))
        g = ser.group_annotations_by_image(gt, 0.0, args.category_id)
        p = ser.group_annotations_by_image(pred, args.score_thresh, args.category_id)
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
