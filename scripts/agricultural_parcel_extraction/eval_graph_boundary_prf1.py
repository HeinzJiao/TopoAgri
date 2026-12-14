#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate full graph boundaries against GT PSLG on the AI4SmallFarms pixel grid.

Read per-image JSON graphs and write micro and per-image metrics plus overlay PNGs.
Example: python eval_graph_boundary_prf1.py --gt-dir /path/to/gt --pred-dir /path/to/predictions
    --output-dir /path/to/results
"""

import argparse
import csv
import json
import math
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm


IMAGE_SIZE = (512, 512)
GRAPH_COUNTS = ("input_edges", "duplicate_edges", "out_of_bounds_edges",
                "degenerate_edges", "frame_edges", "frame_joining_edges")
MATCH_COUNTS = ("matched_pred_pixels", "total_pred_pixels", "matched_gt_pixels", "total_gt_pixels")


def match_files(gt_dir, pred_dir, output_dir):
    directories = {"GT": gt_dir, "Prediction": pred_dir}
    indices = {name: {p.stem: p for p in directory.glob("*.json") if p.is_file()}
               for name, directory in directories.items()}
    gt_files, pred_files = indices["GT"], indices["Prediction"]
    all_stems = gt_files.keys() | pred_files.keys()
    common = gt_files.keys() & pred_files.keys()
    report = {
        "common_images": len(common),
        "expected_image_size": list(IMAGE_SIZE),
        "match_rule": "Exact case-sensitive JSON filename stem",
        "datasets": {
            name: {"directory": str(directories[name]), "file_count": len(files),
                   "missing_stems": sorted(all_stems - files.keys())}
            for name, files in indices.items()
        },
    }
    report_path = output_dir / "file_matching.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, dataset in report["datasets"].items():
        missing = dataset["missing_stems"]
        print(f"{name}: {dataset['file_count']} JSON files, {len(missing)} missing; examples: {missing[:3]}")
    print(f"Matched GT/prediction pairs: {len(common)}. File report: {report_path}")
    if not common or common != all_stems:
        raise ValueError("Expected the same nonempty set of filename stems in the GT and prediction directories.")
    return [(gt_files[stem], pred_files[stem]) for stem in sorted(common)]


def read_graph(path, gt):
    try:
        graph = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read graph JSON: {path}: {error}") from error
    if gt:
        if not isinstance(graph, dict) or not isinstance(graph.get("file_name"), str):
            raise ValueError(f"Expected a GT object with file_name and edges: {path}")
        file_name = graph["file_name"]
        if Path(file_name).name != file_name or Path(file_name).stem != path.stem:
            raise ValueError(f"GT file_name does not match the JSON filename: {path}: {file_name}")
        edges = graph.get("edges")
    else:
        file_name = None
        edges = graph
    if not isinstance(edges, list):
        raise ValueError(f"Expected an edge list: {path}")
    return file_name, edges


def rasterize(edges, path, gt):
    width, height = IMAGE_SIZE
    max_x, max_y = (width - 1, height - 1) if gt else IMAGE_SIZE
    image = Image.new("L", IMAGE_SIZE)
    draw = ImageDraw.Draw(image)
    counts = dict.fromkeys(GRAPH_COUNTS, 0)
    counts["input_edges"] = len(edges)
    seen = set()
    for edge_index, edge in enumerate(edges):
        if (not isinstance(edge, list) or len(edge) != 2 or
                any(not isinstance(point, list) or len(point) != 2 or
                    any(type(value) is not int for value in point) for point in edge)):
            raise ValueError(f"Expected [[x0,y0],[x1,y1]] with integer coordinates: {path}, edge {edge_index}")
        start, end = sorted(map(tuple, edge))
        if (start, end) in seen:
            counts["duplicate_edges"] += 1
            continue
        seen.add((start, end))
        if any(not (0 <= x <= max_x and 0 <= y <= max_y) for x, y in (start, end)):
            counts["out_of_bounds_edges"] += 1
            continue
        if start == end:
            counts["degenerate_edges"] += 1
            continue

        # Grid corners at width or height share the last raster column or row.
        x0, y0 = (min(start[0], width - 1), min(start[1], height - 1))
        x1, y1 = (min(end[0], width - 1), min(end[1], height - 1))
        if (x0 == x1 and x0 in (0, width - 1)) or (y0 == y1 and y0 in (0, height - 1)):
            counts["frame_edges"] += 1
        elif any(x in (0, width - 1) or y in (0, height - 1) for x, y in ((x0, y0), (x1, y1))):
            counts["frame_joining_edges"] += 1
        if (x0, y0) == (x1, y1):
            draw.point((x0, y0), fill=1)
        else:
            draw.line((x0, y0, x1, y1), fill=1, width=1)
    return np.asarray(image, dtype=bool), counts


def load_patch(paths, image_dir):
    gt_path, pred_path = paths
    file_name, edges = read_graph(gt_path, gt=True)
    if image_dir is not None:
        image_path = image_dir / file_name
        with Image.open(image_path) as image:
            if image.size != IMAGE_SIZE:
                raise ValueError(f"Expected image size {IMAGE_SIZE}: {image_path}, got {image.size}")
    gt = rasterize(edges, gt_path, gt=True)
    _, edges = read_graph(pred_path, gt=False)
    pred = rasterize(edges, pred_path, gt=False)
    return file_name, gt, pred


def save_overlay(paths, image_dir, overlay_dir):
    file_name, (gt, gt_counts), (pred, pred_counts) = load_patch(paths, image_dir)
    width, height = IMAGE_SIZE
    header = 44
    canvas = Image.new("RGB", (width, height + header), (26, 29, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), f"{file_name} | Cyan: GT   Magenta: Prediction   White: Exact overlap",
              fill="white")
    draw.text((8, 25), f"Frame segments: GT {gt_counts['frame_edges']}, pred {pred_counts['frame_edges']}",
              fill="white")
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    if image_dir is not None:
        with Image.open(image_dir / file_name) as image:
            base = np.array(image.convert("L"), dtype=np.uint8) // 3
        panel[:] = base[:, :, None]
    panel[gt] = (0, 235, 255)
    panel[pred] = (255, 68, 220)
    panel[gt & pred] = (255, 255, 255)
    canvas.paste(Image.fromarray(panel), (0, header))
    path = overlay_dir / f"{Path(file_name).stem}.png"
    canvas.save(path)
    print(f"Overlay: {path}")


def prf_percent(counts):
    matched_pred, total_pred, matched_gt, total_gt = counts
    precision = matched_pred / total_pred if total_pred else 0.0
    recall = matched_gt / total_gt if total_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision_pct": 100 * precision, "recall_pct": 100 * recall, "f1_pct": 100 * f1}


def evaluate_patch(paths, image_dir, tolerance):
    file_name, (gt, gt_counts), (pred, pred_counts) = load_patch(paths, image_dir)
    total_gt = int(gt.sum())
    total_pred = int(pred.sum())
    matched_pred = matched_gt = 0
    if total_pred and total_gt:
        matched_pred = int(np.count_nonzero(pred & (distance_transform_edt(~gt) <= tolerance)))
        matched_gt = int(np.count_nonzero(gt & (distance_transform_edt(~pred) <= tolerance)))
    counts = (matched_pred, total_pred, matched_gt, total_gt)
    return {
        "image": file_name, "tolerance_px": tolerance,
        **dict(zip(MATCH_COUNTS, counts)), **prf_percent(counts),
        "empty_gt": int(total_gt == 0), "empty_pred": int(total_pred == 0),
        **{f"gt_{key}": value for key, value in gt_counts.items()},
        **{f"pred_{key}": value for key, value in pred_counts.items()},
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate full graph boundary precision, recall and F1.")
    parser.add_argument("--gt-dir", required=True, type=Path, help="Directory of GT PSLG JSON files.")
    parser.add_argument("--pred-dir", required=True, type=Path, help="Directory of predicted graph JSON files.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for CSV reports and overlay PNGs.")
    parser.add_argument("--image-dir", type=Path, help="Optional patch images for size checks and overlay backgrounds.")
    parser.add_argument("--tolerance", type=float, default=2.0, help="Euclidean matching tolerance in pixels.")
    parser.add_argument("--workers", type=int, default=4, help="Number of CPU worker threads.")
    parser.add_argument("--check-only", action="store_true", help="Write the file report and overlays before scoring.")
    args = parser.parse_args()
    if args.workers < 1 or not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("Expected --workers >= 1 and a finite --tolerance >= 0.")

    image_dir = args.image_dir
    if image_dir is None:
        sibling_images = args.gt_dir.parent / "images"
        image_dir = sibling_images if sibling_images.is_dir() else None
    if image_dir is None:
        print("No patch images found. Using the expected 512x512 grid and black overlay backgrounds.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs = match_files(args.gt_dir, args.pred_dir, args.output_dir)
    overlay_dir = args.output_dir / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    indices = sorted({0, len(pairs) // 2, len(pairs) - 1})
    for index in indices:
        save_overlay(pairs[index], image_dir, overlay_dir)
    if args.check_only:
        return

    evaluate = partial(evaluate_patch, image_dir=image_dir, tolerance=args.tolerance)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        per_image = list(tqdm(pool.map(evaluate, pairs), total=len(pairs), desc="Graph boundaries", unit="img"))

    counts = tuple(sum(row[key] for row in per_image) for key in MATCH_COUNTS)
    metrics = prf_percent(counts)
    audit_keys = ("empty_gt", "empty_pred", *(f"{p}_{key}" for p in ("gt", "pred") for key in GRAPH_COUNTS))
    summary = {
        "pred_dir": str(args.pred_dir.resolve()), "images": len(per_image), "tolerance_px": args.tolerance,
        **dict(zip(MATCH_COUNTS, counts)), **metrics,
        **{key: sum(row[key] for row in per_image) for key in audit_keys},
    }
    print(f"\nMicro Graph Boundary P/R/F1 @ {args.tolerance:g} px | {len(pairs)} images | {args.pred_dir}")
    print(f"{'Precision (%)':>14} {'Recall (%)':>12} {'F1 (%)':>10}")
    print(f"{metrics['precision_pct']:>14.4f} {metrics['recall_pct']:>12.4f} {metrics['f1_pct']:>10.4f}")
    write_csv(args.output_dir / "summary.csv", [summary])
    write_csv(args.output_dir / "per_image.csv", per_image)
    print(f"Saved metrics to {args.output_dir}")


if __name__ == "__main__":
    main()
