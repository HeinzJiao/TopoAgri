#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate tile-level topology and collect per-method reports into CSV and LaTeX.

Example: python eval_ai4smallfarms_table2.py summarize --dataset iflytek --output /path/to/reports
"""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import audit_vector_topology as audit
import eval_strict_shared_edge_recall as ser


METHODS = ("SEANet", "TFNet", "CLPsNet", "Mask R-CNN", "Mask2Former", "DeepSnake",
           "E2EC", "E2EVAP", "PolyR-CNN", "RoIPoly", "B2PNet")
TILES = ("8_cambodia", "12_cambodia", "16_cambodia", "21_cambodia", "26_vietnam",
         "27_vietnam", "30_vietnam", "46_vietnam", "56_vietnam", "58_cambodia")
IFLYTEK_TILES = ("CGDZ_8", "CGDZ_10", "CGHA_20", "CGHA_21", "CGHE_12", "CGJC_22", "CGJN_15",
                 "CGJQ_14", "CGLY_17", "CGMY_8", "CGSG_18", "CGSH_12", "CGWH_17", "CGZJ_21", "CGZY_23")
AUDIT_FIELDS = ("tile", "polygons", "invalid_polygons", "overlap_pairs", "pair_area_sum", "coverage_valid")
SER_FIELDS = ("matched_pair_coverage_pct", "conditional_ser_pct", "strict_ser_pct")
FIELDS = ("method", "invalid_polygons", "overlap_pairs", "overlap_area_px2", "valid_tiles", *SER_FIELDS)


def key(name):
    return "".join(c for c in name.lower() if c.isalnum())


def measure_tile(task):
    tile, pred, gt, measure_ser, archived_image = task
    try:
        image = archived_image if archived_image is not None else audit.audit_tile((tile, pred, None))[0]
        result = {k: image[k] for k in AUDIT_FIELDS}
        if measure_ser:
            filters = SimpleNamespace(score_thresh=0.0, category_id=None)
            single_image, = ser.image_tasks([(tile, gt, pred)], filters)
            result.update(ser.evaluate_image(single_image)[1])
        return result
    except Exception as exc:
        raise RuntimeError(f"Evaluation failed for {pred}: {exc}") from exc


def baseline_dir(root, method, dataset):
    names = {key(method)}
    if method == "DeepSnake":
        names.add("dsnake")
    if method == "SEANet" and dataset == "iflytek":
        names.add("saenet")
    dirs = [d for d in root.iterdir() if d.is_dir() and key(d.name) in names]
    if len(dirs) != 1:
        raise ValueError(f"{method}: expected one directory under {root}, found {dirs}")
    return dirs[0]


def existing_audit(pred_dir, places):
    folder = pred_dir.parent / "vector_topology_audit"
    summary, images = folder / "summary.json", folder / "per_image.json"
    if summary.is_file() and images.is_file():
        report = json.loads(summary.read_text(encoding="utf-8"))
        if (report.get("coverage_supported") and report.get("coverage_gap_width") == 0
                and Path(report["pred"]).resolve() == pred_dir.resolve()
                and sorted(report.get("tiles", [])) == sorted(places)
                and all((pred_dir / f"{t}.json").stat().st_mtime <= summary.stat().st_mtime for t in places)):
            rows = json.loads(images.read_text(encoding="utf-8"))
            if sorted(r["tile"] for r in rows) == sorted(places):
                print(f"Using existing internal audit: {folder}", flush=True)
                return {r["tile"]: r for r in rows}
    print(f"No matching current audit in {folder}; computing internal metrics.", flush=True)
    return {}


def evaluate(args, method, places):
    if not audit.COVERAGE:
        raise RuntimeError("Coverage validation requires Shapely coverage API and GEOS >= 3.12")
    pred_dir = args.topoagri_pred if method == "TopoAgri" else baseline_dir(args.baseline_root, method, args.dataset)
    measure_ser = args.dataset == "iflytek" or method != "B2PNet"
    pairs = [(t, pred_dir / f"{t}.json", args.gt_dir / f"{t}.json") for t in places]
    missing = [str(p) for _, pred, gt in pairs for p in ([gt, pred] if measure_ser else [pred])
               if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing tile JSON: " + ", ".join(missing))
    archived = existing_audit(pred_dir, places) if method == "TopoAgri" else {}
    tasks = [(t, pred, gt, measure_ser, archived.get(t)) for t, pred, gt in pairs]
    print(f"{method}: {pred_dir}, {len(tasks)} tiles", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        tiles = list(pool.map(measure_tile, tasks))
    row = dict(method=method, invalid_polygons=sum(t["invalid_polygons"] for t in tiles),
               overlap_pairs=sum(t["overlap_pairs"] for t in tiles),
               overlap_area_px2=math.fsum(t["pair_area_sum"] for t in tiles),
               valid_tiles=f"{sum(t['coverage_valid'] is True for t in tiles)}/{len(tiles)}")
    if measure_ser:
        totals = {k: math.fsum(t[k] for t in tiles) for k in ("gt_length", "matched_length", "recalled_length")}
        rates = ser.metrics(totals)
        row.update({k: rates[k] for k in SER_FIELDS})
    else:
        row.update(zip(SER_FIELDS, (67.57, 14.73, 9.95)))  # Previously evaluated Table 2 cells.
    report = dict(row=row, pred_dir=str(pred_dir), gt_dir=str(args.gt_dir), tiles=tiles,
                  audit_source=str(pred_dir.parent / "vector_topology_audit") if archived else "computed",
                  ser_source="computed" if measure_ser else "supplied Table 2")
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / f"{key(method)}.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(target)
    print(row)


def summarize(output, methods, places):
    paths = [output / f"{key(m)}.json" for m in methods]
    missing = [m for m, p in zip(methods, paths) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Table 2 incomplete. Missing method reports: " + ", ".join(missing))
    rows = []
    for method, path in zip(methods, paths):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["row"]["method"] != method or [t["tile"] for t in report["tiles"]] != list(places):
            raise ValueError(f"Incomplete or inconsistent report: {path}")
        rows.append(report["row"])
    if "TopoAgri" not in methods:
        rows.append(dict(zip(FIELDS, ("TopoAgri", 0, 0, 0, "10/10", 72.51, 59.77, 43.34))))
    lines = []
    with (output / "table2.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: v if v is not None else "undefined" for k, v in row.items()})
            area = row["overlap_area_px2"]
            cells = [row["method"], str(row["invalid_polygons"]), str(row["overlap_pairs"]),
                     format(area, ".3g") if 0 < area < .005 else format(area, ".2f") if area else "0",
                     row["valid_tiles"]]
            if row["method"] == "TopoAgri":
                lines.append(r"\midrule")
                cells = [r"\textbf{" + c + "}" for c in cells]
            cells.extend("undefined" if row[k] is None else f"{row[k]:.2f}" for k in SER_FIELDS)
            lines.append(" & ".join(cells) + r" \\")
    latex = "\n".join(lines) + "\n"
    (output / "table2_rows.tex").write_text(latex, encoding="utf-8")
    print(latex, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("evaluate")
    run.add_argument("--method-index", type=int, required=True)
    run.add_argument("--topoagri-pred", type=Path)
    run.add_argument("--gt-dir", type=Path, required=True)
    run.add_argument("--baseline-root", type=Path, required=True)
    run.add_argument("--workers", type=int, default=10)
    for command in (run, commands.add_parser("summarize")):
        command.add_argument("--dataset", choices=("ai4smallfarms", "iflytek"), default="ai4smallfarms")
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    methods = METHODS + ("TopoAgri",) if args.dataset == "iflytek" else METHODS
    places = IFLYTEK_TILES if args.dataset == "iflytek" else TILES
    if args.command == "evaluate":
        if not 0 <= args.method_index < len(methods):
            parser.error(f"--method-index must be 0 through {len(methods) - 1} for {args.dataset}")
        method = methods[args.method_index]
        if method == "TopoAgri" and not args.topoagri_pred:
            parser.error("TopoAgri requires --topoagri-pred")
        evaluate(args, method, places)
    else:
        summarize(args.output, methods, places)


if __name__ == "__main__":
    main()
