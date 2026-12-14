#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit raw exported COCO polygons (exterior first, followed by holes).

Write topology reports and vector detail views. Pixel coordinates use the
image convention, with y increasing downwards. The coverage validity rate is
the number of fully valid images divided by all input images (0 to 1).
Empty coverages pass. Images with invalid polygons cannot qualify.
Invalid edge segments are counted per polygon in GEOS diagnostic linework.

Example:
    python audit_vector_topology.py --pred /path/to/pred.json --output /path/to/audit
    python audit_vector_topology.py --pred-dir /path/to/pred --output /path/to/tile_audit
"""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from xml.sax.saxutils import escape

import shapely
from shapely.geometry import LinearRing, Polygon, mapping
from shapely.ops import unary_union
from tqdm import tqdm

if __package__:
    from . import eval_shared_edge_recall as coco
else:
    import eval_shared_edge_recall as coco

try:
    from shapely import geos_version, geos_version_string, is_valid_reason
except ImportError:  # Shapely 1.x
    from shapely.geos import geos_version, geos_version_string
    from shapely.validation import explain_validity as is_valid_reason

COVERAGE = (hasattr(shapely, "coverage_is_valid") and
            hasattr(shapely, "coverage_invalid_edges") and geos_version >= (3, 12, 0))

POLYGON_FIELDS = ("image_id", "polygon_id", "annotation_index", "valid", "reason",
                  "self_intersection", "degenerate", "ring_issues", "valid_area",
                  "coverage_invalid_edges", "invalid_view", "coverage_view")
PAIR_FIELDS = ("image_id", "polygon_id_a", "polygon_id_b", "annotation_index_a",
               "annotation_index_b", "area", "bounds", "geometry", "view")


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
            coords = coco.ring_from_flat_list(flat)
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


def area_from_coordinates(geom):
    """Accumulate areas of GEOS double coordinates before float cancellation."""
    if geom.is_empty:
        return Fraction()
    if geom.geom_type == "Polygon":
        def ring_area(ring):
            # All binary64 denominators are powers of two.
            coords = [(x.as_integer_ratio(), y.as_integer_ratio()) for x, y in ring.coords]
            scale = max(max(x[1], y[1]) for x, y in coords)
            xy = [(x * (scale // dx), y * (scale // dy)) for (x, dx), (y, dy) in coords]
            cross = sum(x * v - y * u for (x, y), (u, v) in zip(xy, xy[1:]))
            return Fraction(abs(cross), 2 * scale * scale)
        return ring_area(geom.exterior) - sum(ring_area(r) for r in geom.interiors)
    return sum((area_from_coordinates(g) for g in getattr(geom, "geoms", ())), Fraction())


def geometry_paths(geom, polygonal=False):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [list(r.coords) for r in (geom.exterior, *geom.interiors)]
    if hasattr(geom, "geoms"):
        return [path for part in geom.geoms for path in geometry_paths(part, polygonal)]
    return [] if polygonal else [list(geom.coords)]


def detail_view(folder, name, title, boundaries, highlight=(), point=None, fill=False):
    if folder is None:
        return None
    paths = [path for group in boundaries for path in group]
    focus = [point] if point else [p for path in (highlight or paths) for p in path]
    body = []
    if focus:
        xs, ys = zip(*focus)
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        side = max(2.0, span * 1.4)
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        body.append(f'<svg y="30" width="640" height="500" viewBox="{cx-side/2} {cy-side/2} {side} {side}">')
        layers = list(zip(boundaries, ("#12639c", "#12835a")))
        for group, color in [*layers, (highlight, "#e32b25")]:
            if not group:
                continue
            data = " ".join("M " + " L ".join(f"{x} {y}" for x, y in path) for path in group)
            paint = color if group is highlight and fill else "none"
            body.append(f'<path d="{data}" fill="{paint}" fill-rule="evenodd" fill-opacity=".4" '
                        f'stroke="{color}" stroke-width="2" vector-effect="non-scaling-stroke"/>')
        if point:
            body.append(f'<circle cx="{point[0]}" cy="{point[1]}" r="{side/70}" fill="#e32b25"/>')
        body.append("</svg>")
    else:
        body.append('<text x="12" y="65">No drawable coordinates in this record.</text>')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="535">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<text x="10" y="21" font-family="sans-serif" font-size="14">{escape(title)}</text>'
        + "".join(body) + "</svg>", encoding="utf-8")
    return (Path("cases") / folder.name / name).as_posix()


def audit_image(task):
    ordinal, image_id, annotations, output = task
    folder = output / "cases" / str(ordinal) if output else None
    rows, instances, pairs, overlaps = [], [], [], []
    for index, ann in annotations:
        row, geom, outlines = inspect_polygon(image_id, index, ann)
        rows.append(row)
        if row["valid"]:
            area = area_from_coordinates(geom)
            row["valid_area"] = float(area)
            instances.append({"geometry": geom, "area": area, "row": row})
        else:
            location = re.search(r"\[([^ ]+) ([^\]]+)\]", row["reason"])
            point = tuple(map(float, location.groups())) if location else None
            bad_paths = [outlines[issue["ring_index"]] for issue in row["ring_issues"]] if geom is not None else []
            row["invalid_view"] = detail_view(folder, f"invalid_{index}.svg",
                f"Image {image_id} | polygon {row['polygon_id']} | {row['reason']}", [outlines], bad_paths, point)

    spatial = coco.build_spatial_index(instances)
    for item in instances:
        a = item["geometry"]
        row = item["row"]
        for other in coco.query_candidates(a, spatial):
            b, peer = other["geometry"], other["row"]
            i, j = row["annotation_index"], peer["annotation_index"]
            if j <= i:
                continue
            intersection = a.intersection(b)
            if intersection.area > 0:
                overlaps.append(intersection)
                aid, bid = row["polygon_id"], peer["polygon_id"]
                view = detail_view(folder, f"overlap_{i}_{j}.svg",
                    f"Image {image_id} | blue {aid} | green {bid} | red overlap",
                    [geometry_paths(a), geometry_paths(b)], geometry_paths(intersection, polygonal=True), fill=True)
                pairs.append(dict(image_id=image_id, polygon_id_a=aid, polygon_id_b=bid,
                    annotation_index_a=i, annotation_index_b=j, area=intersection.area,
                    bounds=intersection.bounds, geometry=mapping(intersection), view=view))

    geoms = [item["geometry"] for item in instances]
    coverage = None
    invalid_segments = 0
    if COVERAGE:
        coverage = bool(shapely.coverage_is_valid(geoms, gap_width=0))
        if not coverage:
            edges = shapely.coverage_invalid_edges(geoms, gap_width=0)
            for item, edge in zip(instances, edges):
                if edge.is_empty:
                    continue
                row = item["row"]
                paths = geometry_paths(edge)
                invalid_segments += sum(a != b for path in paths for a, b in zip(path, path[1:]))
                row["coverage_invalid_edges"] = mapping(edge)
                row["coverage_view"] = detail_view(folder, f"coverage_{row['annotation_index']}.svg",
                    f"Image {image_id} | polygon {row['polygon_id']} | red invalid coverage edge",
                    [geometry_paths(item["geometry"])], paths)

    total = sum((item["area"] for item in instances), Fraction())
    union = area_from_coordinates(unary_union(geoms)) if geoms else Fraction()
    excess = total - union
    ir = float(excess / union) if union else None
    invalid = len(rows) - len(instances)
    footprint = area_from_coordinates(unary_union(overlaps)) if overlaps else Fraction()
    pair_sum = sum((Fraction(p["area"]) for p in pairs), Fraction())
    image = dict(image_id=image_id, polygons=len(rows), invalid_polygons=invalid,
        invalid_rings=sum(len(r["ring_issues"]) for r in rows),
        self_intersecting_polygons=sum(r["self_intersection"] for r in rows),
        degenerate_polygons=sum(r["degenerate"] for r in rows), overlap_pairs=len(pairs),
        pair_area_sum=float(pair_sum), overlap_footprint_area=float(footprint),
        coverage_invalid_edge_polygons=(sum(r["coverage_invalid_edges"] is not None for r in rows)
                                        if COVERAGE else None),
        coverage_valid=coverage if not invalid else None, valid_subset_coverage_valid=coverage,
        valid_subset_polygon_area_sum=float(total), valid_subset_union_area=float(union),
        valid_subset_excess_area=float(excess), valid_subset_vector_ir=ir,
        vector_ir=ir if not invalid else None, coverage_invalid_edge_segments=invalid_segments if COVERAGE else None)
    return image, rows, pairs, (total, union, pair_sum, footprint)


class ReportTable:
    """Stream rows to CSV and a JSON array, including empty tables."""

    def __init__(self, stack, output, name, fields):
        stream = stack.enter_context((output / f"{name}.csv").open("x", encoding="utf-8", newline=""))
        self.csv = csv.DictWriter(stream, fieldnames=fields)
        self.csv.writeheader()
        self.json = stack.enter_context((output / f"{name}.json").open("x", encoding="utf-8"))
        self.json.write("[")
        stack.callback(self.json.write, "\n]\n")
        self.first = True

    def write(self, row):
        self.csv.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (tuple, list, dict)) else v
                           for k, v in row.items()})
        self.json.write("\n" if self.first else ",\n")
        json.dump(row, self.json, allow_nan=False)
        self.first = False


def load_images(pred_path, manifest):
    pred = coco.normalize_pred_data(coco.load_json(pred_path))
    grouped = defaultdict(list)
    for index, ann in enumerate(pred["annotations"]):
        grouped[ann["image_id"]].append((index, ann))
    catalog = coco.load_json(manifest)["images"] if manifest else pred.get("images")
    if catalog is None:
        return list(grouped), grouped, "prediction image IDs only"
    ids = [image["id"] for image in catalog]
    unique = set(ids)
    if len(unique) != len(ids):
        raise ValueError("Duplicate image IDs in the image catalog")
    unknown = grouped.keys() - unique
    if unknown:
        raise ValueError(f"Prediction image IDs absent from the image catalog: {unknown}")
    return ids, grouped, "COCO images catalog"


def audit_tile(task):
    ordinal, path, output = task
    ids, grouped, _ = load_images(path, None)
    if len(ids) > 1:
        raise ValueError(f"{path}: expected one tile per file, found image IDs {ids}")
    image_id = ids[0] if ids else None
    annotations = grouped[image_id]
    place = path.stem.removesuffix("_offset")
    source_stems = {place, f"{place}_offset"}
    for index, ann in annotations:
        if ann.get("source_stem", path.stem) not in source_stems:
            raise ValueError(f"{path}: source_stem mismatch at annotation {index}")
    image, polygons, pairs, areas = audit_image((ordinal, image_id, annotations, output))
    image["tile"] = path.stem
    for rows in (polygons, pairs):
        for row in rows:
            row["tile"] = path.stem
    return image, polygons, pairs, areas


def run(pred, manifest, output, workers, places=None):
    tile_mode = pred.is_dir()
    if tile_mode:
        if manifest:
            raise ValueError("--images-json is for single-file predictions. Use --places for tiles.")
        files = {path.stem: path for path in sorted(pred.glob("*.json")) if path.is_file()}
        ids = list(files) if places is None else list(places)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Expected a nonempty list of distinct tile names")
        missing = [name for name in ids if name not in files]
        if missing:
            raise FileNotFoundError(f"Missing tile predictions in {pred}: {', '.join(missing)}")
        tasks = ((i, files[key], output) for i, key in enumerate(ids))
        evaluate, scope = audit_tile, "one tile per prediction file"
    else:
        if places is not None:
            raise ValueError("--places requires a directory of tile predictions")
        ids, grouped, scope = load_images(pred, manifest)
        tasks = ((i, key, grouped[key], output) for i, key in enumerate(ids))
        evaluate = audit_image
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {output}")

    counts = dict.fromkeys(("polygons", "invalid_polygons", "invalid_rings", "self_intersecting_polygons",
        "degenerate_polygons", "overlap_pairs", "coverage_invalid_edge_polygons", "coverage_invalid_edge_segments"), 0)
    affected = dict.fromkeys(("images_with_invalid_polygons", "images_with_overlap",
        "images_with_invalid_coverage_on_valid_subset", "images_with_findings", "empty_images"), 0)
    total = union = pair_sum = footprint = Fraction()
    coverage_valid_images = coverage_invalid_images = 0
    with ExitStack() as stack:
        sample = audit_image((0, None, [], None))[0]
        prefix = ("tile",) if tile_mode else ()
        images = ReportTable(stack, output, "per_image", (*prefix, *sample))
        polygons = ReportTable(stack, output, "per_polygon", prefix + POLYGON_FIELDS)
        pair_table = ReportTable(stack, output, "overlapping_pairs", prefix + PAIR_FIELDS)
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=min(workers, len(ids) or 1)))
            results = pool.map(evaluate, tasks, chunksize=1 if tile_mode else 4)
        else:
            results = map(evaluate, tasks)
        desc = "Auditing tiles" if tile_mode else "Auditing patches"
        for image, rows, pairs, areas in tqdm(results, total=len(ids), desc=desc):
            images.write(image)
            for row in rows:
                polygons.write(row)
            for pair in pairs:
                pair_table.write(pair)
            for key in counts:
                if image[key] is not None:
                    counts[key] += image[key]
            invalid = image["invalid_polygons"] > 0
            bad_coverage = image["valid_subset_coverage_valid"] is False
            coverage_valid_images += image["coverage_valid"] is True
            coverage_invalid_images += image["coverage_valid"] is False
            affected["images_with_invalid_polygons"] += invalid
            affected["images_with_overlap"] += bool(pairs)
            affected["images_with_invalid_coverage_on_valid_subset"] += bad_coverage
            affected["images_with_findings"] += invalid or bool(pairs) or bad_coverage
            affected["empty_images"] += not rows
            a, u, p, f = areas
            total += a
            union += u
            pair_sum += p
            footprint += f

    invalid = counts["invalid_polygons"] > 0
    if not COVERAGE:
        counts["coverage_invalid_edge_polygons"] = None
        counts["coverage_invalid_edge_segments"] = None
        affected["images_with_invalid_coverage_on_valid_subset"] = None
    excess = total - union
    ir = float(excess / union) if union else None
    summary = dict(pred=str(pred), images_json=str(manifest) if manifest else None,
        images=len(ids), image_scope=scope, shapely_version=shapely.__version__,
        geos_version=geos_version_string, coverage_supported=COVERAGE, coverage_gap_width=0,
        coverage_status="available" if COVERAGE else "unavailable: requires Shapely coverage API and GEOS >= 3.12",
        coverage_valid_images=coverage_valid_images if COVERAGE else None,
        coverage_invalid_images=coverage_invalid_images if COVERAGE else None,
        coverage_unevaluable_images=len(ids) - coverage_valid_images - coverage_invalid_images,
        coverage_validity_rate=coverage_valid_images / len(ids) if COVERAGE and ids else None,
        **counts, **affected, valid_polygons=counts["polygons"] - counts["invalid_polygons"],
        coverage_valid=(not affected["images_with_invalid_coverage_on_valid_subset"]
                        if COVERAGE and not invalid else None),
        pair_area_sum=float(pair_sum), overlap_footprint_area=float(footprint),
        valid_subset_polygon_area_sum=float(total), valid_subset_union_area=float(union),
        valid_subset_excess_area=float(excess), valid_subset_vector_ir=ir,
        vector_ir=None if invalid else ir,
        vector_ir_status="undefined: invalid polygons" if invalid else
                         ("defined" if union else "undefined: zero union area"),
        area_units="square pixels; summed within images, then across images",
        pair_scope="all pairs of individually valid polygons within each image",
        polygon_id_fallback="zero-based source annotation index")
    if tile_mode:
        summary["tiles"] = ids
    with (output / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary)
        writer.writeheader()
        writer.writerow(summary)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Audit final COCO polygon topology in vector space.")
    parser.add_argument("--pred", "--pred-dir", required=True, type=Path,
                        help="COCO prediction file or directory of <tile>.json files.")
    parser.add_argument("--places", nargs="+", help="Expected tile names (defaults to all JSON files in the directory).")
    parser.add_argument("--images-json", type=Path, help="COCO image catalog to include patches without predictions.")
    parser.add_argument("--output", required=True, type=Path, help="New or empty report directory.")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel image workers.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    run(args.pred, args.images_json, args.output, args.workers, args.places)


if __name__ == "__main__":
    main()
