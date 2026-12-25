#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Polygonize region label maps with region-first independent contours.

COCO coordinates, area and bounds use the same float export as CHAIN.
This ablation uses the same watershed labels as the patch pipeline.
It removes the shared PSLG construction/polygonization stage:

1. For each region label, extract independent dense contours with OpenCV.
2. Filter candidate regions by support on the predicted parcel mask.
3. Simplify each contour with snapped predicted vertices.
4. Export the simplified independent polygons to COCO-style predictions.

The purpose is to test the value of first constructing a shared boundary graph.
"""

import argparse
import sys
from pathlib import Path
import json
import os
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from tqdm import tqdm

post = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(post), str(post / "polygonization")]
from parcel_graph import (
    build_fallback_image_id_map,
    float_face_geometry,
    load_image_id_map,
    load_parcel_mask,
    resolve_image_id,
    resolve_parcel_mask_path,
)
from polygonize_utils import (
    draw_circle_points_on_canvas,
    load_pred_vertices,
    make_canvas,
    simplify_polyline_by_angle,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Polygonize region labels with independent OpenCV contours and vertex-guided simplification."
    )
    parser.add_argument("--label_map_folder", type=str, required=True,
                        help="Folder containing full-coverage region label maps (.npy)")
    parser.add_argument("--vertex_json_folder", type=str, required=True,
                        help="Folder of predicted vertices JSONs matched by basename")
    parser.add_argument("--parcel_mask_folder", type=str, required=True,
                        help="Folder of predicted parcel masks matched by basename")
    parser.add_argument("--coco_gt_json", type=str, default=None,
                        help="Optional COCO GT json used to map file_name / stem to image_id")
    parser.add_argument("--out_coco_json", type=str, required=True,
                        help="Output COCO prediction json path")
    parser.add_argument("--out_coco_json_folder", type=str, default=None,
                        help="Optional folder to save one COCO prediction json per image/tile")
    parser.add_argument("--vis_dir", type=str, default=None,
                        help="Optional root dir for per-image contour visualizations")
    parser.add_argument("--ext", type=str, default=".npy",
                        help="Label map extension (default: .npy)")
    parser.add_argument("--dist_thresh", type=float, default=5.0,
                        help="Snap radius for predicted vertices to independent contours")
    parser.add_argument("--support_thresh", type=float, default=0.5,
                        help="Minimum parcel-mask support ratio for keeping a region")
    parser.add_argument("--min_area", type=float, default=1.0,
                        help="Minimum polygon area after simplification")
    parser.add_argument("--category_id", type=int, default=100,
                        help="COCO category_id for all predictions")
    parser.add_argument("--score", type=float, default=1.0,
                        help="Score assigned to each prediction")
    parser.add_argument("--debug_file", type=str, default=None,
                        help="Optional single file name to process")
    parser.add_argument("--allow_fallback_image_id", action="store_true",
                        help="Allow stable fallback image_id assignment when a patch file name cannot be found in the COCO GT json")
    return parser.parse_args()


def remove_consecutive_duplicates(points):
    dedup = []
    for p in points:
        p = (float(p[0]), float(p[1]))
        if not dedup or p != dedup[-1]:
            dedup.append(p)
    if len(dedup) >= 2 and dedup[0] == dedup[-1]:
        dedup.pop()
    return dedup


def contour_to_ring(contour):
    pts = contour.reshape(-1, 2)
    return remove_consecutive_duplicates(pts)


def simplify_ring_vertex_guided(ring_xy, pred_xy, dist_thresh):
    ring_xy = remove_consecutive_duplicates(ring_xy)
    if len(ring_xy) < 3:
        return []

    # Select original contour points by index so snapping never quantizes coordinates.
    distances, indices = cKDTree(ring_xy).query(pred_xy, k=1)
    keep = set(indices[distances <= dist_thresh])
    kept = [point for i, point in enumerate(ring_xy) if i in keep]
    if len(kept) < 3:
        return []

    flat = [v for x, y in kept for v in (x, y)]
    flat = simplify_polyline_by_angle(
        flat_coords=flat,
        angle_thresh_deg=0.1,
        closed=True,
        protected=None,
        max_passes=5,
    )
    return remove_consecutive_duplicates(np.asarray(flat).reshape(-1, 2))


def find_label_contours(label_mask):
    contours, hierarchy = cv2.findContours(
        label_mask.astype(np.uint8),
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_NONE,
    )
    if hierarchy is None:
        return []

    hierarchy = hierarchy[0]
    regions = []
    for idx, h in enumerate(hierarchy):
        parent = int(h[3])
        if parent != -1:
            continue
        holes = [
            contours[j]
            for j, hj in enumerate(hierarchy)
            if int(hj[3]) == idx
        ]
        regions.append((contours[idx], holes))
    return regions


def contour_region_mask(shape, exterior_ring, hole_rings):
    region = np.zeros(shape, dtype=np.uint8)
    ext = np.asarray(exterior_ring, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(region, [ext], color=1)
    for hole in hole_rings:
        hole_pts = np.asarray(hole, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(region, [hole_pts], color=0)
    return region.astype(bool)


def parcel_support_ratio(region_mask, parcel_mask01):
    if not np.any(region_mask):
        return 0.0
    return float(parcel_mask01[region_mask].mean())


def polygon_instances_from_contours(exterior, holes, pred_xy, dist_thresh,
                                   min_area):
    ext_vec = simplify_ring_vertex_guided(
        exterior,
        pred_xy=pred_xy,
        dist_thresh=dist_thresh,
    )
    if len(ext_vec) < 3:
        return []

    holes_vec = []
    for hole in holes:
        hv = simplify_ring_vertex_guided(
            hole,
            pred_xy=pred_xy,
            dist_thresh=dist_thresh,
        )
        if len(hv) >= 3:
            holes_vec.append(hv)

    poly = Polygon(ext_vec, holes=holes_vec if holes_vec else None)
    if not poly.is_valid:
        poly = poly.buffer(0)
    # A repaired contour may split into disjoint exteriors, each with its own holes.
    parts = poly.geoms if poly.geom_type == "MultiPolygon" else (poly,)
    return [float_face_geometry(part) for part in parts
            if not part.is_empty and part.area > min_area]


def draw_instances_vis(shape, instances):
    h, w = shape
    canvas = make_canvas(h, w, scale=1)
    for inst in instances:
        rings = inst["segmentation"]
        if not rings:
            continue
        ext = np.asarray(rings[0], dtype=np.float32).reshape(-1, 2).round().astype(np.int32)
        if len(ext) >= 3:
            cv2.polylines(canvas, [ext.reshape(-1, 1, 2)], True, (0, 0, 255), 1, lineType=cv2.LINE_AA)
        for hole in rings[1:]:
            pts = np.asarray(hole, dtype=np.float32).reshape(-1, 2).round().astype(np.int32)
            if len(pts) >= 3:
                cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], True, (255, 0, 0), 1, lineType=cv2.LINE_AA)
    return canvas


def process_one(label_map_path, vertex_json_path, parcel_mask_path, args, vis_subdir=None):
    label_map = np.load(label_map_path).astype(np.int32)
    h, w = label_map.shape
    pred_xy = load_pred_vertices(vertex_json_path)
    parcel_mask01 = load_parcel_mask(parcel_mask_path)

    t0 = time.perf_counter()
    instances = []
    num_regions = 0
    num_kept_regions = 0
    num_contours = 0

    for label in np.unique(label_map):
        label_mask = label_map == int(label)
        contour_groups = find_label_contours(label_mask)
        for contour, hole_contours in contour_groups:
            exterior = contour_to_ring(contour)
            holes = [contour_to_ring(hole) for hole in hole_contours]
            holes = [h for h in holes if len(h) >= 3]
            if len(exterior) < 3:
                continue

            num_regions += 1
            region_mask = contour_region_mask((h, w), exterior, holes)
            if parcel_support_ratio(region_mask, parcel_mask01) < args.support_thresh:
                continue

            num_kept_regions += 1
            parts = polygon_instances_from_contours(
                exterior,
                holes,
                pred_xy=pred_xy,
                dist_thresh=args.dist_thresh,
                min_area=args.min_area,
            )
            if not parts:
                continue
            instances.extend(parts)
            num_contours += 1

    elapsed = time.perf_counter() - t0
    print(
        f"Region-first independent contours time: {elapsed:.3f}s | "
        f"labels={len(np.unique(label_map))} | regions={num_regions} | "
        f"parcel_regions={num_kept_regions} | instances={len(instances)}"
    )

    if vis_subdir is not None:
        os.makedirs(vis_subdir, exist_ok=True)
        vis = draw_instances_vis((h, w), instances)
        vis = draw_circle_points_on_canvas(vis, pred_xy, color=(0, 255, 0), radius=3)
        cv2.imwrite(os.path.join(vis_subdir, "independent_contour_polygons.png"), vis)

    stats = {
        "labels": int(len(np.unique(label_map))),
        "regions": int(num_regions),
        "parcel_regions": int(num_kept_regions),
        "instances": int(len(instances)),
        "contours": int(num_contours),
        "pred_vertices": int(len(pred_xy)),
    }
    return instances, stats


def main():
    args = parse_args()
    file_to_id, stem_to_id = load_image_id_map(args.coco_gt_json)
    if args.vis_dir is not None:
        os.makedirs(args.vis_dir, exist_ok=True)
    if args.out_coco_json_folder is not None:
        os.makedirs(args.out_coco_json_folder, exist_ok=True)

    filenames = sorted([f for f in os.listdir(args.label_map_folder) if f.endswith(args.ext)])
    if args.debug_file is not None:
        filenames = [f for f in filenames if f == args.debug_file]
    if len(filenames) == 0:
        raise ValueError(f"No files found in {args.label_map_folder}")
    fallback_id_map = build_fallback_image_id_map(filenames)

    coco_predictions = []
    for fn in tqdm(filenames, desc="Region-first independent contour polygonizing"):
        label_map_path = os.path.join(args.label_map_folder, fn)
        stem = os.path.splitext(fn)[0]
        vertex_json_path = os.path.join(args.vertex_json_folder, stem + ".json")

        if not os.path.exists(vertex_json_path):
            print(f"[SKIP] missing vertex json: {vertex_json_path}")
            continue
        try:
            parcel_mask_path = resolve_parcel_mask_path(args.parcel_mask_folder, stem)
        except FileNotFoundError as e:
            print(f"[SKIP] {e}")
            continue

        fallback_image_id = None
        if args.allow_fallback_image_id or args.coco_gt_json is None:
            fallback_image_id = fallback_id_map[fn]
        image_id = resolve_image_id(
            fn,
            file_to_id,
            stem_to_id,
            fallback_image_id=fallback_image_id,
        )

        vis_subdir = os.path.join(args.vis_dir, stem) if args.vis_dir is not None else None
        instances, stats = process_one(
            label_map_path=label_map_path,
            vertex_json_path=vertex_json_path,
            parcel_mask_path=parcel_mask_path,
            args=args,
            vis_subdir=vis_subdir,
        )

        image_predictions = []
        for inst in instances:
            pred = {
                "image_id": image_id,
                "category_id": args.category_id,
                "segmentation": inst["segmentation"],
                "score": float(args.score),
                "area": float(inst["area"]),
                "bbox": [float(v) for v in inst["bbox"]],
                "source_file_name": fn,
                "source_stem": stem,
            }
            coco_predictions.append(pred)
            image_predictions.append(pred)

        if args.out_coco_json_folder is not None:
            image_out_path = os.path.join(args.out_coco_json_folder, stem + ".json")
            with open(image_out_path, "w", encoding="utf-8") as f:
                json.dump(image_predictions, f, ensure_ascii=False)

        print(
            f"[OK] {fn} | labels={stats['labels']} | regions={stats['regions']} | "
            f"parcel_regions={stats['parcel_regions']} | instances={stats['instances']} | "
            f"pred_vertices={stats['pred_vertices']}"
        )

    out_dir = os.path.dirname(args.out_coco_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_coco_json, "w", encoding="utf-8") as f:
        json.dump(coco_predictions, f, ensure_ascii=False)

    print(f"Done. COCO predictions saved to: {args.out_coco_json}")


if __name__ == "__main__":
    main()
