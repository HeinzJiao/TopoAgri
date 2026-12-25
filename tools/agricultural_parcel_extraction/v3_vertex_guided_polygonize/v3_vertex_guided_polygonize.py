#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run the v3 vertex-guided polygonization pipeline and export COCO predictions.

The script builds the v3 straight line graph from edge probability maps and
predicted vertices, polygonizes graph faces, filters candidate polygons with a
parcel mask vote, and writes a COCO-style prediction JSON.

Example:
    python tools/agricultural_parcel_extraction/v3_vertex_guided_polygonize/v3_vertex_guided_polygonize.py \
        --edge_map_folder /path/to/edge_maps \
        --vertex_json_folder /path/to/vertex_json \
        --parcel_mask_folder /path/to/parcel_masks \
        --coco_gt_json /path/to/gt.json \
        --out_coco_json /path/to/pred.json
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2
from tqdm import tqdm
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import unary_union, polygonize

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_DIR = os.path.dirname(os.path.dirname(THIS_DIR))
if THIS_DIR not in sys.path:
    sys.path.append(THIS_DIR)
if TOOLS_DIR not in sys.path:
    sys.path.append(TOOLS_DIR)

from build_v3_node_diagnostics import load_edge_map, process_one
from polygonize_utils import load_pred_vertices


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run v3 vertex-guided polygonization and export COCO predictions."
    )
    """
    I/O and export
    """
    parser.add_argument("--edge_map_folder", type=str, required=True,
                        help="Folder containing edge probability maps (.png/.jpg/.tif/.npy).")
    parser.add_argument("--vertex_json_folder", type=str, required=True,
                        help="Folder containing predicted vertices JSON files matched by basename.")
    parser.add_argument("--parcel_mask_folder", type=str, required=True,
                        help="Folder containing predicted parcel masks matched by basename.")
    parser.add_argument("--coco_gt_json", type=str, required=True,
                        help="COCO GT json used to map image stems to image_id.")
    parser.add_argument("--out_coco_json", type=str, required=True,
                        help="Output COCO prediction json path.")
    parser.add_argument("--vis_dir", type=str, default=None,
                        help="Optional folder for kept polygon visualizations.")
    parser.add_argument("--category_id", type=int, default=100,
                        help="COCO category_id for all predictions.")
    parser.add_argument("--score", type=float, default=1.0,
                        help="Score assigned to each prediction.")

    """
    Step 1-4: edge preprocessing and skeletonization
    """
    parser.add_argument("--gaussian_sigma", type=float, default=1.0,
                        help="Gaussian smoothing sigma used before thresholding.")
    parser.add_argument("--high_threshold", type=float, default=0.5,
                        help="High-confidence threshold applied to the smoothed edge map.")
    parser.add_argument("--add_patch_boundary", action="store_true",
                        help="Inject a high-confidence frame mask along the image boundary before smoothing.")
    parser.add_argument("--patch_boundary_width", type=int, default=2,
                        help="Boundary frame width in pixels used when --add_patch_boundary is enabled.")

    """
    Step 5-10: vertex snapping and node construction
    """
    parser.add_argument("--snap_radius", type=float, default=5.0,
                        help="Maximum snap distance from predicted vertices to the skeleton.")
    parser.add_argument("--suppress_radius", type=float, default=3.0,
                        help="Suppression radius used to remove snapped vertices near breakpoints or junctions.")

    """
    Step 13-14: graph boundary snapping and simplification
    """
    parser.add_argument("--graph_boundary_snap_dist", type=float, default=2.0,
                        help="Snap final graph nodes to the image boundary when their distance is within this threshold.")

    """
    Step 14b: short-spur removal
    """
    parser.add_argument("--remove_short_spurs", action="store_true",
                        help="Remove very short degree-1 spur edges before connectivity repair.")
    parser.add_argument("--spur_length_thresh", type=float, default=3.0,
                        help="Length threshold in pixels for optional short-spur removal.")

    """
    Step 15-16: graph repair and terminal extension
    """
    parser.add_argument("--near_gap_dist", type=float, default=8.0,
                        help="Distance threshold for near-gap repair before terminal-edge extension.")
    parser.add_argument("--terminal_extension_max_dist", type=float, default=64.0,
                        help="Maximum extension distance for each terminal edge.")
    parser.add_argument("--short_edge_thresh", type=float, default=1.0,
                        help="Endpoint snapping threshold used inside terminal-edge extension to remove very short split artifacts.")

    """
    Polygonize and parcel-mask filtering
    """
    parser.add_argument("--parcel_accept_ratio", type=float, default=0.5,
                        help="Minimum parcel-mask support ratio for keeping a candidate polygon.")
    parser.add_argument("--min_polygon_area", type=float, default=4.0,
                        help="Minimum candidate polygon area in pixels.")

    """
    Debug
    """
    parser.add_argument("--debug_file", type=str, default=None,
                        help="Optional single file name or stem to process.")

    return parser.parse_args()


def load_image_id_map(coco_gt_json):
    with open(coco_gt_json, "r", encoding="utf-8") as f:
        coco = json.load(f)
    file_to_id = {}
    stem_to_id = {}
    for img in coco.get("images", []):
        file_name = img["file_name"]
        image_id = int(img["id"])
        file_to_id[file_name] = image_id
        stem_to_id[os.path.splitext(os.path.basename(file_name))[0]] = image_id
    return file_to_id, stem_to_id


def resolve_image_id(file_name, file_to_id, stem_to_id):
    if file_name in file_to_id:
        return file_to_id[file_name]
    stem = os.path.splitext(os.path.basename(file_name))[0]
    if stem in stem_to_id:
        return stem_to_id[stem]
    raise KeyError(f"Cannot find image_id for {file_name} in COCO GT json")


def bbox_from_xy(poly_xy):
    xs = [p[0] for p in poly_xy]
    ys = [p[1] for p in poly_xy]
    x0, y0 = float(min(xs)), float(min(ys))
    x1, y1 = float(max(xs)), float(max(ys))
    return [x0, y0, x1 - x0, y1 - y0]


def flatten_ring(ring_xy):
    flat = []
    for x, y in ring_xy:
        flat.extend([float(x), float(y)])
    return flat


def resolve_matched_path(folder, stem, exts):
    for ext in exts:
        path = os.path.join(folder, stem + ext)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Cannot find paired file for stem '{stem}' in {folder}")


def load_parcel_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to read parcel mask: {path}")
    return mask > 127


def polygonize_graph_edges(straight_edges, min_area):
    lines = []
    for a, b in straight_edges:
        if a == b:
            continue
        lines.append(LineString([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))]))
    if len(lines) == 0:
        return []

    merged = unary_union(MultiLineString(lines))
    candidates = []
    for poly in polygonize(merged):
        if poly.is_empty or float(poly.area) < float(min_area):
            continue
        if not isinstance(poly, Polygon):
            continue
        candidates.append(poly)
    return candidates


def ring_from_coords(coords):
    if len(coords) <= 3:
        return []
    if coords[0] == coords[-1]:
        coords = coords[:-1]
    pts = np.asarray(coords, dtype=np.float32).round().astype(np.int32)
    return [(int(x), int(y)) for x, y in pts]


def instance_from_polygon(poly):
    exterior = ring_from_coords(list(poly.exterior.coords))
    if len(exterior) < 3:
        return None

    segmentation = [flatten_ring(exterior)]
    for interior in poly.interiors:
        hole = ring_from_coords(list(interior.coords))
        if len(hole) >= 3:
            segmentation.append(flatten_ring(hole))

    return {
        "polygon_xy": exterior,
        "segmentation": segmentation,
        "bbox": bbox_from_xy(exterior),
        "area": float(poly.area),
    }


def instance_to_mask(inst, shape_hw):
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    rings = inst["segmentation"]
    if len(rings) == 0:
        return mask.astype(bool)

    outer = np.asarray(rings[0], dtype=np.float32).reshape(-1, 2).astype(np.int32).reshape(-1, 1, 2)
    if len(outer) >= 3:
        cv2.fillPoly(mask, [outer], color=1)

    for hole in rings[1:]:
        pts = np.asarray(hole, dtype=np.float32).reshape(-1, 2).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], color=0)
    return mask.astype(bool)


def filter_instances_by_parcel_mask(instances, parcel_mask01, accept_ratio):
    kept = []
    h, w = parcel_mask01.shape
    for inst in instances:
        region = instance_to_mask(inst, (h, w))
        region_area = int(region.sum())
        if region_area == 0:
            continue
        support_ratio = float(parcel_mask01[region].mean())
        if support_ratio >= float(accept_ratio):
            kept.append(inst)
    return kept


def draw_instances(shape_hw, instances):
    h, w = shape_hw
    vis = np.full((h, w, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(123)
    for inst in instances:
        fill_color = tuple(int(v) for v in rng.integers(80, 230, size=3))
        rings = inst["segmentation"]
        if len(rings) == 0:
            continue

        outer = np.asarray(rings[0], dtype=np.float32).reshape(-1, 2).astype(np.int32).reshape(-1, 1, 2)
        if len(outer) >= 3:
            cv2.fillPoly(vis, [outer], color=fill_color)

        for hole in rings[1:]:
            pts = np.asarray(hole, dtype=np.float32).reshape(-1, 2).astype(np.int32).reshape(-1, 1, 2)
            if len(pts) >= 3:
                cv2.fillPoly(vis, [pts], color=(255, 255, 255))

        for ring in inst["segmentation"]:
            pts = np.asarray(ring, dtype=np.float32).reshape(-1, 2).astype(np.int32).reshape(-1, 1, 2)
            if len(pts) >= 3:
                cv2.polylines(vis, [pts], isClosed=True, color=(0, 0, 0), thickness=1, lineType=cv2.LINE_AA)
    return vis


def process_one_image(edge_path, vertex_path, parcel_mask_path, args):
    edge_map = load_edge_map(edge_path)
    pred_xy = load_pred_vertices(vertex_path)
    graph_result = process_one(edge_map=edge_map, pred_xy=pred_xy, args=args)

    candidate_polys = polygonize_graph_edges(
        straight_edges=graph_result["step17_edges"],
        min_area=args.min_polygon_area,
    )
    instances = []
    for poly in candidate_polys:
        inst = instance_from_polygon(poly)
        if inst is not None:
            instances.append(inst)

    parcel_mask01 = load_parcel_mask(parcel_mask_path)
    kept_instances = filter_instances_by_parcel_mask(
        instances=instances,
        parcel_mask01=parcel_mask01,
        accept_ratio=args.parcel_accept_ratio,
    )
    return kept_instances, graph_result, len(candidate_polys)


def main():
    args = parse_args()
    file_to_id, stem_to_id = load_image_id_map(args.coco_gt_json)

    edge_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}
    edge_files = sorted([
        f for f in os.listdir(args.edge_map_folder)
        if os.path.splitext(f)[1].lower() in edge_exts
    ])
    if args.debug_file is not None:
        debug_stem = os.path.splitext(args.debug_file)[0]
        edge_files = [f for f in edge_files if f == args.debug_file or os.path.splitext(f)[0] == debug_stem]
    if len(edge_files) == 0:
        raise ValueError(f"No supported files found in {args.edge_map_folder}")

    if args.vis_dir is not None:
        os.makedirs(args.vis_dir, exist_ok=True)

    predictions = []
    for edge_file in tqdm(edge_files, desc="V3 polygonize"):
        stem = os.path.splitext(edge_file)[0]
        edge_path = os.path.join(args.edge_map_folder, edge_file)
        vertex_path = resolve_matched_path(args.vertex_json_folder, stem, [".json"])
        parcel_mask_path = resolve_matched_path(
            args.parcel_mask_folder,
            stem,
            [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"],
        )
        if parcel_mask_path.lower().endswith(".npy"):
            raise ValueError("Parcel mask .npy input is not supported yet; please provide image masks.")

        kept_instances, graph_result, num_candidates = process_one_image(
            edge_path=edge_path,
            vertex_path=vertex_path,
            parcel_mask_path=parcel_mask_path,
            args=args,
        )
        image_id = resolve_image_id(edge_file, file_to_id, stem_to_id)

        for inst in kept_instances:
            predictions.append({
                "image_id": image_id,
                "category_id": int(args.category_id),
                "segmentation": inst["segmentation"],
                "bbox": inst["bbox"],
                "area": float(inst["area"]),
                "score": float(args.score),
            })

        if args.vis_dir is not None:
            vis = draw_instances(graph_result["skeleton"].shape, kept_instances)
            cv2.imwrite(os.path.join(args.vis_dir, stem + ".png"), vis)

        print(
            f"[OK] {edge_file} | "
            f"candidates={num_candidates} | "
            f"kept={len(kept_instances)} | "
            f"terminal_nodes={len(graph_result['step17_terminal_nodes_xy'])} | "
            f"self_intersections={len(graph_result['step17_self_intersections_xy'])}"
        )

    out_dir = os.path.dirname(args.out_coco_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_coco_json, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False)

    print(f"Done. COCO predictions saved to: {args.out_coco_json}")


if __name__ == "__main__":
    main()

    """
    python tools/agricultural_parcel_extraction/v3_vertex_guided_polygonize/v3_vertex_guided_polygonize.py \
  --edge_map_folder ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/edge_mask_recon \
  --vertex_json_folder ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/vertices_nms-3_th-0.5_topk-1k \
  --parcel_mask_folder ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/parcel_mask_viz \
  --coco_gt_json ../AI4SmallFarms/annotations/test.json \
  --out_coco_json ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v3_vertex_guided_polygonize/pred.json \
  --vis_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v3_vertex_guided_polygonize/polygon_vis \
  --add_patch_boundary \
  --patch_boundary_width 2 \
  --gaussian_sigma 1.0 \
  --high_threshold 0.5 \
  --snap_radius 5.0 \
  --suppress_radius 3.0 \
  --graph_boundary_snap_dist 2.0 \
  --remove_short_spurs \
  --spur_length_thresh 3.0 \
  --near_gap_dist 8.0 \
  --terminal_extension_max_dist 64.0 \
  --short_edge_thresh 1.0

    
    """
