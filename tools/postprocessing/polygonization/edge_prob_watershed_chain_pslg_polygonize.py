#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run watershed partitioning and chain-simplified PSLG polygonization.

Simplify PSLG chains before extracting faces. By default, snap vertices to the
whole graph and suppress matches near structural anchors. Use --disable_dense_ring_fallback to discard closed chains with fewer than three guides.

Inputs:
- edge probability maps or reconstructed edge masks
- predicted vertex JSON files
- predicted parcel masks

Outputs:
- COCO-style polygon prediction JSON
- optional dense and simplified shared graphs as JSON segment lists
- optional watershed and polygonization visualizations

Example:
    PYTHONPATH=./tools/postprocessing python tools/postprocessing/polygonization/edge_prob_watershed_chain_pslg_polygonize.py \
        --input_dir /path/to/edge_prob_maps \
        --vertex_json_folder /path/to/vertex_json \
        --parcel_mask_folder /path/to/parcel_masks \
        --disable_dense_ring_fallback --export_float --out_coco_json /path/to/pred.json
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from itertools import chain

import cv2
import numpy as np
from shapely.geometry import Polygon
from tqdm import tqdm

from parcel_graph import (
    build_fallback_image_id_map,
    face_support_ratio,
    filter_snapped_points,
    flatten_ring,
    load_image_id_map,
    load_parcel_mask,
    resolve_image_id,
    resolve_parcel_mask_path,
    float_face_geometry,
)
from polygonize_utils import (
    bbox_from_xy,
    build_global_segments,
    collect_boundary_vertices,
    compute_vertex_degrees,
    load_pred_vertices,
    make_canvas,
    polygon_from_face,
    polygonize_from_segments,
    snap_points_to_boundary,
    structural_corners_from_degrees,
    break_segments_into_polylines,
    draw_points,
    draw_segments,
    simplify_polyline_by_angle,
)


def add_chain_options(parser):
    parser.add_argument("--snap_mode", choices=("global", "per_chain"), default="global",
                        help="Find the nearest node on the whole graph or independently on each chain.")
    parser.add_argument("--disable_anchor_suppression", action="store_true",
                        help="Keep all snapped points, including matches at structural anchors.")
    parser.add_argument("--angle_thresh_deg", type=float, default=0.1,
                        help="Near-collinear angle threshold for chain simplification.")
    export = parser.add_mutually_exclusive_group()
    export.add_argument("--export_float", action="store_true", default=True,
                        help="Preserve floating-point face geometry (default).")
    export.add_argument("--export_int", dest="export_float", action="store_false",
                        help="Round exported geometry to integer pixel coordinates.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run watershed partitioning with chain-simplified PSLG polygonization."
    )
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Folder containing edge probability maps.")
    parser.add_argument("--vertex_json_folder", type=str, required=True,
                        help="Folder of predicted vertices JSONs matched by basename.")
    parser.add_argument("--parcel_mask_folder", type=str, required=True,
                        help="Folder of predicted parcel masks matched by basename.")
    parser.add_argument("--coco_gt_json", type=str, default=None,
                        help="Optional COCO GT json used to map file_name or stem to image_id.")
    parser.add_argument("--out_coco_json", type=str, required=True,
                        help="Output COCO prediction json path.")
    parser.add_argument("--out_coco_json_folder", type=str, default=None,
                        help="Optional folder to save one prediction json per image.")
    parser.add_argument("--out_dense_graph_dir",
                        help="Save the region partition graph as <tile>.json, including the frame.")
    parser.add_argument("--out_simplified_graph_dir",
                        help="Save chain-simplified segments as <tile>.json before noding and face extraction.")
    parser.add_argument("--out_vis_dir", type=str, default=None,
                        help="Optional folder to save colorized watershed labels.")
    parser.add_argument("--out_seed_mask_vis_dir", type=str, default=None,
                        help="Optional folder to save binary seed-mask visualizations.")
    parser.add_argument("--out_seed_mask_raw_vis_dir", type=str, default=None,
                        help="Optional folder to save raw seed-mask visualizations.")
    parser.add_argument("--out_markers_vis_dir", type=str, default=None,
                        help="Optional folder to save watershed marker visualizations.")
    parser.add_argument("--out_smooth_vis_dir", type=str, default=None,
                        help="Optional folder to save smoothed edge-map visualizations.")
    parser.add_argument("--vis_dir", type=str, default=None,
                        help="Optional root directory for polygonization visualizations.")
    parser.add_argument("--gaussian_sigma", type=float, default=1.0,
                        help="Gaussian smoothing sigma applied before watershed.")
    parser.add_argument("--seed_threshold", type=float, default=0.25,
                        help="Threshold on edge probability for seed extraction.")
    parser.add_argument("--min_seed_area", type=int, default=16,
                        help="Minimum seed area kept before watershed.")
    parser.add_argument("--background_seed_min_area", type=int, default=16,
                        help="Minimum background-supported seed area.")
    parser.add_argument("--seed_parcel_threshold", type=float, default=0.5,
                        help="Parcel-support threshold for seed filtering.")
    parser.add_argument("--add_patch_boundary", action="store_true",
                        help="Boost a thin patch-boundary band before watershed.")
    parser.add_argument("--patch_boundary_width", type=int, default=2,
                        help="Boundary-band width used with --add_patch_boundary.")
    parser.add_argument("--patch_boundary_value", type=float, default=1.0,
                        help="Boundary-band edge value used with --add_patch_boundary.")
    parser.add_argument("--ext", type=str, default=".npy",
                        help="Logical label-map extension used for image_id lookup.")
    parser.add_argument("--dist_thresh", type=float, default=5.0,
                        help="Snap radius for predicted vertices to the boundary graph.")
    parser.add_argument("--corner_eps", type=float, default=2.0,
                        help="Radius for suppressing snapped points near structural anchors.")
    add_chain_options(parser)
    parser.add_argument("--disable_dense_ring_fallback", action="store_true",
                        help="Drop closed chains with fewer than three guided points.")
    parser.add_argument("--workers", type=int, default=1,
                        help="CPU workers for chain simplification and face filtering (default: 1).")
    parser.add_argument("--category_id", type=int, default=100,
                        help="COCO category_id for all predictions.")
    parser.add_argument("--score", type=float, default=1.0,
                        help="Score assigned to each prediction.")
    parser.add_argument("--seed", type=int, default=123,
                        help="Random seed used for visualization colors.")
    parser.add_argument("--debug_file", type=str, default=None,
                        help="Optional single file name to process.")
    parser.add_argument("--allow_fallback_image_id", action="store_true",
                        help="Allow deterministic fallback image_id assignment.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def norm_edge(a, b):
    return (a, b) if a <= b else (b, a)


def dedupe_points(points, closed):
    out = []
    for x, y in points:
        p = (int(x), int(y))
        if not out or p != out[-1]:
            out.append(p)
    if closed and len(out) >= 2 and out[0] == out[-1]:
        out.pop()
    return out


def snap_vertices(pred_xy, boundary_xy, dist_thresh, struct_corners, corner_eps):
    _, snapped = snap_points_to_boundary(pred_xy, boundary_xy, dist_thresh=dist_thresh)
    if corner_eps is None:
        return snapped
    return filter_snapped_points(snapped, struct_corners, corner_eps)


def simplify_chain(chain_pts, closed, keep_set, struct_corners, angle_thresh_deg,
                   allow_dense_fallback):
    if closed:
        kept = [p for p in chain_pts if p in keep_set]
        if len(kept) < 3:
            if not allow_dense_fallback or len(chain_pts) < 3:
                return []
            kept = chain_pts
    else:
        interior = [p for p in chain_pts[1:-1] if p in keep_set]
        kept = [chain_pts[0], *interior, chain_pts[-1]]

    flat = [v for x, y in kept for v in (int(x), int(y))]
    flat = simplify_polyline_by_angle(
        flat_coords=flat,
        angle_thresh_deg=angle_thresh_deg,
        closed=closed,
        protected=struct_corners,
        max_passes=5,
    )

    simplified = np.asarray(flat, dtype=np.int32).reshape(-1, 2)
    simplified = dedupe_points(simplified.tolist(), closed=closed)
    if len(simplified) < (3 if closed else 2):
        return []
    return simplified


def segments_from_chain(points, closed):
    segs = []
    for a, b in zip(points[:-1], points[1:]):
        if a != b:
            segs.append((a, b))
    if closed and len(points) >= 3 and points[-1] != points[0]:
        segs.append((points[-1], points[0]))
    return segs


def simplify_graph_chain(chain, global_keep, pred_xy, struct_corners, dist_thresh,
                         corner_eps, angle_thresh_deg, allow_dense_fallback):
    closed = chain[0] == chain[-1]
    points = dedupe_points(chain, closed=closed)
    if global_keep is None:
        # Count only this chain's matches for the original closed-loop fallback.
        snapped = snap_vertices(pred_xy, np.asarray(points, dtype=np.int32),
                                dist_thresh, struct_corners, corner_eps)
        keep_set = snapped
    else:
        snapped = ()
        keep_set = global_keep
    simplified = simplify_chain(
        points, closed, keep_set, struct_corners, angle_thresh_deg, allow_dense_fallback,
    )
    return segments_from_chain(simplified, closed=closed), snapped


def simplify_chain_batch(chains, simplify):
    return list(map(simplify, chains))


def build_simplified_segments(segments, struct_corners, pred_xy, image_shape, snap_mode,
                              dist_thresh, corner_eps, angle_thresh_deg, allow_dense_fallback,
                              workers=1):
    chains = break_segments_into_polylines(segments, struct_corners)
    snapped_set = set()
    global_keep = None
    if snap_mode == "global":
        boundary_xy, _ = collect_boundary_vertices(segments, *image_shape, include_frame=True)
        snapped_set = snap_vertices(pred_xy, boundary_xy, dist_thresh, struct_corners, corner_eps)
        global_keep = struct_corners | snapped_set
    elif snap_mode != "per_chain":
        raise ValueError(f"Unknown snap mode: {snap_mode}")

    edge_keys = set()
    simplified_segments = []
    simplify = partial(
        simplify_graph_chain, global_keep=global_keep,
        pred_xy=pred_xy if global_keep is None else None, struct_corners=struct_corners,
        dist_thresh=dist_thresh, corner_eps=corner_eps, angle_thresh_deg=angle_thresh_deg,
        allow_dense_fallback=allow_dense_fallback,
    )
    workers = min(workers, len(chains))
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with executor as pool:
        if pool is None:
            results = map(simplify, chains)
        else:
            # Batch chains so that snapping data is serialized once per batch.
            batch_size = max(1, (len(chains) + 4 * workers - 1) // (4 * workers))
            batches = (chains[i:i + batch_size] for i in range(0, len(chains), batch_size))
            simplify_batch = partial(simplify_chain_batch, simplify=simplify)
            results = chain.from_iterable(pool.map(simplify_batch, batches))
        for chain_edges, chain_snapped in results:
            snapped_set.update(chain_snapped)
            for a, b in chain_edges:
                key = norm_edge(a, b)
                if key in edge_keys:
                    continue
                edge_keys.add(key)
                simplified_segments.append((a, b))

    return simplified_segments, len(chains), snapped_set


def save_chain_visualizations(vis_subdir, H, W, overdense_segments, simplified_segments,
                              struct_corners, snapped_set):
    os.makedirs(vis_subdir, exist_ok=True)

    base = make_canvas(H, W, scale=1)
    draw_segments(base, overdense_segments, color=(0, 0, 0), thickness=2, scale=1)
    draw_points(base, struct_corners, color=(0, 0, 255), radius=5, scale=1)
    draw_points(base, snapped_set, color=(0, 255, 0), radius=5, scale=1)
    cv2.imwrite(os.path.join(vis_subdir, "step1_overdense_struct_and_snapped.png"), base)

    simp = make_canvas(H, W, scale=1)
    draw_segments(simp, simplified_segments, color=(0, 0, 0), thickness=2, scale=1)
    draw_points(simp, struct_corners, color=(0, 0, 255), radius=5, scale=1)
    draw_points(simp, snapped_set, color=(0, 255, 0), radius=5, scale=1)
    cv2.imwrite(os.path.join(vis_subdir, "step2_simplified_pslg.png"), simp)


def export_face(face, parcel_mask01, num_snapped, num_anchors, export_float=True):
    if face_support_ratio(face, parcel_mask01) < 0.5:
        return None

    if export_float:
        return {**float_face_geometry(face), "snapped_vertices": num_snapped, "anchors": num_anchors}

    ring_dict = polygon_from_face(face)
    if ring_dict is None:
        return None

    ext_vec = [(int(x), int(y)) for x, y in ring_dict["exterior"]]
    if len(ext_vec) < 3:
        return None
    holes_vec = [[(int(x), int(y)) for x, y in hole]
                 for hole in ring_dict["interiors"] if len(hole) >= 3]

    poly = Polygon(ext_vec, holes=holes_vec if holes_vec else None)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0:
        return None
    return {
        "segmentation": [flatten_ring(ext_vec)] + [flatten_ring(h) for h in holes_vec],
        "bbox": bbox_from_xy(ext_vec),
        "area": max(float(poly.area), 0.0),
        "snapped_vertices": num_snapped,
        "anchors": num_anchors,
    }


def process_one_label_map(label_map, vertex_json_path, parcel_mask_path,
                          dist_thresh, angle_thresh_deg, vis_subdir=None, *,
                          corner_eps=2.0, allow_dense_fallback=True, snap_mode="global",
                          workers=1, dense_graph_path=None, simplified_graph_path=None, export_float=True):
    print("[Polygonize] Loading tile-level vertices and parcel mask...")
    L = label_map.astype(np.int32)
    H, W = L.shape

    t0 = time.perf_counter()
    pred_xy = load_pred_vertices(vertex_json_path)
    parcel_mask01 = load_parcel_mask(parcel_mask_path)
    print(
        f"[Polygonize] Loaded inputs | shape=({H}, {W}) | "
        f"pred_vertices={len(pred_xy)} | load_time={time.perf_counter() - t0:.3f}s"
    )

    t0 = time.perf_counter()
    overdense_segments = build_global_segments(L, include_frame=True)
    if dense_graph_path is not None:
        save_graph(dense_graph_path, overdense_segments)
    print(
        f"[Polygonize] Step 1 build overdense PSLG | "
        f"segments={len(overdense_segments)} | time={time.perf_counter() - t0:.3f}s"
    )

    t0 = time.perf_counter()
    deg = compute_vertex_degrees(overdense_segments)
    struct_corners = structural_corners_from_degrees(deg)
    struct_corners = set(struct_corners) | {(0, 0), (W, 0), (W, H), (0, H)}
    print(
        f"[Polygonize] Step 2 structural anchors | "
        f"anchors={len(struct_corners)} | time={time.perf_counter() - t0:.3f}s"
    )

    t0 = time.perf_counter()
    simplified_segments, chain_count, snapped_set = build_simplified_segments(
        segments=overdense_segments,
        struct_corners=struct_corners,
        pred_xy=pred_xy,
        image_shape=(H, W),
        snap_mode=snap_mode,
        dist_thresh=dist_thresh,
        corner_eps=corner_eps,
        angle_thresh_deg=angle_thresh_deg,
        allow_dense_fallback=allow_dense_fallback,
        workers=workers,
    )
    if simplified_graph_path is not None:
        save_graph(simplified_graph_path, simplified_segments)
    print(
        f"[Polygonize] Step 3 chain simplification | chains={chain_count} | "
        f"simplified_segments={len(simplified_segments)} | snapped={len(snapped_set)} | "
        f"time={time.perf_counter() - t0:.3f}s"
    )

    if vis_subdir is not None:
        print("[Polygonize] Saving chain-PSLG visualizations...")
        save_chain_visualizations(
            vis_subdir=vis_subdir,
            H=H,
            W=W,
            overdense_segments=overdense_segments,
            simplified_segments=simplified_segments,
            struct_corners=struct_corners,
            snapped_set=snapped_set,
        )

    t0 = time.perf_counter()
    faces = polygonize_from_segments(simplified_segments)
    print(
        f"[Polygonize] Step 4 polygonize simplified PSLG | "
        f"faces={len(faces)} | time={time.perf_counter() - t0:.3f}s"
    )

    instances = []
    print("[Polygonize] Step 5 filtering candidate faces ...")
    make_instance = partial(
        export_face, parcel_mask01=parcel_mask01,
        num_snapped=len(snapped_set), num_anchors=len(struct_corners), export_float=export_float,
    )
    face_workers = min(workers, len(faces))
    # Share the tile mask across the face workers.
    executor = ThreadPoolExecutor(max_workers=face_workers) if face_workers > 1 else nullcontext()
    with executor as pool:
        results = pool.map(make_instance, faces) if pool else map(make_instance, faces)
        for instance in tqdm(results, total=len(faces), desc="Step 5 filtering faces", leave=False):
            if instance is not None:
                instances.append(instance)

    stats = {
        "segments": len(overdense_segments),
        "chains": chain_count,
        "simplified_segments": len(simplified_segments),
        "anchors": len(struct_corners),
        "snapped_vertices": len(snapped_set),
        "faces": len(faces),
        "instances": len(instances),
    }
    return instances, stats


def save_graph(path, segments):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(segments, file, separators=(",", ":"))
        file.write("\n")


def main():
    from edge_prob_watershed_region_label import (
        build_full_coverage_labels, colorize_labels, load_prob_map, visualize_prob_map, visualize_seed_mask,
    )

    args = parse_args()

    print("[Main] Loading COCO image-id map...")
    file_to_id, stem_to_id = load_image_id_map(args.coco_gt_json)

    for out_dir in (
        args.out_vis_dir,
        args.out_seed_mask_vis_dir,
        args.out_seed_mask_raw_vis_dir,
        args.out_markers_vis_dir,
        args.out_smooth_vis_dir,
        args.vis_dir,
        args.out_coco_json_folder,
        args.out_dense_graph_dir,
        args.out_simplified_graph_dir,
    ):
        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)

    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}
    filenames = sorted(
        f for f in os.listdir(args.input_dir)
        if os.path.splitext(f)[1].lower() in valid_exts
    )
    if args.debug_file is not None:
        filenames = [f for f in filenames if f == args.debug_file]
    if len(filenames) == 0:
        raise ValueError(f"No supported files found in {args.input_dir}")

    logical_filenames = [os.path.splitext(f)[0] + args.ext for f in filenames]
    fallback_id_map = build_fallback_image_id_map(logical_filenames)

    coco_predictions = []
    for fname in tqdm(filenames, desc="Watershed + chain polygonize"):
        print(f"\n[Main] ===== Processing {fname} =====")
        in_path = os.path.join(args.input_dir, fname)

        t0 = time.perf_counter()
        prob = load_prob_map(in_path)
        print(
            f"[Main] Edge map loaded | shape={prob.shape} | "
            f"min={float(prob.min()):.4f} | max={float(prob.max()):.4f} | "
            f"time={time.perf_counter() - t0:.3f}s"
        )

        stem = os.path.splitext(fname)[0]
        logical_name = stem + args.ext
        vertex_json_path = os.path.join(args.vertex_json_folder, stem + ".json")
        if not os.path.exists(vertex_json_path):
            print(f"[SKIP] missing vertex json: {vertex_json_path}")
            continue

        try:
            parcel_mask_path = resolve_parcel_mask_path(args.parcel_mask_folder, stem)
        except FileNotFoundError as e:
            print(f"[SKIP] {e}")
            continue
        parcel_mask01 = load_parcel_mask(parcel_mask_path)

        print("[Main] Running build_full_coverage_labels ...")
        t0 = time.perf_counter()
        labels, edge_prob_smooth, seed_mask_raw, seed_mask, markers = build_full_coverage_labels(
            edge_prob=prob,
            seed_threshold=args.seed_threshold,
            min_seed_area=args.min_seed_area,
            gaussian_sigma=args.gaussian_sigma,
            add_patch_boundary=args.add_patch_boundary,
            patch_boundary_width=args.patch_boundary_width,
            patch_boundary_value=args.patch_boundary_value,
            parcel_mask=parcel_mask01,
            background_seed_min_area=args.background_seed_min_area,
            seed_parcel_threshold=args.seed_parcel_threshold,
        )
        print(
            f"[Main] build_full_coverage_labels done | "
            f"regions={len(np.unique(labels))} | markers={len(np.unique(markers))} | "
            f"time={time.perf_counter() - t0:.3f}s"
        )

        if args.out_vis_dir is not None:
            cv2.imwrite(os.path.join(args.out_vis_dir, stem + ".png"),
                        colorize_labels(labels, seed=args.seed))
        if args.out_seed_mask_vis_dir is not None:
            cv2.imwrite(os.path.join(args.out_seed_mask_vis_dir, stem + ".png"),
                        visualize_seed_mask(seed_mask))
        if args.out_seed_mask_raw_vis_dir is not None:
            cv2.imwrite(os.path.join(args.out_seed_mask_raw_vis_dir, stem + ".png"),
                        visualize_seed_mask(seed_mask_raw))
        if args.out_markers_vis_dir is not None:
            cv2.imwrite(os.path.join(args.out_markers_vis_dir, stem + ".png"),
                        colorize_labels(markers, seed=args.seed))
        if args.out_smooth_vis_dir is not None:
            cv2.imwrite(os.path.join(args.out_smooth_vis_dir, stem + ".png"),
                        visualize_prob_map(edge_prob_smooth))

        fallback_image_id = None
        if args.allow_fallback_image_id or args.coco_gt_json is None:
            fallback_image_id = fallback_id_map[logical_name]
        image_id = resolve_image_id(
            logical_name,
            file_to_id,
            stem_to_id,
            fallback_image_id=fallback_image_id,
        )

        t0 = time.perf_counter()
        vis_subdir = os.path.join(args.vis_dir, stem) if args.vis_dir is not None else None
        graph_name = stem + ".json"
        dense_path = os.path.join(args.out_dense_graph_dir, graph_name) if args.out_dense_graph_dir else None
        simplified_path = os.path.join(args.out_simplified_graph_dir, graph_name) if args.out_simplified_graph_dir else None
        graph_paths = [os.path.realpath(p) for p in (dense_path, simplified_path) if p]
        reserved = {os.path.realpath(p) for p in (vertex_json_path, args.coco_gt_json, args.out_coco_json) if p}
        if args.out_coco_json_folder:
            reserved.add(os.path.realpath(os.path.join(args.out_coco_json_folder, graph_name)))
        if len(set(graph_paths)) != len(graph_paths) or reserved.intersection(graph_paths):
            raise ValueError(f"Use separate directories for graph exports, inputs and predictions: {graph_name}")
        instances, stats = process_one_label_map(
            label_map=labels,
            vertex_json_path=vertex_json_path,
            parcel_mask_path=parcel_mask_path,
            dist_thresh=args.dist_thresh,
            angle_thresh_deg=args.angle_thresh_deg,
            vis_subdir=vis_subdir,
            snap_mode=args.snap_mode,
            corner_eps=None if args.disable_anchor_suppression else args.corner_eps,
            allow_dense_fallback=not args.disable_dense_ring_fallback,
            workers=args.workers,
            dense_graph_path=dense_path,
            simplified_graph_path=simplified_path,
            export_float=args.export_float,
        )
        print(f"[Main] Chain polygonization done | time={time.perf_counter() - t0:.3f}s")

        image_predictions = []
        for inst in instances:
            pred = {
                "image_id": image_id,
                "category_id": args.category_id,
                "segmentation": inst["segmentation"],
                "score": float(args.score),
                "area": float(inst["area"]),
                "bbox": [float(v) for v in inst["bbox"]],
                "source_file_name": logical_name,
                "source_stem": stem,
            }
            coco_predictions.append(pred)
            image_predictions.append(pred)

        if args.out_coco_json_folder is not None:
            image_out_path = os.path.join(args.out_coco_json_folder, stem + ".json")
            with open(image_out_path, "w", encoding="utf-8") as f:
                json.dump(image_predictions, f, ensure_ascii=False)
            print(f"[Main] Saved per-image json: {image_out_path}")

        print(
            f"[OK] {fname} | regions={len(np.unique(labels))} | "
            f"segments={stats['segments']} | chains={stats['chains']} | "
            f"simplified_segments={stats['simplified_segments']} | "
            f"anchors={stats['anchors']} | snappedV={stats['snapped_vertices']} | "
            f"faces={stats['faces']} | instances={stats['instances']}"
        )

    out_dir = os.path.dirname(args.out_coco_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_coco_json, "w", encoding="utf-8") as f:
        json.dump(coco_predictions, f, ensure_ascii=False)

    print(f"Done. COCO predictions saved to: {args.out_coco_json}")


if __name__ == "__main__":
    main()
