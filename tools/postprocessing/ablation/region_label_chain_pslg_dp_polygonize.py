#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Polygonize region label maps with pure-DP PSLG simplification.

COCO coordinates, area and bounds use the same float export as CHAIN.
This ablation uses the same watershed labels as the patch pipeline.
The inputs and COCO export logic stay aligned with the vertex-guided script,
but predicted vertices are not used. Instead, the overdense PSLG is simplified
directly:

1. Build the dense PSLG from region-label transitions.
2. Split the graph into maximal chains whose endpoints are structural nodes
   (degree != 2, plus image-frame corners).
3. Simplify each open chain with Douglas-Peucker while preserving endpoints.
4. Simplify all-degree-2 closed cycles with closed Douglas-Peucker.
5. Polygonize the simplified PSLG and export parcel faces as COCO polygons.
"""

import argparse
import sys
from pathlib import Path
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm

post = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(post), str(post / "polygonization")]
from parcel_graph import (
    build_fallback_image_id_map,
    face_support_ratio,
    float_face_geometry,
    load_image_id_map,
    load_parcel_mask,
    resolve_image_id,
    resolve_parcel_mask_path,
)
from polygonize_utils import (
    build_global_segments,
    compute_vertex_degrees,
    draw_circle_points_on_canvas,
    draw_segments,
    make_canvas,
    polygonize_from_segments,
    structural_corners_from_degrees,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Polygonize full-coverage region label maps with pure-DP PSLG simplification."
    )
    parser.add_argument("--label_map_folder", type=str, required=True,
                        help="Folder containing full-coverage region label maps (.npy)")
    parser.add_argument("--vertex_json_folder", type=str, default=None,
                        help="Compatibility argument only. Predicted vertices are ignored.")
    parser.add_argument("--parcel_mask_folder", type=str, required=True,
                        help="Folder of predicted parcel masks matched by basename")
    parser.add_argument("--coco_gt_json", type=str, default=None,
                        help="Optional COCO GT json used to map file_name / stem to image_id")
    parser.add_argument("--out_coco_json", type=str, required=True,
                        help="Output COCO prediction json path")
    parser.add_argument("--out_coco_json_folder", type=str, default=None,
                        help="Optional folder to save one COCO prediction json per image/tile")
    parser.add_argument("--vis_dir", type=str, default=None,
                        help="Optional root dir for per-image intermediate visualizations")
    parser.add_argument("--ext", type=str, default=".npy",
                        help="Label map extension (default: .npy)")
    parser.add_argument("--dp_epsilon", type=float, default=2.0,
                        help="Douglas-Peucker epsilon used to simplify PSLG chains")
    parser.add_argument("--category_id", type=int, default=100,
                        help="COCO category_id for all predictions")
    parser.add_argument("--score", type=float, default=1.0,
                        help="Score assigned to each prediction")
    parser.add_argument("--debug_file", type=str, default=None,
                        help="Optional single file name to process")
    parser.add_argument("--allow_fallback_image_id", action="store_true",
                        help="Allow stable fallback image_id assignment when a patch file name cannot be found in the COCO GT json")
    return parser.parse_args()


def edge_key(a, b):
    a = tuple(a)
    b = tuple(b)
    return tuple(sorted((a, b)))


def build_adjacency(segments):
    adjacency = defaultdict(set)
    for a, b in segments:
        a = tuple(a)
        b = tuple(b)
        if a == b:
            continue
        adjacency[a].add(b)
        adjacency[b].add(a)
    return adjacency


def remove_consecutive_duplicates(points):
    dedup = []
    for p in points:
        p = (float(p[0]), float(p[1]))
        if not dedup or p != dedup[-1]:
            dedup.append(p)
    return dedup


def simplify_open_chain_dp(chain, epsilon):
    chain = remove_consecutive_duplicates(chain)
    if len(chain) <= 2 or epsilon <= 0:
        return chain

    cnt = np.asarray(chain, dtype=np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(cnt, epsilon=float(epsilon), closed=False)
    pts = approx.reshape(-1, 2).tolist()
    pts = remove_consecutive_duplicates(pts)

    if not pts:
        return [chain[0], chain[-1]]
    pts[0] = chain[0]
    pts[-1] = chain[-1]
    pts = remove_consecutive_duplicates(pts)
    if len(pts) < 2:
        return [chain[0], chain[-1]]
    return pts


def simplify_closed_cycle_dp(cycle, epsilon):
    cycle = remove_consecutive_duplicates(cycle)
    if len(cycle) >= 2 and cycle[0] == cycle[-1]:
        cycle = cycle[:-1]
    if len(cycle) <= 3 or epsilon <= 0:
        return cycle

    cnt = np.asarray(cycle, dtype=np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(cnt, epsilon=float(epsilon), closed=True)
    pts = approx.reshape(-1, 2).tolist()
    pts = remove_consecutive_duplicates(pts)
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < 3:
        return cycle
    return pts


def trace_open_chains(adjacency, anchor_points, visited_edges):
    chains = []
    for start in sorted(anchor_points):
        for nxt0 in sorted(adjacency.get(start, [])):
            key0 = edge_key(start, nxt0)
            if key0 in visited_edges:
                continue

            chain = [start, nxt0]
            visited_edges.add(key0)
            prev = start
            cur = nxt0

            while cur not in anchor_points:
                candidates = [
                    n for n in sorted(adjacency.get(cur, []))
                    if n != prev and edge_key(cur, n) not in visited_edges
                ]
                if not candidates:
                    break
                nxt = candidates[0]
                visited_edges.add(edge_key(cur, nxt))
                chain.append(nxt)
                prev, cur = cur, nxt

            if len(chain) >= 2:
                chains.append(chain)
    return chains


def trace_remaining_cycles(adjacency, visited_edges):
    cycles = []
    open_leftovers = []
    all_edges = {
        edge_key(a, b)
        for a, nbrs in adjacency.items()
        for b in nbrs
        if a != b
    }

    for key in sorted(all_edges):
        if key in visited_edges:
            continue

        start, first = key
        chain = [start, first]
        visited_edges.add(edge_key(start, first))
        prev = start
        cur = first

        while True:
            if cur == start:
                break
            candidates = [
                n for n in sorted(adjacency.get(cur, []))
                if n != prev and edge_key(cur, n) not in visited_edges
            ]
            if not candidates:
                break
            nxt = candidates[0]
            visited_edges.add(edge_key(cur, nxt))
            chain.append(nxt)
            prev, cur = cur, nxt

        if len(chain) >= 4 and chain[-1] == start:
            cycles.append(chain[:-1])
        elif len(chain) >= 2:
            open_leftovers.append(chain)

    return cycles, open_leftovers


def chains_to_segments(open_chains, closed_cycles, dp_epsilon):
    simplified_segments = []
    simplified_open_chains = []
    simplified_closed_cycles = []

    for chain in open_chains:
        simp = simplify_open_chain_dp(chain, dp_epsilon)
        if len(simp) < 2:
            continue
        simplified_open_chains.append(simp)
        for a, b in zip(simp[:-1], simp[1:]):
            if a != b:
                simplified_segments.append((a, b))

    for cycle in closed_cycles:
        simp = simplify_closed_cycle_dp(cycle, dp_epsilon)
        if len(simp) < 3:
            continue
        simplified_closed_cycles.append(simp)
        for i, a in enumerate(simp):
            b = simp[(i + 1) % len(simp)]
            if a != b:
                simplified_segments.append((a, b))

    dedup = []
    seen = set()
    for a, b in simplified_segments:
        key = edge_key(a, b)
        if key in seen:
            continue
        seen.add(key)
        dedup.append((a, b))

    return dedup, simplified_open_chains, simplified_closed_cycles


def simplify_pslg_with_dp(segments, height, width, dp_epsilon):
    deg = compute_vertex_degrees(segments)
    anchor_points = structural_corners_from_degrees(deg)
    anchor_points = set(anchor_points) | {(0, 0), (width, 0), (width, height), (0, height)}

    adjacency = build_adjacency(segments)
    visited_edges = set()
    open_chains = trace_open_chains(adjacency, anchor_points, visited_edges)
    closed_cycles, open_leftovers = trace_remaining_cycles(adjacency, visited_edges)
    open_chains.extend(open_leftovers)

    simplified_segments, simplified_open_chains, simplified_closed_cycles = chains_to_segments(
        open_chains=open_chains,
        closed_cycles=closed_cycles,
        dp_epsilon=dp_epsilon,
    )

    stats = {
        "anchors": len(anchor_points),
        "open_chains": len(open_chains),
        "closed_cycles": len(closed_cycles),
        "dense_segments": len(segments),
        "simplified_segments": len(simplified_segments),
        "simplified_open_chains": len(simplified_open_chains),
        "simplified_closed_cycles": len(simplified_closed_cycles),
    }
    return simplified_segments, anchor_points, stats


def save_dp_visualizations(vis_subdir, height, width, dense_segments, simplified_segments, anchor_points):
    os.makedirs(vis_subdir, exist_ok=True)

    dense = make_canvas(height, width, scale=1)
    draw_segments(dense, dense_segments, color=(0, 0, 0), thickness=2, scale=1)
    cv2.imwrite(os.path.join(vis_subdir, "step1_overdense_pslg.png"), dense)

    anchors = dense.copy()
    anchors = draw_circle_points_on_canvas(
        anchors,
        anchor_points,
        color=(0, 0, 255),
        radius=5,
    )
    cv2.imwrite(os.path.join(vis_subdir, "step2_struct_corners_overlay.png"), anchors)

    simplified = make_canvas(height, width, scale=1)
    draw_segments(simplified, simplified_segments, color=(0, 0, 0), thickness=2, scale=1)
    cv2.imwrite(os.path.join(vis_subdir, "step3_dp_simplified_pslg.png"), simplified)

    combined = simplified.copy()
    combined = draw_circle_points_on_canvas(
        combined,
        anchor_points,
        color=(0, 0, 255),
        radius=5,
    )
    cv2.imwrite(os.path.join(vis_subdir, "step4_dp_simplified_pslg_anchors.png"), combined)


def polygonize_instances_from_simplified_segments(simplified_segments, parcel_mask01):
    faces = polygonize_from_segments(simplified_segments)
    instances = []

    for face in tqdm(faces, desc="Polygonizing DP-simplified faces", leave=False):
        if face_support_ratio(face, parcel_mask01) < 0.5:
            continue

        if not face.is_empty and face.area > 0:
            instances.append(float_face_geometry(face))

    return instances, len(faces)


def process_one(label_map_path, parcel_mask_path, dp_epsilon, vis_subdir=None):
    L = np.load(label_map_path).astype(np.int32)
    height, width = L.shape
    parcel_mask01 = load_parcel_mask(parcel_mask_path)

    t0 = time.perf_counter()
    dense_segments = build_global_segments(L, include_frame=True)
    build_time = time.perf_counter() - t0
    print(f"Step 1 build_global_segments time: {build_time:.3f}s")

    t0 = time.perf_counter()
    simplified_segments, anchor_points, graph_stats = simplify_pslg_with_dp(
        dense_segments,
        height=height,
        width=width,
        dp_epsilon=dp_epsilon,
    )
    simplify_time = time.perf_counter() - t0
    print(
        "Step 2 DP simplify PSLG time: "
        f"{simplify_time:.3f}s | "
        f"segments {len(dense_segments)} -> {len(simplified_segments)} | "
        f"open_chains={graph_stats['open_chains']} | "
        f"closed_cycles={graph_stats['closed_cycles']}"
    )

    if vis_subdir is not None:
        save_dp_visualizations(
            vis_subdir=vis_subdir,
            height=height,
            width=width,
            dense_segments=dense_segments,
            simplified_segments=simplified_segments,
            anchor_points=anchor_points,
        )

    t0 = time.perf_counter()
    instances, face_count = polygonize_instances_from_simplified_segments(
        simplified_segments,
        parcel_mask01,
    )
    polygonize_time = time.perf_counter() - t0
    print(f"Step 3 polygonize simplified PSLG time: {polygonize_time:.3f}s")

    stats = {
        **graph_stats,
        "faces": face_count,
        "instances": len(instances),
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
    for fn in tqdm(filenames, desc="Pure-DP PSLG polygonizing region labels"):
        label_map_path = os.path.join(args.label_map_folder, fn)
        stem = os.path.splitext(fn)[0]

        try:
            parcel_mask_path = resolve_parcel_mask_path(args.parcel_mask_folder, stem)
        except FileNotFoundError as e:
            print(f"[SKIP] {e}")
            continue

        vis_subdir = os.path.join(args.vis_dir, stem) if args.vis_dir is not None else None

        fallback_image_id = None
        if args.allow_fallback_image_id or args.coco_gt_json is None:
            fallback_image_id = fallback_id_map[fn]
        image_id = resolve_image_id(
            fn,
            file_to_id,
            stem_to_id,
            fallback_image_id=fallback_image_id,
        )

        instances, stats = process_one(
            label_map_path=label_map_path,
            parcel_mask_path=parcel_mask_path,
            dp_epsilon=args.dp_epsilon,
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
            f"[OK] {fn} | dense_segments={stats['dense_segments']} | "
            f"simplified_segments={stats['simplified_segments']} | "
            f"anchors={stats['anchors']} | open_chains={stats['open_chains']} | "
            f"closed_cycles={stats['closed_cycles']} | faces={stats['faces']} | "
            f"instances={stats['instances']}"
        )

    out_dir = os.path.dirname(args.out_coco_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_coco_json, "w", encoding="utf-8") as f:
        json.dump(coco_predictions, f, ensure_ascii=False)

    print(f"Done. COCO predictions saved to: {args.out_coco_json}")


if __name__ == "__main__":
    main()
