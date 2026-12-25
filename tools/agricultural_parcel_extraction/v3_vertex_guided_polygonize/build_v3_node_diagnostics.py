#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build diagnostic visualizations for steps 1-16 of the v3 polygonization pipeline.

This script takes edge probability maps and predicted vertices, then produces:
- the raw edge map
- the edge map after optional patch-boundary injection
- smoothed edge maps
- high-confidence binary masks
- skeleton maps
- breakpoint / junction detection results
- snapped and filtered predicted vertices
- the final node set N = J U B U V_keep
- the straight line graph before and after boundary-node snapping

It is intended to validate the node-building stage, chain extraction, and the
initial straight line graph construction.

Example:
    python tools/agricultural_parcel_extraction/v3_vertex_guided_polygonize/build_v3_node_diagnostics.py \
        --edge_map_folder /path/to/edge_maps \
        --vertex_json_folder /path/to/vertex_json \
        --output_dir /path/to/output_dir
"""

import os
import sys
import argparse
import numpy as np
import cv2
from tqdm import tqdm
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_DIR = os.path.dirname(os.path.dirname(THIS_DIR))
if TOOLS_DIR not in sys.path:
    sys.path.append(TOOLS_DIR)

from polygonize_utils import load_pred_vertices


COLOR_BREAKPOINT = (0, 255, 255)
COLOR_JUNCTION_CANDIDATE = (255, 255, 0)
COLOR_JUNCTION_REP = (0, 0, 255)
COLOR_SNAPPED = (0, 255, 0)
COLOR_KEPT = (255, 0, 255)
COLOR_FINAL = (0, 128, 255)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build step-by-step diagnostics for the v3 node construction pipeline."
    )
    parser.add_argument("--edge_map_folder", type=str, required=True,
                        help="Folder containing edge probability maps (.png/.jpg/.tif/.npy).")
    parser.add_argument("--vertex_json_folder", type=str, required=True,
                        help="Folder containing predicted vertices JSON files matched by basename.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Root folder for diagnostic outputs.")
    parser.add_argument("--gaussian_sigma", type=float, default=1.0,
                        help="Gaussian smoothing sigma used before thresholding.")
    parser.add_argument("--high_threshold", type=float, default=0.5,
                        help="High-confidence threshold applied to the smoothed edge map.")
    parser.add_argument("--add_patch_boundary", action="store_true",
                        help="Inject a high-confidence frame mask along the image boundary before smoothing.")
    parser.add_argument("--patch_boundary_width", type=int, default=2,
                        help="Boundary frame width in pixels used when --add_patch_boundary is enabled.")
    parser.add_argument("--snap_radius", type=float, default=5.0,
                        help="Maximum snap distance from predicted vertices to the skeleton.")
    parser.add_argument("--suppress_radius", type=float, default=3.0,
                        help="Suppression radius used to remove snapped vertices near breakpoints or junctions.")
    parser.add_argument("--graph_boundary_snap_dist", type=float, default=2.0,
                        help="Snap final graph nodes to the image boundary when their distance is within this threshold.")
    parser.add_argument("--remove_short_spurs", action="store_true",
                        help="Remove very short degree-1 spur edges before connectivity repair.")
    parser.add_argument("--spur_length_thresh", type=float, default=3.0,
                        help="Length threshold in pixels for optional short-spur removal.")
    parser.add_argument("--near_gap_dist", type=float, default=8.0,
                        help="Distance threshold for near-gap repair before terminal-edge extension.")
    parser.add_argument("--terminal_extension_max_dist", type=float, default=64.0,
                        help="Maximum extension distance for each terminal edge in steps 15-16.")
    parser.add_argument("--short_edge_thresh", type=float, default=1.0,
                        help="Endpoint snapping threshold for removing very short split artifacts in step 17.")
    parser.add_argument("--debug_file", type=str, default=None,
                        help="Optional single file name to process.")
    return parser.parse_args()


def load_edge_map(path):
    ext = os.path.splitext(path)[1].lower()

    if ext == ".npy":
        edge_map = np.load(path)
        edge_map = np.asarray(edge_map)

        if edge_map.ndim == 2:
            pass
        elif edge_map.ndim == 3:
            if edge_map.shape[0] in {2, 3} and edge_map.shape[-1] not in {2, 3}:
                edge_map = edge_map.astype(np.float32).mean(axis=0)
            elif edge_map.shape[-1] in {2, 3}:
                edge_map = edge_map.astype(np.float32).mean(axis=-1)
            else:
                edge_map = np.squeeze(edge_map)
        else:
            edge_map = np.squeeze(edge_map)

        if edge_map.ndim != 2:
            raise ValueError(f"Expected a 2D edge map, got shape {edge_map.shape} for {path}")
        edge_map = edge_map.astype(np.float32)
    else:
        edge_map = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if edge_map is None:
            raise ValueError(f"Failed to read image: {path}")
        if edge_map.ndim == 3:
            edge_map = cv2.cvtColor(edge_map, cv2.COLOR_BGR2GRAY)
        edge_map = edge_map.astype(np.float32)
        if edge_map.max() > 1.0:
            edge_map = edge_map / 255.0

    return np.clip(edge_map, 0.0, 1.0)


def smooth_edge_map(edge_map, sigma):
    if sigma <= 0:
        return edge_map
    ksize = max(3, int(np.ceil(float(sigma) * 6)))
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(edge_map, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def add_patch_boundary_mask(edge_map, boundary_width):
    if boundary_width <= 0:
        return edge_map.copy()

    h, w = edge_map.shape
    edge_with_boundary = edge_map.copy()
    bw = int(boundary_width)

    edge_with_boundary[:bw, :] = 1.0
    edge_with_boundary[h - bw:, :] = 1.0
    edge_with_boundary[:, :bw] = 1.0
    edge_with_boundary[:, w - bw:] = 1.0
    return edge_with_boundary


def skeleton_neighbor_count(skeleton01):
    kernel = np.ones((3, 3), dtype=np.uint8)
    counts = cv2.filter2D(skeleton01.astype(np.float32), cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
    counts = np.rint(counts).astype(np.int32) - skeleton01.astype(np.int32)
    return counts


def mask_to_points(mask):
    ys, xs = np.where(mask)
    return [(int(x), int(y)) for y, x in zip(ys, xs)]


def choose_cluster_representative(cluster_points_xy):
    pts = np.asarray(cluster_points_xy, dtype=np.float32)
    centroid = pts.mean(axis=0)
    d2 = np.sum((pts - centroid[None, :]) ** 2, axis=1)
    idx = int(np.argmin(d2))
    return int(pts[idx, 0]), int(pts[idx, 1])


def cluster_junction_candidates(junction_candidate_mask):
    num_labels, labels = cv2.connectedComponents(junction_candidate_mask.astype(np.uint8), connectivity=8)
    representatives = []
    clusters = []
    for label_idx in range(1, num_labels):
        ys, xs = np.where(labels == label_idx)
        cluster_points = [(int(x), int(y)) for y, x in zip(ys, xs)]
        rep = choose_cluster_representative(cluster_points)
        clusters.append({
            "label": int(label_idx),
            "points_xy": cluster_points,
            "representative_xy": rep,
        })
        representatives.append(rep)
    return sorted(set(representatives)), clusters


def snap_vertices_to_skeleton(pred_xy, skeleton_points_xy, snap_radius):
    if pred_xy.shape[0] == 0 or len(skeleton_points_xy) == 0:
        return [], []

    skeleton_arr = np.asarray(skeleton_points_xy, dtype=np.float32)
    tree = cKDTree(skeleton_arr)
    distances, indices = tree.query(pred_xy.astype(np.float32), k=1)

    snapped = []
    dropped = []
    for pred, dist, idx in zip(pred_xy, distances, indices):
        px, py = int(pred[0]), int(pred[1])
        if float(dist) <= float(snap_radius):
            sx, sy = skeleton_arr[int(idx)]
            snapped.append({
                "pred_xy": (px, py),
                "snap_xy": (int(sx), int(sy)),
                "distance": float(dist),
            })
        else:
            dropped.append({
                "pred_xy": (px, py),
                "distance": float(dist),
            })
    return snapped, dropped


def suppress_snapped_vertices(snapped_points_xy, anchor_points_xy, suppress_radius):
    kept = []
    removed = []
    radius2 = float(suppress_radius) * float(suppress_radius)

    for x, y in snapped_points_xy:
        is_near_anchor = False
        for ax, ay in anchor_points_xy:
            dx = float(x - ax)
            dy = float(y - ay)
            if dx * dx + dy * dy <= radius2:
                is_near_anchor = True
                break
        if is_near_anchor:
            removed.append((int(x), int(y)))
        else:
            kept.append((int(x), int(y)))

    return sorted(set(kept)), sorted(set(removed))


def save_gray_image(path, image01):
    vis = np.clip(image01, 0.0, 1.0)
    cv2.imwrite(path, (vis * 255.0).astype(np.uint8))


def save_binary_image(path, binary_mask):
    cv2.imwrite(path, binary_mask.astype(np.uint8) * 255)


def overlay_points_on_skeleton(
    skeleton01,
    breakpoints_xy=None,
    junction_candidates_xy=None,
    junction_reps_xy=None,
    snapped_xy=None,
    kept_xy=None,
    final_xy=None,
):
    vis = cv2.cvtColor((skeleton01.astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)

    for points_xy, color in [
        (junction_candidates_xy or [], COLOR_JUNCTION_CANDIDATE),
        (breakpoints_xy or [], COLOR_BREAKPOINT),
        (snapped_xy or [], COLOR_SNAPPED),
        (kept_xy or [], COLOR_KEPT),
        (junction_reps_xy or [], COLOR_JUNCTION_REP),
        (final_xy or [], COLOR_FINAL),
    ]:
        for x, y in points_xy:
            if 0 <= y < vis.shape[0] and 0 <= x < vis.shape[1]:
                vis[y, x] = color
    return vis


def build_skeleton_adjacency(skeleton01):
    points_xy = mask_to_points(skeleton01)
    point_set = set(points_xy)
    adjacency = {point: set() for point in points_xy}

    for x, y in points_xy:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb = (x + dx, y + dy)
                if nb in point_set:
                    adjacency[(x, y)].add(nb)
    return adjacency


def build_cluster_pixel_to_rep(junction_clusters):
    pixel_to_rep = {}
    for cluster in junction_clusters:
        rep = tuple(cluster["representative_xy"])
        for point in cluster["points_xy"]:
            pixel_to_rep[tuple(point)] = rep
    return pixel_to_rep


def build_compressed_skeleton_graph(skeleton01, junction_clusters):
    adjacency = build_skeleton_adjacency(skeleton01)
    pixel_to_rep = build_cluster_pixel_to_rep(junction_clusters)

    compressed_adjacency = {}
    for point, neighbors in adjacency.items():
        src = pixel_to_rep.get(point, point)
        compressed_adjacency.setdefault(src, set())
        for nb in neighbors:
            dst = pixel_to_rep.get(nb, nb)
            if src == dst:
                continue
            compressed_adjacency.setdefault(dst, set())
            compressed_adjacency[src].add(dst)
            compressed_adjacency[dst].add(src)
    return compressed_adjacency


def edge_key(a, b):
    return tuple(sorted((tuple(a), tuple(b))))


def extract_node_to_node_chains(compressed_adjacency, final_nodes_xy):
    final_nodes = set(final_nodes_xy)
    visited_edges = set()
    chains = []

    for start in sorted(final_nodes):
        for nxt in sorted(compressed_adjacency.get(start, [])):
            key = edge_key(start, nxt)
            if key in visited_edges:
                continue

            chain = [start]
            prev = start
            cur = nxt
            visited_edges.add(key)

            while True:
                chain.append(cur)

                if cur in final_nodes and cur != start:
                    chains.append(chain)
                    break

                next_candidates = [p for p in compressed_adjacency.get(cur, set()) if p != prev]
                if len(next_candidates) != 1:
                    break

                nxt2 = next_candidates[0]
                key2 = edge_key(cur, nxt2)
                if key2 in visited_edges:
                    break
                visited_edges.add(key2)
                prev, cur = cur, nxt2

    dedup = []
    seen = set()
    for chain in chains:
        if len(chain) < 2:
            continue
        signature = tuple(chain)
        rev_signature = tuple(reversed(chain))
        if signature in seen or rev_signature in seen:
            continue
        seen.add(signature)
        dedup.append(chain)
    return dedup


def chains_to_straight_edges(chains):
    edges = []
    seen = set()
    for chain in chains:
        if len(chain) < 2:
            continue
        a = tuple(chain[0])
        b = tuple(chain[-1])
        if a == b:
            continue
        key = edge_key(a, b)
        if key in seen:
            continue
        seen.add(key)
        edges.append((a, b))
    return edges


def visualize_straight_line_graph(image_shape, nodes_xy, straight_edges):
    h, w = image_shape[:2]
    vis = np.full((h, w, 3), 255, dtype=np.uint8)

    for (x0, y0), (x1, y1) in straight_edges:
        cv2.line(vis, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 0), 1, lineType=cv2.LINE_AA)

    for x, y in nodes_xy:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= iy < h and 0 <= ix < w:
            vis[iy, ix] = (0, 0, 255)
    return vis


def snap_point_to_image_boundary(point_xy, h, w, max_dist):
    x = float(point_xy[0])
    y = float(point_xy[1])
    corners = [
        (0.0, 0.0),
        (float(w - 1), 0.0),
        (0.0, float(h - 1)),
        (float(w - 1), float(h - 1)),
    ]

    corner_candidates = []
    for cx, cy in corners:
        dist = float(np.hypot(x - cx, y - cy))
        corner_candidates.append((cx, cy, dist))
    bx, by, dist = min(corner_candidates, key=lambda item: item[2])
    if dist <= float(max_dist):
        return int(round(bx)), int(round(by))

    candidates = [
        (x, 0.0, abs(y - 0.0)),
        (x, float(h - 1), abs(y - float(h - 1))),
        (0.0, y, abs(x - 0.0)),
        (float(w - 1), y, abs(x - float(w - 1))),
    ]
    bx, by, dist = min(candidates, key=lambda item: item[2])
    if dist <= float(max_dist):
        return int(round(bx)), int(round(by))
    return int(round(x)), int(round(y))


def snap_graph_nodes_to_image_boundary(nodes_xy, straight_edges, image_shape, max_dist):
    h, w = image_shape[:2]
    snapped_nodes = [snap_point_to_image_boundary(node, h, w, max_dist) for node in nodes_xy]
    old_to_new = {tuple(old): tuple(new) for old, new in zip(nodes_xy, snapped_nodes)}

    snapped_edges = []
    seen = set()
    for a, b in straight_edges:
        na = old_to_new.get(tuple(a), tuple(a))
        nb = old_to_new.get(tuple(b), tuple(b))
        if na == nb:
            continue
        key = edge_key(na, nb)
        if key in seen:
            continue
        seen.add(key)
        snapped_edges.append((na, nb))

    snapped_node_set = sorted(set(snapped_nodes))
    return snapped_node_set, snapped_edges


def build_graph_adjacency_from_edges(straight_edges):
    adjacency = {}
    for a, b in straight_edges:
        adjacency.setdefault(tuple(a), set()).add(tuple(b))
        adjacency.setdefault(tuple(b), set()).add(tuple(a))
    return adjacency


def are_three_points_collinear(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    return (bx - ax) * (cy - by) - (by - ay) * (cx - bx) == 0


def merge_collinear_non_junction_nodes(nodes_xy, straight_edges, junction_nodes_xy):
    junction_nodes = {tuple(p) for p in junction_nodes_xy}
    edges = [(tuple(a), tuple(b)) for a, b in straight_edges]

    changed = True
    while changed:
        changed = False
        adjacency = build_graph_adjacency_from_edges(edges)
        for node in sorted(adjacency.keys()):
            if node in junction_nodes:
                continue
            neighbors = sorted(adjacency.get(node, set()))
            if len(neighbors) != 2:
                continue
            a, c = neighbors
            if not are_three_points_collinear(a, node, c):
                continue

            remove_keys = {edge_key(a, node), edge_key(node, c)}
            new_edges = []
            for e0, e1 in edges:
                if edge_key(e0, e1) in remove_keys:
                    continue
                new_edges.append((e0, e1))
            merged_key = edge_key(a, c)
            if all(edge_key(e0, e1) != merged_key for e0, e1 in new_edges):
                new_edges.append((a, c))
            edges = new_edges
            changed = True
            break

    final_nodes = set()
    for a, b in edges:
        final_nodes.add(tuple(a))
        final_nodes.add(tuple(b))
    return sorted(final_nodes), sorted(edges)


def get_terminal_nodes(nodes_xy, straight_edges):
    adjacency = build_graph_adjacency_from_edges(straight_edges)
    terminals = []
    for node in nodes_xy:
        if len(adjacency.get(tuple(node), set())) == 1:
            terminals.append(tuple(node))
    return sorted(terminals)


def is_on_image_boundary(point_xy, image_shape):
    h, w = image_shape[:2]
    x, y = int(round(point_xy[0])), int(round(point_xy[1]))
    return x == 0 or x == w - 1 or y == 0 or y == h - 1


def remove_short_terminal_spurs(nodes_xy, straight_edges, protected_nodes_xy, image_shape, length_thresh):
    protected_nodes = {tuple(p) for p in protected_nodes_xy}
    edges = [(tuple(a), tuple(b)) for a, b in straight_edges]
    removed_edges = []

    changed = True
    while changed:
        changed = False
        adjacency = build_graph_adjacency_from_edges(edges)
        terminal_nodes = [node for node, neighbors in adjacency.items() if len(neighbors) == 1]

        for terminal in sorted(terminal_nodes):
            if terminal in protected_nodes:
                continue
            if is_on_image_boundary(terminal, image_shape):
                continue

            neighbor = next(iter(adjacency[terminal]))
            length = float(np.hypot(terminal[0] - neighbor[0], terminal[1] - neighbor[1]))
            if length > float(length_thresh):
                continue

            remove_key = edge_key(terminal, neighbor)
            edges = [(a, b) for a, b in edges if edge_key(a, b) != remove_key]
            removed_edges.append((terminal, neighbor))
            changed = True
            break

    remaining_nodes = set()
    for a, b in edges:
        remaining_nodes.add(tuple(a))
        remaining_nodes.add(tuple(b))
    return sorted(remaining_nodes), sorted(edges), sorted(removed_edges)


def near_gap_repair(nodes_xy, straight_edges, max_dist):
    nodes = [tuple(node) for node in nodes_xy]
    edges = [(tuple(a), tuple(b)) for a, b in straight_edges]
    if len(nodes) == 0:
        return [], [], []

    node_arr = np.asarray(nodes, dtype=np.float32)
    tree = cKDTree(node_arr)
    added_edges = []

    changed = True
    while changed:
        changed = False
        adjacency = build_graph_adjacency_from_edges(edges)
        edge_key_set = {edge_key(a, b) for a, b in edges}
        terminal_nodes = get_terminal_nodes(nodes, edges)

        for terminal in terminal_nodes:
            neighbors = sorted(adjacency.get(tuple(terminal), set()))
            if len(neighbors) != 1:
                continue

            prev_node = neighbors[0]
            direction = np.asarray(terminal, dtype=np.float64) - np.asarray(prev_node, dtype=np.float64)
            if np.linalg.norm(direction) < 1e-6:
                continue

            dists, idxs = tree.query(np.asarray(terminal, dtype=np.float32), k=len(nodes))
            if np.isscalar(dists):
                dists = np.asarray([dists], dtype=np.float32)
                idxs = np.asarray([idxs], dtype=np.int32)

            radius_candidates = []
            for dist, idx in zip(dists, idxs):
                if float(dist) > float(max_dist):
                    break
                candidate = nodes[int(idx)]
                if candidate == tuple(terminal):
                    continue
                if candidate in neighbors:
                    continue
                if edge_key(terminal, candidate) in edge_key_set:
                    continue
                radius_candidates.append((candidate, float(dist)))

            forward_candidates = []
            for candidate, dist in radius_candidates:
                vec_to_candidate = np.asarray(candidate, dtype=np.float64) - np.asarray(terminal, dtype=np.float64)
                if np.dot(direction, vec_to_candidate) <= 0:
                    continue
                forward_candidates.append((candidate, dist))

            chosen = None
            if len(forward_candidates) > 0:
                chosen = min(forward_candidates, key=lambda item: item[1])[0]

            if chosen is None:
                continue

            edges.append((tuple(terminal), tuple(chosen)))
            added_edges.append((tuple(terminal), tuple(chosen)))
            changed = True
            break

    final_nodes = set()
    for a, b in edges:
        final_nodes.add(tuple(a))
        final_nodes.add(tuple(b))
    dedup_edges = []
    seen = set()
    for a, b in edges:
        key = edge_key(a, b)
        if key in seen or a == b:
            continue
        seen.add(key)
        dedup_edges.append((a, b))
    return sorted(final_nodes), sorted(dedup_edges), sorted(added_edges)


def cross_2d(a, b):
    return a[0] * b[1] - a[1] * b[0]


def ray_segment_intersection(ray_origin, ray_direction, seg_a, seg_b, eps=1e-6):
    p = np.asarray(ray_origin, dtype=np.float64)
    r = np.asarray(ray_direction, dtype=np.float64)
    q = np.asarray(seg_a, dtype=np.float64)
    s = np.asarray(seg_b, dtype=np.float64) - q

    rxs = cross_2d(r, s)
    q_p = q - p
    if abs(rxs) < eps:
        return None

    t = cross_2d(q_p, s) / rxs
    u = cross_2d(q_p, r) / rxs
    if t <= eps:
        return None
    if u < -eps or u > 1.0 + eps:
        return None

    point = p + t * r
    return float(t), (float(point[0]), float(point[1])), float(u)


def extend_terminal_edges_to_first_intersection(nodes_xy, straight_edges, max_dist, short_edge_thresh):
    edges = [(tuple(a), tuple(b)) for a, b in straight_edges]
    extension_edges = []
    inserted_nodes = []

    terminal_nodes = get_terminal_nodes(nodes_xy, edges)
    for terminal in terminal_nodes:
        adjacency = build_graph_adjacency_from_edges(edges)
        neighbors = sorted(adjacency.get(tuple(terminal), set()))
        if len(neighbors) != 1:
            continue

        prev_node = neighbors[0]
        direction = np.asarray(terminal, dtype=np.float64) - np.asarray(prev_node, dtype=np.float64)
        if np.linalg.norm(direction) < 1e-6:
            continue

        incident_key = edge_key(terminal, prev_node)
        best_hit = None

        for seg_a, seg_b in edges:
            if edge_key(seg_a, seg_b) == incident_key:
                continue
            hit = ray_segment_intersection(terminal, direction, seg_a, seg_b)
            if hit is None:
                continue
            t, point, u = hit
            if t > float(max_dist):
                continue
            if best_hit is None or t < best_hit["t"]:
                best_hit = {
                    "t": t,
                    "point": point,
                    "u": u,
                    "hit_edge": (tuple(seg_a), tuple(seg_b)),
                }

        if best_hit is None:
            continue

        hit_point = best_hit["point"]
        hit_edge = best_hit["hit_edge"]
        hit_u = best_hit["u"]

        dist_to_a = float(np.hypot(hit_point[0] - hit_edge[0][0], hit_point[1] - hit_edge[0][1]))
        dist_to_b = float(np.hypot(hit_point[0] - hit_edge[1][0], hit_point[1] - hit_edge[1][1]))

        if dist_to_a <= float(short_edge_thresh):
            intersection_node = tuple(hit_edge[0])
        elif dist_to_b <= float(short_edge_thresh):
            intersection_node = tuple(hit_edge[1])
        elif abs(hit_u) <= 1e-6:
            intersection_node = tuple(hit_edge[0])
        elif abs(hit_u - 1.0) <= 1e-6:
            intersection_node = tuple(hit_edge[1])
        else:
            intersection_node = (float(hit_point[0]), float(hit_point[1]))
            new_edges = []
            removed = False
            for a, b in edges:
                if not removed and edge_key(a, b) == edge_key(*hit_edge):
                    removed = True
                    new_edges.append((tuple(a), intersection_node))
                    new_edges.append((intersection_node, tuple(b)))
                else:
                    new_edges.append((tuple(a), tuple(b)))
            edges = new_edges
            inserted_nodes.append(intersection_node)

        ext_key = edge_key(tuple(terminal), intersection_node)
        if all(edge_key(a, b) != ext_key for a, b in edges):
            edges.append((tuple(terminal), intersection_node))
            extension_edges.append((tuple(terminal), intersection_node))

    final_nodes = set()
    for a, b in edges:
        final_nodes.add(tuple(a))
        final_nodes.add(tuple(b))
    dedup_edges = []
    seen = set()
    for a, b in edges:
        key = edge_key(a, b)
        if key in seen or a == b:
            continue
        seen.add(key)
        dedup_edges.append((a, b))
    return sorted(final_nodes), sorted(dedup_edges), sorted(extension_edges), sorted(set(inserted_nodes))


def normalize_graph_edges(straight_edges):
    normalized_edges = []
    seen = set()
    for a, b in straight_edges:
        na = (int(round(a[0])), int(round(a[1])))
        nb = (int(round(b[0])), int(round(b[1])))
        if na == nb:
            continue
        key = edge_key(na, nb)
        if key in seen:
            continue
        seen.add(key)
        normalized_edges.append((na, nb))

    nodes = set()
    for a, b in normalized_edges:
        nodes.add(a)
        nodes.add(b)
    return sorted(nodes), sorted(normalized_edges)


def segment_intersection_strict(edge_a, edge_b, eps=1e-6):
    a0, a1 = edge_a
    b0, b1 = edge_b
    shared = {tuple(a0), tuple(a1)} & {tuple(b0), tuple(b1)}
    if shared:
        return None

    p = np.asarray(a0, dtype=np.float64)
    r = np.asarray(a1, dtype=np.float64) - p
    q = np.asarray(b0, dtype=np.float64)
    s = np.asarray(b1, dtype=np.float64) - q
    rxs = cross_2d(r, s)
    if abs(rxs) < eps:
        return None

    q_p = q - p
    t = cross_2d(q_p, s) / rxs
    u = cross_2d(q_p, r) / rxs
    if eps < t < 1.0 - eps and eps < u < 1.0 - eps:
        point = p + t * r
        return (float(point[0]), float(point[1]))
    return None


def find_self_intersections(straight_edges):
    intersections = []
    edges = [(tuple(a), tuple(b)) for a, b in straight_edges]
    for i in range(len(edges)):
        for j in range(i + 1, len(edges)):
            point = segment_intersection_strict(edges[i], edges[j])
            if point is not None:
                intersections.append(point)
    return intersections


def visualize_graph_diagnostics(image_shape, nodes_xy, straight_edges, terminal_nodes_xy, intersections_xy):
    vis = visualize_straight_line_graph(image_shape, nodes_xy, straight_edges)
    h, w = image_shape[:2]

    for x, y in terminal_nodes_xy:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= iy < h and 0 <= ix < w:
            vis[iy, ix] = (0, 255, 255)

    for x, y in intersections_xy:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= iy < h and 0 <= ix < w:
            vis[iy, ix] = (255, 0, 0)
    return vis


def process_one(edge_map, pred_xy, args):
    edge_map_raw = edge_map.copy()
    if args.add_patch_boundary:
        edge_map_for_smooth = add_patch_boundary_mask(edge_map_raw, args.patch_boundary_width)
    else:
        edge_map_for_smooth = edge_map_raw.copy()

    edge_smooth = smooth_edge_map(edge_map_for_smooth, sigma=args.gaussian_sigma)
    binary_high = edge_smooth >= float(args.high_threshold)
    skeleton = skeletonize(binary_high)

    neighbor_count = skeleton_neighbor_count(skeleton.astype(np.uint8))
    breakpoint_mask = skeleton & (neighbor_count == 1)
    junction_candidate_mask = skeleton & (neighbor_count > 2)

    breakpoints_xy = mask_to_points(breakpoint_mask)
    junction_candidates_xy = mask_to_points(junction_candidate_mask)
    junction_reps_xy, junction_clusters = cluster_junction_candidates(junction_candidate_mask)

    skeleton_points_xy = mask_to_points(skeleton)
    snapped_records, dropped_pred_records = snap_vertices_to_skeleton(
        pred_xy=pred_xy,
        skeleton_points_xy=skeleton_points_xy,
        snap_radius=args.snap_radius,
    )
    snapped_xy = sorted({item["snap_xy"] for item in snapped_records})

    anchor_points_xy = sorted(set(breakpoints_xy) | set(junction_reps_xy))
    kept_xy, removed_xy = suppress_snapped_vertices(
        snapped_points_xy=snapped_xy,
        anchor_points_xy=anchor_points_xy,
        suppress_radius=args.suppress_radius,
    )

    final_nodes_xy = sorted(set(junction_reps_xy) | set(breakpoints_xy) | set(kept_xy))
    compressed_adjacency = build_compressed_skeleton_graph(skeleton, junction_clusters)
    chains = extract_node_to_node_chains(
        compressed_adjacency=compressed_adjacency,
        final_nodes_xy=final_nodes_xy,
    )
    straight_edges = chains_to_straight_edges(chains)
    boundary_snapped_nodes_xy, boundary_snapped_edges = snap_graph_nodes_to_image_boundary(
        nodes_xy=final_nodes_xy,
        straight_edges=straight_edges,
        image_shape=skeleton.shape,
        max_dist=args.graph_boundary_snap_dist,
    )
    boundary_snapped_junctions_xy, _ = snap_graph_nodes_to_image_boundary(
        nodes_xy=junction_reps_xy,
        straight_edges=[],
        image_shape=skeleton.shape,
        max_dist=args.graph_boundary_snap_dist,
    )
    simplified_nodes_xy, simplified_edges = merge_collinear_non_junction_nodes(
        nodes_xy=boundary_snapped_nodes_xy,
        straight_edges=boundary_snapped_edges,
        junction_nodes_xy=boundary_snapped_junctions_xy,
    )
    if args.remove_short_spurs:
        step14b_nodes_xy, step14b_edges, step14b_removed_edges = remove_short_terminal_spurs(
            nodes_xy=simplified_nodes_xy,
            straight_edges=simplified_edges,
            protected_nodes_xy=boundary_snapped_junctions_xy,
            image_shape=skeleton.shape,
            length_thresh=args.spur_length_thresh,
        )
    else:
        step14b_nodes_xy = simplified_nodes_xy
        step14b_edges = simplified_edges
        step14b_removed_edges = []

    step15_nodes_xy, step15_edges, step15_added_edges = near_gap_repair(
        nodes_xy=step14b_nodes_xy,
        straight_edges=step14b_edges,
        max_dist=args.near_gap_dist,
    )
    step16_nodes_xy, step16_edges, step16_extension_edges, step16_inserted_nodes = extend_terminal_edges_to_first_intersection(
        nodes_xy=step15_nodes_xy,
        straight_edges=step15_edges,
        max_dist=args.terminal_extension_max_dist,
        short_edge_thresh=args.short_edge_thresh,
    )
    step17_nodes_xy, step17_edges = normalize_graph_edges(step16_edges)
    step17_terminal_nodes_xy = get_terminal_nodes(step17_nodes_xy, step17_edges)
    step17_self_intersections_xy = find_self_intersections(step17_edges)

    return {
        "edge_map_raw": edge_map_raw,
        "edge_map_with_patch_boundary": edge_map_for_smooth,
        "edge_smooth": edge_smooth,
        "binary_high": binary_high,
        "skeleton": skeleton,
        "neighbor_count": neighbor_count,
        "breakpoints_xy": breakpoints_xy,
        "junction_candidates_xy": junction_candidates_xy,
        "junction_reps_xy": junction_reps_xy,
        "junction_clusters": junction_clusters,
        "snapped_records": snapped_records,
        "dropped_pred_records": dropped_pred_records,
        "snapped_xy": snapped_xy,
        "kept_xy": kept_xy,
        "removed_xy": removed_xy,
        "final_nodes_xy": final_nodes_xy,
        "chains": chains,
        "straight_edges": straight_edges,
        "boundary_snapped_nodes_xy": boundary_snapped_nodes_xy,
        "boundary_snapped_edges": boundary_snapped_edges,
        "boundary_snapped_junctions_xy": boundary_snapped_junctions_xy,
        "simplified_nodes_xy": simplified_nodes_xy,
        "simplified_edges": simplified_edges,
        "remove_short_spurs_enabled": args.remove_short_spurs,
        "step14b_nodes_xy": step14b_nodes_xy,
        "step14b_edges": step14b_edges,
        "step14b_removed_edges": step14b_removed_edges,
        "step15_nodes_xy": step15_nodes_xy,
        "step15_edges": step15_edges,
        "step15_added_edges": step15_added_edges,
        "step16_nodes_xy": step16_nodes_xy,
        "step16_edges": step16_edges,
        "step16_extension_edges": step16_extension_edges,
        "step16_inserted_nodes": step16_inserted_nodes,
        "step17_nodes_xy": step17_nodes_xy,
        "step17_edges": step17_edges,
        "step17_terminal_nodes_xy": step17_terminal_nodes_xy,
        "step17_self_intersections_xy": step17_self_intersections_xy,
    }


def step_output_path(output_dir, step_name, stem):
    step_dir = os.path.join(output_dir, step_name)
    os.makedirs(step_dir, exist_ok=True)
    return os.path.join(step_dir, stem + ".png")


def save_outputs(stem, result, output_dir):
    save_gray_image(step_output_path(output_dir, "step1_input_edge_map", stem), result["edge_map_raw"])
    save_gray_image(
        step_output_path(output_dir, "step2_edge_map_with_patch_boundary", stem),
        result["edge_map_with_patch_boundary"],
    )
    save_gray_image(step_output_path(output_dir, "step3_smooth_edge_map", stem), result["edge_smooth"])
    save_binary_image(step_output_path(output_dir, "step4_binary_high", stem), result["binary_high"])

    step5_vis = overlay_points_on_skeleton(
        result["skeleton"],
        breakpoints_xy=result["breakpoints_xy"],
        junction_candidates_xy=result["junction_candidates_xy"],
    )
    cv2.imwrite(step_output_path(output_dir, "step6_skeleton_breakpoint_junction_candidate", stem), step5_vis)

    step6_vis = overlay_points_on_skeleton(
        result["skeleton"],
        breakpoints_xy=result["breakpoints_xy"],
        junction_reps_xy=result["junction_reps_xy"],
    )
    cv2.imwrite(step_output_path(output_dir, "step7_skeleton_all_nodes_after_junction_merge", stem), step6_vis)

    step7_vis = overlay_points_on_skeleton(
        result["skeleton"],
        junction_reps_xy=result["junction_reps_xy"],
        breakpoints_xy=result["breakpoints_xy"],
        snapped_xy=result["snapped_xy"],
    )
    cv2.imwrite(step_output_path(output_dir, "step8_skeleton_step7_nodes_plus_snapped_vertices", stem), step7_vis)

    step9_vis = overlay_points_on_skeleton(
        result["skeleton"],
        final_xy=result["final_nodes_xy"],
    )
    cv2.imwrite(step_output_path(output_dir, "step10_skeleton_final_node_set", stem), step9_vis)

    graph_vis = visualize_straight_line_graph(
        image_shape=result["skeleton"].shape,
        nodes_xy=result["final_nodes_xy"],
        straight_edges=result["straight_edges"],
    )
    cv2.imwrite(step_output_path(output_dir, "step13_straight_line_graph", stem), graph_vis)

    boundary_graph_vis = visualize_straight_line_graph(
        image_shape=result["skeleton"].shape,
        nodes_xy=result["simplified_nodes_xy"],
        straight_edges=result["simplified_edges"],
    )
    cv2.imwrite(
        step_output_path(output_dir, "step14_boundary_snapped_and_collinear_merged_straight_line_graph", stem),
        boundary_graph_vis,
    )

    if result["remove_short_spurs_enabled"]:
        step14b_graph_vis = visualize_straight_line_graph(
            image_shape=result["skeleton"].shape,
            nodes_xy=result["step14b_nodes_xy"],
            straight_edges=result["step14b_edges"],
        )
        cv2.imwrite(
            step_output_path(output_dir, "step14b_short_spur_removed_graph", stem),
            step14b_graph_vis,
        )

    step15_graph_vis = visualize_straight_line_graph(
        image_shape=result["skeleton"].shape,
        nodes_xy=result["step15_nodes_xy"],
        straight_edges=result["step15_edges"],
    )
    cv2.imwrite(
        step_output_path(output_dir, "step15_near_gap_repaired_graph", stem),
        step15_graph_vis,
    )

    step16_graph_vis = visualize_straight_line_graph(
        image_shape=result["skeleton"].shape,
        nodes_xy=result["step16_nodes_xy"],
        straight_edges=result["step16_edges"],
    )
    cv2.imwrite(
        step_output_path(output_dir, "step16_terminal_edge_extended_graph", stem),
        step16_graph_vis,
    )

    step17_graph_vis = visualize_straight_line_graph(
        image_shape=result["skeleton"].shape,
        nodes_xy=result["step17_nodes_xy"],
        straight_edges=result["step17_edges"],
    )
    cv2.imwrite(
        step_output_path(output_dir, "step17_topology_cleaned_graph", stem),
        step17_graph_vis,
    )

    step17_diag_vis = visualize_graph_diagnostics(
        image_shape=result["skeleton"].shape,
        nodes_xy=result["step17_nodes_xy"],
        straight_edges=result["step17_edges"],
        terminal_nodes_xy=result["step17_terminal_nodes_xy"],
        intersections_xy=result["step17_self_intersections_xy"],
    )
    cv2.imwrite(
        step_output_path(output_dir, "step17_topology_diagnostics", stem),
        step17_diag_vis,
    )

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}
    filenames = sorted([
        f for f in os.listdir(args.edge_map_folder)
        if os.path.splitext(f)[1].lower() in valid_exts
    ])
    if args.debug_file is not None:
        filenames = [f for f in filenames if f == args.debug_file]
    if len(filenames) == 0:
        raise ValueError(f"No supported files found in {args.edge_map_folder}")

    for fname in tqdm(filenames, desc="V3 node diagnostics"):
        stem = os.path.splitext(fname)[0]
        edge_path = os.path.join(args.edge_map_folder, fname)
        vertex_path = os.path.join(args.vertex_json_folder, stem + ".json")
        if not os.path.isfile(vertex_path):
            raise FileNotFoundError(f"Missing vertex json for {fname}: {vertex_path}")

        edge_map = load_edge_map(edge_path)
        pred_xy = load_pred_vertices(vertex_path)

        result = process_one(edge_map=edge_map, pred_xy=pred_xy, args=args)
        save_outputs(stem=stem, result=result, output_dir=args.output_dir)

        print(
            f"[OK] {fname} | "
            f"breakpoints={len(result['breakpoints_xy'])} | "
            f"junction_reps={len(result['junction_reps_xy'])} | "
            f"snapped={len(result['snapped_xy'])} | "
            f"kept={len(result['kept_xy'])} | "
            f"final_nodes={len(result['final_nodes_xy'])} | "
            f"chains={len(result['chains'])} | "
            f"straight_edges={len(result['straight_edges'])} | "
            f"boundary_snapped_nodes={len(result['boundary_snapped_nodes_xy'])} | "
            f"simplified_nodes={len(result['simplified_nodes_xy'])} | "
            f"simplified_edges={len(result['simplified_edges'])} | "
            f"step14b_removed_spurs={len(result['step14b_removed_edges'])} | "
            f"step15_added_edges={len(result['step15_added_edges'])} | "
            f"step16_extension_edges={len(result['step16_extension_edges'])} | "
            f"step16_inserted_nodes={len(result['step16_inserted_nodes'])} | "
            f"step17_terminal_nodes={len(result['step17_terminal_nodes_xy'])} | "
            f"step17_self_intersections={len(result['step17_self_intersections_xy'])}"
        )

    print(f"Done. Diagnostics saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

    """
    python tools/agricultural_parcel_extraction/v3_vertex_guided_polygonize/build_v3_node_diagnostics.py \
  --edge_map_folder ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/edge_mask_recon \
  --vertex_json_folder ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/vertices_nms-3_th-0.5_topk-1k \
  --output_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v3_vertex_guided_polygonize/diag \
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
  --short_edge_thresh 1.0 \
  --debug_file 8_cambodia_13.npy
    """
