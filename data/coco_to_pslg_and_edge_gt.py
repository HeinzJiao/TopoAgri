#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build pixel-aligned PSLG ground truth and optional edge targets from COCO polygons.

The script reads a COCO annotation file plus its paired images, converts polygon
rings into noded PSLG edges, writes one JSON file per image, and can optionally
save PSLG visualizations, rasterized edge masks, and deduplicated vertex lists.

Example:
    python data/coco_to_pslg_and_edge_gt.py \
        --coco_json_file /path/to/annotations.json \
        --image_folder /path/to/images \
        --out_vis_folder /path/to/vis \
        --out_json_folder /path/to/pslg_json
"""

import os
import json
import cv2
import numpy as np
import argparse


def _segments_from_ring(ring_xy: np.ndarray):
    """Convert one ring into closed line segments."""
    n = len(ring_xy)
    if n < 2:
        return []
    segs = []
    for i in range(n):
        p0 = (int(ring_xy[i][0]), int(ring_xy[i][1]))
        p1 = (int(ring_xy[(i + 1) % n][0]), int(ring_xy[(i + 1) % n][1]))
        if p0 != p1:
            segs.append((p0, p1))
    return segs


def _dedup_consecutive_points(pts: np.ndarray):
    """Remove consecutive duplicate points and a duplicated closing point."""
    if len(pts) == 0:
        return pts

    keep = [0]
    for i in range(1, len(pts)):
        if not (pts[i][0] == pts[i - 1][0] and pts[i][1] == pts[i - 1][1]):
            keep.append(i)
    pts = pts[keep]

    # Closed rings often repeat the first point at the end.
    if len(pts) >= 2 and (pts[0][0] == pts[-1][0] and pts[0][1] == pts[-1][1]):
        pts = pts[:-1]

    return pts


def extract_raw_segments_from_coco_annotations(anns, h, w):
    """
    Extract raw polygon segments from one image before noding.

    Processing order:
    1. Round floating-point vertices to integer pixels.
    2. Clip vertices to the valid image range.
    3. Remove consecutive duplicates and a duplicated closing point.
    4. Convert each ring into closed segments.
    """
    raw_segments = []
    for ann in anns:
        for ring in ann.get("segmentation", []):
            ring_xy = np.array(ring, dtype=np.float64).reshape((-1, 2))
            ring_xy = np.round(ring_xy).astype(np.int32)

            # Clip to the image extent before building edges.
            ring_xy[:, 0] = np.clip(ring_xy[:, 0], 0, w - 1)
            ring_xy[:, 1] = np.clip(ring_xy[:, 1], 0, h - 1)

            # Remove zero-length edges introduced by clipping or rounding.
            ring_xy = _dedup_consecutive_points(ring_xy)

            # A valid ring needs at least three distinct points.
            if len(ring_xy) < 3:
                continue

            raw_segments.extend(_segments_from_ring(ring_xy))

    return raw_segments


def build_noded_pslg_edges(raw_segments):
    """
    Convert raw segments into noded PSLG edges.

    Input:
        raw_segments: [((x0, y0), (x1, y1)), ...]
        Raw polygon edges from all annotations, already aligned to pixels.

    Output:
        edges: List[([x0, y0], [x1, y1])]
        Atomic PSLG edges with integer endpoints and no unresolved crossings,
        T-junctions, or collinear overlaps.

    The implementation uses `shapely.ops.unary_union` to node the segment set,
    then splits each resulting polyline into adjacent atomic edges and removes
    undirected duplicates.
    """
    from shapely.geometry import LineString, MultiLineString, GeometryCollection
    from shapely.ops import unary_union

    if not raw_segments:
        return []

    # Convert the raw segments into Shapely lines.
    lines = []
    for (x0, y0), (x1, y1) in raw_segments:
        if (x0, y0) != (x1, y1):
            lines.append(LineString([(x0, y0), (x1, y1)]))
    if not lines:
        return []

    # `unary_union` performs the noding and overlap normalization.
    u = unary_union(MultiLineString(lines))

    # Collect all LineString geometries from the union result.
    if u.geom_type == "LineString":
        line_geoms = [u]
    elif u.geom_type == "MultiLineString":
        line_geoms = list(u.geoms)
    elif u.geom_type == "GeometryCollection":
        line_geoms = []
        for g in u.geoms:
            if g.geom_type == "LineString":
                line_geoms.append(g)
            elif g.geom_type == "MultiLineString":
                line_geoms.extend(list(g.geoms))
    else:
        return []

    # Split each LineString into atomic edges and deduplicate them.
    edge_set = set()
    edges = []

    for ls in line_geoms:
        coords = list(ls.coords)
        for i in range(len(coords) - 1):
            p0 = (int(round(coords[i][0])), int(round(coords[i][1])))
            p1 = (int(round(coords[i + 1][0])), int(round(coords[i + 1][1])))
            if p0 == p1:
                continue

            # Normalize edge direction so AB and BA map to the same key.
            a, b = (p0, p1) if p0 <= p1 else (p1, p0)
            key = (a[0], a[1], b[0], b[1])
            if key in edge_set:
                continue

            edge_set.add(key)
            edges.append([[a[0], a[1]], [b[0], b[1]]])

    return edges


def draw_pslg_on_image(image, edges, edge_color=(255, 255, 0), edge_thickness=1,
                       draw_nodes=False, node_color=(0, 0, 255), node_radius=3):
    """Overlay PSLG edges on an image."""
    for p0, p1 in edges:
        x0, y0 = int(p0[0]), int(p0[1])
        x1, y1 = int(p1[0]), int(p1[1])
        cv2.line(image, (x0, y0), (x1, y1), edge_color, edge_thickness)
        if draw_nodes:
            cv2.circle(image, (x0, y0), node_radius, node_color, -1)
            cv2.circle(image, (x1, y1), node_radius, node_color, -1)
    return image


def rasterize_edges_to_mask(h, w, edges, thickness=1):
    """Rasterize PSLG edges into a single-channel 0/255 mask."""
    m = np.zeros((h, w), dtype=np.uint8)
    for p0, p1 in edges:
        x0, y0 = int(p0[0]), int(p0[1])
        x1, y1 = int(p1[0]), int(p1[1])
        cv2.line(m, (x0, y0), (x1, y1), 255, thickness)

    return m


def extract_vertices_from_edges(edges):
    """
    Extract a sorted, deduplicated vertex list from PSLG edges.

    Args:
        edges: List[([x0, y0], [x1, y1])]

    Returns:
        List[[x, y], ...]
    """
    vset = set()
    for p0, p1 in edges:
        vset.add((int(p0[0]), int(p0[1])))
        vset.add((int(p1[0]), int(p1[1])))
    verts = sorted(list(vset))
    return [[x, y] for x, y in verts]


def process_coco_to_pslg(coco_json_file, image_folder, out_vis_folder, out_json_folder,
                         edge_thickness=1, draw_nodes=False,
                         out_edge_mask_folder=None, edge_mask_thickness=1,
                         out_vertex_json_folder=None):
    """
    Build per-image PSLG targets from a COCO annotation file.

    Outputs include PSLG JSON files, visualization images, and optional edge
    masks or vertex JSON files.
    """

    # Create output directories.
    os.makedirs(out_vis_folder, exist_ok=True)
    os.makedirs(out_json_folder, exist_ok=True)
    if out_vertex_json_folder is not None:
        os.makedirs(out_vertex_json_folder, exist_ok=True)
    if out_edge_mask_folder is not None:
        os.makedirs(out_edge_mask_folder, exist_ok=True)

    # Load the COCO annotation file.
    with open(coco_json_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Build an image_id -> annotations index for faster lookup.
    ann_by_image = {}
    for ann in coco.get("annotations", []):
        ann_by_image.setdefault(ann["image_id"], []).append(ann)

    # Process each image independently.
    for img in coco.get("images", []):
        image_id = img["id"]
        file_name = img["file_name"]
        image_path = os.path.join(image_folder, file_name)

        # Load the paired image.
        if not os.path.exists(image_path):
            print(f"[Skip] Missing image: {image_path}")
            continue

        image = cv2.imread(image_path)
        if image is None:
            print(f"[Skip] Failed to read image: {image_path}")
            continue
        h, w = image.shape[:2]

        # Fetch all annotations for this image.
        anns = ann_by_image.get(image_id, [])

        # Convert raw polygon segments into a noded, pixel-aligned PSLG.
        raw_segments = extract_raw_segments_from_coco_annotations(anns, h=512, w=512)
        pslg_edges = build_noded_pslg_edges(raw_segments)

        # Save the PSLG JSON target.
        base = os.path.splitext(file_name)[0]
        json_path = os.path.join(out_json_folder, base + ".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"image_id": image_id, "file_name": file_name, "edges": pslg_edges}, f, ensure_ascii=False)
        print(f"[Saved] PSLG JSON: {json_path} (edges={len(pslg_edges)})")

        # Save an image overlay for quick inspection.
        vis = draw_pslg_on_image(image.copy(), pslg_edges,
                                 edge_thickness=edge_thickness, draw_nodes=draw_nodes)
        vis_path = os.path.join(out_vis_folder, file_name)
        cv2.imwrite(vis_path, vis)
        print(f"[Saved] PSLG visualization: {vis_path}")

        # Optionally rasterize the PSLG into an edge mask.
        if out_edge_mask_folder is not None:
            edge_mask = rasterize_edges_to_mask(h, w, pslg_edges, thickness=edge_mask_thickness)

            # Optional endpoint thickening for rasterized masks.
            # for p0, p1 in pslg_edges:
            #     cv2.circle(edge_mask, (p0[0], p0[1]), 1, 255, -1)
            #     cv2.circle(edge_mask, (p1[0], p1[1]), 1, 255, -1)

            mask_path = os.path.join(out_edge_mask_folder, base + ".png")
            cv2.imwrite(mask_path, edge_mask)
            print(f"[Saved] Edge mask: {mask_path}")

        # Optionally save the deduplicated PSLG vertex list.
        if out_vertex_json_folder is not None:
            verts = extract_vertices_from_edges(pslg_edges)
            vpath = os.path.join(out_vertex_json_folder, base + ".json")
            with open(vpath, "w", encoding="utf-8") as f:
                json.dump(verts, f, ensure_ascii=False)
            print(f"[Saved] Vertex JSON: {vpath} (verts={len(verts)})")


def parse_args():
    p = argparse.ArgumentParser(
        description="Build pixel-aligned noded PSLG targets from COCO polygons."
    )
    p.add_argument("--coco_json_file", type=str, required=True, help="Path to the COCO annotation JSON file.")
    p.add_argument("--image_folder", type=str, required=True, help="Directory containing images referenced by COCO file_name.")
    p.add_argument("--out_vis_folder", type=str, required=True, help="Directory for PSLG visualization images.")
    p.add_argument("--out_json_folder", type=str, required=True, help="Directory for PSLG JSON files.")
    p.add_argument("--edge_thickness", type=int, default=1, help="Line thickness used in visualization images.")
    p.add_argument("--draw_nodes", action="store_true", help="Draw PSLG endpoints on visualization images.")
    p.add_argument("--out_edge_mask_folder", type=str, default=None, 
                   help="Optional output directory for rasterized edge masks.")
    p.add_argument("--edge_mask_thickness", type=int, default=1, help="Line thickness used in rasterized edge masks.")
    p.add_argument("--out_vertex_json_folder", type=str, default=None,
                   help="Optional output directory for deduplicated PSLG vertex JSON files.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_coco_to_pslg(
        coco_json_file=args.coco_json_file,
        image_folder=args.image_folder,
        out_vis_folder=args.out_vis_folder,
        out_json_folder=args.out_json_folder,
        edge_thickness=args.edge_thickness,
        draw_nodes=args.draw_nodes,
        out_edge_mask_folder=args.out_edge_mask_folder,
        edge_mask_thickness=args.edge_mask_thickness,
        out_vertex_json_folder=args.out_vertex_json_folder,
    )

    """
    Usage (example):

    Generate PSLG only:
    python3 coco_to_pslg_and_edge_gt.py \
    --coco_json_file "./AI4SmallFarms_split_0.05/annotations/test.json" \
    --image_folder "./AI4SmallFarms_split_0.05/test" \
    --out_vis_folder "./AI4SmallFarms_split_0.05/test_vis_pslg" \
    --out_json_folder "./AI4SmallFarms_split_0.05/test_pslg.json"

    Generate PSLG and edge masks:
    w2: edge_mask_thickness=2
    ep1:
    # Optional endpoint thickening.
            for p0, p1 in pslg_edges:
                cv2.circle(edge_mask, (p0[0], p0[1]), 1, 255, -1)
                cv2.circle(edge_mask, (p1[0], p1[1]), 1, 255, -1)
    python3 coco_to_pslg_and_edge_gt.py \
    --coco_json_file "./AI4SmallFarms_split_0.05/annotations/test.json" \
    --image_folder "./AI4SmallFarms_split_0.05/test" \
    --out_vis_folder "./AI4SmallFarms_split_0.05/test_vis_pslg" \
    --out_json_folder "./AI4SmallFarms_split_0.05/test_pslg.json" \
    --draw_nodes \
    --out_edge_mask_folder "./AI4SmallFarms_split_0.05/test_edge_masks_w2_ep1" \
    --edge_mask_thickness 2

    Generate PSLG and vertex-list JSON files:
    Comment out:
    # Optional endpoint thickening.
            for p0, p1 in pslg_edges:
                cv2.circle(edge_mask, (p0[0], p0[1]), 1, 255, -1)
                cv2.circle(edge_mask, (p1[0], p1[1]), 1, 255, -1)
    python3 coco_to_pslg_and_edge_gt.py \
    --coco_json_file "./AI4SmallFarms_split_0.05/annotations/test.json" \
    --image_folder "./AI4SmallFarms_split_0.05/test" \
    --out_vis_folder "./AI4SmallFarms_split_0.05/test_vis_pslg" \
    --out_json_folder "./AI4SmallFarms_split_0.05/test_pslg_json" \
    --draw_nodes \
    --out_edge_mask_folder "./AI4SmallFarms_split_0.05/test_edge_masks_w1" \
    --edge_mask_thickness 1 \
    --out_vertex_json_folder "./AI4SmallFarms_split_0.05/test_vertices"
    """
