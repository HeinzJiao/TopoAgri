"""Shared boundary graph construction, simplification and visualization."""

import json

import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString
from shapely.ops import polygonize, unary_union


def load_pred_vertices(json_path):
    with open(json_path, 'r') as f:
        arr = json.load(f)
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    return np.asarray(arr, dtype=np.int32)


def build_global_segments(L, include_frame=True):
    """
    Build unit grid segments from label transitions in a multi-class map.
    """
    H, W = L.shape
    segs = []

    # Vertical segments from horizontal label changes.
    diff_v = (L[:, 1:] != L[:, :-1])
    ys, xs = np.where(diff_v)
    for y, x in zip(ys, xs + 1):
        segs.append(((int(x), int(y)), (int(x), int(y + 1))))

    # Horizontal segments from vertical label changes.
    diff_h = (L[1:, :] != L[:-1, :])
    ys, xs = np.where(diff_h)
    for y, x in zip(ys + 1, xs):
        segs.append(((int(x), int(y)), (int(x + 1), int(y))))

    if include_frame:
        # Top and bottom image frame.
        for x in range(W):
            segs.append(((x, 0), (x + 1, 0)))
            segs.append(((x, H), (x + 1, H)))
        # Left and right image frame.
        for y in range(H):
            segs.append(((0, y), (0, y + 1)))
            segs.append(((W, y), (W, y + 1)))

    return segs


def polygonize_from_segments(segments):
    ls = [LineString([p0, p1]) for (p0, p1) in segments]
    mls = MultiLineString(ls)
    merged = unary_union(mls)
    return list(polygonize(merged))


def compute_vertex_degrees(segments):
    deg = {}
    for (p0, p1) in segments:
        p0 = tuple(p0)
        p1 = tuple(p1)
        deg[p0] = deg.get(p0, 0) + 1
        deg[p1] = deg.get(p1, 0) + 1
    return deg


def structural_corners_from_degrees(deg_dict):
    return {k for k, v in deg_dict.items() if v != 2}


def collect_boundary_vertices(segments, H, W, include_frame=True):
    vs = set()
    for (p0, p1) in segments:
        vs.add((int(p0[0]), int(p0[1])))
        vs.add((int(p1[0]), int(p1[1])))

    if include_frame:
        for x in range(0, W + 1):
            vs.add((x, 0))
            vs.add((x, H))
        for y in range(0, H + 1):
            vs.add((0, y))
            vs.add((W, y))

    arr = np.array(list(vs), dtype=np.int32)
    return arr, vs


def snap_points_to_boundary(pred_xy, boundary_xy, dist_thresh=3.0):
    if pred_xy.shape[0] == 0 or boundary_xy.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int32), set()
    tree = cKDTree(boundary_xy.astype(np.float32))
    d, idx = tree.query(pred_xy.astype(np.float32), k=1)
    keep = d <= float(dist_thresh)
    snapped = boundary_xy[idx[keep]]
    snapped_set = {(int(x), int(y)) for x, y in snapped}
    snapped_arr = np.array(list(snapped_set), dtype=np.int32)
    return snapped_arr, snapped_set


def make_canvas(H, W, scale=2):
    """Create a white canvas that also covers the grid border at `H` and `W`."""
    canvas = np.ones(( (H+1)*scale, (W+1)*scale, 3 ), dtype=np.uint8) * 255
    return canvas


def _to_img_pt(x, y, scale):
    return (int(x*scale), int(y*scale))


def draw_segments(canvas, segments, color=(0,0,0), thickness=1, scale=2):
    """Draw a list of grid-aligned segments."""
    for (p0, p1) in segments:
        x0,y0 = p0; x1,y1 = p1
        cv2.line(canvas, _to_img_pt(x0,y0,scale), _to_img_pt(x1,y1,scale), color, thickness, lineType=cv2.LINE_AA)


def draw_points(canvas, pts_xy, color, radius=2, scale=2):
    """Draw integer grid points or pixel points."""
    for x,y in pts_xy:
        cv2.circle(canvas, _to_img_pt(int(x), int(y), scale), radius, color, -1, lineType=cv2.LINE_AA)


def break_segments_into_polylines(segments, struct_corners):
    """
    Split an undirected segment set into polylines at structural corners.
    """
    from collections import defaultdict, deque

    # Build the adjacency map and undirected edge set.
    adj = defaultdict(set)
    edges = set()
    for (x1, y1), (x2, y2) in segments:
        a = (int(x1), int(y1))
        b = (int(x2), int(y2))
        if a == b:
            continue
        adj[a].add(b)
        adj[b].add(a)
        e = frozenset((a, b))
        edges.add(e)

    # Vertex degree table.
    deg = {v: len(nbs) for v, nbs in adj.items()}
    struct_corners = set((int(x), int(y)) for (x, y) in struct_corners)

    visited = set()  # Visited undirected edges.
    polylines = []

    def next_unvisited_neighbor(u, prev=None):
        """Return one unvisited neighbor of `u` other than `prev`, if any."""
        for w in adj[u]:
            if prev is not None and w == prev:
                continue
            if frozenset((u, w)) not in visited:
                return w
        return None

    def walk_path(start, nb):
        """
        Walk along unvisited edges until a structural corner or endpoint is hit.
        """
        path = [start, nb]
        visited.add(frozenset((start, nb)))
        prev, cur = start, nb

        while True:
            # Stop when reaching a structural corner away from the start.
            if (cur in struct_corners or deg.get(cur, 0) != 2) and cur != start:
                break
            # Otherwise continue along the only remaining unvisited edge.
            nxt = next_unvisited_neighbor(cur, prev)
            if nxt is None:
                # No continuation is available.
                break
            visited.add(frozenset((cur, nxt)))
            path.append(nxt)
            prev, cur = cur, nxt

            # Stop when the walk closes a loop.
            if cur == start:
                break

        # Keep only non-trivial paths.
        if len(path) >= 2:
            polylines.append(path)

    # Pass 1: start from structural corners to cover open chains first.
    for v in adj.keys():
        if deg.get(v, 0) != 2 or v in struct_corners:
            for nb in list(adj[v]):
                e = frozenset((v, nb))
                if e in visited:
                    continue
                walk_path(v, nb)

    # Pass 2: process any remaining pure cycles.
    for e in list(edges):
        if e in visited:
            continue
        a, b = tuple(e)
        # Start from one remaining edge and walk around the cycle.
        path = [a, b]
        visited.add(frozenset((a, b)))
        prev, cur = a, b

        while True:
            nxt = next_unvisited_neighbor(cur, prev)
            if nxt is None:
                # Stop if the walk unexpectedly ends before closing the loop.
                break
            visited.add(frozenset((cur, nxt)))
            path.append(nxt)
            prev, cur = cur, nxt
            if cur == a:
                # The cycle is closed.
                break

        if len(path) >= 2:
            polylines.append(path)

    return polylines


def simplify_polyline_by_angle(
    flat_coords,
    angle_thresh_deg = 2.0,
    closed = True,          # Keep True for closed rings without duplicated endpoints.
    protected = None,  # {(x, y), ...} points protected on the integer grid
    max_passes = 10,
):
    """
    Merge nearly collinear adjacent edges by removing the middle vertex.

    Args:
        flat_coords: Flattened coordinates for either a ring or an open polyline.
        closed: Treat the input as a closed ring without duplicating endpoints.
        protected: Optional set of integer-grid points that must be preserved.
        max_passes: Safety cap for the iterative angle-based simplification.

    Returns:
        Flattened coordinates in the same format, still without endpoint
        duplication.
    """
    pts = np.asarray(flat_coords, dtype=np.float32).reshape(-1, 2)
    min_n = 3 if closed else 2
    if pts.shape[0] <= min_n:
        return flat_coords

    prot = set() if protected is None else {
        (int(round(x)), int(round(y))) for (x, y) in protected
    }

    cos_thr = float(np.cos(np.deg2rad(angle_thresh_deg)))

    def _unit(v):
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-9 else None

    for _ in range(max_passes):
        m = pts.shape[0]
        if m <= min_n:
            break

        keep = np.ones(m, dtype=bool)
        changed = False

        # For closed rings, every point can be tested as a middle vertex.
        idxs = range(m) if closed else range(1, m - 1)
        for i in idxs:
            if not keep[i]:
                continue

            ip = (i - 1) % m if closed else i - 1
            inx = (i + 1) % m if closed else i + 1
            if ip < 0 or inx >= m:     # Preserve open-polyline endpoints.
                continue

            b = pts[i]
            # Never remove protected points.
            if (int(round(b[0])), int(round(b[1]))) in prot:
                continue

            a, c = pts[ip], pts[inx]
            u1, u2 = _unit(b - a), _unit(c - b)
            if u1 is None or u2 is None:
                # Remove the middle point when a zero-length edge appears.
                keep[i] = False
                changed = True
                continue

            # Merge when adjacent edges are almost collinear and point forward.
            if float(np.clip(u1.dot(u2), -1.0, 1.0)) >= cos_thr:
                keep[i] = False
                changed = True

        if not changed:
            break
        pts = pts[keep]

    # Keep the existing convention: no duplicated first/last point.
    return pts.reshape(-1).astype(
        type(flat_coords[0]) if len(flat_coords) > 0 else np.float32
    ).tolist()


def bbox_from_xy(poly_xy):
    xs = [p[0] for p in poly_xy]
    ys = [p[1] for p in poly_xy]
    x0, y0 = float(min(xs)), float(min(ys))
    x1, y1 = float(max(xs)), float(max(ys))
    return [x0, y0, x1 - x0, y1 - y0]


def polygon_from_face(face_poly):
    ext = list(face_poly.exterior.coords)
    if len(ext) <= 3:
        return None
    if ext[0] == ext[-1]:
        ext = ext[:-1]
    exterior = np.array(ext, dtype=np.float32).round().astype(np.int32)

    holes = []
    for ring in face_poly.interiors:
        coords = list(ring.coords)
        if len(coords) <= 3:
            continue
        if coords[0] == coords[-1]:
            coords = coords[:-1]
        holes.append(np.array(coords, dtype=np.float32).round().astype(np.int32))

    return {"exterior": exterior, "interiors": holes}


def draw_circle_points_on_canvas(canvas, points_xy, color, radius):
    h, w = canvas.shape[:2]
    bgr = tuple(int(v) for v in color)
    radius = int(radius)
    for x, y in points_xy:
        ix, iy = int(x), int(y)
        if 0 <= iy < h and 0 <= ix < w:
            cv2.circle(canvas, (ix, iy), radius, bgr, -1, lineType=cv2.LINE_AA)
    return canvas
