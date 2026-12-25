#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Merge filtered whole-tile polygons along patch seams.

This is the third step of the B2PNet official-style patch polygon stitching
pipeline. It reads `{place}_whole_all_filter.json` files, detects seam-aligned
edges, splices matched polygons, and writes final `{place}.json` tile-level
COCO predictions.

Example:
    python tools/agricultural_parcel_extraction/B2PNet_official/2_Json_polygon_ponts_merge_final.py \
        --work-root /path/to/whole_Json \
        --places 8_cambodia 12_cambodia \
        --patch 256
"""

import json
import os
import argparse
from collections import defaultdict, deque
from typing import List, Tuple, Dict

import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

DEFAULT_PLACES = [
    "8_cambodia", "12_cambodia", "16_cambodia", "21_cambodia", "26_vietnam",
    "27_vietnam", "30_vietnam", "46_vietnam", "56_vietnam", "58_cambodia",
]

# ================== 可调参数 ==================
PATCH_SIZE    = 256      # 拼缝网格大小 512/256
SEAM_TOL      = 2.0      # 点到缝线的容差 (像素)
MIN_EDGE_LEN  = 15.0     # 参与判定的最短边长
OVERLAP_THR   = 0.70     # 重叠比例阈值（相对于较短边）
AREA_EPS      = 1e-8     # 极小碎片过滤
# ==============================================


# ----------------- COCO 读取（单 polygon） -----------------
def coco_load_polygons_single(coco_json):
    """
    读取 COCO，多边形仅取 segmentation[0]。
    自动修复无效几何；若修复为 MultiPolygon，取面积最大者。
    返回 items: [{'geom': Polygon, 'ann_id': int, 'category_id': int}, ...]
    """
    items = []
    for ann in coco_json.get("annotations", []):
        seg = ann.get("segmentation")
        if not seg or not isinstance(seg, list):
            continue
        poly = seg[0]
        if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
            continue
        xy = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        g = Polygon(xy)
        if not g.is_valid:
            g = g.buffer(0)
            if isinstance(g, MultiPolygon):
                g = max(g.geoms, key=lambda p: p.area)
        if g.is_empty or g.area <= AREA_EPS:
            continue
        items.append({
            "geom": g,
            "ann_id": ann.get("id", -1),
            "category_id": ann.get("category_id", 0)
        })
    return items


# ----------------- 基础工具 -----------------
def round_to_seam(val, patch_size=PATCH_SIZE):
    """把坐标四舍五入到最近的拼缝值（patch 的倍数）。"""
    return int(round(val / patch_size)) * patch_size

def interval_overlap(a1, a2, b1, b2):
    return max(0.0, min(a2, b2) - max(a1, b1))

def ccw_ring(poly: Polygon):
    """返回逆时针外环坐标（去掉首尾重复点）。"""
    g = orient(poly, sign=1.0)  # 逆时针
    pts = list(g.exterior.coords)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts

def walk_ccw(pts, start_exclusive, end_inclusive):
    """逆时针遍历：从 start_exclusive 的下一个点开始，到 end_inclusive（包含）。"""
    n = len(pts)
    out = []
    i = (start_exclusive + 1) % n
    while True:
        out.append(pts[i])
        if i == end_inclusive:
            break
        i = (i + 1) % n
    return out

def dedupe_collinear(coords, eps=1e-12):
    """去相邻重复点 + 去严格共线的中点，避免零长度边。"""
    # 去相邻重复
    tmp = []
    for p in coords:
        if not tmp or abs(tmp[-1][0]-p[0]) > eps or abs(tmp[-1][1]-p[1]) > eps:
            tmp.append(p)
    # 去三点共线
    if len(tmp) >= 3:
        def area2(a, b, c):
            return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        out = [tmp[0]]
        for i in range(1, len(tmp)-1):
            if abs(area2(tmp[i-1], tmp[i], tmp[i+1])) > eps:
                out.append(tmp[i])
        out.append(tmp[-1])
        tmp = out
    return tmp


# ----------------- 在缝线上提取满足判定的边 -----------------
def extract_seam_edges(geom: Polygon,
                       tol=SEAM_TOL,
                       patch_size=PATCH_SIZE,
                       min_edge_len=MIN_EDGE_LEN):
    """
    仅提取位于拼缝线上的水平/竖直边：
      - orient: 'v'|'h'
      - seam:   常数 seam 值（x 或 y）
      - interval: (a,b) 表示沿另一轴的范围
      - side:   'L'|'R'（竖缝）或 'T'|'B'（横缝），由重心相对缝线的方向决定
      - idxu, idxv: 该边在外环中的两端顶点索引（u->v 相邻，逆时针）
    """
    res = []
    pts = np.asarray(geom.exterior.coords, dtype=np.float64)  # 含闭合点
    if len(pts) <= 1:
        return res
    cx, cy = geom.centroid.x, geom.centroid.y
    n = len(pts) - 1  # 最后一个与第一个相同

    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[i+1]
        dx, dy = x2 - x1, y2 - y1

        # 竖直边（x 基本不变）
        if abs(dx) < 2.0:
            seam_x = round_to_seam(x1, patch_size)
            if abs(x1 - seam_x) <= tol and abs(x2 - seam_x) <= tol:
                a, b = sorted([y1, y2])
                L = b - a
                if L > min_edge_len:
                    side = 'L' if cx < seam_x else 'R'
                    res.append({
                        "orient": "v",
                        "seam": seam_x,
                        "interval": (a, b),
                        "length": L,
                        "side": side,
                        "idxu": i,
                        "idxv": (i+1) % n
                    })

        # 水平边（y 基本不变）
        if abs(dy) < 2.0:
            seam_y = round_to_seam(y1, patch_size)
            if abs(y1 - seam_y) <= tol and abs(y2 - seam_y) <= tol:
                a, b = sorted([x1, x2])
                L = b - a
                if L > min_edge_len:
                    side = 'T' if cy < seam_y else 'B'
                    res.append({
                        "orient": "h",
                        "seam": seam_y,
                        "interval": (a, b),
                        "length": L,
                        "side": side,
                        "idxu": i,
                        "idxv": (i+1) % n
                    })
    return res


# ----------------- 并查集 -----------------
class DSU:
    def __init__(self, n):
        self.p = list(range(n))
        self.r = [0]*n
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1
        return True


# ----------------- 在一个多边形上，找与给定 seam 匹配的边 -----------------
def find_edge_on_seam(poly: Polygon, orient_flag: str, seam_val: float,
                      interval: Tuple[float, float], tol=SEAM_TOL):
    pts = ccw_ring(poly)
    n = len(pts)
    a, b = interval if interval[0] <= interval[1] else (interval[1], interval[0])
    best = None  # (overlap, idx_u, idx_v)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i+1) % n]
        if orient_flag == 'v':
            if abs(x1 - seam_val) <= tol and abs(x2 - seam_val) <= tol:
                lo, hi = sorted([y1, y2])
                ov = interval_overlap(lo, hi, a, b)
                if ov > 0 and (best is None or ov > best[0]):
                    best = (ov, i, (i+1) % n)
        else:
            if abs(y1 - seam_val) <= tol and abs(y2 - seam_val) <= tol:
                lo, hi = sorted([x1, x2])
                ov = interval_overlap(lo, hi, a, b)
                if ov > 0 and (best is None or ov > best[0]):
                    best = (ov, i, (i+1) % n)
    return best


# ----------------- “按顶点序插入”：插入补段 T→…→S -----------------
def splice_by_edge_indices(base_poly: Polygon,
                           new_poly: Polygon,
                           base_uv,  # (Ub, Vb) 逆时针相邻 U->V
                           new_uv    # (Us, Vs) 逆时针相邻 S->T
                           ) -> Polygon:
    """
    在 base 的 U->V 之间，插入 new 的补段 T→…→S（不含缝线段 S→T），
    从而把 new 的“外侧整段”全部并入。
    """
    Ub, Vb = base_uv
    Us, Vs = new_uv

    L = ccw_ring(base_poly)
    R = ccw_ring(new_poly)
    nL, nR = len(L), len(R)

    assert (Vb - Ub) % nL == 1, "base U->V 必须相邻（逆时针）"
    assert (Vs - Us) % nR == 1, "new  S->T 必须相邻（逆时针）"

    # 关键：插入 new 的“补段”= T→…→S（绕外圈），而不是 seam 段 S→T
    seg_new_complement  = walk_ccw(R, Vs, Us)   # T → … → S（含 S）
    seg_base_complement = walk_ccw(L, Vb, Ub)   # V → … → U（含 U）

    seq = [L[Ub]] + seg_new_complement + [L[Vb]] + seg_base_complement
    seq = dedupe_collinear(seq)

    G = Polygon(seq)
    if not G.is_valid:
        G = G.buffer(0)
        if isinstance(G, MultiPolygon):
            G = max(G.geoms, key=lambda p: p.area)
    return G


# ----------------- 轻量后处理：缝线吸附 + 去重/去共线 + 严格 A-B-A 折返删除 -----------------
def snap_to_seams_coords(coords, patch=PATCH_SIZE, tol=SEAM_TOL):
    """将靠近拼缝的点吸附到精确缝线（x 或 y 为 patch 的整数倍）"""
    out = []
    for x, y in coords:
        rx = round(x / patch) * patch
        ry = round(y / patch) * patch
        if abs(x - rx) <= tol: x = rx
        if abs(y - ry) <= tol: y = ry
        out.append((float(x), float(y)))
    return out

def remove_adjacent_duplicates(coords, eps=1e-9):
    """相邻重复点去除（开环序列）"""
    if not coords: return coords
    out = [coords[0]]
    for p in coords[1:]:
        if (abs(out[-1][0]-p[0]) > eps) or (abs(out[-1][1]-p[1]) > eps):
            out.append(p)
    return out

def remove_strict_ABA(coords, eps=1e-9):
    """
    严格回折删除：若存在 A, B, A（邻接关系）则删除中点 B。
    要求 coords 为开环（不含重复闭合点）。
    """
    if len(coords) < 3:
        return coords
    pts = list(coords)
    changed = True
    while changed and len(pts) >= 3:
        changed = False
        n = len(pts)
        # 扫描每个中点 i，看 (i-1) 与 (i+1) 是否同一点
        to_delete = []
        for i in range(n):
            a = pts[(i-1) % n]
            b = pts[i]
            c = pts[(i+1) % n]
            if (abs(a[0]-c[0]) <= eps) and (abs(a[1]-c[1]) <= eps):
                # 检测到 A-B-A，标记删除 B(i)
                to_delete.append(i)
        if to_delete:
            # 为避免索引错乱，从大到小删除
            for i in sorted(set(to_delete), reverse=True):
                del pts[i]
            changed = True
    return pts

def postprocess_polygon_strict(poly: Polygon,
                               patch=PATCH_SIZE,
                               seam_tol=SEAM_TOL,
                               eps_dup=1e-9,
                               eps_col=1e-12):
    """
    吸附到缝线 -> 去重复+去共线 -> 严格 A-B-A 删除 -> 再去重复+去共线 -> 构造 Polygon
    """
    pts = ccw_ring(poly)
    if len(pts) < 3:
        return poly

    # 1) 缝线吸附
    pts = snap_to_seams_coords(pts, patch=patch, tol=seam_tol)
    # 2) 去重复 + 去共线
    pts = remove_adjacent_duplicates(pts, eps=eps_dup)
    pts = dedupe_collinear(pts, eps=eps_col)
    if len(pts) < 3:
        return Polygon(pts)

    # 3) 严格 A-B-A 回折删除（吸附后会变成严格相等）
    pts = remove_strict_ABA(pts, eps=eps_dup)

    # 4) 再次去重复 + 去共线
    pts = remove_adjacent_duplicates(pts, eps=eps_dup)
    pts = dedupe_collinear(pts, eps=eps_col)
    if len(pts) < 3:
        return Polygon(pts)

    G = Polygon(pts)
    if not G.is_valid:
        # 极少数情况下兜底修复
        G = G.buffer(0)
        if isinstance(G, MultiPolygon) and len(list(G.geoms)) > 0:
            G = max(G.geoms, key=lambda p: p.area)
    return G


# ----------------- 对一组（N>=2）逐个“按边插入”进行拼接 -----------------
def merge_group_by_splicing(items, group_indices: List[int],
                            seam_pairs: Dict[frozenset, dict],
                            overlap_thr=OVERLAP_THR, tol=SEAM_TOL):
    """
    items[i]['geom'] 是 Polygon；
    seam_pairs[{i,j}] 含 'orient','seam','interval' 等字段。
    每次都在“当前 merged”与“待插入 polygon”上现找 seam 边，避免索引失效。
    """
    if not group_indices:
        return None
    # 邻接表（仅此组内）
    adj = defaultdict(list)
    for key, info in seam_pairs.items():
        i, j = tuple(key)
        if i in group_indices and j in group_indices:
            adj[i].append((j, info))
            adj[j].append((i, info))

    # 以组内第一个面为起点
    root = group_indices[0]
    merged = items[root]['geom']
    visited = {root}
    q = deque([root])

    while q:
        u = q.popleft()
        for v, info in adj[u]:
            if v in visited:
                continue
            visited.add(v)
            q.append(v)

            orient_flag = info['orient']
            seam_val    = info['seam']
            a, b        = info['interval']

            # 在“当前 merged”上重新定位 seam 边 U→V
            e_base = find_edge_on_seam(merged, orient_flag, seam_val, (a, b), tol)
            if e_base is None:
                continue
            _, Ub, Vb = e_base

            # 在“待插入面 items[v]”上定位 seam 边 S→T
            e_new = find_edge_on_seam(items[v]['geom'], orient_flag, seam_val, (a, b), tol)
            if e_new is None:
                continue
            _, Us, Vs = e_new

            # 在 U→V 之间插入 new 的补段 T→…→S（把 new 的全部外侧顶点带入）
            merged = splice_by_edge_indices(merged, items[v]['geom'],
                                            base_uv=(Ub, Vb), new_uv=(Us, Vs))

    # ★ 仅当该组由 ≥3 个小多边形拼接而成时，做轻量后处理（吸附 + 去重/共线 + 严格 A-B-A）
    if len(group_indices) > 2:
        merged = postprocess_polygon_strict(
            merged,
            patch=PATCH_SIZE,
            seam_tol=SEAM_TOL,
            eps_dup=1e-9,
            eps_col=1e-12
        )

    return merged


# ----------------- 构建 seam_pairs + DSU 分组 -----------------
def build_pairs_and_groups(items):
    """
    提取每个多边形的 seam 边，按 (orient,seam) 分桶；两侧匹配重叠≥阈值则成对。
    返回：
      seam_pairs: {frozenset({i,j}): {'orient','seam','interval','ov','i','j','i_uv':(u,v),'j_uv':(u,v)}}
      groups: List[List[int]]  并查集得到的若干组
    """
    # 1) 提取 seam 边并分桶
    seam_bucket = defaultdict(list)  # key: (orient,seam) -> [(idx, edge), ...]
    for idx, it in enumerate(items):
        edges = extract_seam_edges(
            it["geom"],
            tol=SEAM_TOL,
            patch_size=PATCH_SIZE,
            min_edge_len=MIN_EDGE_LEN,
        )
        for e in edges:
            seam_bucket[(e["orient"], e["seam"])].append((idx, e))

    # 2) 在每条 seam 上两侧配对
    dsu = DSU(len(items))
    seam_pairs = {}

    for (orient, seam_val), lst in seam_bucket.items():
        if orient == "v":
            left  = [(i, e) for i, e in lst if e["side"] == "L"]
            right = [(i, e) for i, e in lst if e["side"] == "R"]
            for i, ei in left:
                a1, a2 = ei["interval"]; len_i = ei["length"]
                for j, ej in right:
                    b1, b2 = ej["interval"]; len_j = ej["length"]
                    ov = interval_overlap(a1, a2, b1, b2)
                    if ov >= OVERLAP_THR * min(len_i, len_j):
                        dsu.union(i, j)
                        key = frozenset({i, j})
                        if key not in seam_pairs or ov > seam_pairs[key]["ov"]:
                            seam_pairs[key] = {
                                "orient": orient,
                                "seam": seam_val,
                                "interval": (max(min(a1, a2), min(b1, b2)),
                                             min(max(a1, a2), max(b1, b2))),
                                "ov": ov,
                                "i": i, "j": j,
                                "i_uv": (ei["idxu"], ei["idxv"]),
                                "j_uv": (ej["idxu"], ej["idxv"]),
                            }
        else:  # 'h'
            top    = [(i, e) for i, e in lst if e["side"] == "T"]
            bottom = [(i, e) for i, e in lst if e["side"] == "B"]
            for i, ei in top:
                a1, a2 = ei["interval"]; len_i = ei["length"]
                for j, ej in bottom:
                    b1, b2 = ej["interval"]; len_j = ej["length"]
                    ov = interval_overlap(a1, a2, b1, b2)
                    if ov >= OVERLAP_THR * min(len_i, len_j):
                        dsu.union(i, j)
                        key = frozenset({i, j})
                        if key not in seam_pairs or ov > seam_pairs[key]["ov"]:
                            seam_pairs[key] = {
                                "orient": orient,
                                "seam": seam_val,
                                "interval": (max(min(a1, a2), min(b1, b2)),
                                             min(max(a1, a2), max(b1, b2))),
                                "ov": ov,
                                "i": i, "j": j,
                                "i_uv": (ei["idxu"], ei["idxv"]),
                                "j_uv": (ej["idxu"], ej["idxv"]),
                            }

    # 3) DSU -> 组
    gid = defaultdict(list)
    for i in range(len(items)):
        gid[dsu.find(i)].append(i)
    groups = list(gid.values())
    return seam_pairs, groups


# ----------------- 导出 COCO -----------------
def export_coco(polys: List[Polygon], img_info, categories, out_path):
    out = {
        "images": [img_info],
        "type": "instance",
        "categories": categories,
        "annotations": []
    }
    ann_id = 0
    for G in polys:
        if G.is_empty:
            continue
        ext = np.asarray(G.exterior.coords, dtype=np.float64)
        if len(ext) < 4:
            continue
        ext = ext[:-1]  # 去首尾重复
        x0, y0 = ext[:, 0].min(), ext[:, 1].min()
        x1, y1 = ext[:, 0].max(), ext[:, 1].max()
        w, h = x1 - x0, y1 - y0

        out["annotations"].append({
            "segmentation": [ext.flatten().tolist()],
            "area": float(G.area),
            "bbox": [float(x0), float(y0), float(w), float(h)],
            "category_id": 0,
            "id": ann_id,
            "iscrowd": 0,
            "ignore": 0,
            "image_id": img_info["id"]
        })
        ann_id += 1

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(out['annotations'])} polygons -> {out_path}")


# ----------------- 主流程 -----------------
def main(in_json: str, out_json: str):
    coco = json.load(open(in_json, "r"))
    assert len(coco["images"]) >= 1, "images 为空"
    img_info = coco["images"][0]
    categories = coco.get("categories", [{"id": 0, "name": "CultivatedLand"}])

    items = coco_load_polygons_single(coco)
    print(f"Loaded {len(items)} polygons")

    seam_pairs, groups = build_pairs_and_groups(items)
    print(f"Groups: {len(groups)}, seam_pairs: {len(seam_pairs)}")

    merged_geoms = []
    for idxs in groups:
        if len(idxs) == 1:
            G = items[idxs[0]]["geom"]
        else:
            G = merge_group_by_splicing(items, idxs, seam_pairs,
                                        overlap_thr=OVERLAP_THR, tol=SEAM_TOL)
            if G is None:
                # 兜底：把该组直接 union（极少触发）
                G = unary_union([items[i]["geom"] for i in idxs])

        if isinstance(G, Polygon):
            merged_geoms.append(G)
        elif isinstance(G, MultiPolygon):
            merged_geoms.extend(list(G.geoms))

    export_coco(merged_geoms, img_info, categories, out_json)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stitch polygons along tile seams by vertex-splicing")
    parser.add_argument("--input",
                        default=None,
                        help="Optional single input COCO JSON. If set, --output is required.")
    parser.add_argument("--output",
                        default=None,
                        help="Optional single output COCO JSON. Required with --input.")
    parser.add_argument("--work-root",
                        default="./outputs/ai4smallfarms_M5/test_overlap_512_256/ddim/B2PNet_official/whole_Json",
                        help="Directory containing step-1 filtered JSON files.")
    parser.add_argument("--places", nargs="+", default=DEFAULT_PLACES,
                        help="Tile names to process in batch mode.")
    parser.add_argument("--input-suffix", default="_whole_all_filter.json",
                        help="Input file suffix appended to each place name in batch mode.")
    parser.add_argument("--output-suffix", default=".json",
                        help="Output file suffix appended to each place name in batch mode.")
    parser.add_argument("--patch", type=int, default=PATCH_SIZE, help="Patch seam grid size.")
    parser.add_argument("--tol", type=float, default=SEAM_TOL, help="Seam-line tolerance in pixels.")
    parser.add_argument("--min_edge", type=float, default=MIN_EDGE_LEN, help="Minimum seam edge length.")
    parser.add_argument("--overlap", type=float, default=OVERLAP_THR, help="Interval overlap ratio threshold.")
    args = parser.parse_args()

    globals()["PATCH_SIZE"] = args.patch
    globals()["SEAM_TOL"] = args.tol
    globals()["MIN_EDGE_LEN"] = args.min_edge
    globals()["OVERLAP_THR"] = args.overlap

    if args.input or args.output:
        if not (args.input and args.output):
            raise ValueError("--input and --output must be used together.")
        main(args.input, args.output)
    else:
        for place in args.places:
            print(f"==================== {place} ====================")
            in_json = os.path.join(args.work_root, f"{place}{args.input_suffix}")
            out_json = os.path.join(args.work_root, f"{place}{args.output_suffix}")
            main(in_json, out_json)
