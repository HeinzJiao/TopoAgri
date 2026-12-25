#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filter overlapping whole-tile polygons for B2PNet official-style stitching.

This is the second step of the patch polygon stitching pipeline. It reads
`{place}_whole_all.json` files from step 0, removes highly overlapping duplicate
polygons by greedy area ordering, and writes `{place}_whole_all_filter.json`.

Example:
    python tools/agricultural_parcel_extraction/B2PNet_official/1_filter_all_json.py \
        --work-root /path/to/whole_Json \
        --places 8_cambodia 12_cambodia \
        --ratio 0.1
"""

import os, json, argparse
import numpy as np
from typing import List, Tuple
from shapely.geometry import Polygon, MultiPolygon
from shapely.prepared import prep

AREA_EPS = 1e-8

DEFAULT_PLACES = [
    "8_cambodia", "12_cambodia", "16_cambodia", "21_cambodia", "26_vietnam",
    "27_vietnam", "30_vietnam", "46_vietnam", "56_vietnam", "58_cambodia",
]


from shapely.geometry import Polygon, MultiPolygon, GeometryCollection
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.validation import explain_validity

# 兼容 Shapely 1.8 / 2.x 的 make_valid
try:
    from shapely.validation import make_valid as _make_valid
except Exception:
    from shapely import make_valid as _make_valid

AREA_EPS = 1e-8

def _clean_ring(coords):
    """coords: list/ndarray(flat) -> ndarray (K,2) 清洗后的环"""
    a = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    # 去 NaN/Inf
    m = ~np.isnan(a).any(1) & ~np.isinf(a).any(1)
    a = a[m]
    # 去连续重复点
    if len(a) >= 2:
        keep = np.ones(len(a), dtype=bool)
        keep[1:] = np.any(np.diff(a, axis=0) != 0, axis=1)
        a = a[keep]
    # 去掉最后一个与第一个重复的闭合点
    if len(a) >= 2 and np.allclose(a[0], a[-1]):
        a = a[:-1]
    return a

def _safe_polygon_from_ring(ring_xy):
    """单个 ring -> 尽量返回合法 Polygon（失败则返回空 Polygon）"""
    ring_xy = _clean_ring(ring_xy)
    if len(ring_xy) < 3:
        return Polygon()  # 空
    g = Polygon(ring_xy)
    if not g.is_valid:
        try:
            g = _make_valid(g)
        except Exception:
            # 兜底再试一次轻微缓冲
            try:
                g = g.buffer(0)
            except Exception:
                # 实在不行就放弃
                return Polygon()
    # 可能返回 Multi/GC，取最大 polygon
    if isinstance(g, (MultiPolygon, GeometryCollection)):
        polys = [p for p in getattr(g, 'geoms', []) if isinstance(p, Polygon)]
        if not polys:
            return Polygon()
        g = max(polys, key=lambda p: p.area)
    # 过滤掉极小/空
    if g.is_empty or g.area <= AREA_EPS:
        return Polygon()
    return g

def load_coco_polys(path):
    coco = json.load(open(path, "r"))
    assert coco.get("images"), "images 为空"
    img_info = coco["images"][0]
    cats = coco.get("categories", [{"id": 0, "name": "CultivatedLand"}])

    items = []
    for ann in coco.get("annotations", []):
        seg = ann.get("segmentation")
        if seg is None:
            continue

        # 仅处理 polygon 类型（list of list）；RLE 可自行扩展解码
        if not isinstance(seg, list):
            continue

        # seg 可能是多个 ring（COCO 多多边形通常每个 ring 就是一块，不带洞）
        polys = []
        for ring in seg:
            if not isinstance(ring, list) or len(ring) < 6:
                continue
            g = _safe_polygon_from_ring(ring)
            if not g.is_empty and g.area > AREA_EPS:
                polys.append(g)

        if not polys:
            continue

        # 可选：把多个 ring union；也可直接取最大者
        try:
            g = unary_union(polys) if len(polys) > 1 else polys[0]
        except Exception:
            # union 失败则取最大者
            g = max(polys, key=lambda p: p.area)

        if isinstance(g, (MultiPolygon, GeometryCollection)):
            subs = [p for p in getattr(g, 'geoms', []) if isinstance(p, Polygon)]
            if not subs:
                continue
            g = max(subs, key=lambda p: p.area)

        if g.is_empty or g.area <= AREA_EPS:
            continue

        minx, miny, maxx, maxy = g.bounds
        items.append({
            "geom": g,
            "area": float(g.area),
            "bbox": (minx, miny, maxx, maxy),
            "ann_id": ann.get("id", -1),
            "category_id": ann.get("category_id", 0),
        })
    return coco, img_info, cats, items




def load_coco_polys_(path):
    coco = json.load(open(path, "r"))
    assert coco.get("images"), "images 为空"
    img_info = coco["images"][0]
    cats = coco.get("categories", [{"id":0,"name":"CultivatedLand"}])

    items = []
    for ann in coco.get("annotations", []):
        seg = ann.get("segmentation")
        if not seg or not isinstance(seg, list): 
            continue
        poly = seg[0]
        if not isinstance(poly, list) or len(poly) < 6:
            continue
        xy = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        g = Polygon(xy)
        if not g.is_valid:
            g = g.buffer(0)
        if isinstance(g, MultiPolygon):
            # 也可以改成展开全部子面
            g = max(g.geoms, key=lambda p: p.area) if len(g.geoms) else Polygon()
        if g.is_empty or g.area <= AREA_EPS:
            continue
        minx, miny, maxx, maxy = g.bounds
        items.append({
            "geom": g,
            "area": float(g.area),
            "bbox": (minx, miny, maxx, maxy),
            "ann_id": ann.get("id", -1),
            "category_id": ann.get("category_id", 0),
        })
    return coco, img_info, cats, items

# ---- 可选 R-tree （若未安装 rtree 则用列表备选） ----
class SpatialIndex:
    def __init__(self):
        try:
            from rtree import index  # pip install rtree
            self._use_rtree = True
            p = index.Property()
            p.interleaved = True
            self._idx = index.Index(properties=p)
        except Exception:
            self._use_rtree = False
            self._boxes = []   # (minx,miny,maxx,maxy)
    def insert(self, i, bounds):
        if self._use_rtree:
            self._idx.insert(i, bounds)
        else:
            self._boxes.append((i, bounds))
    def query(self, bounds):
        if self._use_rtree:
            return list(self._idx.intersection(bounds))
        # 朴素 bbox 过滤（很快，因只对 kept 集合做）
        minx,miny,maxx,maxy = bounds
        hits = []
        for i,(j,(a,b,c,d)) in enumerate(self._boxes):
            if not (c < minx or a > maxx or d < miny or b > maxy):
                hits.append(j)
        return [h for h,_ in self._boxes] if False else [j for j,(a,b,c,d) in self._boxes
            if not (c < minx or a > maxx or d < miny or b > maxy)]

def export_coco(out_path, img_info, cats, geoms):
    out = {
        "images": [img_info],
        "type": "instance",
        "categories": cats,
        "annotations": []
    }
    ann_id = 0
    for g in geoms:
        if g.is_empty: 
            continue
        ext = np.asarray(g.exterior.coords, dtype=np.float64)
        if len(ext) < 4:
            continue
        ext = ext[:-1]
        x0,y0 = ext[:,0].min(), ext[:,1].min()
        x1,y1 = ext[:,0].max(), ext[:,1].max()
        w,h = x1-x0, y1-y0
        out["annotations"].append({
            "segmentation": [ext.flatten().tolist()],
            "area": float(g.area),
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

def filter_by_overlap(items, ratio=0.1):
    """
    贪心从大到小保留；若 candidate 与任一已保留几何的交叠面积 > ratio*min(area_small, area_big)，
    则删除较小者（这里 candidate 总不大于 kept，因为我们从大到小遍历）。
    """
    # 从大到小排序
    order = sorted(range(len(items)), key=lambda i: items[i]["area"], reverse=True)

    kept_geoms = []           # shapely Polygon 列表
    kept_preps = []           # prepared 几何（用于 intersects 加速）
    kept_areas = []
    kept_bounds = []
    index = SpatialIndex()

    for idx in order:
        g = items[idx]["geom"]
        a = items[idx]["area"]
        bounds = items[idx]["bbox"]

        # 先用 R-tree / bbox 过滤，找可能相交的“已保留”几何
        cand_ids = []
        if hasattr(index, "_use_rtree") and index._use_rtree:
            cand_ids = index.query(bounds)
        else:
            # 简化版：线性过滤已保留 bbox（对 kept 数量一般也很快）
            for j,(minx,miny,maxx,maxy) in enumerate(kept_bounds):
                if not (maxx < bounds[0] or minx > bounds[2] or maxy < bounds[1] or miny > bounds[3]):
                    cand_ids.append(j)

        discard = False
        for j in cand_ids:
            # 先快速 intersects，再精确 intersection.area
            if not kept_preps[j].intersects(g):
                continue
            inter = kept_geoms[j].intersection(g)
            if inter.is_empty:
                continue
            inter_a = float(inter.area)
            if inter_a > ratio * min(a, kept_areas[j]):
                discard = True
                break

        if discard:
            continue

        # 通过：加入 kept
        k = len(kept_geoms)
        kept_geoms.append(g)
        kept_preps.append(prep(g))
        kept_areas.append(a)
        kept_bounds.append(bounds)
        index.insert(k, bounds)

    return kept_geoms

def main(in_json, out_json, ratio):
    coco, img_info, cats, items = load_coco_polys(in_json)
    print(f"Loaded {len(items)} polygons")
    kept = filter_by_overlap(items, ratio=ratio)
    print(f"Kept {len(kept)} polygons (ratio={ratio})")
    export_coco(out_json, img_info, cats, kept)

def parse_args():
    parser = argparse.ArgumentParser("Remove overlapping polygons by area dominance.")
    parser.add_argument(
        "--work-root",
        default="./outputs/ai4smallfarms_M5/test_overlap_512_256/ddim/B2PNet_official/whole_Json",
        help="Directory containing step-0 whole-tile JSON files.",
    )
    parser.add_argument(
        "--places",
        nargs="+",
        default=DEFAULT_PLACES,
        help="Tile names to process.",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.1,
        help="Overlap threshold relative to the smaller polygon area.",
    )
    parser.add_argument(
        "--input-suffix",
        default="_whole_all.json",
        help="Input file suffix appended to each place name.",
    )
    parser.add_argument(
        "--output-suffix",
        default="_whole_all_filter.json",
        help="Output file suffix appended to each place name.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    for place in args.places:
        print(f"==================== {place} ====================")
        in_json = os.path.join(args.work_root, f"{place}{args.input_suffix}")
        out_json = os.path.join(args.work_root, f"{place}{args.output_suffix}")
        main(in_json, out_json, args.ratio)
