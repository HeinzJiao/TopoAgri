"""
The code is adapted from https://github.com/spgriffin/polis
- 支持 pred 为“完整 COCO 字典”（与 GT 结构一致）
- 批量评估多个 place，并输出总体平均
- 显示每个图像参与计算的 polygon 对数 (N)
"""

import os
import json
import argparse
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from shapely import geometry
from shapely.geometry import Polygon
from pycocotools import mask as maskUtils
from pycocotools.coco import COCO


def bounding_box(points):
    """返回 [x_min, y_min, w, h] 的 bbox。"""
    bot_left_x, bot_left_y = float('inf'), float('inf')
    top_right_x, top_right_y = float('-inf'), float('-inf')
    for x, y in points:
        bot_left_x = min(bot_left_x, x)
        bot_left_y = min(bot_left_y, y)
        top_right_x = max(top_right_x, x)
        top_right_y = max(top_right_y, y)
    return [bot_left_x, bot_left_y, top_right_x - bot_left_x, top_right_y - bot_left_y]


def polis_one_side(coords, bndry):
    s = 0.0
    for pt in (geometry.Point(c) for c in coords[:-1]):  # skip last duplicate
        s += bndry.distance(pt)
    return s / float(2 * len(coords))


def compare_polys(poly_a, poly_b):
    bndry_a, bndry_b = poly_a.exterior, poly_b.exterior
    dist = polis_one_side(bndry_a.coords, bndry_b)
    dist += polis_one_side(bndry_b.coords, bndry_a)
    return dist


class PolisEval:
    def __init__(self, cocoGt=None, cocoDt=None):
        self.cocoGt = cocoGt
        self.cocoDt = cocoDt
        self._gts = defaultdict(list)
        self._dts = defaultdict(list)
        self.imgIds = list(sorted(self.cocoGt.imgs.keys()))

    def _prepare(self):
        gts = self.cocoGt.loadAnns(self.cocoGt.getAnnIds(imgIds=self.imgIds))
        dts = self.cocoDt.loadAnns(self.cocoDt.getAnnIds(imgIds=self.imgIds))
        self._gts.clear(); self._dts.clear()
        for gt in gts:
            self._gts[gt['image_id']].append(gt)
        for dt in dts:
            self._dts[dt['image_id']].append(dt)

    def _ann_poly_coords(self, ann):
        seg = ann.get('segmentation', [])
        if not isinstance(seg, list) or len(seg) == 0:
            return None
        flat = seg[0]
        if not flat:
            return None
        arr = np.asarray(flat, dtype=float).reshape(-1, 2)
        if arr.shape[0] < 3:
            return None
        return arr

    def evaluateImg(self, imgId, iou_thresh=0.5):
        gts = self._gts[imgId]
        dts = self._dts[imgId]

        if len(gts) == 0 or len(dts) == 0:
            return 0.0, 0

        gt_coords_list, dt_coords_list = [], []
        for gt in gts:
            coords = self._ann_poly_coords(gt)
            if coords is not None:
                gt_coords_list.append(coords)
        for dt in dts:
            coords = self._ann_poly_coords(dt)
            if coords is not None:
                dt_coords_list.append(coords)

        if len(gt_coords_list) == 0 or len(dt_coords_list) == 0:
            return 0.0, 0

        gt_bboxs = [bounding_box(coords) for coords in gt_coords_list]
        dt_bboxs = [bounding_box(coords) for coords in dt_coords_list]

        iscrowd = [0] * len(gt_bboxs)
        ious = maskUtils.iou(dt_bboxs, gt_bboxs, iscrowd)

        img_polis_sum = 0.0
        num_matches = 0
        for gi, gt_coords in enumerate(gt_coords_list):
            matched_idx = int(np.argmax(ious[:, gi])) if ious.shape[0] > 0 else -1
            if matched_idx >= 0:
                iou = float(ious[matched_idx, gi])
                if iou > iou_thresh:
                    polis_val = compare_polys(Polygon(gt_coords), Polygon(dt_coords_list[matched_idx]))
                    img_polis_sum += polis_val
                    num_matches += 1

        if num_matches == 0:
            return 0.0, 0
        return img_polis_sum / num_matches, num_matches

    def evaluate(self, show_progress=True):
        self._prepare()
        polis_tot = 0.0
        match_tot = 0
        num_valid_imgs = 0

        results = []

        iterator = tqdm(self.imgIds, desc="POLIS", leave=False) if show_progress else self.imgIds
        for imgId in iterator:
            img_avg, num_matches = self.evaluateImg(imgId)
            if num_matches > 0:
                polis_tot += img_avg
                match_tot += num_matches
                num_valid_imgs += 1
            results.append((imgId, img_avg, num_matches))

        if num_valid_imgs == 0:
            print("average polis: NaN (no valid matches)")
            return float('nan'), results

        polis_avg = polis_tot / num_valid_imgs
        print('average polis: %f' % (polis_avg))
        return polis_avg, results


def _load_pred_as_coco_like(gt_coco, pred_path):
    with open(pred_path, "r") as f:
        pred_obj = json.load(f)

    if isinstance(pred_obj, dict):
        dt_coco = COCO()
        dt_coco.dataset = pred_obj
        dt_coco.createIndex()
        return dt_coco
    else:
        gt_coco.dataset.setdefault("info", {})
        return gt_coco.loadRes(pred_obj)
    
    # places = ['CGDZ_8', 'CGDZ_10', 'CGHA_20', 'CGHA_21', 'CGHE_12', 'CGJC_22',
    #           'CGJN_15', 'CGJQ_14', 'CGLY_17', 'CGMY_8','CGSG_18', 'CGSH_12',
    #           'CGWH_17', 'CGZJ_21', 'CGZY_23']



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-dir", required=True, help="Directory containing GT COCO JSON files named as <place>.json.")
    parser.add_argument("--pred-dir", required=True, help="Directory containing prediction COCO JSON files named as <place>.json.")
    parser.add_argument("--places", nargs="+", required=True, help="Tile / place names to evaluate, e.g. 8_cambodia 12_cambodia.")
    args = parser.parse_args()

    gt_fmt = os.path.join(args.gt_dir, "{place}.json")
    pred_fmt = os.path.join(args.pred_dir, "{place}.json")

    per_place = []
    all_vals = []
    all_counts = []

    for place in args.places:
        print(f"==================={place}=======================")
        gt_path = gt_fmt.format(place=place)
        pred_path = pred_fmt.format(place=place)

        if not os.path.exists(gt_path):
            print(f"[WARN] GT not found: {gt_path} (skip)")
            continue
        if not os.path.exists(pred_path):
            print(f"[WARN] Pred not found: {pred_path} (skip)")
            continue

        gt_coco = COCO(gt_path)
        dt_coco = _load_pred_as_coco_like(gt_coco, pred_path)

        evaluator = PolisEval(gt_coco, dt_coco)
        avg_polis, results = evaluator.evaluate(show_progress=False)

        # 总结每张图
        total_matches = sum(n for _, _, n in results)
        per_place.append((place, avg_polis, total_matches))
        if not np.isnan(avg_polis):
            all_vals.append(avg_polis)
            all_counts.append(total_matches)

    # 输出
    print("\n=== Per-image POLIS ===")
    for place, v, n in per_place:
        s = "NaN" if (v is None or np.isnan(v)) else f"{v:.6f}"
        print(f"{place}: {s}  (N={n})")
    if len(all_vals) == 0:
        print("\nOverall average POLIS: NaN (no valid images)")
    else:
        overall = float(np.mean(all_vals))
        totalN = sum(all_counts)
        print(f"\nOverall average POLIS over {len(all_vals)} images: {overall:.6f}  (Total N={totalN})")
