#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
efficient_segmentation_eval_places.py (支持“预测为完整COCO结构”)
- 兼容两种预测文件格式：
  A) COCO results 列表（常见提交格式）
  B) 完整 COCO 数据集结构（含 images/categories/annotations，可只含一张图）
- 每个 place：逐 IoU 打印 Precision/Recall/F1，并输出对 IoU 的均值
- 预测无 score 时自动只跑 score>=0.0
- 输出“最终 Micro 平均”与“最终 Macro 平均”（跨 place）
"""

import os
import json
import argparse
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as maskUtils


# ---------------- 工具函数 ----------------

def encode_segms(segms, height, width):
    """
    将一条标注里的 segmentation（可能是 polygon 列表或 RLE dict）
    统一编码为 RLE dict（counts 为 str），返回列表（与输入等长）。
    """
    encoded = []
    for segm in segms:
        if isinstance(segm, dict):
            counts = segm.get("counts")
            if isinstance(counts, bytes):
                counts = counts.decode("utf-8")
            encoded.append({"counts": counts, "size": segm.get("size", [height, width])})
        elif isinstance(segm, list):
            rles = maskUtils.frPyObjects(segm, height, width)
            if isinstance(rles, list):
                encoded.append(maskUtils.merge(rles))
            else:
                encoded.append(rles)
        else:
            raise ValueError(f"Unsupported segmentation type: {type(segm)}")
    return encoded


def coerce_predictions(pred_path, infos):
    """
    将预测文件统一“折叠”为 COCO results 列表：
      [{"image_id": id, "segmentation": <poly或RLE>, "score": <float或缺省>}, ...]
    - pred 可以是 list（COCO results）或 dict（完整 COCO 结构）。
    - infos: {img_id: (h, w)}，来自 GT 的图像尺寸，用于过滤陌生的 image_id。
    返回：results_list, has_score(boolean)
    """
    with open(pred_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    results = []
    if isinstance(raw, list):
        # 直接就是 COCO results
        for ann in raw:
            img_id = ann["image_id"]
            if img_id in infos and "segmentation" in ann:
                results.append({
                    "image_id": img_id,
                    "segmentation": ann["segmentation"],
                    "score": ann.get("score", None)
                })
    elif isinstance(raw, dict):
        # 完整 COCO 结构：取 annotations
        anns = raw.get("annotations", [])
        for ann in anns:
            img_id = ann["image_id"]
            if img_id in infos and "segmentation" in ann:
                results.append({
                    "image_id": img_id,
                    "segmentation": ann["segmentation"],
                    "score": ann.get("score", None)
                })
    else:
        raise ValueError("预测文件既不是 list 也不是 dict，无法解析。")

    has_score = any(a.get("score") is not None for a in results)
    return results, has_score


def batch_eval(args):
    """
    对一组图像批量评测，返回每个 IoU 阈值的 (tp, fp, fn) 累加。
    args: (batch_ids, gt_rles_by_img, pred_rles_by_img, iou_thrs)
    """
    batch_ids, gt_rles_by_img, pred_rles_by_img, iou_thrs = args
    agg = {thr: [0, 0, 0] for thr in iou_thrs}  # tp, fp, fn

    for img_id in batch_ids:
        gt = gt_rles_by_img.get(img_id, [])
        pd = pred_rles_by_img.get(img_id, [])

        # 空预测：全算 FN
        if not pd:
            for thr in iou_thrs:
                agg[thr][2] += len(gt)
            continue

        # 空 GT：全算 FP
        if not gt:
            for thr in iou_thrs:
                agg[thr][1] += len(pd)
            continue

        iscrowd = [0] * len(gt)  # 如有 crowd，可换成真实标记
        iou_mat = maskUtils.iou(pd, gt, iscrowd)  # shape: (P, G)

        for thr in iou_thrs:
            tp = fp = 0
            matched = np.zeros(len(gt), dtype=bool)
            # 逐预测贪心匹配（pd 顺序外部已按 score 降序）
            for i in range(len(pd)):
                row = iou_mat[i].copy()
                row[matched] = -1.0
                j = int(row.argmax())
                if j >= 0 and row[j] >= thr:
                    tp += 1
                    matched[j] = True
                else:
                    fp += 1
            fn = int((~matched).sum())
            agg[thr][0] += tp
            agg[thr][1] += fp
            agg[thr][2] += fn

    return agg


def metrics_from_counts(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


# ---------------- 主流程 ----------------

def evaluate_places(places, gt_root, pred_root,
                    iou_thrs=(0.5, 0.75, 0.9),
                    score_thrs=(0.0,),
                    batch_size=50,
                    nthreads=None):
    """
    对多个 place 评测并打印结果。
    返回：
      - global_totals: {score_thr: {iou_thr: [tp,fp,fn]}}  （Micro 聚合用）
      - per_place_totals: {score_thr: {place: {iou_thr: [tp,fp,fn]}}} （Macro 聚合用）
      - global_score_thrs: 实际参与汇总的 score 阈值集合
      - iou_thrs: IoU 阈值元组
    """
    if nthreads is None:
        nthreads = multiprocessing.cpu_count()

    global_totals = {}    # Micro：{score_thr: {iou_thr: [tp,fp,fn]}}
    per_place_totals = {} # Macro：{score_thr: {place: {iou_thr: [tp,fp,fn]}}}
    global_score_thrs = set()




    for place in places:
        # place = "tile_r2_c2"
        print(f"\n================ {place} ================")
        gt_path   = os.path.join(gt_root,   place + ".json")

        # pred_path = os.path.join(pred_root, place + "_offset.json")
        pred_path = os.path.join(pred_root, place + ".json")
        coco = COCO(gt_path)
        img_ids = coco.getImgIds()
        infos = {img["id"]: (img["height"], img["width"]) for img in coco.loadImgs(img_ids)}

        # 1) 预解码 GT（一次）
        gt_rles = {}
        for img_id in img_ids:
            h, w = infos[img_id]
            anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id]))
            segs = [ann["segmentation"] for ann in anns]
            gt_rles[img_id] = encode_segms(segs, h, w)

        # 2) 读取预测（兼容两种格式），并按 image_id 聚合 (score, rle)
        results, has_score = coerce_predictions(pred_path, infos)
        score_thrs_effective = (0.0,) if not has_score else tuple(score_thrs)
        global_score_thrs.update(score_thrs_effective)

        preds_by_img = {}
        for ann in results:
            img_id = ann["image_id"]
            h, w = infos[img_id]
            rle = encode_segms([ann["segmentation"]], h, w)[0]  # 再保稳一次
            s = ann.get("score", 1.0 if has_score else None)
            preds_by_img.setdefault(img_id, []).append((s, rle))

        # 3) 对每个 score 阈值：构建“已过滤且按分数降序”的 RLE 列表，评测并打印
        for sthr in score_thrs_effective:
            pred_rles = {}
            for img_id, lst in preds_by_img.items():
                if has_score:
                    kept = [r for (s, r) in sorted(lst, key=lambda x: (x[0] if x[0] is not None else -1), reverse=True)
                            if (s is not None and s >= sthr)]
                else:
                    kept = [r for (_, r) in lst]
                if kept:
                    pred_rles[img_id] = kept

            # 批任务
            batches = [img_ids[i:i + batch_size] for i in range(0, len(img_ids), batch_size)]
            tasks = [(b, gt_rles, pred_rles, iou_thrs) for b in batches]

            # 并行评测
            total = {thr: [0, 0, 0] for thr in iou_thrs}
            with ThreadPoolExecutor(max_workers=nthreads) as ex:
                for res in ex.map(batch_eval, tasks, chunksize=8):
                    for thr, (tp, fp, fn) in res.items():
                        total[thr][0] += tp
                        total[thr][1] += fp
                        total[thr][2] += fn

            # 输出该 place 的结果
            title = f"score >= {sthr}" if has_score else "no-score (all used)"
            print(f"\n--- Results for {title} ---")
            print("IoU\tPrecision\tRecall\tF1")
            place_ps, place_rs, place_f1s = [], [], []
            for thr in iou_thrs:
                tp, fp, fn = total[thr]
                p, r, f1 = metrics_from_counts(tp, fp, fn)
                place_ps.append(p); place_rs.append(r); place_f1s.append(f1)
                print(f"{thr:.2f}\t{p:.4f}\t\t{r:.4f}\t{f1:.4f}")
           
            print(f"Mean over IoUs\n{np.mean(place_ps):.4f}\n{np.mean(place_rs):.4f}\n{np.mean(place_f1s):.4f}")

            # ---- Micro 汇总 ----
            if sthr not in global_totals:
                global_totals[sthr] = {thr: [0, 0, 0] for thr in iou_thrs}
            for thr in iou_thrs:
                gt_tp, gt_fp, gt_fn = global_totals[sthr][thr]
                tp, fp, fn = total[thr]
                global_totals[sthr][thr] = [gt_tp + tp, gt_fp + fp, gt_fn + fn]

            # ---- Macro 汇总：存每个 place 的 totals ----
            per_place_totals.setdefault(sthr, {}).setdefault(place, {})
            for thr in iou_thrs:
                per_place_totals[sthr][place][thr] = list(total[thr])  # [tp,fp,fn]

        print("===========================================")

    return global_totals, per_place_totals, sorted(global_score_thrs), iou_thrs


# ---------------- CLI ----------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate COCO segmentation per place (pred can be full COCO or results list) + final micro & macro averages")
    parser.add_argument("--gt-root", type=str, 
                        # default='/home/zuo/mywork/datasets/agricultural-parcel/AI4Smallfarms/512-512/annotations/whole',
                        # default='/home/zuo/mywork/datasets/agricultural-parcel/Sichuan/512-512/whole_annotations',
                        default='/home/zuo/mywork/datasets/agricultural-parcel/iFLYTEK/out_shp/train/512-512/annotations/whole',
                        help="目录：每个 place 的 GT json 放这里，文件名 <place>.json")
    parser.add_argument("--pred-root", type=str, 
                        # default='/home/zuo/mywork/datasets/agricultural-parcel/AI4Smallfarms/whole_tile/test_overlap_512_256/resnet_50/Json_00_300/type3/ratio_0.1',
                        default="/home/zuo/mywork/datasets/agricultural-parcel/iFLYTEK/whole_tile/test_overlap_768_608/AI4SmallFarms2IFLY/RoIPoly/whole_Json",
                        # default='/home/zuo/mywork/datasets/agricultural-parcel/iFLYTEK/whole_tile/test_overlap_768_608/train-self/RoIPoly/whole_Json',
                        help="目录：每个 place 的预测 json 放这里，文件名 <place>.json")
    
    parser.add_argument("--places", type=str, nargs="+",
                        default=['12_cambodia','16_cambodia','21_cambodia',
                                 '26_vietnam','27_vietnam','30_vietnam',
                                 '46_vietnam','56_vietnam','58_cambodia','8_cambodia'],
                
                        # default=['CGDZ_8', 'CGDZ_10', 'CGHA_20', 'CGHA_21', 'CGHE_12', 'CGJC_22',
                        #         'CGJN_15', 'CGJQ_14', 'CGLY_17', 'CGMY_8','CGSG_18', 'CGSH_12',
                        #         'CGWH_17', 'CGZJ_21', 'CGZY_23'],

                        help="要评测的 place 列表")
    parser.add_argument("--iou-thrs", type=float, nargs="+", default=[0.5, 0.75, 0.9],
                        help="IoU 阈值列表")
    parser.add_argument("--score-thrs", type=float, nargs="+", 
                        # default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,0.7,0.8],
                        default=[0.0],
                        # default=[ 0.5],
                        help="预测分数阈值列表（预测无 score 时会自动退化为 [0.0]）")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="每个并行任务处理的图像数（单图时无所谓）")
    parser.add_argument("--nthreads", type=int, default=multiprocessing.cpu_count(),
                        help="线程数（默认 CPU 核）")
    return parser.parse_args()


def main():
    args = parse_args()
    print(args.pred_root)
    global_totals, per_place_totals, global_score_thrs, iou_thrs = evaluate_places(
        places=args.places,
        gt_root=args.gt_root,
        pred_root=args.pred_root,
        iou_thrs=tuple(args.iou_thrs),
        score_thrs=tuple(args.score_thrs),
        batch_size=int(args.batch_size),
        nthreads=int(args.nthreads),
    )

    # ===== 最终 Micro 平均（跨 place 的 micro-averaged）=====
    print("\n================ FINAL MICRO (across places) ================")
    for sthr in global_score_thrs:
        totals = global_totals.get(sthr, None)
        if not totals:
            continue
        print(f"\n>>> score >= {sthr} <<<")
        print("IoU\tPrecision\tRecall\tF1")
        ps, rs, f1s = [], [], []
        for thr in iou_thrs:
            tp, fp, fn = totals[thr]
            p, r, f1 = metrics_from_counts(tp, fp, fn)
            ps.append(p); rs.append(r); f1s.append(f1)
            print(f"{thr:.2f}\t{p:.4f}\t\t{r:.4f}\t{f1:.4f}")
        # print(f"Mean over IoUs\t{np.mean(ps):.4f}\t\t{np.mean(rs):.4f}\t{np.mean(f1s):.4f}")
        print(f"Mean over IoUs\n{np.mean(ps):.4f}\n{np.mean(rs):.4f}\n{np.mean(f1s):.4f}")
    print("=============================================================")

    # ===== 最终 Macro 平均（跨 place 的算术平均）=====
    # 只对“实际参与该 score 阈值评测”的 place 求平均
    print("\n================ FINAL MACRO (mean over places) ================")
    for sthr in global_score_thrs:
        if sthr not in per_place_totals:
            continue
        per_place = per_place_totals[sthr]  # {place: {iou_thr: [tp,fp,fn]}}
        considered_places = list(per_place.keys())
        if not considered_places:
            continue

        print(f"\n>>> score >= {sthr} <<<")
        print(f"(places averaged: {len(considered_places)})")
        print("IoU\tPrecision\tRecall\tF1")
        ps_mean, rs_mean, f1_mean = [], [], []
        for thr in iou_thrs:
            p_list, r_list, f1_list = [], [], []
            for place in considered_places:
                if thr not in per_place[place]:
                    continue
                tp, fp, fn = per_place[place][thr]
                p, r, f1 = metrics_from_counts(tp, fp, fn)
                p_list.append(p); r_list.append(r); f1_list.append(f1)
            p_avg = float(np.mean(p_list)) if p_list else 0.0
            r_avg = float(np.mean(r_list)) if r_list else 0.0
            f1_avg = float(np.mean(f1_list)) if f1_list else 0.0
            ps_mean.append(p_avg); rs_mean.append(r_avg); f1_mean.append(f1_avg)
            print(f"{thr:.2f}\t{p_avg:.4f}\t\t{r_avg:.4f}\t{f1_avg:.4f}")
        print(f"Mean over IoUs\t{np.mean(ps_mean):.4f}\t\t{np.mean(rs_mean):.4f}\t{np.mean(f1_mean):.4f}")

    print("================================================================")


if __name__ == "__main__":
    main()