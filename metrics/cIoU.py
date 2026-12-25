"""
This is the code from https://github.com/zorzi-s/PolyWorldPretrainedNetwork.
@article{zorzi2021polyworld,
  title={PolyWorld: Polygonal Building Extraction with Graph Neural Networks in Satellite Images},
  author={Zorzi, Stefano and Bazrafkan, Shabab and Habenschuss, Stefan and Fraundorfer, Friedrich},
  journal={arXiv preprint arXiv:2111.15491},
  year={2021}
}
"""

from pycocotools.coco import COCO
#from .coco import COCO
from pycocotools import mask as cocomask
import numpy as np
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from tqdm import tqdm
import os
import cv2
# from boundary_iou.utils import compute_boundary_iou


def save_binary_mask(mask, output_dir, image_name):
    if not output_dir:
        return
    os.makedirs(output_dir, exist_ok=True)
    mask_filename = os.path.splitext(os.path.basename(image_name))[0] + ".png"
    mask_path = os.path.join(output_dir, mask_filename)
    cv2.imwrite(mask_path, (mask.astype(np.uint8) * 255))

def mask_to_boundary(mask, dilation_ratio=0.02):
    """
    Convert binary mask to boundary mask.
    :param mask (numpy array, uint8): binary mask
    :param dilation_ratio (float): ratio to calculate dilation = dilation_ratio * image_diagonal
    :return: boundary mask (numpy array)
    """
    h, w = mask.shape
    img_diag = np.sqrt(h ** 2 + w ** 2)
    dilation = int(round(dilation_ratio * img_diag))
    if dilation < 1:
        dilation = 1

    # Pad image so mask truncated by the image border is also considered as boundary.
    new_mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    new_mask_erode = cv2.erode(new_mask, kernel, iterations=dilation)
    mask_erode = new_mask_erode[1 : h + 1, 1 : w + 1]
    # G_d intersects G in the paper.
    return mask - mask_erode

def calc_IoU(a, b):
    i = np.logical_and(a, b)  # intersection
    u = np.logical_or(a, b)  # union
    I = np.sum(i)
    U = np.sum(u)

    iou = I/(U + 1e-9)

    is_void = U == 0
    if is_void:
        return 1.0
    else:
        return iou

def iou_score(pred, targs):
    # pred[pred > 0] = 1
    # targs[targs > 0] = 1
    # pred = (pred > 0.5).astype(np.float32)
    # targs = (targs > 0.5).astype(np.float32)
    if pred.sum() == 0 and targs.sum() == 0:
        return 1
    intersection = (pred * targs).sum()
    union = pred.sum() + targs.sum() - intersection
    # return intersection, union
    return intersection / (union + 1e-10)

def compute_n_ratio(pred_vertices, gt_vertices):
    # Handle cases where the ground truth has no vertices
    if gt_vertices == 0:
        if pred_vertices == 0:
            return 1  # Both are zero, return a ratio of 1
        else:
            return float('NaN')  # If no ground truth vertices but there are predicted, return NaN
    else:
        return pred_vertices / gt_vertices  # Normal case, compute ratio


def seg_to_rle(seg, H, W):
    """Handle polygon / RLE-dict / RLE-string uniformly -> RLE dict/array."""
    if isinstance(seg, list):
        # polygon(s)
        return cocomask.frPyObjects(seg, H, W)
    elif isinstance(seg, dict):
        # RLE dict
        rle = seg
        if isinstance(rle.get('counts', None), str):
            rle = {'size': rle['size'], 'counts': rle['counts'].encode('ascii')}
        return rle
    elif isinstance(seg, str):
        # counts-only compressed RLE string
        return {'size': [H, W], 'counts': seg.encode('ascii')}
    else:
        raise TypeError(f"Unsupported segmentation type: {type(seg)}")


def anns_to_union_rle_and_N(anns, h, w):
    """Merge all annotations of one image into one union RLE and count vertices."""
    rles = []
    n_vertices = 0
    for ann in anns:
        seg = ann["segmentation"]
        if isinstance(seg, list):
            rle = cocomask.frPyObjects(seg, h, w)
            if isinstance(rle, list):
                rles.extend(rle)
            else:
                rles.append(rle)
            n_vertices += sum(len(poly) // 2 for poly in seg)
        elif isinstance(seg, dict):
            rle = dict(seg)
            if isinstance(rle.get("counts"), str):
                rle["counts"] = rle["counts"].encode("utf-8")
            rles.append(rle)

    if not rles:
        empty = np.zeros((h, w), dtype=np.uint8, order="F")
        return cocomask.encode(empty), 0

    return cocomask.merge(rles), n_vertices


def anns_to_mask_and_vertex_count(anns, height, width):
    """Rasterize the exterior and subtract interior rings for each instance."""
    mask = np.zeros((height, width), dtype=np.uint8)
    vertices = 0
    for ann in anns:
        rings = ann['segmentation']
        decoded = cocomask.decode(seg_to_rle(rings, height, width))
        if decoded.ndim > 2:
            exterior = decoded[:, :, 0].copy()
            for index in range(1, decoded.shape[-1]):
                exterior = np.logical_and(exterior, np.logical_not(decoded[:, :, index]))
        else:
            exterior = decoded
        mask |= exterior.astype(np.uint8)
        vertices += sum(len(ring) // 2 for ring in rings)
    return mask, vertices


def _evaluate_image(task, *, fast, return_masks):
    img, gt_anns, dt_anns = task
    height, width = img['height'], img['width']
    if fast:
        gt_rle, n_gt = anns_to_union_rle_and_N(gt_anns, height, width)
        dt_rle, n_dt = anns_to_union_rle_and_N(dt_anns, height, width)
        gt_mask = cocomask.decode(gt_rle)
        dt_mask = cocomask.decode(dt_rle)
        iou = float(cocomask.iou([dt_rle], [gt_rle], [0])[0, 0])
    else:
        gt_mask, n_gt = anns_to_mask_and_vertex_count(gt_anns, height, width)
        dt_mask, n_dt = anns_to_mask_and_vertex_count(dt_anns, height, width)
        iou = calc_IoU(dt_mask, gt_mask)

    boundary_iou = calc_IoU(mask_to_boundary(dt_mask), mask_to_boundary(gt_mask))
    vertex_penalty = 1 - np.abs(n_dt - n_gt) / (n_dt + n_gt + 1e-9)
    n_ratio = compute_n_ratio(n_dt, n_gt)
    masks = (gt_mask, dt_mask) if return_masks else None
    return os.path.basename(img['file_name']), iou, boundary_iou, iou * vertex_penalty, n_ratio, masks


def compute_IoU_cIoU(
    input_json,
    gti_annotations,
    output_dir=None,
    gt_mask_output_dir=None,
    pred_mask_output_dir=None,
    fast=False,
    workers=1,
):
    """
    Compute IoU, Boundary-IoU, C-IoU, S-IoU, N-ratio metrics between predictions and ground truth.
    
    Arguments:
        input_json: str, path to COCO-style prediction file
        gti_annotations: str, path to COCO-style ground truth annotation file
        output_dir: str, where to save per-image evaluation results
        gt_mask_output_dir: str or None, optional directory to save generated GT masks
        pred_mask_output_dir: str or None, optional directory to save generated prediction masks
        workers: int, number of worker processes for per-image evaluation

    Notes / assumptions:
        1) If an image has no GT polygons, its GT mask is all zeros.
           - If the prediction is also empty => IoU is treated as 1.0 (void-void).
           - If the prediction has false positives => IoU becomes 0 and is penalized.
        2) Vertex counts include all polygon rings in ann["segmentation"]
           (exterior + interior holes), which is more accurate than using only
           ann["segmentation"][0].

    Returns:
        None. Prints dataset-level mean metrics and optionally saves per-image results.
    """
    coco_gt = COCO(gti_annotations)

    coco_gt.dataset.setdefault('info', {"description": "tmp", "version": "1.0"})
    coco_gt.dataset.setdefault('licenses', [])

    submission_file = json.loads(open(input_json).read())
    coco_dt = coco_gt.loadRes(submission_file)

    annotation_name = os.path.splitext(os.path.basename(input_json))[0]

    all_image_ids = coco_gt.getImgIds()
    pred_image_ids = {int(ann["image_id"]) for ann in submission_file}

    if not pred_image_ids.issubset(all_image_ids):
        missing_ids = pred_image_ids - set(all_image_ids)
        raise ValueError(f"Error: Predictions contain image IDs not in GT: {missing_ids}")

    results = []  # per-image outputs (optional saving)
    list_iou = []
    list_ciou = []
    list_boundary_iou = []
    list_n_ratio = []

    if fast:
        gt_annotations = coco_gt.imgToAnns
        dt_annotations = coco_dt.imgToAnns
        tasks = ((coco_gt.imgs[image_id], gt_annotations.get(image_id, []), dt_annotations.get(image_id, []))
                 for image_id in all_image_ids)
    else:
        tasks = ((coco_gt.imgs[image_id],
                  coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=image_id)),
                  coco_dt.loadAnns(coco_dt.getAnnIds(imgIds=image_id)))
                 for image_id in all_image_ids)

    evaluate = partial(_evaluate_image, fast=fast,
                       return_masks=bool(gt_mask_output_dir or pred_mask_output_dir))
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with executor as pool:
        scores = pool.map(evaluate, tasks, chunksize=4) if pool else map(evaluate, tasks)
        bar = tqdm(scores, total=len(all_image_ids))
        for image_name, iou, boundary_iou, ciou, n_ratio, masks in bar:
            if masks is not None:
                gt_mask, dt_mask = masks
                save_binary_mask(gt_mask, gt_mask_output_dir, image_name)
                save_binary_mask(dt_mask, pred_mask_output_dir, image_name)

            list_iou.append(iou)
            list_ciou.append(ciou)
            list_boundary_iou.append(boundary_iou)
            list_n_ratio.append(n_ratio)
            results.append({
                "image_name": image_name,
                "n_ratio": round(n_ratio, 2),
                "iou": round(iou * 100, 2),
                "c_iou": round(ciou * 100, 2),
                "boundary_iou": round(boundary_iou * 100, 2),
            })

            bar.set_description(
                f"iou:{np.mean(list_iou) * 100:.2f}, "
                f"boundary-iou:{np.mean(list_boundary_iou) * 100:.2f}, "
                f"n-ratio:{np.nanmean(list_n_ratio):.2f}, "
                f"c-iou:{np.mean(list_ciou) * 100:.2f}, "
            )

    # -------------------------------------------------------------------------
    # 4) Optional: Save per-image results (JSONL)
    # -------------------------------------------------------------------------
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, annotation_name + "_iou_biou_ciou_n-ratio.json")
        with open(output_file, 'w') as f:
            for result in sorted(results, key=lambda x: x['image_name']):
                json.dump(result, f)
                f.write('\n')

    # -------------------------------------------------------------------------
    # 5) Summary
    # -------------------------------------------------------------------------
    print("Done!")
    print("Mean IoU:", f"iou:{np.mean(list_iou) * 100:.2f}")
    print("Mean Boundary IoU:", f"boundary-iou:{np.mean(list_boundary_iou) * 100:.2f}")
    print("Mean n_ratio:", f"n-ratio:{np.nanmean(list_n_ratio):.2f}")
    print("Mean C-IoU:", f"c-iou:{np.mean(list_ciou) * 100:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-file", default="")
    parser.add_argument("--dt-file", default="")
    parser.add_argument("--gt-mask-output", default=None)
    parser.add_argument("--pred-mask-output", default=None)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    gt_file = args.gt_file
    dt_file = args.dt_file
    compute_IoU_cIoU(input_json=dt_file,
                    gti_annotations=gt_file,
                    gt_mask_output_dir=args.gt_mask_output,
                    pred_mask_output_dir=args.pred_mask_output,
                    fast=args.fast)

    """
    python3 metrics/cIoU.py \
        --gt-file ../AI4SmallFarms/annotations/test.json \
        --dt-file ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v2_vertex_guided_polygonize/dt5_ce2_at0.1/pred.json \
        --gt-mask-output ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v2_vertex_guided_polygonize/dt5_ce2_at0.1/tmp/gt_masks
        --pred-mask-output ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v2_vertex_guided_polygonize/dt5_ce2_at0.1/tmp/pred_masks
    """
