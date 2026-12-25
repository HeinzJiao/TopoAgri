#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Match parcel inputs, score faces and export patch batches as COCO predictions."""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# Allow sibling CLI scripts to find tools/postprocessing/polygonize_utils.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_parser(description="Polygonize full-coverage region label maps with a PSLG-style pipeline."):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--label_map_folder", type=str, required=True,
                        help="Folder containing full-coverage region label maps (.npy)")
    parser.add_argument("--vertex_json_folder", type=str, required=True,
                        help="Folder of predicted vertices JSONs: [[x,y], ...] matched by basename")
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
    parser.add_argument("--dist_thresh", type=float, default=5.0,
                        help="Snap radius for predicted vertices to the boundary graph (pixels)")
    parser.add_argument("--corner_eps", type=float, default=2.0,
                        help="Radius for suppressing snapped points too close to structural anchors (pixels)")
    parser.add_argument("--disable_dense_ring_fallback", action="store_true",
                        help="Drop rings with fewer than three guided points instead of keeping the dense ring")
    parser.add_argument("--category_id", type=int, default=100,
                        help="COCO category_id for all predictions")
    parser.add_argument("--score", type=float, default=1.0,
                        help="Score assigned to each prediction")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of CPU processes for patch polygonization (default: 1).")
    parser.add_argument("--debug_file", type=str, default=None,
                        help="Optional single file name to process")
    parser.add_argument("--allow_fallback_image_id", action="store_true",
                        help="Allow stable fallback image_id assignment when a patch file name cannot be found in the COCO GT json")
    return parser


def load_image_id_map(coco_gt_json):
    if coco_gt_json is None:
        return {}, {}
    with open(coco_gt_json, "r", encoding="utf-8") as f:
        coco = json.load(f)
    file_to_id = {}
    stem_to_id = {}
    for img in coco.get("images", []):
        file_name = img["file_name"]
        image_id = int(img["id"])
        file_to_id[file_name] = image_id
        stem_to_id[os.path.splitext(os.path.basename(file_name))[0]] = image_id
    return file_to_id, stem_to_id


def resolve_image_id(file_name, file_to_id, stem_to_id, fallback_image_id=None):
    if file_name in file_to_id:
        return file_to_id[file_name]
    stem = os.path.splitext(os.path.basename(file_name))[0]
    if stem in stem_to_id:
        return stem_to_id[stem]
    if fallback_image_id is not None:
        return int(fallback_image_id)
    raise KeyError(f"Cannot find image_id for {file_name} in COCO GT json")


def build_fallback_image_id_map(filenames):
    """
    Build a stable per-file fallback image_id map.

    This is mainly used for patch-level polygon export when only tile-level
    COCO GT exists. The downstream stitching step can rely on `source_file_name`
    instead of `image_id`, so these ids only need to be deterministic within
    one export run.
    """
    return {fn: idx + 1 for idx, fn in enumerate(sorted(filenames))}


def flatten_ring(ring_xy):
    flat = []
    for x, y in ring_xy:
        flat.extend([float(x), float(y)])
    return flat


def filter_snapped_points(snapped_set, struct_corners, corner_eps):
    kept = set()
    r2 = float(corner_eps * corner_eps)
    for sx, sy in snapped_set:
        near_anchor = False
        for cx, cy in struct_corners:
            dx = sx - cx
            dy = sy - cy
            if dx * dx + dy * dy <= r2:
                near_anchor = True
                break
        if not near_anchor:
            kept.add((int(sx), int(sy)))
    return kept


def resolve_parcel_mask_path(parcel_mask_folder, stem):
    for ext in (".npy", ".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        path = os.path.join(parcel_mask_folder, stem + ext)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Cannot find parcel mask for stem '{stem}' in {parcel_mask_folder}")


def load_parcel_mask(parcel_mask_path):
    ext = os.path.splitext(parcel_mask_path)[1].lower()
    if ext == ".npy":
        m = np.load(parcel_mask_path)
        m = np.asarray(m)
        if m.ndim == 3:
            m = np.squeeze(m)
            if m.ndim == 3:
                if m.shape[0] == 1:
                    m = m[0]
                elif m.shape[-1] == 1:
                    m = m[..., 0]
        if m.ndim != 2:
            raise ValueError(f"Expected 2D parcel mask after parsing .npy input, got shape {m.shape} for {parcel_mask_path}")
        m = m.astype(np.float32)
        return m >= 0.5

    m = cv2.imread(parcel_mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"Failed to read parcel mask: {parcel_mask_path}")
    return m > 127


def face_support_ratio(face_poly, parcel_mask01):
    h, w = parcel_mask01.shape
    region = np.zeros((h, w), dtype=np.uint8)

    ext = list(face_poly.exterior.coords)
    if len(ext) <= 3:
        return 0.0
    if ext[0] == ext[-1]:
        ext = ext[:-1]
    ext_pts = np.array(ext, dtype=np.float32).round().astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(region, [ext_pts], color=1)

    for ring in face_poly.interiors:
        coords = list(ring.coords)
        if len(coords) <= 3:
            continue
        if coords[0] == coords[-1]:
            coords = coords[:-1]
        hole_pts = np.array(coords, dtype=np.float32).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(region, [hole_pts], color=0)

    region = region.astype(bool)
    if not np.any(region):
        return 0.0
    return float(parcel_mask01[region].mean())


def _polygonize_patch(task, args, process_image):
    fn, image_id, vertex_json_path, parcel_mask_path = task
    stem = os.path.splitext(fn)[0]
    instances, stats = process_image(
        label_map_path=os.path.join(args.label_map_folder, fn),
        vertex_json_path=vertex_json_path,
        parcel_mask_path=parcel_mask_path,
        dist_thresh=args.dist_thresh,
        corner_eps=args.corner_eps,
        allow_dense_fallback=not args.disable_dense_ring_fallback,
        vis_subdir=os.path.join(args.vis_dir, stem) if args.vis_dir is not None else None,
    )
    predictions = [
        {
            "image_id": image_id,
            "category_id": args.category_id,
            "segmentation": inst["segmentation"],
            "score": float(args.score),
            "area": float(inst["area"]),
            "bbox": [float(v) for v in inst["bbox"]],
            "source_file_name": fn,
            "source_stem": stem,
        }
        for inst in instances
    ]
    if args.out_coco_json_folder is not None:
        image_out_path = os.path.join(args.out_coco_json_folder, stem + ".json")
        with open(image_out_path, "w", encoding="utf-8") as f:
            json.dump(predictions, f, ensure_ascii=False)
    print(f"[OK] {fn} | segments={stats['segments']} | anchors={stats['anchors']} | "
          f"snappedV={stats['snapped_vertices']} | faces={stats['faces']} | "
          f"instances={stats['instances']}")
    return predictions


def _init_worker():
    cv2.setNumThreads(1)


def polygonize_folder(args, process_image):
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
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

    tasks = []
    for fn in filenames:
        stem = os.path.splitext(fn)[0]
        vertex_json_path = os.path.join(args.vertex_json_folder, stem + ".json")

        if not os.path.exists(vertex_json_path):
            print(f"[SKIP] missing vertex json: {vertex_json_path}")
            continue
        try:
            parcel_mask_path = resolve_parcel_mask_path(args.parcel_mask_folder, stem)
        except FileNotFoundError as e:
            print(f"[SKIP] {e}")
            continue

        fallback_image_id = None
        if args.allow_fallback_image_id or args.coco_gt_json is None:
            fallback_image_id = fallback_id_map[fn]
        image_id = resolve_image_id(
            fn,
            file_to_id,
            stem_to_id,
            fallback_image_id=fallback_image_id,
        )
        tasks.append((fn, image_id, vertex_json_path, parcel_mask_path))

    workers = min(args.workers, len(tasks))
    run_patch = partial(_polygonize_patch, args=args, process_image=process_image)
    executor = ProcessPoolExecutor(workers, initializer=_init_worker) if workers > 1 else nullcontext()
    coco_predictions = []
    with executor as pool:
        results = pool.map(run_patch, tasks) if pool else map(run_patch, tasks)
        for predictions in tqdm(results, total=len(tasks), desc="Polygonizing region labels"):
            coco_predictions.extend(predictions)

    out_dir = os.path.dirname(args.out_coco_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_coco_json, "w", encoding="utf-8") as f:
        json.dump(coco_predictions, f, ensure_ascii=False)

    print(f"Done. COCO predictions saved to: {args.out_coco_json}")


def float_face_geometry(face):
    rings = [face.exterior, *face.interiors]
    xmin, ymin, xmax, ymax = face.bounds
    return {
        "segmentation": [flatten_ring(ring.coords[:-1]) for ring in rings],
        "area": face.area,
        "bbox": [xmin, ymin, xmax - xmin, ymax - ymin],
    }
