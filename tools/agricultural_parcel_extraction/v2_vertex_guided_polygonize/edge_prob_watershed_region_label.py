#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build full-coverage region label maps from edge probability maps with watershed.

This script builds a full-coverage region-label map from an edge probability
map or an LDM-reconstructed edge mask. The current pipeline is:

1. Use the edge probability map or LDM-reconstructed edge mask directly,
   instead of thresholding and skeletonizing it first.
2. Apply moderate smoothing to the input boundary map.
   Purpose: bridge 1-2 px micro-breaks around junctions and along boundaries,
   so that the global topology is more stable.
3. Extract low-edge-response regions with
   `seed_mask_raw = edge_prob_smooth <= seed_threshold`.
   These regions are treated as candidate region interiors.
4. Apply `remove_small_objects` to `seed_mask_raw`.
   Purpose: remove tiny noisy seeds and avoid many unstable small basins.
5. Run connected-components labeling on the cleaned `seed_mask`.
   Each connected component becomes one watershed marker / seed basin.
   If no sufficient valid seed remains, the code falls back to one global
   marker for the whole image.
6. Run watershed-style region partitioning, treating predicted boundaries as
   barriers, so that the whole image domain is partitioned into seamless
   regions.

Core hyperparameters:

1. `gaussian_sigma` (default: 1.0)
   Controls the smoothing strength.
   Larger values make it easier to bridge 1-2 px small breaks, but also make
   it easier to blur away narrow gaps and nearby double-boundary details.
2. `seed_threshold` (default: 0.25)
   Controls `seed_mask_raw = edge_prob_smooth <= seed_threshold`.
   Larger values mark more pixels as low-edge-response areas, so seeds become
   larger and more likely to merge together. Smaller values make seeds more
   conservative.
3. `min_seed_area` (default: 16)
   Controls the minimum object size kept by `remove_small_objects`.
   Larger values remove more tiny noisy seeds, but also make it easier to
   delete true small regions or seeds inside narrow gaps.

The output is a full-coverage region-label map in which every pixel belongs
to exactly one region.

Optional patch-boundary-aware recovery:
- `--add_patch_boundary` enables a simple patch-boundary boost before
  smoothing and watershed.
- This is intended as a mild v2 ablation inspired by the v3 PB idea.
- When enabled, a border band with width `--patch_boundary_width` is boosted
  to at least `--patch_boundary_value` through a `max(...)` update, so the
  default behavior remains unchanged unless the flag is provided.

Example:
    python tools/agricultural_parcel/edge_prob_watershed_region_label.py \
        --input_dir /path/to/edge_prob_maps \
        --output_dir /path/to/region_label_maps \
        --out_vis_dir /path/to/region_vis
"""

import os
import argparse
import time
import numpy as np
import cv2
from tqdm import tqdm
from skimage.segmentation import watershed
from skimage.morphology import remove_small_objects


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build full-coverage region label maps from edge probability maps with watershed."
    )
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Folder containing edge probability maps (.png/.jpg/.tif/.npy)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Folder to save full-coverage region label maps (.npy)")
    parser.add_argument("--out_vis_dir", type=str, default=None,
                        help="Optional folder to save colorized region visualizations")
    parser.add_argument("--out_seed_mask_vis_dir", type=str, default=None,
                        help="Optional folder to save binary seed-mask visualizations")
    parser.add_argument("--out_seed_mask_raw_vis_dir", type=str, default=None,
                        help="Optional folder to save seed-mask visualizations before small-object removal")
    parser.add_argument("--out_markers_vis_dir", type=str, default=None,
                        help="Optional folder to save colorized watershed-marker visualizations")
    parser.add_argument("--out_smooth_vis_dir", type=str, default=None,
                        help="Optional folder to save smoothed edge-map visualizations")
    parser.add_argument("--seed_threshold", type=float, default=0.25,
                        help="Threshold on edge probability for seed extraction (default: 0.25)")
    parser.add_argument("--min_seed_area", type=int, default=16,
                        help="Minimum seed area in pixels kept before watershed (default: 16)")
    parser.add_argument("--background_seed_min_area", type=int, default=16,
                        help="Minimum seed area for background-supported seed components when parcel masks are available")
    parser.add_argument("--seed_parcel_threshold", type=float, default=0.5,
                        help="Parcel-support threshold used for parcel-aware seed filtering")
    parser.add_argument("--parcel_mask_folder", type=str, default=None,
                        help="Optional folder of parcel masks used for parcel-aware seed filtering")
    parser.add_argument("--gaussian_sigma", type=float, default=1.0,
                        help="Gaussian smoothing sigma applied to the edge probability map before watershed (default: 1.0)")
    parser.add_argument("--add_patch_boundary", action="store_true",
                        help="Boost a thin patch-boundary band before smoothing and watershed")
    parser.add_argument("--patch_boundary_width", type=int, default=2,
                        help="Boundary-band width in pixels used when --add_patch_boundary is enabled (default: 2)")
    parser.add_argument("--patch_boundary_value", type=float, default=1.0,
                        help="Boundary-band edge value enforced by max update when --add_patch_boundary is enabled (default: 1.0)")
    parser.add_argument("--seed", type=int, default=123,
                        help="Random seed used for region-color visualization (default: 123)")
    parser.add_argument("--debug_file", type=str, default=None,
                        help="Optional single file name to process")
    return parser.parse_args()


def load_prob_map(path):
    ext = os.path.splitext(path)[1].lower()

    if ext == ".npy":
        prob = np.load(path)
        prob = np.asarray(prob)

        if prob.ndim == 2:
            pass
        elif prob.ndim == 3:
            # Support common layouts:
            #   - H x W x 1
            #   - 1 x H x W
            #   - H x W x 3 / C x H x W with 3 channels: average the three channels
            if prob.shape[-1] == 1:
                prob = prob[..., 0]
            elif prob.shape[0] == 1:
                prob = prob[0]
            elif prob.shape[0] == 3 and prob.shape[-1] != 3:
                prob = prob.astype(np.float32).mean(axis=0)
            elif prob.shape[-1] == 3:
                prob = prob.astype(np.float32).mean(axis=-1)
            else:
                prob = np.squeeze(prob)
        else:
            prob = np.squeeze(prob)

        if prob.ndim != 2:
            raise ValueError(f"Expected a 2D edge map after parsing .npy input, got shape {prob.shape} for {path}")
        prob = prob.astype(np.float32)
    else:
        prob = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if prob is None:
            raise ValueError(f"Failed to read image: {path}")
        if prob.ndim == 3:
            prob = cv2.cvtColor(prob, cv2.COLOR_BGR2GRAY)
        prob = prob.astype(np.float32)

        if prob.max() > 1.0:
            prob = prob / 255.0

    return np.clip(prob, 0.0, 1.0)


def smooth_prob(prob, sigma):
    if sigma <= 0:
        return prob

    ksize = max(3, int(np.ceil(sigma * 6)))
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(prob, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def apply_patch_boundary_boost(prob, width, value):
    if width <= 0:
        return prob

    h, w = prob.shape
    band = np.zeros((h, w), dtype=bool)
    band[:width, :] = True
    band[-width:, :] = True
    band[:, :width] = True
    band[:, -width:] = True

    prob_out = prob.copy()
    prob_out[band] = np.maximum(prob_out[band], float(value))
    return np.clip(prob_out, 0.0, 1.0)


def resolve_parcel_mask_path(parcel_mask_folder, stem):
    if parcel_mask_folder is None:
        return None
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"]:
        path = os.path.join(parcel_mask_folder, stem + ext)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No parcel mask found for stem={stem} in {parcel_mask_folder}")


def load_parcel_mask_for_seed_filter(parcel_mask_path):
    ext = os.path.splitext(parcel_mask_path)[1].lower()
    if ext == ".npy":
        mask = np.asarray(np.load(parcel_mask_path))
        mask = np.squeeze(mask)
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D parcel mask, got shape {mask.shape} for {parcel_mask_path}")
        return mask.astype(np.float32) >= 0.5

    mask = cv2.imread(parcel_mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to read parcel mask: {parcel_mask_path}")
    return mask > 127


def filter_seed_components(seed_mask, min_seed_area, parcel_mask=None,
                           background_seed_min_area=16, seed_parcel_threshold=0.5):
    t_total = time.perf_counter()
    if parcel_mask is None:
        t0 = time.perf_counter()
        if min_seed_area > 1:
            seed_mask = remove_small_objects(seed_mask, min_size=int(min_seed_area), connectivity=2)
        remove_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        num_labels, markers = cv2.connectedComponents(seed_mask.astype(np.uint8), connectivity=8)
        cc_time = time.perf_counter() - t0
        if num_labels <= 1:
            markers = np.ones(seed_mask.shape, dtype=np.int32)
        else:
            markers = markers.astype(np.int32)
        total_time = time.perf_counter() - t_total
        print(
            f"[SeedFilter] mode=global | labels={num_labels} | "
            f"remove_small_objects={remove_time:.3f}s | connected_components={cc_time:.3f}s | total={total_time:.3f}s"
        )
        return seed_mask, markers

    if parcel_mask.shape != seed_mask.shape:
        raise ValueError(f"Parcel mask shape {parcel_mask.shape} does not match seed mask shape {seed_mask.shape}")

    t0 = time.perf_counter()
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(seed_mask.astype(np.uint8), connectivity=8)
    cc_time = time.perf_counter() - t0
    if num_labels <= 1:
        total_time = time.perf_counter() - t_total
        print(
            f"[SeedFilter] mode=parcel-aware | labels={num_labels} | "
            f"connected_components={cc_time:.3f}s | total={total_time:.3f}s"
        )
        return seed_mask & False, np.ones(seed_mask.shape, dtype=np.int32)

    t0 = time.perf_counter()
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float32)
    parcel_counts = np.bincount(
        labels.ravel(),
        weights=parcel_mask.astype(np.float32).ravel(),
        minlength=num_labels,
    )
    parcel_support = parcel_counts / np.maximum(areas, 1.0)
    support_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    area_thresholds = np.where(
        parcel_support >= float(seed_parcel_threshold),
        int(min_seed_area),
        int(background_seed_min_area),
    )
    keep = areas >= np.maximum(area_thresholds, 1)
    keep[0] = False

    relabel = np.zeros(num_labels, dtype=np.int32)
    keep_ids = np.flatnonzero(keep)
    relabel[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
    keep_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    markers = relabel[labels]
    seed_mask = markers > 0
    if len(keep_ids) == 0:
        markers = np.ones(seed_mask.shape, dtype=np.int32)
    map_time = time.perf_counter() - t0

    total_time = time.perf_counter() - t_total
    print(
        f"[SeedFilter] mode=parcel-aware | labels={num_labels} | kept={len(keep_ids)} | "
        f"connected_components={cc_time:.3f}s | support_stats={support_time:.3f}s | "
        f"keep_relabel={keep_time:.3f}s | marker_map={map_time:.3f}s | total={total_time:.3f}s"
    )

    return seed_mask, markers


def build_seed_markers(edge_prob, seed_threshold, min_seed_area, parcel_mask=None,
                       background_seed_min_area=16, seed_parcel_threshold=0.5):
    """
    Build watershed markers from low-edge-probability seed regions.

    Steps:
    1. Threshold the edge map and keep only low-response pixels as candidate
       region interiors. The intuition is that region seeds should lie away
       from strong predicted boundaries.
    2. Remove tiny connected components so that small noisy seed fragments do
       not create many unstable watershed basins.
    3. Run connected-components labeling on the remaining seed mask. Each
       connected component becomes one watershed marker.
    4. If no valid foreground seed survives, fall back to one global marker,
       which makes watershed return a single full-image region.
    """
    seed_mask_raw = edge_prob <= float(seed_threshold)
    seed_mask = seed_mask_raw.copy()
    seed_mask, markers = filter_seed_components(
        seed_mask,
        min_seed_area=min_seed_area,
        parcel_mask=parcel_mask,
        background_seed_min_area=background_seed_min_area,
        seed_parcel_threshold=seed_parcel_threshold,
    )
    return markers, seed_mask_raw, seed_mask


def build_full_coverage_labels(edge_prob, seed_threshold, min_seed_area, gaussian_sigma,
                               add_patch_boundary=False, patch_boundary_width=2,
                               patch_boundary_value=1.0, parcel_mask=None,
                               background_seed_min_area=16, seed_parcel_threshold=0.5):
    """
    Partition the full image domain into region labels with watershed.

    Steps:
    1. Smooth the edge map to suppress small local noise before seed
       extraction and flooding.
    2. Build watershed markers from low-edge regions. These markers act as the
       initial basins that will expand during watershed.
    3. Run watershed directly on the smoothed edge map. High edge responses
       act as barriers, while the full-image boolean mask ensures that every
       pixel is assigned to some region.
    4. Return the result as an integer full-coverage region-label map.
    """
    edge_prob_repaired = edge_prob
    if add_patch_boundary:
        edge_prob_repaired = apply_patch_boundary_boost(
            edge_prob_repaired,
            width=int(patch_boundary_width),
            value=float(patch_boundary_value),
        )

    edge_prob_smooth = smooth_prob(edge_prob_repaired, sigma=gaussian_sigma)
    markers, seed_mask_raw, seed_mask = build_seed_markers(
        edge_prob_smooth,
        seed_threshold,
        min_seed_area,
        parcel_mask=parcel_mask,
        background_seed_min_area=background_seed_min_area,
        seed_parcel_threshold=seed_parcel_threshold,
    )
    labels = watershed(edge_prob_smooth, markers=markers, mask=np.ones(edge_prob.shape, dtype=bool))
    return labels.astype(np.int32), edge_prob_smooth, seed_mask_raw, seed_mask, markers


def colorize_labels(labels, seed=123):
    rng = np.random.default_rng(int(seed))
    unique_labels, inverse = np.unique(labels, return_inverse=True)
    if len(unique_labels) == 0:
        h, w = labels.shape
        return np.zeros((h, w, 3), dtype=np.uint8)

    colors = rng.integers(0, 256, size=(len(unique_labels), 3), dtype=np.uint8)
    colors[unique_labels <= 0] = 0
    return colors[inverse].reshape(labels.shape + (3,))


def visualize_seed_mask(seed_mask):
    return (seed_mask.astype(np.uint8) * 255)


def visualize_prob_map(prob):
    vis = np.clip(prob, 0.0, 1.0)
    return (vis * 255).astype(np.uint8)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.out_vis_dir is not None:
        os.makedirs(args.out_vis_dir, exist_ok=True)
    if args.out_seed_mask_vis_dir is not None:
        os.makedirs(args.out_seed_mask_vis_dir, exist_ok=True)
    if args.out_seed_mask_raw_vis_dir is not None:
        os.makedirs(args.out_seed_mask_raw_vis_dir, exist_ok=True)
    if args.out_markers_vis_dir is not None:
        os.makedirs(args.out_markers_vis_dir, exist_ok=True)
    if args.out_smooth_vis_dir is not None:
        os.makedirs(args.out_smooth_vis_dir, exist_ok=True)

    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}
    filenames = sorted([
        f for f in os.listdir(args.input_dir)
        if os.path.splitext(f)[1].lower() in valid_exts
    ])
    if args.debug_file is not None:
        filenames = [f for f in filenames if f == args.debug_file]
    if len(filenames) == 0:
        raise ValueError(f"No supported files found in {args.input_dir}")

    for fname in tqdm(filenames, desc="Watershed partition"):
        in_path = os.path.join(args.input_dir, fname)
        prob = load_prob_map(in_path)
        parcel_mask = None
        if args.parcel_mask_folder is not None:
            stem = os.path.splitext(fname)[0]
            parcel_mask_path = resolve_parcel_mask_path(args.parcel_mask_folder, stem)
            parcel_mask = load_parcel_mask_for_seed_filter(parcel_mask_path)
        labels, edge_prob_smooth, seed_mask_raw, seed_mask, markers = build_full_coverage_labels(
            edge_prob=prob,
            seed_threshold=args.seed_threshold,
            min_seed_area=args.min_seed_area,
            gaussian_sigma=args.gaussian_sigma,
            add_patch_boundary=args.add_patch_boundary,
            patch_boundary_width=args.patch_boundary_width,
            patch_boundary_value=args.patch_boundary_value,
            parcel_mask=parcel_mask,
            background_seed_min_area=args.background_seed_min_area,
            seed_parcel_threshold=args.seed_parcel_threshold,
        )

        stem = os.path.splitext(fname)[0]
        out_path = os.path.join(args.output_dir, stem + ".npy")
        # Only narrow the saved array. Watershed and visualization keep Int32 IDs.
        dtype = np.uint16 if labels.max() <= np.iinfo(np.uint16).max else np.int32
        np.save(out_path, labels.astype(dtype, copy=False), allow_pickle=False)

        if args.out_vis_dir is not None:
            vis = colorize_labels(labels, seed=args.seed)
            cv2.imwrite(os.path.join(args.out_vis_dir, stem + ".png"), vis)
        if args.out_seed_mask_vis_dir is not None:
            seed_vis = visualize_seed_mask(seed_mask)
            cv2.imwrite(os.path.join(args.out_seed_mask_vis_dir, stem + ".png"), seed_vis)
        if args.out_seed_mask_raw_vis_dir is not None:
            seed_raw_vis = visualize_seed_mask(seed_mask_raw)
            cv2.imwrite(os.path.join(args.out_seed_mask_raw_vis_dir, stem + ".png"), seed_raw_vis)
        if args.out_markers_vis_dir is not None:
            markers_vis = colorize_labels(markers, seed=args.seed)
            cv2.imwrite(os.path.join(args.out_markers_vis_dir, stem + ".png"), markers_vis)
        if args.out_smooth_vis_dir is not None:
            smooth_vis = visualize_prob_map(edge_prob_smooth)
            cv2.imwrite(os.path.join(args.out_smooth_vis_dir, stem + ".png"), smooth_vis)

        print(f"[OK] {fname} | seeds={len(np.unique(markers))} | regions={len(np.unique(labels))}")

    print(f"Done. Region label maps saved to: {args.output_dir}")
    if args.out_vis_dir is not None:
        print(f"Done. Region visualizations saved to: {args.out_vis_dir}")


if __name__ == "__main__":
    main()

    """
    Usage Example:
    python tools/agricultural_parcel/edge_prob_watershed_region_label.py \
        --input_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/edge_mask_recon \
        --output_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/region_label_maps \
        --out_vis_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/region_vis

    python tools/agricultural_parcel/edge_prob_watershed_region_label.py \
    --input_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/edge_mask_recon \
    --output_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v2_vertex_guided_polygonize/region_label_maps \
    --out_vis_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v2_vertex_guided_polygonize/region_vis \
    --out_seed_mask_raw_vis_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v2_vertex_guided_polygonize/seed_raw_vis \
    --out_seed_mask_vis_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v2_vertex_guided_polygonize/seed_vis \
    --out_markers_vis_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v2_vertex_guided_polygonize/markers_vis \
    --out_smooth_vis_dir ./outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/ddim/v2_vertex_guided_polygonize/smooth_vis \
    --gaussian_sigma 1.0

    input 
    - smooth -> 
    smooth_vis 
    - edge_prob <= float(seed_threshold) 
    seed_mask_raw_vis
    - remove small objects -> 
    seed_mask_vis 
    - cv2.connectedComponents ->
    markers
    """
