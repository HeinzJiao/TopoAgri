#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run TopoAgri from COCO data to patch or tile polygons.

Example: python run.py iflytek tile-post --output /path/to/decoded_tile_predictions
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
POST = Path("tools/postprocessing")
POLY = POST / "polygonization"
VAE = "config-files/autoencoder_kl_f4.yaml"
DATA = {
    "ai4smallfarms": ("AI4SmallFarms", 0.103377, 0.084019),
    "iflytek": ("iFLYTEK", 0.105203, 0.085096),
}


def run(script, *args):
    cmd = [sys.executable, str(script), *map(str, args)]
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def prepare(data, workers):
    train = data / "train"
    gt = data / "annotations/train.json"
    edge = train / "edge_masks_w2_0255_augmented"
    heat = train / "vertex_heatmaps_sigma-3_augmented"
    run("data/coco_to_pslg_and_edge_gt.py", "--coco_json_file", gt,
        "--image_folder", train / "images", "--out_vis_folder", train / "vis_pslg",
        "--out_json_folder", train / "pslg_json", "--out_edge_mask_folder", edge / "rot0",
        "--edge_mask_thickness", 2, "--out_vertex_json_folder", train / "vertices")
    run("data/coco_to_mask.py", "--coco_json_file", gt,
        "--mask_output_folder", train / "parcel_masks_0255")
    for src, dst in [(edge / "rot0", "masks"), (train / "parcel_masks_0255", "parcel_masks")]:
        run("data/convert_mask_01_0255.py", "--root", src, "--out_root", train / dst,
            "--mode", "0255_to_01")
    run("data/generate_vertex_heatmaps.py", "--json_dir", train / "vertices",
        "--save_dir", heat / "rot0", "--sigma", 3)
    for src, branch, kind in [(edge, "edge_mask", "mask"), (heat, "heatmap", "heatmap")]:
        run("data/augment_heatmap_d4.py", "--input_dir", src / "rot0",
            "--output_dir", src, "--transforms", "flip_h", "flip_v")
        for aug in ("rot0", "flip_h", "flip_v"):
            run("latent_encoder_accelerated.py", "--config", VAE, "--input", src / aug,
                "--output_dir", train / f"{branch}_augmented_latent_kl-4" / aug,
                "--type", kind, "--batch-size", 4, "--num-workers", workers,
                "--scale-samples", 128)


def decode(out, tile, edge_scale, vertex_scale, workers):
    for branch, kind, scale in [("edge_mask", "mask", edge_scale),
                                ("vertex_heatmap", "heatmap", vertex_scale)]:
        run("latent_decoder_accelerated.py", "--config", VAE,
            "--latent_dir", out / "ddim" / f"{branch}_latent_pt" / tile,
            "--npy_dir", out / "ddim" / f"{branch}_recon" / tile,
            "--output_dir", out / "ddim" / f"{branch}_recon_vis" / tile,
            "--scale_factor", scale, "--type", kind, "--batch-size", 8,
            "--num-workers", workers)


def postprocess(out, tile, gt, workers):
    masks = out / "parcel_mask_viz"
    edges = out / "ddim/edge_mask_recon"
    heat = out / "ddim/vertex_heatmap_recon"
    work = out / "post" / tile
    if not gt.is_file():
        raise FileNotFoundError(gt)
    stems = {p.stem for p in (masks / tile).glob("*.png")}
    if not tile:
        stems = {Path(im["file_name"]).stem for im in json.loads(gt.read_text())["images"]}
    for folder, ext in [(masks, ".png"), (edges, ".npy"), (heat, ".npy")]:
        actual = {p.stem for p in (folder / tile).glob("*" + ext)}
        if not stems or actual != stems:
            raise ValueError(f"Missing or mismatched predictions in {folder / tile}")
    if tile:
        for folder, suffix, method, option, value in [
            (masks, ".png", "validcrop", "--margin", 128),
            (heat, ".npy", "validcrop", "--margin", 128),
            (edges, ".npy", "overlapavg", "--mask_patch_boundary_px", 2),
        ]:
            run(POST / "stitching" / f"stitch_patch_predictions_to_tile_{method}.py",
                "--input-dir", folder, "--output-path", work / folder.name,
                "--tile_names", tile, "--suffix", suffix, option, value)
        masks, edges, heat = [work / p.name for p in (masks, edges, heat)]
    vertices = work / "vertices"
    run(POST / "extract_vertices_from_heatmap.py", "--input_dir", heat,
        "--save_dir", vertices, "--kernel_size", 3, "--threshold", 0.5)
    common = ["--vertex_json_folder", vertices, "--parcel_mask_folder", masks,
              "--coco_gt_json", gt, "--workers", workers, "--dist_thresh", 5,
              "--corner_eps", 2, "--angle_thresh_deg", 0.1, "--snap_mode", "global",
              "--disable_dense_ring_fallback", "--export_float"]
    if tile:
        run(POLY / "edge_prob_watershed_chain_pslg_polygonize.py",
            "--input_dir", edges, "--debug_file", tile + ".npy", "--gaussian_sigma", 1,
            "--seed_threshold", 0.1, "--min_seed_area", 1000, "--background_seed_min_area", 16,
            "--seed_parcel_threshold", 0.5, *common,
            "--out_coco_json", out / "pred" / gt.name)
    else:
        labels = work / "region_label_maps"
        run(POLY / "edge_prob_watershed_region_label.py", "--input_dir", edges,
            "--output_dir", labels, "--gaussian_sigma", 1, "--seed_threshold", 0.25,
            "--min_seed_area", 16)
        run(POLY / "region_label_chain_pslg_polygonize.py", "--label_map_folder", labels,
            *common, "--out_coco_json", out / "pred.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATA)
    parser.add_argument("stage", choices=["prepare", "train", "patch-test", "patch-post",
                                          "tile-test", "tile-post"])
    parser.add_argument("--tiles", nargs="+", help="Tile folder names. Defaults to all available tiles.")
    parser.add_argument("--output", type=Path, help="Prediction root for testing or post-processing.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--edge-scale", type=float)
    parser.add_argument("--vertex-scale", type=float)
    args = parser.parse_args()
    if args.tiles and not args.stage.startswith("tile-"):
        parser.error("--tiles requires a tile stage")
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "tools"), str(ROOT / POST),
                                               os.environ.get("PYTHONPATH", "")])
    name, edge, vertex = DATA[args.dataset]
    data = Path("..") / name
    exp = f"{args.dataset}_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8"
    cfg = Path("config-files/topo_agri") / (exp + ".yaml")
    model = Path("outputs") / exp
    if args.stage == "prepare":
        return prepare(data, args.workers)
    if args.stage == "train":
        return run("scripts/train_iter.py", "--config-file", cfg)
    level, action = args.stage.split("-")
    out = args.output or model / level
    source = data / "test_overlap_512_256"
    tiles = [""]
    if level == "tile":
        folder = source if action == "test" else out / "parcel_mask_viz"
        tiles = args.tiles or sorted(p.name for p in folder.iterdir() if p.is_dir())
        if not tiles or any(Path(t).name != t or t == ".." for t in tiles):
            parser.error("Expected tile folder names")
    if action == "test":
        marker = model / "last_checkpoint"
        if not marker.is_file() or not Path(marker.read_text().strip()).is_file():
            raise SystemExit(f"Set {marker} to the path of a trained checkpoint.")
    for tile in tiles:
        if action == "post":
            place = tile.removesuffix("_offset") if args.dataset == "iflytek" else tile
            gt = data / "whole_Json" / (place + ".json") if tile else data / "annotations/test.json"
            postprocess(out, tile, gt, args.workers)
            continue
        options = ["--config-file", cfg, "--sampler", "ddim", "--ddim-steps", args.steps]
        if tile:
            run("scripts/infer_image_tiles.py", *options, "--input-path", source / tile,
                "--output-dir", out)
        else:
            run("scripts/test.py", *options, "TEST_OUTPUT_DIR", out, "TEST_LDM_MASK_PNG_ONLY", True)
        decode(out, tile, args.edge_scale or edge, args.vertex_scale or vertex, args.workers)


if __name__ == "__main__":
    main()
