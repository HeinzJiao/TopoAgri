#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run inference on one image or one image directory under a given configuration.

This script loads the model defined by the config file, restores a checkpoint,
applies the same test-time preprocessing as `scripts/test.py`, and saves class-ID
PNG masks, segmentation previews, probabilities, and vertex latents.

Example:
    python scripts/infer_image.py --config-file /path/to/config.yaml \
        --input-path /path/to/image_or_dir --sampler ddim --ddim-steps 200
"""

import argparse
import logging
import os
import os.path as osp

import numpy as np
import torch
from PIL import Image
from skimage import io
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate
from tqdm import tqdm
from yacs.config import CfgNode as CN

from topomapper.config import cfg
from topomapper.dataset.transforms import Compose, Normalize, ResizeImage, ToTensor
from topomapper.utils.checkpoint import DetectronCheckpointer
from topomapper.utils.comm import to_single_device
from topomapper.utils.logger import setup_logger
from tools.test_pipelines import CATEGORY_COLORS_BGR, binary_id_to_color, seg_mask_to_image

torch.multiprocessing.set_sharing_strategy('file_system')

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Image inference")
    parser.add_argument(
        "--config-file",
        metavar="FILE",
        type=str,
        required=True,
        help="Path to the config file.",
    )
    parser.add_argument(
        "--input-path",
        type=str,
        required=True,
        help="Path to one input image or one directory of input images.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path. If omitted, load the latest checkpoint from cfg.OUTPUT_DIR.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Optional output directory. If omitted, use cfg.OUTPUT_DIR or cfg.TEST_OUTPUT_DIR.",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default=None,
        choices=["direct", "ddim", "ddpm", "flow"],
        help="Sampling method to use.",
    )
    parser.add_argument(
        "--ddim-steps",
        type=int,
        default=200,
        help="Number of DDIM sampling steps.",
    )
    parser.add_argument(
        "--fm-steps",
        type=int,
        default=None,
        help="Number of fixed ODE steps for Flow inference.",
    )
    parser.add_argument(
        "--fm-solver",
        type=str,
        default=None,
        choices=["euler", "heun"],
        help="Fixed-step ODE solver for Flow inference.",
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="Modify config options using the command line.",
    )
    return parser.parse_args()


def resolve_model_class(cfg):
    dataset_name = cfg.DATASETS.TRAIN[0]

    backbones_for_uper = {"VMamba", "HRNet48v2", "HRNet32v2", "HRNet18v2", "ResNetUNet101"}
    if cfg.MODEL.NAME not in backbones_for_uper:
        raise ValueError(f"Unsupported backbone for UPer detector: {cfg.MODEL.NAME}")

    uc = getattr(cfg.MODEL, "unet_config", None)
    use_ldm = isinstance(uc, CN) and bool(uc.get("target", None))
    generator_type = str(getattr(cfg.MODEL, "GENERATOR_TYPE", "auto")).lower()
    if generator_type == "ldm":
        use_ldm = True

    enable_mask = bool(getattr(cfg.MODEL, "ENABLE_MASK_BRANCH", True))
    semseg_only = bool(getattr(cfg.MODEL, "SEMSEG_ONLY", False))
    dual_seg = bool(getattr(cfg.MODEL, "DUAL_SEG", False))
    latent_unet = bool(getattr(cfg.MODEL, "LATENT_UNET", False))
    joint_latent = bool(getattr(cfg.MODEL, "JOINT_LATENT", False))
    edge_head_multicue = bool(getattr(cfg.MODEL, "EDGE_HEAD_MULTICUE", False))
    use_rgee = bool(getattr(cfg.MODEL, "RGEE", False))
    fuse_type = str(getattr(cfg.MODEL, "FUSE", getattr(cfg.MODEL, "COND_FUSE_TYPE", "concat"))).lower()

    is_vh = cfg.DATASETS.FACTORY == "VertexHeatmapTrainDataset"
    is_mask_only = dataset_name == "deventer_512_train"
    is_vh_afm = dataset_name == "deventer_512_train_with_vertex_heatmap_afm"

    if generator_type == "flow":
        from topomapper.upernet_detector_vh_m_fm import BuildingUPerNetFlowDetector
        return BuildingUPerNetFlowDetector

    if semseg_only:
        from topomapper.upernet_detector_semseg import BuildingUPerNetSemSegDetector as BuildingUPerNetDetector
        return BuildingUPerNetDetector

    if latent_unet:
        from topomapper.upernet_detector_vh_m_latent_unet_dualseg import (
            BuildingUPerNetDualSegLatentUNetDetector as BuildingUPerNetDetector,
        )
        return BuildingUPerNetDetector

    if use_ldm:
        if enable_mask:
            if dual_seg:
                if joint_latent:
                    if edge_head_multicue:
                        if use_rgee and fuse_type == "pacm":
                            raise NotImplementedError(
                                "PACM + RGEE is not implemented yet. "
                                "Please use either MODEL.RGEE=True with MODEL.FUSE='concat', "
                                "or MODEL.RGEE=False with MODEL.FUSE='pacm'."
                            )
                        if use_rgee:
                            from topomapper.upernet_detector_vh_m_ldm_dualseg_jointlatent_edgehead_multicue_rgee import (
                                BuildingUPerNetDualSegJointLatentEdgeHeadMultiCueRGEEDetector as BuildingUPerNetDetector,
                            )
                        elif fuse_type == "pacm":
                            from topomapper.upernet_detector_vh_m_ldm_dualseg_jointlatent_edgehead_multicue_pacm import (
                                BuildingUPerNetDualSegJointLatentEdgeHeadMultiCuePACMDetector as BuildingUPerNetDetector,
                            )
                        else:
                            from topomapper.upernet_detector_vh_m_ldm_dualseg_jointlatent_edgehead_multicue import (
                                BuildingUPerNetDualSegJointLatentEdgeHeadMultiCueDetector as BuildingUPerNetDetector,
                            )
                    else:
                        from topomapper.upernet_detector_vh_m_ldm_dualseg_jointlatent import (
                            BuildingUPerNetDualSegJointLatentDetector as BuildingUPerNetDetector,
                        )
                else:
                    from topomapper.upernet_detector_vh_m_ldm_dualseg import (
                        BuildingUPerNetDualSegDetector as BuildingUPerNetDetector,
                    )
            else:
                from topomapper.upernet_detector_vh_m_ldm import BuildingUPerNetDetector
            return BuildingUPerNetDetector

        if joint_latent:
            from topomapper.upernet_detector_vh_ldm_jointlatent import (
                BuildingUPerNetJointLatentDetector as BuildingUPerNetDetector,
            )
        else:
            from topomapper.upernet_detector_vh_ldm import BuildingUPerNetDetector
        return BuildingUPerNetDetector

    if dual_seg:
        if is_vh:
            from topomapper.upernet_detector_vertexheatmap_deconv_dualseg import (
                BuildingUPerNetVertexHeatmapDualSegDetector as BuildingUPerNetDetector,
            )
        else:
            from topomapper.upernet_detector_dualseg import BuildingUPerNetDualSegDetector as BuildingUPerNetDetector
        return BuildingUPerNetDetector

    if is_vh:
        upsample_method = cfg.MODEL.DECODE_HEAD.get("UPSAMPLE_METHOD", None)
        if upsample_method in {"deconv", "bilinear", "nearest"}:
            from topomapper.upernet_detector_vertexheatmap_deconv import BuildingUPerNetDetector
            return BuildingUPerNetDetector

        from topomapper.upernet_detector_vertexheatmap import BuildingUPerNetDetector
        return BuildingUPerNetDetector

    if is_mask_only:
        from topomapper.upernet_detector import BuildingUPerNetDetector
        return BuildingUPerNetDetector

    if is_vh_afm:
        from topomapper.upernet_detector_vertexheatmap_afm import BuildingUPerNetDetector
        return BuildingUPerNetDetector

    raise ValueError(
        f"Unsupported dataset '{dataset_name}' or incompatible model configuration '{cfg.MODEL.NAME}'."
    )


def collect_input_images(input_path):
    if osp.isfile(input_path):
        image_paths = [input_path]
    elif osp.isdir(input_path):
        image_paths = []
        for name in sorted(os.listdir(input_path)):
            path = osp.join(input_path, name)
            if osp.isfile(path) and osp.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                image_paths.append(path)
    else:
        raise ValueError(f"Input path does not exist: {input_path}")

    if not image_paths:
        raise ValueError(f"No input images found: {input_path}")
    stems = [osp.splitext(osp.basename(path))[0] for path in image_paths]
    if len(set(stems)) != len(stems):
        raise ValueError("Input images must have unique filename stems to avoid overwriting outputs.")
    return image_paths


def build_test_transform(cfg):
    return Compose(
        [
            ResizeImage(cfg.DATASETS.IMAGE.HEIGHT, cfg.DATASETS.IMAGE.WIDTH),
            ToTensor(),
            Normalize(
                cfg.DATASETS.IMAGE.PIXEL_MEAN,
                cfg.DATASETS.IMAGE.PIXEL_STD,
                cfg.DATASETS.IMAGE.TO_255,
            ),
        ]
    )


class ImageInferenceDataset(Dataset):
    def __init__(self, cfg, image_paths):
        self.image_paths = image_paths
        self.transform = build_test_transform(cfg)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = io.imread(image_path).astype(np.float32)[:, :, :3]
        height, width = image.shape[:2]
        ann = {
            "filename": osp.basename(image_path),
            "height": height,
            "width": width,
        }
        image, ann = self.transform(image, ann)
        return image, ann


def collate_inference_batch(batch):
    return default_collate([b[0] for b in batch]), [b[1] for b in batch]


def build_inference_loader(cfg, image_paths):
    dataset = ImageInferenceDataset(cfg, image_paths)
    return DataLoader(
        dataset,
        batch_size=cfg.SOLVER.IMS_PER_BATCH,
        collate_fn=collate_inference_batch,
        shuffle=False,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
    )


def disable_inference_ema_prints(model):
    inner = model.module if hasattr(model, "module") else model
    if hasattr(inner, "ema_scope"):
        original_ema_scope = inner.ema_scope
        inner.ema_scope = lambda context=None, _orig=original_ema_scope: _orig(
            None if context == "inference" else context
        )


def save_segmentation_outputs(output_dir, filename_stem, seg_mask, prob_map):
    prob_map_npy_dir = osp.join(output_dir, "prob_map_npy")
    prob_map_viz_dir = osp.join(output_dir, "prob_map_viz")
    seg_mask_viz_dir = osp.join(output_dir, "seg_mask_viz")
    seg_mask_png_dir = osp.join(output_dir, "seg_mask_png")

    os.makedirs(prob_map_npy_dir, exist_ok=True)
    os.makedirs(prob_map_viz_dir, exist_ok=True)
    os.makedirs(seg_mask_viz_dir, exist_ok=True)
    os.makedirs(seg_mask_png_dir, exist_ok=True)

    np.save(osp.join(prob_map_npy_dir, f"{filename_stem}.npy"), prob_map.astype(np.float32))
    Image.fromarray(seg_mask.astype(np.uint8)).save(
        osp.join(seg_mask_png_dir, f"{filename_stem}.png")
    )
    if prob_map.shape[0] == 5:
        # Match visualize_all_categories_vectorized.py, including sparse-class patches.
        palette = np.array([CATEGORY_COLORS_BGR[i][::-1] for i in range(5)], dtype=np.uint8)
        preview = Image.fromarray(palette[seg_mask])
    else:
        preview = seg_mask_to_image(seg_mask)
    preview.save(osp.join(seg_mask_viz_dir, f"{filename_stem}.png"))

    for class_id in range(prob_map.shape[0]):
        prob_img = (prob_map[class_id] * 255.0).clip(0, 255).astype(np.uint8)
        Image.fromarray(prob_img, mode="L").save(
            osp.join(prob_map_viz_dir, f"{filename_stem}_prob_{class_id}.png")
        )


def save_parcel_outputs(output_dir, filename_stem, parcel_mask):
    parcel_mask_viz_dir = osp.join(output_dir, "parcel_mask_viz")

    os.makedirs(parcel_mask_viz_dir, exist_ok=True)

    h, w = parcel_mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in binary_id_to_color.items():
        color_mask[parcel_mask == class_id] = color
    Image.fromarray(color_mask).save(osp.join(parcel_mask_viz_dir, f"{filename_stem}.png"))


def save_vertex_heatmap_outputs(output_dir, filename_stem, heatmap):
    heatmap_npy_dir = osp.join(output_dir, "junction_prob_npy")
    heatmap_viz_dir = osp.join(output_dir, "junction_prob_viz")
    os.makedirs(heatmap_npy_dir, exist_ok=True)
    os.makedirs(heatmap_viz_dir, exist_ok=True)

    heatmap = np.asarray(heatmap, dtype=np.float32)
    np.save(osp.join(heatmap_npy_dir, f"{filename_stem}.npy"), heatmap)
    heatmap_image = (np.clip(heatmap, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(heatmap_image, mode="L").save(
        osp.join(heatmap_viz_dir, f"{filename_stem}.png")
    )


def save_latent_outputs(output_dir, sampler, filename_stem, vertex_latent, edge_latent):
    vertex_heatmap_latent_dir = osp.join(output_dir, sampler, "vertex_heatmap_latent_pt")
    os.makedirs(vertex_heatmap_latent_dir, exist_ok=True)
    torch.save(vertex_latent, osp.join(vertex_heatmap_latent_dir, f"{filename_stem}.pt"))

    if edge_latent is not None:
        edge_mask_latent_dir = osp.join(output_dir, sampler, "edge_mask_latent_pt")
        os.makedirs(edge_mask_latent_dir, exist_ok=True)
        torch.save(edge_latent, osp.join(edge_mask_latent_dir, f"{filename_stem}.pt"))


def build_model(cfg, checkpoint_path):
    logger = logging.getLogger("testing")
    device = cfg.MODEL.DEVICE

    model_class = resolve_model_class(cfg)
    model = model_class(cfg).to(device)

    inner = model.module if hasattr(model, "module") else model
    if getattr(inner, "use_ema", False):
        logger.info(f"EMA enabled for inference (decay={getattr(inner, 'ema_decay', None)}).")

    checkpointer = DetectronCheckpointer(
        cfg,
        model,
        save_dir=cfg.OUTPUT_DIR,
        save_to_disk=True,
        logger=logger,
    )
    if checkpoint_path:
        checkpointer.load(checkpoint_path, use_latest=False)
    else:
        checkpointer.load()

    disable_inference_ema_prints(model)
    return model.eval()


def save_batch_outputs(cfg, output_dir, annotations, output):
    batch_mask_probs = output.get("mask_prob", None)
    batch_seg_masks = output.get("seg_mask", None)
    batch_parcel_masks = output.get("parcel_seg_mask", None)
    batch_vertex_heatmaps = output.get("jloc_prob", None)
    vertex_latent_recon = output.get("vertex_heatmap_latent_recon", None)
    edge_latent_recon = output.get("edge_mask_latent_recon", None)

    for idx, ann in enumerate(annotations):
        filename_stem = osp.splitext(ann["filename"])[0]

        if batch_mask_probs is not None and batch_seg_masks is not None:
            save_segmentation_outputs(
                output_dir,
                filename_stem,
                batch_seg_masks[idx].numpy(),
                batch_mask_probs[idx].numpy(),
            )

        if batch_parcel_masks is not None:
            save_parcel_outputs(
                output_dir,
                filename_stem,
                batch_parcel_masks[idx].numpy(),
            )

        if batch_vertex_heatmaps is not None:
            save_vertex_heatmap_outputs(
                output_dir,
                filename_stem,
                batch_vertex_heatmaps[idx].numpy(),
            )

        if vertex_latent_recon is not None:
            edge_latent = None if edge_latent_recon is None else edge_latent_recon[idx]
            save_latent_outputs(
                output_dir,
                cfg.SAMPLER,
                filename_stem,
                vertex_latent_recon[idx],
                edge_latent,
            )


def infer_dataset(cfg, model, image_paths, output_dir):
    device = cfg.MODEL.DEVICE
    loader = build_inference_loader(cfg, image_paths)

    for images, annotations in tqdm(loader, desc="Inference", leave=True):
        with torch.no_grad():
            output, _ = model(images.to(device), to_single_device(annotations, device))
            output = to_single_device(output, "cpu")
        save_batch_outputs(cfg, output_dir, annotations, output)


def main():
    args = parse_args()

    cfg.merge_from_file(args.config_file)
    generator_type = str(getattr(cfg.MODEL, "GENERATOR_TYPE", "auto")).lower()
    if generator_type == "flow":
        if args.sampler not in {None, "flow"}:
            raise ValueError("Flow configs require --sampler flow.")
        cfg.SAMPLER = "flow"
    else:
        if args.sampler == "flow":
            raise ValueError("--sampler flow requires MODEL.GENERATOR_TYPE=flow.")
        cfg.SAMPLER = "direct" if args.sampler is None else args.sampler
    if args.ddim_steps is not None:
        cfg.DDIM_STEPS = args.ddim_steps
    if args.fm_steps is not None:
        cfg.MODEL.FLOW.STEPS = args.fm_steps
    if args.fm_solver is not None:
        cfg.MODEL.FLOW.SOLVER = args.fm_solver
    if args.output_dir:
        cfg.TEST_OUTPUT_DIR = args.output_dir

    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = cfg.TEST_OUTPUT_DIR if cfg.TEST_OUTPUT_DIR else cfg.OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    logger = setup_logger("testing", output_dir, out_file="infer_image_log.txt")
    logger.info(args)
    logger.info(f"Loaded configuration file {args.config_file}")
    logger.info(f"Checkpoint load dir (cfg.OUTPUT_DIR): {cfg.OUTPUT_DIR}")
    logger.info(f"Inference output dir: {output_dir}")

    image_paths = collect_input_images(args.input_path)
    logger.info(f"Found {len(image_paths)} image(s) under: {args.input_path}")
    logger.info(f"Inference batch size: {cfg.SOLVER.IMS_PER_BATCH}")
    model = build_model(cfg, args.checkpoint)
    infer_dataset(cfg, model, image_paths, output_dir)
    logger.info(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()

    """
    PYTHONPATH=./:$PYTHONPATH python scripts/infer_image.py --config-file config-files/topo_agri/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8.yaml \
        --input-path ../AI4SmallFarms/test_overlap_512_256/58_cambodia \
        --sampler ddim \
        --ddim-steps 200 \
        --output-dir outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_kl4_b8/test_overlap_512_256
    """
