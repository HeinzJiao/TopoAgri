#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Testing pipelines for model inference output export.

This module runs dataset-level inference and saves masks, probability maps,
and optional latent reconstructions for downstream evaluation and analysis.
"""

import os
import os.path as osp
import json
import torch
import logging
import numpy as np
import scipy
from PIL import Image
from tqdm import tqdm
from skimage import io
from yacs.config import CfgNode as CN
from topomapper.utils.comm import to_single_device
from topomapper.dataset import build_test_dataset

# Binary visualization color mapping for background / foreground outputs.
binary_id_to_color = {
    0: (0, 0, 0),        # background
    1: (255, 255, 255),  # foreground
}

CATEGORY_COLORS_BGR = {
    4: (237, 174, 120),  # Water
    3: (181, 226, 173),  # Vegetation
    2: (234, 245, 251),  # Unvegetated
    1: (193, 167, 141),  # Road
    0: (199, 224, 242),  # Building
}


def seg_mask_to_image(seg_mask):
    seg_mask = np.asarray(seg_mask)

    if seg_mask.ndim != 2:
        raise ValueError(f"Expected a 2D segmentation mask, got shape {seg_mask.shape}")

    unique_ids = np.unique(seg_mask)
    if len(unique_ids) <= 2:
        bw_mask = (seg_mask > 0).astype(np.uint8) * 255
        return Image.fromarray(bw_mask, mode="L")

    h, w = seg_mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, bgr in CATEGORY_COLORS_BGR.items():
        color_mask[seg_mask == class_id] = (bgr[2], bgr[1], bgr[0])
    return Image.fromarray(color_mask, mode="RGB")

class TestPipeline():
    def __init__(self, cfg, eval_type='coco_iou'):
        self.cfg = cfg
        self.device = cfg.MODEL.DEVICE
        self.dataset_name = cfg.DATASETS.TEST[0]
        self.eval_type = eval_type
        uc = getattr(cfg.MODEL, "unet_config", None)
        self.use_ldm = isinstance(uc, CN) and bool(uc.get("target", None))
        self.sampler = cfg.get("SAMPLER", None)

        # Default: cfg.OUTPUT_DIR (keep old behavior)
        # Override: cfg.TEST.OUTPUT_DIR (only for test-time outputs, e.g., zero-shot)
        self.output_dir = cfg.TEST_OUTPUT_DIR if cfg.TEST_OUTPUT_DIR else cfg.OUTPUT_DIR

        self.gt_file = ''
        self.dt_file = ''
    
    def test(self, model):
        if self.use_ldm:
            self.test_on_deventer_ldm(model, self.dataset_name)
        elif (
            bool(getattr(self.cfg.MODEL, "SEMSEG_ONLY", False))
            or bool(getattr(self.cfg.MODEL, "DUAL_SEG", False))
            or self.cfg.DATASETS.FACTORY == "VertexHeatmapTrainDataset"
            or 'deventer' in self.dataset_name
        ):
            self.test_on_deventer(model, self.dataset_name)

    def test_on_deventer(self, model, dataset_name):
        logger = logging.getLogger("testing")
        logger.info(f'Testing on {dataset_name} dataset')

        # Build the test dataset.
        test_dataset = build_test_dataset(self.cfg)

        # Create output directories.
        seg_prob_npy_dir = osp.join(self.output_dir, 'seg_prob_npy')  # Segmentation probabilities (.npy).
        seg_mask_npy_dir = osp.join(self.output_dir, 'seg_mask_npy')  # Class-ID segmentation masks (.npy).
        junc_prob_npy_dir = osp.join(self.output_dir, 'junction_prob_npy')  # Junction probability maps (.npy).
        seg_mask_viz_dir = osp.join(self.output_dir, 'seg_mask_viz')  # Segmentation mask visualization (.png).
        parcel_prob_npy_dir = osp.join(self.output_dir, 'parcel_prob_npy')
        parcel_mask_viz_dir = osp.join(self.output_dir, 'parcel_mask_viz')

        os.makedirs(seg_prob_npy_dir, exist_ok=True)
        os.makedirs(seg_mask_npy_dir, exist_ok=True)
        os.makedirs(junc_prob_npy_dir, exist_ok=True)
        os.makedirs(seg_mask_viz_dir, exist_ok=True)

        # Run inference.
        logging.getLogger("testing").info(f"Test outputs will be saved to: {self.output_dir}")
        for i, (images, annotations) in enumerate(tqdm(test_dataset)):
            with torch.no_grad():
                output, _ = model(images.to(self.device), to_single_device(annotations, self.device))
                output = to_single_device(output, 'cpu')

            batch_mask_probs = output['mask_prob']  # (B, num_classes, H, W), per-class probability map.
            batch_seg_masks = output['seg_mask']  # (B, H, W), int64 segmentation label map.
            batch_junc_probs = output.get('jloc_prob', None)  # (B, H, W), float junction probability map.
            batch_parcel_probs = output.get('parcel_mask_prob', None)
            batch_parcel_masks = output.get('parcel_seg_mask', None)
            if batch_parcel_probs is not None and batch_parcel_masks is not None:
                os.makedirs(parcel_prob_npy_dir, exist_ok=True)
                os.makedirs(parcel_mask_viz_dir, exist_ok=True)
            if 'reseg_mask' in output:
                batch_reseg_masks = output['reseg_mask']

            for b in range(images.size(0)):
                filename = annotations[b]['filename']
                name_no_ext = os.path.splitext(filename)[0]

                seg_prob = batch_mask_probs[b].numpy()  # (num_classes, H, W)
                seg_mask = batch_seg_masks[b].numpy()  # (H, W)
                # Save the segmentation probability map (.npy).
                np.save(osp.join(seg_prob_npy_dir, f'{name_no_ext}.npy'), seg_prob)
                np.save(osp.join(seg_mask_npy_dir, f'{name_no_ext}.npy'), seg_mask.astype(np.uint8))
                seg_mask_to_image(seg_mask).save(osp.join(seg_mask_viz_dir, f'{name_no_ext}.png'))

                if batch_junc_probs is not None:
                    junc_prob = batch_junc_probs[b].numpy()  # (H, W)
                    np.save(osp.join(junc_prob_npy_dir, f'{name_no_ext}.npy'), junc_prob)
                if batch_parcel_probs is not None and batch_parcel_masks is not None:
                    parcel_prob = batch_parcel_probs[b].numpy()
                    parcel_mask = batch_parcel_masks[b].numpy()
                    np.save(osp.join(parcel_prob_npy_dir, f'{name_no_ext}.npy'), parcel_prob)
                    seg_mask_to_image(parcel_mask).save(osp.join(parcel_mask_viz_dir, f'{name_no_ext}.png'))
        logger.info(f'All segmentation probs (.npy) saved to: {seg_prob_npy_dir}')
        logger.info(f'All class-ID segmentation masks (.npy) saved to: {seg_mask_npy_dir}')
        logger.info(f'All segmentation mask visualizations saved to: {seg_mask_viz_dir}')
        if batch_junc_probs is not None:
            logger.info(f'All junction probability maps (.npy) saved to: {junc_prob_npy_dir}')
        if batch_parcel_probs is not None and batch_parcel_masks is not None:
            logger.info(f'All parcel probs (.npy) saved to: {parcel_prob_npy_dir}')
            logger.info(f'All parcel mask visualizations saved to: {parcel_mask_viz_dir}')

    def test_on_deventer_ldm(self, model, dataset_name):
        logger = logging.getLogger("testing")
        logger.info(f'Testing on {dataset_name} dataset')

        # Build the test dataset.
        test_dataset = build_test_dataset(self.cfg)

        # Create output directories.
        prob_map_npy_dir = osp.join(self.output_dir, 'prob_map_npy')      # probability map (.npy)
        prob_map_viz_dir = osp.join(self.output_dir, 'prob_map_viz')      # Grayscale probability maps (.png).
        seg_mask_npy_dir = osp.join(self.output_dir, 'seg_mask_npy')      # Class-ID segmentation masks (.npy).
        seg_mask_viz_dir = osp.join(self.output_dir, 'seg_mask_viz')      # Segmentation mask visualization (.png).

        # Save optional parcel outputs for dual-seg models. Older models do not
        # provide these keys and will skip this block automatically.
        parcel_mask_viz_dir = osp.join(self.output_dir, 'parcel_mask_viz')
        vertex_heatmap_latent_dir = osp.join(self.output_dir, self.sampler, 'vertex_heatmap_latent_pt')
        edge_mask_latent_dir = osp.join(self.output_dir, self.sampler, 'edge_mask_latent_pt')

        os.makedirs(vertex_heatmap_latent_dir, exist_ok=True)
        mask_png_only = self.cfg.get('TEST_LDM_MASK_PNG_ONLY', False)

        # Run inference.
        for i, (images, annotations) in enumerate(tqdm(test_dataset)):
            with torch.no_grad():
                output, _ = model(images.to(self.device), to_single_device(annotations, self.device))
                if mask_png_only:
                    export_keys = ('seg_mask', 'parcel_seg_mask', 'vertex_heatmap_latent_recon', 'edge_mask_latent_recon')
                    output = {key: output[key] for key in export_keys if key in output}
                output = to_single_device(output, 'cpu')

            batch_mask_probs = output.get('mask_prob', None)
            batch_seg_masks = output.get('seg_mask', None)

            save_seg_arrays = batch_mask_probs is not None and batch_seg_masks is not None
            save_seg_png = save_seg_arrays or (mask_png_only and batch_seg_masks is not None)
            if save_seg_arrays:
                os.makedirs(prob_map_npy_dir, exist_ok=True)
                os.makedirs(prob_map_viz_dir, exist_ok=True)
                os.makedirs(seg_mask_npy_dir, exist_ok=True)
            if save_seg_png:
                os.makedirs(seg_mask_viz_dir, exist_ok=True)

            # Optional parcel outputs for dual-seg models; None for older models.
            batch_parcel_masks = output.get('parcel_seg_mask', None)
            vertex_heatmap_latent_recon = output['vertex_heatmap_latent_recon']  # shape: (B, 3, H/4, W/4)
            edge_mask_latent_recon = output.get('edge_mask_latent_recon', None)

            for b in range(images.size(0)):
                filename = annotations[b]['filename']
                name_no_ext = os.path.splitext(filename)[0]

                if save_seg_png:
                    seg_mask = batch_seg_masks[b].numpy()
                    seg_mask_to_image(seg_mask).save(osp.join(seg_mask_viz_dir, f'{name_no_ext}.png'))

                if save_seg_arrays:
                    prob_map = batch_mask_probs[b].numpy().astype(np.float32)
                    np.save(osp.join(prob_map_npy_dir, f'{name_no_ext}.npy'), prob_map)
                    np.save(osp.join(seg_mask_npy_dir, f'{name_no_ext}.npy'), seg_mask.astype(np.uint8))
                    for class_id, channel in enumerate(prob_map):
                        prob_img = (channel * 255.0).clip(0, 255).astype(np.uint8)
                        Image.fromarray(prob_img, mode='L').save(
                            osp.join(prob_map_viz_dir, f'{name_no_ext}_prob_{class_id}.png')
                        )

                # If parcel outputs are available, also save parcel masks.
                if batch_parcel_masks is not None:
                    os.makedirs(parcel_mask_viz_dir, exist_ok=True)

                    parcel_mask = batch_parcel_masks[b].numpy()

                    ph, pw = parcel_mask.shape
                    parcel_color_mask = np.zeros((ph, pw, 3), dtype=np.uint8)
                    for class_id, color in binary_id_to_color.items():
                        parcel_color_mask[parcel_mask == class_id] = color
                    Image.fromarray(parcel_color_mask).save(osp.join(parcel_mask_viz_dir, f'{name_no_ext}.png'))

                # Save the reconstructed vertex heatmap latent as `.pt`.
                save_path = osp.join(vertex_heatmap_latent_dir, f"{name_no_ext}.pt")
                torch.save(vertex_heatmap_latent_recon[b], save_path)

                if edge_mask_latent_recon is not None:
                    os.makedirs(edge_mask_latent_dir, exist_ok=True)
                    edge_save_path = osp.join(edge_mask_latent_dir, f"{name_no_ext}.pt")
                    torch.save(edge_mask_latent_recon[b], edge_save_path)

        if not mask_png_only and os.path.isdir(prob_map_npy_dir):
            logger.info(f'All probability maps (.npy) saved to: {prob_map_npy_dir}')
        if not mask_png_only and os.path.isdir(prob_map_viz_dir):
            logger.info(f'All probability visualizations saved to: {prob_map_viz_dir}')
        if not mask_png_only and os.path.isdir(seg_mask_npy_dir):
            logger.info(f'All class-ID segmentation masks (.npy) saved to: {seg_mask_npy_dir}')
        if os.path.isdir(seg_mask_viz_dir):
            logger.info(f'All segmentation mask visualizations saved to: {seg_mask_viz_dir}')
        logger.info(f'All vertex heatmap latents (.pt) saved to: {vertex_heatmap_latent_dir}')
        if os.path.isdir(edge_mask_latent_dir):
            logger.info(f'All edge mask latents (.pt) saved to: {edge_mask_latent_dir}')
        # This directory is populated only when parcel outputs are present.
        if os.path.isdir(parcel_mask_viz_dir):
            logger.info(f'Parcel mask visualizations will be saved to: {parcel_mask_viz_dir}')


            
