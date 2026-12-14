#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dual-segmentation detector with direct latent-vertex UNet regression.

The model keeps the standard ACPV-Net backbone and dual-segmentation branches,
but replaces diffusion training and sampling with deterministic KL-4 vertex
latent prediction. The UNet receives UPerNet features and returns a three-
channel latent tensor at one-quarter image resolution.
"""

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .modules.ema import LitEma
from .upernet_detector_vh_m_ldm_dualseg import BuildingUPerNetDualSegDetector


class BuildingUPerNetDualSegLatentUNetDetector(BuildingUPerNetDualSegDetector):
    """Predict vertex latents directly without noise or diffusion sampling."""

    def __init__(self, cfg, test=False):
        super().__init__(cfg, test=test)

        # Keep the configured UNet while removing its noisy-latent wrapper.
        direct_unet = self.model.diffusion_model
        self.model = direct_unet
        if self.use_ema:
            del self.model_ema
            self.model_ema = LitEma(
                self.model,
                decay=self.ema_decay,
                use_num_upates=self.ema_use_num_updates,
            )

    def predict_vertex_latent(self, features):
        fixed_timestep = torch.zeros(
            features.shape[0], dtype=torch.long, device=features.device
        )
        return self.model(features, timesteps=fixed_timestep)

    def forward_train(self, images, annotations=None, iteration=None, output_dir=None):
        self.train_step += 1

        inputs = self.backbone(images)
        features = self.uper_head(inputs)
        features_aux = self.auxiliary_head(inputs)

        edge_pred = self.mask_predictor(features)
        edge_pred = F.interpolate(
            edge_pred, scale_factor=4, mode="bilinear", align_corners=False
        )
        edge_pred_aux = self.mask_aux_predictor(features_aux)

        parcel_feature = self.parcel_mask_head(features)
        parcel_pred = self.parcel_mask_predictor(parcel_feature)
        parcel_pred = F.interpolate(
            parcel_pred, scale_factor=4, mode="bilinear", align_corners=False
        )
        parcel_pred_aux = self.parcel_aux_predictor(features_aux)

        targets, _ = self.formatter(annotations)
        latent_gt = targets["vertex_heatmap_latent"]
        latent_pred = self.predict_vertex_latent(features)

        edge_gt = targets["mask"].squeeze(1).long()
        parcel_gt = targets["parcel_mask"].squeeze(1).long()

        loss_dict = {
            "loss_vertex_heatmap_l1": F.l1_loss(latent_pred, latent_gt),
            "loss_mask": self.segmentation_loss(
                edge_pred, edge_gt, loss_type=self.mask_loss_type
            ),
            "loss_mask_aux": self.segmentation_loss(
                edge_pred_aux, edge_gt, loss_type=self.mask_aux_loss_type
            ),
            "loss_parcel_mask": self.segmentation_loss(
                parcel_pred,
                parcel_gt,
                loss_type=self.parcel_loss_type,
                w_bg=self.parcel_w_bg,
                w_obj=self.parcel_w_obj,
            ),
            "loss_parcel_mask_aux": self.segmentation_loss(
                parcel_pred_aux,
                parcel_gt,
                loss_type=self.parcel_aux_loss_type,
                w_bg=self.parcel_w_bg,
                w_obj=self.parcel_w_obj,
            ),
        }

        if iteration is not None and output_dir is not None and iteration % 5000 == 0:
            with torch.no_grad():
                if self.use_ema:
                    with self.ema_scope(context=f"viz@iter{iteration}"):
                        latent_vis = self.predict_vertex_latent(features)
                else:
                    latent_vis = latent_pred

                visualize_latent_unet_dualseg(
                    output_dir=output_dir,
                    images=images,
                    latent_gt=latent_gt,
                    latent_pred=latent_vis,
                    edge_pred=edge_pred,
                    edge_pred_aux=edge_pred_aux,
                    edge_gt=edge_gt,
                    parcel_pred=parcel_pred,
                    parcel_pred_aux=parcel_pred_aux,
                    parcel_gt=parcel_gt,
                    iteration=iteration,
                )

        return loss_dict, {}

    def forward_test(self, images, annotations=None, sampler="direct", ddim_steps=200):
        inputs = self.backbone(images)
        features = self.uper_head(inputs)

        edge_pred = self.mask_predictor(features)
        edge_pred = F.interpolate(
            edge_pred, scale_factor=4, mode="bilinear", align_corners=False
        )
        edge_mask_prob = edge_pred.softmax(dim=1)
        edge_seg_mask = edge_mask_prob.argmax(dim=1)

        parcel_feature = self.parcel_mask_head(features)
        parcel_pred = self.parcel_mask_predictor(parcel_feature)
        parcel_pred = F.interpolate(
            parcel_pred, scale_factor=4, mode="bilinear", align_corners=False
        )
        parcel_mask_prob = parcel_pred.softmax(dim=1)
        parcel_seg_mask = parcel_mask_prob.argmax(dim=1)

        with self.ema_scope(context="inference"):
            latent_recon = self.predict_vertex_latent(features)

        output = {
            "vertex_heatmap_latent_recon": latent_recon,
            "mask_prob": edge_mask_prob,
            "seg_mask": edge_seg_mask,
            "edge_mask_prob": edge_mask_prob,
            "edge_seg_mask": edge_seg_mask,
            "parcel_mask_prob": parcel_mask_prob,
            "parcel_seg_mask": parcel_seg_mask,
        }
        return output, {}


def visualize_latent_unet_dualseg(output_dir, images, latent_gt, latent_pred,
                                  edge_pred, edge_pred_aux, edge_gt,
                                  parcel_pred, parcel_pred_aux, parcel_gt,
                                  iteration):
    """Save direct latent predictions and dual-segmentation masks."""
    vis_dir = os.path.join(output_dir, "train_latent_unet_vis")
    os.makedirs(vis_dir, exist_ok=True)

    image = images[0].detach().cpu().numpy()
    pixel_mean = np.array([109.730, 103.832, 98.681]).reshape(3, 1, 1)
    pixel_std = np.array([22.275, 22.124, 23.229]).reshape(3, 1, 1)
    image = np.clip(image * pixel_std + pixel_mean, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(np.transpose(image, (1, 2, 0)), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(vis_dir, f"image_{iteration}.png"), image)

    for name, latent in (("latent_gt", latent_gt), ("latent_pred", latent_pred)):
        latent = latent[0].detach().cpu().numpy()
        for channel, values in enumerate(latent):
            values = normalize_to_uint8(values)
            values = cv2.applyColorMap(values, cv2.COLORMAP_VIRIDIS)
            cv2.imwrite(
                os.path.join(vis_dir, f"{name}_{iteration}_ch{channel}.png"),
                values,
            )

    masks = {
        "skeleton_pred": logits_to_mask(edge_pred),
        "skeleton_pred_aux": logits_to_mask(edge_pred_aux),
        "skeleton_gt": edge_gt[0].detach().cpu().numpy(),
        "crack_pred": logits_to_mask(parcel_pred),
        "crack_pred_aux": logits_to_mask(parcel_pred_aux),
        "crack_gt": parcel_gt[0].detach().cpu().numpy(),
    }
    for name, mask in masks.items():
        cv2.imwrite(
            os.path.join(vis_dir, f"{name}_{iteration}.png"),
            (np.asarray(mask) > 0).astype(np.uint8) * 255,
        )


def logits_to_mask(logits):
    return logits.softmax(dim=1).argmax(dim=1)[0].detach().cpu().numpy()


def normalize_to_uint8(values):
    values = np.asarray(values, dtype=np.float32)
    values = values - float(values.min())
    scale = float(values.max())
    if scale > 1e-6:
        values = values / scale
    return np.clip(values * 255.0, 0, 255).astype(np.uint8)
