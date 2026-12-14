#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dual-segmentation + joint-latent diffusion variant with:
- a dedicated edge feature head
- region-guided edge enhancement (RGEE)
- multi-cue diffusion conditioning fusion

This variant extends
`upernet_detector_vh_m_ldm_dualseg_jointlatent_edgehead_multicue.py` by using
the interior / region feature to spatially enhance the edge branch before edge
prediction and diffusion conditioning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import cv2
import numpy as np

from .upernet_detector_vh_m_ldm_dualseg_jointlatent_edgehead_multicue import (
    BuildingUPerNetDualSegJointLatentEdgeHeadMultiCueDetector,
    DualSegJointLatentAnnotationFormatter,
    joint_edge_visualize,
)


class RegionGuidedEdgeEnhancement(nn.Module):
    """
    Region-to-edge enhancement with spatial guidance.

    The module predicts a single-channel spatial guidance map from edge and
    region features, uses it to gate a projected region feature, and injects
    the gated region cue into the edge feature through a residual connection.

    Pseudocode:
      - `F_e = EdgeHead(F_s)`
      - `F_r = RegionHead(F_s)`
      - `G_s = sigmoid(Conv(cat(F_e, F_r)))`
      - `R = Proj(F_r)`
      - `F_e_refined = Refine(F_e + G_s * R)`
      - `edge_pred = Predictor(F_e_refined)`
    """

    def __init__(self, channels, make_conv):
        super().__init__()
        self.guidance_predictor = nn.Sequential(
            make_conv(channels * 2, channels, channels),
            nn.Conv2d(channels, 1, kernel_size=1, stride=1, padding=0),
        )
        self.region_proj = make_conv(channels, channels, channels)
        self.edge_refine = make_conv(channels, channels, channels)

    def forward(self, edge_feature, region_feature):
        guidance_logits = self.guidance_predictor(torch.cat([edge_feature, region_feature], dim=1))
        guidance_map = torch.sigmoid(guidance_logits)
        gated_region = self.region_proj(region_feature) * guidance_map
        enhanced_edge = self.edge_refine(edge_feature + gated_region)
        return enhanced_edge, guidance_map


class BuildingUPerNetDualSegJointLatentEdgeHeadMultiCueRGEEDetector(
    BuildingUPerNetDualSegJointLatentEdgeHeadMultiCueDetector
):
    """
    Edge-head + multi-cue joint-latent detector with RGEE.

    Compared with the current edgehead + multicue + interior variant, this
    model inserts a region-guided edge enhancement block between the dedicated
    edge feature head and the final edge prediction / diffusion condition.
    """

    def __init__(self, cfg, test=False):
        super().__init__(cfg, test=test)
        if not test:
            self.formatter = DualSegJointLatentAnnotationFormatter(cfg)
        self.rgee = RegionGuidedEdgeEnhancement(self.channels, self._make_conv)

    def apply_rgee(self, edge_feature, interior_feature):
        return self.rgee(edge_feature, interior_feature)

    def forward_train(self, images, annotations=None, iteration=None, output_dir=None):
        self.train_step += 1

        inputs = self.backbone(images)
        features = self.uper_head(inputs)
        features_aux = self.auxiliary_head(inputs)

        shared_feature = features

        edge_feature = self.edge_mask_head(shared_feature)
        parcel_feature = self.parcel_mask_head(shared_feature)

        # RGEE
        edge_feature_enhanced, edge_guidance_map = self.apply_rgee(edge_feature, parcel_feature)

        edge_pred = self.mask_predictor(edge_feature_enhanced)
        edge_pred = F.interpolate(edge_pred, scale_factor=4, mode='bilinear', align_corners=False)
        edge_pred_aux = self.mask_aux_predictor(features_aux)

        parcel_pred = self.parcel_mask_predictor(parcel_feature)
        parcel_pred = F.interpolate(parcel_pred, scale_factor=4, mode='bilinear', align_corners=False)
        parcel_pred_aux = self.parcel_aux_predictor(features_aux)

        cond = self.fuse_condition_features(
            shared_feature=shared_feature,
            edge_feature=edge_feature_enhanced,
            interior_feature=parcel_feature,
        )
        targets, metas = self.formatter(annotations)
        joint_latent_gt, edge_latent_gt, vertex_latent_gt = self.build_joint_latent(targets)
        bsz = joint_latent_gt.shape[0]
        t = torch.randint(0, self.num_timesteps, (bsz,), device=joint_latent_gt.device).long()
        latent_noisy, pred_noise, noise = self.predict_joint_latent_noise(joint_latent_gt, cond, t)

        loss_dict = self.compute_joint_latent_loss(pred_noise, noise)

        edge_gt = targets['mask'].squeeze(1).long()
        loss_dict['loss_mask'] = self.segmentation_loss(
            edge_pred, edge_gt, loss_type=self.mask_loss_type
        )
        loss_dict['loss_mask_aux'] = self.segmentation_loss(
            edge_pred_aux, edge_gt, loss_type=self.mask_aux_loss_type
        )

        parcel_gt = targets['parcel_mask'].squeeze(1).long()
        loss_dict['loss_parcel_mask'] = self.segmentation_loss(
            parcel_pred,
            parcel_gt,
            loss_type=self.parcel_loss_type,
            w_bg=self.parcel_w_bg,
            w_obj=self.parcel_w_obj,
        )
        loss_dict['loss_parcel_mask_aux'] = self.segmentation_loss(
            parcel_pred_aux,
            parcel_gt,
            loss_type=self.parcel_aux_loss_type,
            w_bg=self.parcel_w_bg,
            w_obj=self.parcel_w_obj,
        )

        if iteration is not None and iteration % 10000 == 0:
            with torch.no_grad():
                if getattr(self, "use_ema", False):
                    with self.ema_scope(context=f"viz@iter{iteration}"):
                        pred_noise_ema = self.apply_model(x_noisy=latent_noisy, t=t, cond=cond)
                        latent_recon = self.predict_start_from_noise(latent_noisy, t, pred_noise_ema)
                else:
                    pred_noise_cur = self.apply_model(x_noisy=latent_noisy, t=t, cond=cond)
                    latent_recon = self.predict_start_from_noise(latent_noisy, t, pred_noise_cur)

                edge_latent_recon, vertex_latent_recon = self.split_joint_latent(latent_recon)
                joint_edge_visualize(
                    output_dir=output_dir,
                    edge_latent_gt=edge_latent_gt,
                    edge_latent_recon=edge_latent_recon,
                    vertex_latent_gt=vertex_latent_gt,
                    vertex_latent_recon=vertex_latent_recon,
                    latent_noisy=latent_noisy,
                    edge_mask_pred=edge_pred,
                    edge_mask_pred_aux=edge_pred_aux,
                    edge_gt_mask=edge_gt,
                    parcel_mask_pred=parcel_pred,
                    parcel_mask_pred_aux=parcel_pred_aux,
                    parcel_gt_mask=parcel_gt,
                    images=images,
                    iteration=iteration,
                    t=t,
                )
                visualize_rgee_features(
                    output_dir=output_dir,
                    iteration=iteration,
                    spatial_guidance_map=edge_guidance_map,
                    edge_feature=edge_feature,
                    edge_feature_refined=edge_feature_enhanced,
                    interior_feature=parcel_feature,
                    cond=cond,
                )

        extra_info = {"edge_guidance_map": edge_guidance_map}
        return loss_dict, extra_info

    def forward_test(self, images, annotations=None, sampler="direct", ddim_steps=200):
        inputs = self.backbone(images)
        features = self.uper_head(inputs)
        features_aux = self.auxiliary_head(inputs)

        shared_feature = features

        edge_feature = self.edge_mask_head(shared_feature)
        parcel_feature = self.parcel_mask_head(shared_feature)
        edge_feature_enhanced, edge_guidance_map = self.apply_rgee(edge_feature, parcel_feature)

        edge_pred = self.mask_predictor(edge_feature_enhanced)
        edge_pred = F.interpolate(edge_pred, scale_factor=4, mode='bilinear', align_corners=False)
        edge_mask_prob = edge_pred.softmax(dim=1)
        edge_seg_mask = edge_mask_prob.argmax(dim=1)

        parcel_pred = self.parcel_mask_predictor(parcel_feature)
        parcel_pred = F.interpolate(parcel_pred, scale_factor=4, mode='bilinear', align_corners=False)
        parcel_mask_prob = parcel_pred.softmax(dim=1)
        parcel_seg_mask = parcel_mask_prob.argmax(dim=1)

        cond = self.fuse_condition_features(
            shared_feature=shared_feature,
            edge_feature=edge_feature_enhanced,
            interior_feature=parcel_feature,
        )
        bsz, _, h4, w4 = features.shape
        latent_shape = (bsz, self.edge_latent_channels + self.vertex_latent_channels, h4, w4)

        if getattr(self, "use_ema", False):
            scope = self.ema_scope(context="inference")
        else:
            from contextlib import contextmanager

            @contextmanager
            def _null():
                yield

            scope = _null()

        with scope:
            if sampler == "direct":
                noise_x = torch.randn(latent_shape, device=cond.device)
                final_t = torch.tensor([self.num_timesteps - 1], device=cond.device).long()
                pred_noise = self.apply_model(x_noisy=noise_x, t=final_t, cond=cond)
                latent_recon = self.predict_start_from_noise(noise_x, final_t, pred_noise)
            elif sampler == "ddim":
                samples, intermediates = self.sample_log(cond=cond, shape=latent_shape, ddim_steps=ddim_steps)
                latent_recon = samples
            else:
                raise ValueError(f"Unsupported sampler: {sampler}")

        edge_latent_recon, vertex_latent_recon = self.split_joint_latent(latent_recon)
        output = {
            "edge_mask_latent_recon": edge_latent_recon,
            "vertex_heatmap_latent_recon": vertex_latent_recon,
            "joint_latent_recon": latent_recon,
            "mask_prob": edge_mask_prob,
            "seg_mask": edge_seg_mask,
            "edge_mask_prob": edge_mask_prob,
            "edge_seg_mask": edge_seg_mask,
            "parcel_mask_prob": parcel_mask_prob,
            "parcel_seg_mask": parcel_seg_mask,
            "edge_guidance_map": edge_guidance_map,
        }
        extra_info = {}
        return output, extra_info


def visualize_rgee_features(
    output_dir,
    iteration,
    spatial_guidance_map,
    edge_feature,
    edge_feature_refined,
    interior_feature,
    cond,
):
    feature_dir = os.path.join(output_dir, "rgee_features")
    os.makedirs(feature_dir, exist_ok=True)

    def to_uint8(arr):
        arr = np.asarray(arr, dtype=np.float32)
        arr_min, arr_max = float(np.min(arr)), float(np.max(arr))
        if arr_max - arr_min < 1e-5:
            return np.zeros_like(arr, dtype=np.uint8)
        arr = 255.0 * (arr - arr_min) / (arr_max - arr_min)
        return arr.astype(np.uint8)

    def save_heatmap(name, tensor_2d):
        arr = tensor_2d.detach().cpu().numpy()
        heatmap = cv2.applyColorMap(to_uint8(arr), cv2.COLORMAP_JET)
        cv2.imwrite(os.path.join(feature_dir, f"{name}_{iteration}.png"), heatmap)

    edge_delta = edge_feature_refined - edge_feature

    save_heatmap("spatial_guidance_map", spatial_guidance_map[0, 0])
    save_heatmap("mean_edge_feature_delta", edge_delta[0].mean(dim=0))
    save_heatmap("mean_cond", cond[0].mean(dim=0))
    save_heatmap("mean_edge_feature", edge_feature[0].mean(dim=0))
    save_heatmap("mean_edge_feature_refined", edge_feature_refined[0].mean(dim=0))
    save_heatmap("mean_interior_feature", interior_feature[0].mean(dim=0))
