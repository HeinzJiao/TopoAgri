#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Joint-latent LDM variant without segmentation branches.

[Added]
- New model built from `upernet_detector_vh_m_ldm_dualseg_jointlatent.py`.

[Deleted relative to `upernet_detector_vh_m_ldm_dualseg_jointlatent.py`]
- edge segmentation branch (`mask_predictor`, `mask_aux_predictor`)
- parcel segmentation branch (`parcel_mask_*`, `parcel_aux_predictor`)
- all segmentation losses and segmentation outputs

[Kept]
- VMamba/UPerNet features as the diffusion condition
- joint latent target = [edge_mask_latent, vertex_heatmap_latent]
- optional EMA for the diffusion denoiser
"""

import os
import cv2
import torch
import numpy as np
import torch.nn.functional as F
from contextlib import contextmanager

from .upernet_detector_vh_ldm import BuildingUPerNetDetector as BuildingUPerNetLDMOnlyDetector
from .upernet_detector_vh_ldm import visualize
from .upernet_detector_vh_m_ldm import DiffusionWrapper
from .upernet_detector_vh_m_ldm_dualseg_jointlatent import DualSegJointLatentAnnotationFormatter
from .modules.ema import LitEma


class BuildingUPerNetJointLatentDetector(BuildingUPerNetLDMOnlyDetector):
    """
    LDM-only joint-latent detector.

    The model keeps only:
    1. backbone + UPerNet decoder
    2. joint latent diffusion branch

    It does not build or supervise any edge/parcel segmentation branch.
    """

    def __init__(self, cfg, test=False):
        super().__init__(cfg, test=test)

        if not test:
            self.formatter = DualSegJointLatentAnnotationFormatter(cfg)

        loss_cfg = cfg.MODEL.LOSS
        unet_config = cfg.MODEL.unet_config

        self.edge_latent_channels = int(cfg.MODEL.get("EDGE_LATENT_CHANNELS", 3))
        self.vertex_latent_channels = int(cfg.MODEL.get("VERTEX_LATENT_CHANNELS", 3))
        self.joint_latent_channels = self.edge_latent_channels + self.vertex_latent_channels

        self.loss_edge_latent = float(loss_cfg.get("LOSS_EDGE_LATENT", 1.0))
        self.loss_vertex_latent = float(loss_cfg.get("LOSS_VERTEX_LATENT", 1.0))

        # [Modified] Rebuild the denoiser so the latent projection matches the
        # joint latent channel count instead of vertex-only latent channels.
        self.model = DiffusionWrapper(
            diff_model_config=unet_config,
            conditioning_key=cfg.MODEL.conditioning_key,
            in_channels=self.joint_latent_channels,
            out_channels=unet_config.params.model_channels,
        )

        # [Added] EMA support aligned with `upernet_detector_vh_m_ldm.py`.
        self.use_ema = getattr(cfg, "USE_EMA", False)
        self.ema_decay = getattr(cfg, "EMA_DECAY", 0.9999)
        self.ema_use_num_updates = getattr(cfg, "EMA_USE_NUM_UPDATES", True)
        if self.use_ema:
            self.model_ema = LitEma(
                self.model,
                decay=self.ema_decay,
                use_num_upates=self.ema_use_num_updates,
            )

    @contextmanager
    def ema_scope(self, context: str = None):
        if getattr(self, "use_ema", False):
            self.model_ema.store(self.model.parameters())
            self.model_ema.copy_to(self.model)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield
        finally:
            if getattr(self, "use_ema", False):
                self.model_ema.restore(self.model.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def on_train_batch_end(self):
        if getattr(self, "use_ema", False):
            self.model_ema(self.model)

    def split_joint_latent(self, latent):
        edge_latent = latent[:, :self.edge_latent_channels]
        vertex_latent = latent[:, self.edge_latent_channels:self.joint_latent_channels]
        return edge_latent, vertex_latent

    def build_joint_latent(self, targets):
        edge_latent_gt = targets["edge_mask_latent"]
        vertex_latent_gt = targets["vertex_heatmap_latent"]
        joint_latent_gt = torch.cat([edge_latent_gt, vertex_latent_gt], dim=1)
        return joint_latent_gt, edge_latent_gt, vertex_latent_gt

    def predict_joint_latent_noise(self, joint_latent_gt, cond, t):
        noise = torch.randn_like(joint_latent_gt)
        latent_noisy = self.q_sample(x_start=joint_latent_gt, t=t, noise=noise)
        pred_noise = self.apply_model(x_noisy=latent_noisy, t=t, cond=cond)
        return latent_noisy, pred_noise, noise

    def compute_joint_latent_loss(self, pred_noise, noise):
        pred_edge_noise, pred_vertex_noise = self.split_joint_latent(pred_noise)
        gt_edge_noise, gt_vertex_noise = self.split_joint_latent(noise)

        loss_edge = F.l1_loss(pred_edge_noise, gt_edge_noise, reduction="none").mean(dim=(1, 2, 3)).mean()
        loss_vertex = F.l1_loss(pred_vertex_noise, gt_vertex_noise, reduction="none").mean(dim=(1, 2, 3)).mean()

        return {
            "loss_edge_latent_l1": loss_edge * self.loss_edge_latent,
            "loss_vertex_heatmap_l1": loss_vertex * self.loss_vertex_latent,
        }

    def forward_train(self, images, annotations=None, iteration=None, output_dir=None):
        self.train_step += 1

        # [Kept] UPerNet features are still the only diffusion condition.
        features = self.uper_head(self.backbone(images))
        cond = features

        targets, _ = self.formatter(annotations)
        joint_latent_gt, edge_latent_gt, vertex_latent_gt = self.build_joint_latent(targets)

        bsz = joint_latent_gt.shape[0]
        t = torch.randint(0, self.num_timesteps, (bsz,), device=joint_latent_gt.device).long()
        latent_noisy, pred_noise, noise = self.predict_joint_latent_noise(joint_latent_gt, cond, t)

        loss_dict = self.compute_joint_latent_loss(pred_noise, noise)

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
                visualize_jointlatent_noseg(
                    output_dir=output_dir,
                    edge_latent_gt=edge_latent_gt,
                    edge_latent_recon=edge_latent_recon,
                    vertex_latent_gt=vertex_latent_gt,
                    vertex_latent_recon=vertex_latent_recon,
                    latent_noisy=latent_noisy,
                    images=images,
                    iteration=iteration,
                    t=t,
                )

        extra_info = {}
        return loss_dict, extra_info

    def forward_test(self, images, annotations=None, sampler="direct", ddim_steps=200):
        features = self.uper_head(self.backbone(images))
        cond = features

        bsz, _, h4, w4 = features.shape
        latent_shape = (bsz, self.joint_latent_channels, h4, w4)

        if getattr(self, "use_ema", False):
            scope = self.ema_scope(context="inference")
        else:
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
                samples, _ = self.sample_log(cond=cond, shape=latent_shape, ddim_steps=ddim_steps)
                latent_recon = samples
            else:
                raise ValueError(f"Unsupported sampler: {sampler}")

        edge_latent_recon, vertex_latent_recon = self.split_joint_latent(latent_recon)
        output = {
            "edge_mask_latent_recon": edge_latent_recon,
            "vertex_heatmap_latent_recon": vertex_latent_recon,
            "joint_latent_recon": latent_recon,
        }
        extra_info = {}
        return output, extra_info


def visualize_jointlatent_noseg(
    output_dir,
    edge_latent_gt,
    edge_latent_recon,
    vertex_latent_gt,
    vertex_latent_recon,
    latent_noisy,
    images,
    iteration,
    t,
):
    # [Kept] Reuse the original LDM-only visualization for the vertex latent.
    visualize(
        output_dir=output_dir,
        latent_noisy=latent_noisy[:, -vertex_latent_gt.shape[1]:],
        latent_gt=vertex_latent_gt,
        latent_recon=vertex_latent_recon,
        images=images,
        iteration=iteration,
        t=t,
    )

    edge_latent_dir = os.path.join(output_dir, "edge_latent")
    os.makedirs(edge_latent_dir, exist_ok=True)

    edge_gt_np = edge_latent_gt[0].detach().cpu().numpy()
    edge_recon_np = edge_latent_recon[0].detach().cpu().numpy()

    for c in range(edge_gt_np.shape[0]):
        def to_uint8(arr):
            arr_min, arr_max = np.min(arr), np.max(arr)
            if arr_max - arr_min < 1e-5:
                return np.zeros_like(arr, dtype=np.uint8)
            arr = 255.0 * (arr - arr_min) / (arr_max - arr_min)
            return arr.astype(np.uint8)

        gt_vis = cv2.applyColorMap(to_uint8(edge_gt_np[c]), cv2.COLORMAP_VIRIDIS)
        recon_vis = cv2.applyColorMap(to_uint8(edge_recon_np[c]), cv2.COLORMAP_VIRIDIS)
        cv2.imwrite(os.path.join(edge_latent_dir, f"edge_latent_gt_{iteration}_ch{c}.png"), gt_vis)
        cv2.imwrite(os.path.join(edge_latent_dir, f"edge_latent_recon_{iteration}_ch{c}.png"), recon_vis)

    print(f"[Visualize] Saved joint-latent no-seg visualization for iteration {iteration} to: {output_dir}")
