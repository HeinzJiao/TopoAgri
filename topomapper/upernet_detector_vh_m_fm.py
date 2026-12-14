#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UPerNet detector with a linear I-CFM vertex-latent generator.

The semantic segmentation path and latent conditioning interface match the
existing Deventer LDM detector. The generator instead learns a velocity field
from Gaussian noise at t=0 to vertex-heatmap latents at t=1 and uses fixed-step
ODE integration during inference.
"""

import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .modules.flow_matching import (
    euler_sample,
    expand_time_like,
    flow_matching_loss,
    heun_sample,
    sample_linear_icfm_pair,
)
from .upernet_detector_vh_m_ldm import BuildingUPerNetDetector


class BuildingUPerNetFlowDetector(BuildingUPerNetDetector):
    """Generate vertex latents with conditional velocity regression."""

    def __init__(self, cfg, test=False):
        super().__init__(cfg, test=test)

        flow_cfg = cfg.MODEL.FLOW
        self.flow_path = str(flow_cfg.PATH).lower()
        self.flow_loss_type = str(flow_cfg.LOSS).lower()
        self.flow_time_scale = float(flow_cfg.TIME_SCALE)
        self.flow_solver = str(flow_cfg.SOLVER).lower()
        self.flow_steps = int(flow_cfg.STEPS)
        self.flow_timing = bool(flow_cfg.TIMING)
        self.flow_generator = None
        self.sampler = "flow"

        if self.flow_path != "linear_icfm":
            raise ValueError(f"Unsupported flow path: {self.flow_path}")
        if self.flow_loss_type != "mse":
            raise ValueError(f"Unsupported flow loss: {self.flow_loss_type}")
        if self.flow_solver not in {"euler", "heun"}:
            raise ValueError(f"Unsupported flow solver: {self.flow_solver}")
        if self.flow_steps <= 0:
            raise ValueError("MODEL.FLOW.STEPS must be positive.")

    def set_inference_seed(self, seed):
        """Seed the generator used only for Flow initial Gaussian noise."""
        device = next(self.parameters()).device
        self.flow_generator = torch.Generator(device=device)
        self.flow_generator.manual_seed(int(seed))

    def predict_velocity(self, x_t, t, cond):
        t_model = t * self.flow_time_scale
        return self.model(x_t, t_model, cond=cond)

    def forward_train(self, images, annotations=None, iteration=None, output_dir=None):
        self.train_step += 1

        inputs = self.backbone(images)
        features = self.uper_head(inputs)
        features_aux = self.auxiliary_head(inputs)

        mask_pred = self.mask_predictor(features)
        mask_pred = F.interpolate(
            mask_pred, scale_factor=4, mode="bilinear", align_corners=False
        )
        mask_pred_aux = self.mask_aux_predictor(features_aux)

        targets, _ = self.formatter(annotations)
        latent_gt = targets["vertex_heatmap_latent"]
        _, t, x_t, target_v = sample_linear_icfm_pair(latent_gt)
        pred_v = self.predict_velocity(x_t, t, features)

        gt_mask = targets["mask"].squeeze(1).long()
        loss_dict = {
            "loss_vertex_flow": flow_matching_loss(
                pred_v, target_v, loss_type=self.flow_loss_type
            ),
            "loss_mask": self.segmentation_loss(
                mask_pred, gt_mask, loss_type=self.mask_loss_type
            ),
            "loss_mask_aux": self.segmentation_loss(
                mask_pred_aux, gt_mask, loss_type=self.mask_aux_loss_type
            ),
        }

        if iteration is not None and output_dir is not None and iteration % 5000 == 0:
            with torch.no_grad():
                if self.use_ema:
                    with self.ema_scope(context=f"flow-viz@iter{iteration}"):
                        pred_v_vis = self.predict_velocity(x_t, t, features)
                else:
                    pred_v_vis = pred_v

                x1_hat = x_t + (1.0 - expand_time_like(t, x_t)) * pred_v_vis
                visualize_flow_training(
                    output_dir=output_dir,
                    x_t=x_t,
                    latent_gt=latent_gt,
                    latent_recon=x1_hat,
                    mask_pred=mask_pred,
                    mask_pred_aux=mask_pred_aux,
                    gt_mask=gt_mask,
                    images=images,
                    iteration=iteration,
                    t=t,
                )

        return loss_dict, {}

    def sample_flow(self, cond, shape):
        noise = torch.randn(
            shape,
            device=cond.device,
            dtype=cond.dtype,
            generator=self.flow_generator,
        )
        velocity_fn = lambda x, t: self.predict_velocity(x, t, cond)

        if self.flow_solver == "euler":
            return euler_sample(velocity_fn, noise, self.flow_steps)
        return heun_sample(velocity_fn, noise, self.flow_steps)

    def forward_test(self, images, annotations=None, sampler="flow", ddim_steps=200):
        if self.flow_timing:
            synchronize_if_cuda(images)
            total_start = time.perf_counter()

        inputs = self.backbone(images)
        features = self.uper_head(inputs)

        mask_pred = self.mask_predictor(features)
        mask_pred = F.interpolate(
            mask_pred, scale_factor=4, mode="bilinear", align_corners=False
        )
        mask_prob = mask_pred.softmax(dim=1)
        seg_mask = mask_prob.argmax(dim=1)

        latent_shape = (features.shape[0], 3, features.shape[2], features.shape[3])

        if self.flow_timing:
            synchronize_if_cuda(features)
            pre_generator_end = time.perf_counter()

        with self.ema_scope(context="flow-inference"):
            if self.flow_timing:
                synchronize_if_cuda(features)
                generator_start = time.perf_counter()
            latent_recon = self.sample_flow(features, latent_shape)
            if self.flow_timing:
                synchronize_if_cuda(latent_recon)
                generator_end = time.perf_counter()

        extra_info = {
            "flow_nfe": self.flow_steps if self.flow_solver == "euler" else 2 * self.flow_steps,
            "flow_batch_size": images.shape[0],
        }
        if self.flow_timing:
            extra_info["flow_generator_latency_ms"] = (
                generator_end - generator_start
            ) * 1000.0
            extra_info["flow_total_neural_latency_ms"] = (
                pre_generator_end - total_start + generator_end - generator_start
            ) * 1000.0

        output = {
            "vertex_heatmap_latent_recon": latent_recon,
            "mask_prob": mask_prob,
            "seg_mask": seg_mask,
        }
        return output, extra_info


def synchronize_if_cuda(tensor):
    if tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)


def visualize_flow_training(output_dir, x_t, latent_gt, latent_recon,
                            mask_pred, mask_pred_aux, gt_mask,
                            images, iteration, t):
    """Save flow states and segmentation outputs every 5,000 iterations."""
    image_dir = os.path.join(output_dir, "image")
    latent_dir = os.path.join(output_dir, "flow_latent")
    mask_dir = os.path.join(output_dir, "mask")
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(latent_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    time_value = float(t[0].detach().cpu())
    latent_items = {
        "flow_xt": x_t[0],
        "latent_gt": latent_gt[0],
        "latent_x1_hat": latent_recon[0],
    }
    for name, latent in latent_items.items():
        for channel, values in enumerate(latent.detach().cpu().numpy()):
            color = cv2.applyColorMap(normalize_to_uint8(values), cv2.COLORMAP_VIRIDIS)
            path = os.path.join(
                latent_dir,
                f"{name}_{iteration}_ch{channel}_t{time_value:.4f}.png",
            )
            cv2.imwrite(path, color)

    image = images[0].detach().cpu().numpy()
    pixel_mean = np.array([109.730, 103.832, 98.681]).reshape(3, 1, 1)
    pixel_std = np.array([22.275, 22.124, 23.229]).reshape(3, 1, 1)
    image = np.clip(image * pixel_std + pixel_mean, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(np.transpose(image, (1, 2, 0)), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(image_dir, f"image_{iteration}.png"), image)

    masks = {
        "mask_pred": logits_to_mask(mask_pred),
        "mask_pred_aux": logits_to_mask(mask_pred_aux),
        "mask_gt": gt_mask[0].detach().cpu().numpy(),
    }
    for name, mask in masks.items():
        cv2.imwrite(
            os.path.join(mask_dir, f"{name}_{iteration}.png"),
            deventer_mask_to_bgr(mask),
        )

    print(f"[Visualize] Saved Flow latent + mask results at iteration {iteration}.")


def normalize_to_uint8(values):
    values = np.asarray(values, dtype=np.float32)
    value_min = float(values.min())
    value_max = float(values.max())
    if value_max - value_min < 1e-5:
        return np.zeros_like(values, dtype=np.uint8)
    return ((values - value_min) * 255.0 / (value_max - value_min)).astype(np.uint8)


def logits_to_mask(logits):
    return logits.softmax(dim=1).argmax(dim=1)[0].detach().cpu().numpy()


def deventer_mask_to_bgr(mask):
    colors = {
        4: (237, 174, 120),
        3: (181, 226, 173),
        2: (234, 245, 251),
        1: (193, 167, 141),
        0: (199, 224, 242),
    }
    output = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in colors.items():
        output[mask == class_id] = color
    return output
