#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UPerNet detector for direct vertex heatmaps and dual segmentation."""

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data.dataloader import default_collate

from .upernet_detector_vertexheatmap_deconv import BuildingUPerNetDetector


class BuildingUPerNetVertexHeatmapDualSegDetector(BuildingUPerNetDetector):
    """Add a crack-region branch to the direct vertex-heatmap detector."""

    def __init__(self, cfg, test=False):
        super().__init__(cfg, test=test)
        if not test:
            self.formatter = VertexHeatmapDualSegAnnotationFormatter()

        aux_cfg = cfg.MODEL.AUX_HEAD
        self.parcel_mask_head = self._make_conv(self.channels, self.channels, self.channels)
        self.parcel_mask_predictor = self._make_predictor(self.channels, self.num_classes)

        parcel_dropout = (
            nn.Dropout2d(aux_cfg.DROPOUT_RATIO)
            if aux_cfg.DROPOUT_RATIO > 0
            else nn.Identity()
        )
        self.parcel_aux_upsample_head = nn.Sequential(
            parcel_dropout,
            nn.ReLU(),
            nn.Upsample(scale_factor=16, mode="bilinear", align_corners=False),
            nn.Conv2d(aux_cfg.CHANNELS, aux_cfg.NUM_CLASSES, kernel_size=3, padding=1),
        )
        self.visualize_every = 1000
        self.pixel_mean = np.asarray(cfg.DATASETS.IMAGE.PIXEL_MEAN, dtype=np.float32)
        self.pixel_std = np.asarray(cfg.DATASETS.IMAGE.PIXEL_STD, dtype=np.float32)

    def forward_train(self, images, annotations=None, iteration=None, output_dir=None):
        self.train_step += 1

        inputs = self.backbone(images)
        features = self.uper_head(inputs)
        mask_pred, jloc_pred = self.predict(features)

        features_aux = self.auxiliary_head(inputs)
        mask_pred_aux, jloc_pred_aux = self.predict_aux(features_aux)

        parcel_feature = self.parcel_mask_head(features)
        parcel_pred = self.parcel_mask_predictor(parcel_feature)
        parcel_pred = F.interpolate(
            parcel_pred,
            scale_factor=4,
            mode="bilinear",
            align_corners=False,
        )
        parcel_pred_aux = self.parcel_aux_upsample_head(features_aux)

        targets, _ = self.formatter(annotations)
        loss_dict = self.compute_loss(
            images,
            mask_pred,
            jloc_pred,
            mask_pred_aux,
            jloc_pred_aux,
            targets,
            {},
            use_geometric_consistency=False,
            use_edge_supervised_jloc=False,
            apply_edge_sup_to_aux=False,
            iteration=None,
            output_dir=None,
            visualize_every=self.visualize_every,
        )

        parcel_gt = targets["parcel_mask"].squeeze(1).long()
        loss_dict["loss_parcel_mask"] = F.cross_entropy(parcel_pred, parcel_gt)
        loss_dict["loss_parcel_mask_aux"] = F.cross_entropy(parcel_pred_aux, parcel_gt)

        if iteration is not None and iteration % self.visualize_every == 0:
            with torch.no_grad():
                visualize_training_outputs(
                    output_dir=output_dir,
                    images=images,
                    skeleton_pred=mask_pred,
                    skeleton_pred_aux=mask_pred_aux,
                    skeleton_gt=targets["mask"],
                    crack_pred=parcel_pred,
                    crack_pred_aux=parcel_pred_aux,
                    crack_gt=targets["parcel_mask"],
                    vertex_pred=jloc_pred,
                    vertex_pred_aux=jloc_pred_aux,
                    vertex_gt=targets["junc_heatmap"],
                    iteration=iteration,
                    pixel_mean=self.pixel_mean,
                    pixel_std=self.pixel_std,
                )
        return loss_dict, {}

    def forward_test(self, images, annotations=None, apply_sigmoid=False):
        inputs = self.backbone(images)
        features = self.uper_head(inputs)

        mask_pred, jloc_pred = self.predict(features)
        mask_prob = mask_pred.softmax(dim=1)
        seg_mask = mask_prob.argmax(dim=1)

        parcel_feature = self.parcel_mask_head(features)
        parcel_pred = self.parcel_mask_predictor(parcel_feature)
        parcel_pred = F.interpolate(
            parcel_pred,
            scale_factor=4,
            mode="bilinear",
            align_corners=False,
        )
        parcel_mask_prob = parcel_pred.softmax(dim=1)
        parcel_seg_mask = parcel_mask_prob.argmax(dim=1)

        if apply_sigmoid:
            jloc_pred = torch.sigmoid(jloc_pred)

        output = {
            "mask_prob": mask_prob,
            "seg_mask": seg_mask,
            "edge_mask_prob": mask_prob,
            "edge_seg_mask": seg_mask,
            "parcel_mask_prob": parcel_mask_prob,
            "parcel_seg_mask": parcel_seg_mask,
            "jloc_prob": jloc_pred.squeeze(1),
        }
        return output, {}


class VertexHeatmapDualSegAnnotationFormatter(object):
    """Collate skeleton masks, crack-region masks, and vertex heatmaps."""

    def __call__(self, annotations):
        targets = []
        for ann in annotations:
            targets.append({
                "mask": ann["mask"][None],
                "parcel_mask": ann["parcel_mask"][None],
                "junc_heatmap": ann["junc_heatmap"][None],
            })
        return default_collate(targets), [{} for _ in annotations]


def visualize_training_outputs(output_dir, images, skeleton_pred, skeleton_pred_aux,
                               skeleton_gt, crack_pred, crack_pred_aux, crack_gt,
                               vertex_pred, vertex_pred_aux, vertex_gt, iteration,
                               pixel_mean, pixel_std):
    """Save the first training sample with task-appropriate color mappings."""
    vis_root = os.path.join(output_dir, "train_visualization")
    temp_dir = os.path.join(vis_root, "temp")
    directories = {
        "image": os.path.join(vis_root, "image"),
        "skeleton_mask": os.path.join(temp_dir, "skeleton_mask"),
        "skeleton_prob": os.path.join(temp_dir, "skeleton_prob"),
        "crack_mask": os.path.join(temp_dir, "crack_mask"),
        "crack_prob": os.path.join(temp_dir, "crack_prob"),
        "vertex_heatmap": os.path.join(temp_dir, "vertex_heatmap"),
    }
    for directory in directories.values():
        os.makedirs(directory, exist_ok=True)

    image = images[0].detach().cpu().numpy()
    image = image * pixel_std[:, None, None] + pixel_mean[:, None, None]
    image = np.clip(image, 0, 255).astype(np.uint8).transpose(1, 2, 0)
    cv2.imwrite(
        os.path.join(directories["image"], f"image_{iteration}.png"),
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
    )

    save_segmentation_visuals(
        directories["skeleton_mask"],
        directories["skeleton_prob"],
        "skeleton",
        skeleton_pred,
        skeleton_pred_aux,
        skeleton_gt,
        iteration,
    )
    save_segmentation_visuals(
        directories["crack_mask"],
        directories["crack_prob"],
        "crack",
        crack_pred,
        crack_pred_aux,
        crack_gt,
        iteration,
    )

    heatmap_dir = directories["vertex_heatmap"]
    save_jet_heatmap(
        torch.sigmoid(vertex_pred[0]),
        os.path.join(heatmap_dir, f"vertex_pred_{iteration}.png"),
    )
    save_jet_heatmap(
        torch.sigmoid(vertex_pred_aux[0]),
        os.path.join(heatmap_dir, f"vertex_pred_aux_{iteration}.png"),
    )
    save_jet_heatmap(
        vertex_gt[0],
        os.path.join(heatmap_dir, f"vertex_gt_{iteration}.png"),
    )


def save_segmentation_visuals(mask_dir, prob_dir, prefix, pred, pred_aux, gt, iteration):
    """Save binary masks in black and white and foreground probabilities in grayscale."""
    pred_prob = pred.softmax(dim=1)[0, 1]
    pred_aux_prob = pred_aux.softmax(dim=1)[0, 1]
    pred_mask = pred.argmax(dim=1)[0]
    pred_aux_mask = pred_aux.argmax(dim=1)[0]
    gt_mask = gt[0, 0]

    save_grayscale(
        os.path.join(mask_dir, f"{prefix}_pred_{iteration}.png"),
        (pred_mask > 0).float(),
    )
    save_grayscale(
        os.path.join(mask_dir, f"{prefix}_pred_aux_{iteration}.png"),
        (pred_aux_mask > 0).float(),
    )
    save_grayscale(
        os.path.join(mask_dir, f"{prefix}_gt_{iteration}.png"),
        (gt_mask > 0).float(),
    )
    save_grayscale(
        os.path.join(prob_dir, f"{prefix}_prob_{iteration}.png"),
        pred_prob,
    )
    save_grayscale(
        os.path.join(prob_dir, f"{prefix}_prob_aux_{iteration}.png"),
        pred_aux_prob,
    )


def save_grayscale(path, tensor):
    array = tensor.detach().float().cpu().numpy()
    array = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    cv2.imwrite(path, array)


def save_jet_heatmap(tensor, path):
    array = tensor.detach().float().cpu().numpy().squeeze()
    array = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    cv2.imwrite(path, cv2.applyColorMap(array, cv2.COLORMAP_JET))
