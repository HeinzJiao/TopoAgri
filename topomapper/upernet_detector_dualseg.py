#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dual semantic segmentation UPerNet detector.

This model removes the entire LDM branch from the dual-seg joint-latent
multi-cue detector. It keeps a shared backbone + UPerNet decoder, then predicts
two semantic masks:
- edge/crack mask through a dedicated edge feature head
- parcel/region mask through a dedicated parcel feature head
"""

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data.dataloader import default_collate

from topomapper.backbones import build_backbone
from topomapper.fcn_head_feat import FCNHead
from topomapper.uper_head import UPerHead


class BuildingUPerNetDualSegDetector(nn.Module):
    def __init__(self, cfg, test=False):
        super(BuildingUPerNetDualSegDetector, self).__init__()
        self.backbone = build_backbone(cfg)
        self.backbone_name = cfg.MODEL.NAME
        self.num_classes = cfg.DATASETS.NUM_CLASSES

        if not test:
            self.formatter = DualSegAnnotationFormatter()

        self.origin_height = cfg.DATASETS.ORIGIN.HEIGHT
        self.origin_width = cfg.DATASETS.ORIGIN.WIDTH

        decode_cfg = cfg.MODEL.DECODE_HEAD
        self.uper_head = UPerHead(
            in_channels=decode_cfg.IN_CHANNELS,
            in_index=decode_cfg.IN_INDEX,
            pool_scales=decode_cfg.POOL_SCALES,
            channels=decode_cfg.CHANNELS,
            dropout_ratio=decode_cfg.DROPOUT_RATIO,
            num_classes=self.num_classes,
            align_corners=decode_cfg.ALIGN_CORNERS,
        )
        self.channels = decode_cfg.CHANNELS

        aux_cfg = cfg.MODEL.AUX_HEAD
        self.auxiliary_head = FCNHead(
            in_channels=aux_cfg.IN_CHANNELS,
            in_index=aux_cfg.IN_INDEX,
            channels=aux_cfg.CHANNELS,
            num_convs=aux_cfg.NUM_CONVS,
            concat_input=aux_cfg.CONCAT_INPUT,
            dropout_ratio=aux_cfg.DROPOUT_RATIO,
            num_classes=aux_cfg.NUM_CLASSES,
            align_corners=aux_cfg.ALIGN_CORNERS,
        )
        self.aux_dropout = nn.Dropout2d(aux_cfg.DROPOUT_RATIO) if aux_cfg.DROPOUT_RATIO > 0 else nn.Identity()

        self.edge_mask_head = self._make_conv(self.channels, self.channels, self.channels)
        self.edge_mask_predictor = self._make_predictor(self.channels, self.num_classes)
        self.edge_aux_predictor = nn.Sequential(
            self.aux_dropout,
            nn.ReLU(inplace=True),
            nn.Conv2d(aux_cfg.CHANNELS, aux_cfg.NUM_CLASSES, kernel_size=3, padding=1),
        )

        self.parcel_mask_head = self._make_conv(self.channels, self.channels, self.channels)
        self.parcel_mask_predictor = self._make_predictor(self.channels, self.num_classes)
        self.parcel_aux_predictor = nn.Sequential(
            self.aux_dropout,
            nn.ReLU(inplace=True),
            nn.Conv2d(aux_cfg.CHANNELS, aux_cfg.NUM_CLASSES, kernel_size=3, padding=1),
        )

        loss_cfg = cfg.MODEL.LOSS
        self.mask_loss_type = loss_cfg.MASK_LOSS_TYPE.lower()
        self.mask_aux_loss_type = loss_cfg.MASK_AUX_LOSS_TYPE.lower()
        self.w_bg = float(loss_cfg.W_BG)
        self.w_obj = float(loss_cfg.W_OBJ)

        self.parcel_loss_type = loss_cfg.get("PARCEL_LOSS_TYPE", self.mask_loss_type).lower()
        self.parcel_aux_loss_type = loss_cfg.get("PARCEL_AUX_LOSS_TYPE", self.mask_aux_loss_type).lower()
        self.parcel_w_bg = float(loss_cfg.get("PARCEL_W_BG", self.w_bg))
        self.parcel_w_obj = float(loss_cfg.get("PARCEL_W_OBJ", self.w_obj))

        self.use_ema = False
        self.train_step = 0

    def on_train_batch_end(self):
        return None

    def forward(self, images, annotations=None, iteration=None, output_dir=None):
        if self.training:
            return self.forward_train(images, annotations=annotations, iteration=iteration, output_dir=output_dir)
        return self.forward_test(images, annotations=annotations)

    def forward_train(self, images, annotations=None, iteration=None, output_dir=None):
        self.train_step += 1

        inputs = self.backbone(images)
        shared_feature = self.uper_head(inputs)
        aux_feature = self.auxiliary_head(inputs)

        edge_feature = self.edge_mask_head(shared_feature)
        edge_pred = self.edge_mask_predictor(edge_feature)
        edge_pred_aux = self.edge_aux_predictor(aux_feature)

        parcel_feature = self.parcel_mask_head(shared_feature)
        parcel_pred = self.parcel_mask_predictor(parcel_feature)
        parcel_pred_aux = self.parcel_aux_predictor(aux_feature)

        targets, _ = self.formatter(annotations)
        edge_gt = self._squeeze_mask(targets["mask"]).long()
        parcel_gt = self._squeeze_mask(targets["parcel_mask"]).long()

        edge_pred = self.resize_to_target(edge_pred, edge_gt)
        edge_pred_aux = self.resize_to_target(edge_pred_aux, edge_gt)
        parcel_pred = self.resize_to_target(parcel_pred, parcel_gt)
        parcel_pred_aux = self.resize_to_target(parcel_pred_aux, parcel_gt)

        loss_dict = {
            "loss_mask": self.segmentation_loss(
                edge_pred,
                edge_gt,
                loss_type=self.mask_loss_type,
                w_bg=self.w_bg,
                w_obj=self.w_obj,
            ),
            "loss_mask_aux": self.segmentation_loss(
                edge_pred_aux,
                edge_gt,
                loss_type=self.mask_aux_loss_type,
                w_bg=self.w_bg,
                w_obj=self.w_obj,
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
                visualize_dualseg_training(
                    output_dir=output_dir,
                    images=images,
                    edge_pred=edge_pred,
                    edge_pred_aux=edge_pred_aux,
                    edge_gt=edge_gt,
                    parcel_pred=parcel_pred,
                    parcel_pred_aux=parcel_pred_aux,
                    parcel_gt=parcel_gt,
                    iteration=iteration,
                )
        return loss_dict, {}

    def forward_test(self, images, annotations=None):
        inputs = self.backbone(images)
        shared_feature = self.uper_head(inputs)

        edge_feature = self.edge_mask_head(shared_feature)
        edge_pred = self.edge_mask_predictor(edge_feature)
        edge_pred = F.interpolate(
            edge_pred,
            size=(self.origin_height, self.origin_width),
            mode="bilinear",
            align_corners=False,
        )
        edge_mask_prob = edge_pred.softmax(dim=1)
        edge_seg_mask = edge_mask_prob.argmax(dim=1)

        parcel_feature = self.parcel_mask_head(shared_feature)
        parcel_pred = self.parcel_mask_predictor(parcel_feature)
        parcel_pred = F.interpolate(
            parcel_pred,
            size=(self.origin_height, self.origin_width),
            mode="bilinear",
            align_corners=False,
        )
        parcel_mask_prob = parcel_pred.softmax(dim=1)
        parcel_seg_mask = parcel_mask_prob.argmax(dim=1)

        output = {
            "mask_prob": edge_mask_prob,
            "seg_mask": edge_seg_mask,
            "edge_mask_prob": edge_mask_prob,
            "edge_seg_mask": edge_seg_mask,
            "parcel_mask_prob": parcel_mask_prob,
            "parcel_seg_mask": parcel_seg_mask,
        }
        return output, {}

    def segmentation_loss(self, logits, target, loss_type="ce", w_bg=None, w_obj=None):
        if loss_type == "ce":
            return F.cross_entropy(logits, target)

        if loss_type == "weighted_ce":
            class_weight = self.class_weight(logits, w_bg=w_bg, w_obj=w_obj)
            return F.cross_entropy(logits, target, weight=class_weight)

        raise ValueError(f"Unsupported loss type: {loss_type}")

    def class_weight(self, logits, w_bg=None, w_obj=None):
        if logits.shape[1] == 2:
            return torch.tensor(
                [self.w_bg if w_bg is None else w_bg, self.w_obj if w_obj is None else w_obj],
                dtype=logits.dtype,
                device=logits.device,
            )
        return None

    @staticmethod
    def resize_to_target(logits, target):
        return F.interpolate(
            logits,
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def _make_conv(self, dim_in, dim_hid, dim_out):
        return nn.Sequential(
            nn.Conv2d(dim_in, dim_hid, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_hid),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_hid, dim_hid, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_hid),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_hid, dim_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True),
        )

    def _make_predictor(self, dim_in, dim_out):
        hidden_dim = int(dim_in / 4)
        return nn.Sequential(
            nn.Conv2d(dim_in, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim_out, kernel_size=1),
        )

    @staticmethod
    def _squeeze_mask(mask):
        if mask.ndim == 4 and mask.shape[1] == 1:
            return mask.squeeze(1)
        return mask


class DualSegAnnotationFormatter(object):
    def __call__(self, annotations):
        targets = []
        metas = []
        for ann in annotations:
            targets.append({
                "mask": ann["mask"],
                "parcel_mask": ann["parcel_mask"],
            })
            metas.append({})
        return default_collate(targets), metas


def visualize_dualseg_training(output_dir, images, edge_pred, edge_pred_aux, edge_gt,
                               parcel_pred, parcel_pred_aux, parcel_gt, iteration):
    vis_dir = os.path.join(output_dir, "train_dualseg_vis")
    os.makedirs(vis_dir, exist_ok=True)

    image = images[0].detach().cpu().numpy()
    image = np.transpose(image, (1, 2, 0))
    image = normalize_to_uint8(image)

    edge_pred_mask = logits_to_mask(edge_pred)
    edge_aux_mask = logits_to_mask(edge_pred_aux)
    edge_gt_mask = edge_gt[0].detach().cpu().numpy()

    parcel_pred_mask = logits_to_mask(parcel_pred)
    parcel_aux_mask = logits_to_mask(parcel_pred_aux)
    parcel_gt_mask = parcel_gt[0].detach().cpu().numpy()

    cv2.imwrite(os.path.join(vis_dir, f"image_{iteration}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(vis_dir, f"edge_pred_{iteration}.png"), binary_mask_to_uint8(edge_pred_mask))
    cv2.imwrite(os.path.join(vis_dir, f"edge_pred_aux_{iteration}.png"), binary_mask_to_uint8(edge_aux_mask))
    cv2.imwrite(os.path.join(vis_dir, f"edge_gt_{iteration}.png"), binary_mask_to_uint8(edge_gt_mask))
    cv2.imwrite(os.path.join(vis_dir, f"parcel_pred_{iteration}.png"), binary_mask_to_uint8(parcel_pred_mask))
    cv2.imwrite(os.path.join(vis_dir, f"parcel_pred_aux_{iteration}.png"), binary_mask_to_uint8(parcel_aux_mask))
    cv2.imwrite(os.path.join(vis_dir, f"parcel_gt_{iteration}.png"), binary_mask_to_uint8(parcel_gt_mask))


def logits_to_mask(logits):
    return logits.softmax(dim=1).argmax(dim=1)[0].detach().cpu().numpy()


def binary_mask_to_uint8(mask):
    return (np.asarray(mask) > 0).astype(np.uint8) * 255


def normalize_to_uint8(image):
    image = np.asarray(image, dtype=np.float32)
    image = image - float(image.min())
    denom = float(image.max())
    if denom > 1e-6:
        image = image / denom
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)
