#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantic-segmentation-only UPerNet detector.

This model uses the configured backbone, such as VMamba, with a UPerNet decoder
and an auxiliary FCN branch. It predicts only semantic segmentation masks and
does not create junction, vertex heatmap, edge, parcel, or diffusion branches.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data.dataloader import default_collate

from topomapper.backbones import build_backbone
from topomapper.fcn_head_feat import FCNHead
from topomapper.uper_head import UPerHead


class BuildingUPerNetSemSegDetector(nn.Module):
    def __init__(self, cfg, test=False):
        super(BuildingUPerNetSemSegDetector, self).__init__()
        self.backbone = build_backbone(cfg)
        self.backbone_name = cfg.MODEL.NAME
        self.num_classes = cfg.DATASETS.NUM_CLASSES

        if not test:
            self.formatter = AnnotationFormatter()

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
        if aux_cfg.DROPOUT_RATIO > 0:
            self.aux_dropout = nn.Dropout2d(aux_cfg.DROPOUT_RATIO)
        else:
            self.aux_dropout = nn.Identity()

        self.mask_head = self._make_conv(self.channels, self.channels, self.channels)
        self.mask_predictor = self._make_predictor(self.channels, self.num_classes)
        self.mask_aux_predictor = nn.Sequential(
            self.aux_dropout,
            nn.ReLU(inplace=True),
            nn.Conv2d(aux_cfg.CHANNELS, aux_cfg.NUM_CLASSES, kernel_size=3, padding=1),
        )

        loss_cfg = cfg.MODEL.LOSS
        self.mask_loss_type = loss_cfg.MASK_LOSS_TYPE.lower()
        self.mask_aux_loss_type = loss_cfg.MASK_AUX_LOSS_TYPE.lower()
        self.w_bg = float(loss_cfg.W_BG)
        self.w_obj = float(loss_cfg.W_OBJ)
        self.use_ema = False

        self.train_step = 0

    def on_train_batch_end(self):
        return None

    def forward(self, images, annotations=None, iteration=None, output_dir=None):
        if self.training:
            return self.forward_train(images, annotations=annotations)
        return self.forward_test(images, annotations=annotations)

    def forward_train(self, images, annotations=None):
        self.train_step += 1

        inputs = self.backbone(images)
        features = self.uper_head(inputs)
        aux_features = self.auxiliary_head(inputs)

        mask_pred = self.mask_predictor(self.mask_head(features))
        mask_pred_aux = self.mask_aux_predictor(aux_features)

        targets, _ = self.formatter(annotations)
        gt_mask = self._squeeze_mask(targets["mask"]).long()

        mask_pred = F.interpolate(
            mask_pred,
            size=gt_mask.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        mask_pred_aux = F.interpolate(
            mask_pred_aux,
            size=gt_mask.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        loss_dict = {
            "loss_mask": self.segmentation_loss(
                mask_pred,
                gt_mask,
                loss_type=self.mask_loss_type,
            ),
            "loss_mask_aux": self.segmentation_loss(
                mask_pred_aux,
                gt_mask,
                loss_type=self.mask_aux_loss_type,
            ),
        }
        return loss_dict, {}

    def forward_test(self, images, annotations=None):
        inputs = self.backbone(images)
        features = self.uper_head(inputs)
        mask_pred = self.mask_predictor(self.mask_head(features))
        mask_pred = F.interpolate(
            mask_pred,
            size=(self.origin_height, self.origin_width),
            mode="bilinear",
            align_corners=False,
        )
        mask_prob = mask_pred.softmax(dim=1)
        seg_mask = mask_prob.argmax(dim=1)

        output = {
            "mask_prob": mask_prob,
            "seg_mask": seg_mask,
        }
        return output, {}

    def segmentation_loss(self, logits, target, loss_type="ce"):
        if loss_type == "ce":
            return F.cross_entropy(logits, target)

        if loss_type == "weighted_ce":
            class_weight = self.class_weight(logits)
            return F.cross_entropy(logits, target, weight=class_weight)

        raise ValueError(f"Unsupported loss type: {loss_type}")

    def class_weight(self, logits):
        if logits.shape[1] == 2:
            return torch.tensor(
                [self.w_bg, self.w_obj],
                dtype=logits.dtype,
                device=logits.device,
            )
        return None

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


class AnnotationFormatter(object):
    def __call__(self, annotations):
        targets = []
        metas = []
        for ann in annotations:
            targets.append({"mask": ann["mask"]})
            metas.append({})
        return default_collate(targets), metas
