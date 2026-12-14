#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dual-segmentation + joint-latent diffusion variant with:
- a dedicated edge feature head
- primitive-aware conditioning module (PACM)

This variant extends
`upernet_detector_vh_m_ldm_dualseg_jointlatent_edgehead_multicue.py` by
replacing the simple shared / edge / region concatenation used for diffusion
conditioning with adaptive cue reweighting.
"""

import torch
import torch.nn as nn

from .upernet_detector_vh_m_ldm_dualseg_jointlatent_edgehead_multicue import (
    BuildingUPerNetDualSegJointLatentEdgeHeadMultiCueDetector,
)


class PrimitiveAwareConditioningModule(nn.Module):
    """
    Primitive-aware conditioning for shared, edge, and region cues.

    Instead of directly concatenating all cues, PACM predicts two spatial gates
    from the joint cue tensor and uses them to adaptively inject projected edge
    and region features into the shared feature:

      - `G_e = sigmoid(Conv(cat(F_s, F_e, F_r)))`
      - `G_r = sigmoid(Conv(cat(F_s, F_e, F_r)))`
      - `Cond = F_s + G_e * Proj(F_e) + G_r * Proj(F_r)`
    """

    def __init__(self, channels, make_conv):
        super().__init__()
        in_channels = channels * 3
        self.edge_gate = nn.Sequential(
            make_conv(in_channels, channels, channels),
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0),
        )
        self.region_gate = nn.Sequential(
            make_conv(in_channels, channels, channels),
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0),
        )
        self.edge_proj = make_conv(channels, channels, channels)
        self.region_proj = make_conv(channels, channels, channels)
        self.out_refine = make_conv(channels, channels, channels)

    def forward(self, shared_feature, edge_feature, region_feature):
        cue_tensor = torch.cat([shared_feature, edge_feature, region_feature], dim=1)
        edge_gate = torch.sigmoid(self.edge_gate(cue_tensor))
        region_gate = torch.sigmoid(self.region_gate(cue_tensor))

        conditioned = (
            shared_feature
            + edge_gate * self.edge_proj(edge_feature)
            + region_gate * self.region_proj(region_feature)
        )
        conditioned = self.out_refine(conditioned)
        return conditioned, edge_gate, region_gate


class BuildingUPerNetDualSegJointLatentEdgeHeadMultiCuePACMDetector(
    BuildingUPerNetDualSegJointLatentEdgeHeadMultiCueDetector
):
    """
    Edge-head + multi-cue joint-latent detector with PACM conditioning.

    Relative to the baseline multicue model, this variant keeps the same edge
    and parcel branches, but replaces condition fusion with adaptive
    edge/region cue gating before diffusion.
    """

    def __init__(self, cfg, test=False):
        cfg_init = cfg.clone()
        cfg_init.defrost()
        cfg_init.MODEL.FUSE = "concat"
        cfg_init.MODEL.COND_FUSE_TYPE = "concat"
        cfg_init.freeze()

        super().__init__(cfg_init, test=test)
        self.fuse_type = "pacm"
        self.pacm = PrimitiveAwareConditioningModule(self.channels, self._make_conv)

    def fuse_condition_features(self, shared_feature, edge_feature, interior_feature):
        cond, _, _ = self.pacm(shared_feature, edge_feature, interior_feature)
        return cond
