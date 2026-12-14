import torch

from topomapper.csrc.lib.afm_op import afm
from torch.utils.data.dataloader import default_collate

class Encoder(object):
    def __init__(self, cfg):
        self.target_h = cfg.DATASETS.TARGET.HEIGHT
        self.target_w = cfg.DATASETS.TARGET.WIDTH

        self.origin_h = cfg.DATASETS.ORIGIN.HEIGHT
        self.origin_w = cfg.DATASETS.ORIGIN.WIDTH

    def __call__(self, annotations):
        targets = []
        metas   = []
        for ann in annotations:
            t,m = self._process_per_image(ann)
            targets.append(t)
            metas.append(m)
        
        return default_collate(targets), metas

    def _process_per_image(self, ann):
        # 读取基本信息
        junctions = ann['junctions']  # 已是 Tensor, shape: (N, 2), dtype: float32
        mask = ann['mask']  # 已是 Tensor, shape: (128, 128), dtype: float32 or long
        junc_ori = ann['junc_ori']
        mask_ori = ann['mask_ori']
        junc_aux = ann['junc_aux']
        mask_aux = ann['mask_aux']

        device = junctions.device
        height, width = ann['height'], ann['width']  # 128, 128

        # 构建 junction map
        jmap = torch.zeros((height, width), device=device, dtype=torch.long)
        coords = torch.round(junctions).long()
        x = coords[:, 0].clamp(0, width - 1)
        y = coords[:, 1].clamp(0, height - 1)
        jmap[y, x] = 1

        jmap_ori = torch.zeros((self.origin_h, self.origin_w), device=device, dtype=torch.long)
        coords_ori = torch.round(junc_ori).long()
        x = coords_ori[:, 0].clamp(0, self.origin_w - 1)
        y = coords_ori[:, 1].clamp(0, self.origin_h - 1)
        jmap_ori[y, x] = 1

        jmap_aux = torch.zeros((self.origin_h // 16, self.origin_w // 16), device=device, dtype=torch.long)
        coords_aux = torch.round(junc_aux).long()
        x = coords_aux[:, 0].clamp(0, (self.origin_w // 16) - 1)
        y = coords_aux[:, 1].clamp(0, (self.origin_h // 16) - 1)
        jmap_aux[y, x] = 1

        # 构建空 afmap（暂不使用）
        afmap = torch.zeros((2, height, width), device=device, dtype=torch.float32)

        target = {
            'jloc': jmap[None],  # (1, 128, 128)
            'jloc_ori': jmap_ori[None], # (1, 512, 512)
            'mask': mask[None],  # (1, 128, 128)
            'mask_ori': mask_ori[None],  # (1, 512, 512)
            'afmap': afmap,  # (2, 128, 128)
            'jloc_aux': jmap_aux[None],
            'mask_aux': mask_aux[None]
        }

        meta = {
            'junc': junctions  # (N, 2)
        }

        return target, meta