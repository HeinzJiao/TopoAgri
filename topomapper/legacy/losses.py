import torch
import torch.nn.functional as F
from torch import nn
import os
import cv2
import numpy as np

# ------------------------------
# 基础算子：Sobel梯度 & 高斯平滑
# ------------------------------
def _sobel_kernels(device, dtype):
    kx = torch.tensor([[1, 0, -1],
                       [2, 0, -2],
                       [1, 0, -1]], dtype=dtype, device=device).view(1,1,3,3)
    ky = torch.tensor([[1, 2, 1],
                       [0, 0, 0],
                       [-1,-2,-1]], dtype=dtype, device=device).view(1,1,3,3)
    return kx, ky

def _conv_sobel(x):
    """
    x: (B, C, H, W)
    返回每通道梯度 (gx, gy)，以及跨通道梯度幅值 mag = sqrt(sum_c(gx^2+gy^2))
    """
    B, C, H, W = x.shape
    kx, ky = _sobel_kernels(x.device, x.dtype)
    pad = (1,1,1,1)
    gx_list, gy_list = [], []
    for c in range(C):
        xc = x[:, c:c+1]
        gx = F.conv2d(F.pad(xc, pad, mode='replicate'), kx)
        gy = F.conv2d(F.pad(xc, pad, mode='replicate'), ky)
        gx_list.append(gx); gy_list.append(gy)
    gx = torch.cat(gx_list, dim=1)  # (B,C,H,W)
    gy = torch.cat(gy_list, dim=1)
    mag = torch.sqrt((gx**2 + gy**2).sum(dim=1, keepdim=True) + 1e-8)  # 跨通道聚合
    return gx, gy, mag

def _gaussian_kernel(kernel_size=5, sigma=1.0, device='cpu', dtype=torch.float32):
    ax = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size-1)/2.
    xx, yy = torch.meshgrid(ax, ax, indexing='ij')
    kernel = torch.exp(-(xx**2 + yy**2) / (2*sigma**2))
    kernel = kernel / kernel.sum()
    return kernel.view(1,1,kernel_size,kernel_size)

def _gaussian_blur(x, kernel_size=5, sigma=1.0):
    """
    x: (B,1,H,W) 或 (B,C,H,W) 都可以（逐通道平滑）
    """
    B, C, H, W = x.shape
    k = _gaussian_kernel(kernel_size, sigma, x.device, x.dtype)
    k = k.repeat(C, 1, 1, 1)  # depthwise
    x = F.pad(x, (kernel_size//2,)*4, mode='replicate')
    return F.conv2d(x, k, groups=C)

# ------------------------------
# 几何一致性损失
# ------------------------------
def geometric_consistency_losses(
    mask_pred,           # (B, C_cls, H, W)  logits
    jloc_pred,           # (B, 1, H, W)      logits
    lambda_edge_vertex=1.0,
    lambda_dir=0.2,
    smooth_sigma_k=1.0,
    smooth_sigma_e=1.0,
    iteration=None,
    output_dir=None,
    visualize_every=1000,
    detach_mask_for_geom=False,   # True: e不反传到mask分支
    softdist_gamma=1.0,           # <1 更温和，例如0.5
    k_weight_thresh=None          # 例如0.3，只在强响应区域做方向项
):
    losses = {}

    # --- 1) 从mask预测得到“边界响应” e ---
    probs = F.softmax(mask_pred, dim=1)                # (B,C,H,W)
    if detach_mask_for_geom:
        probs = probs.detach()

    # _conv_sobel 对每个类求 Sobel 梯度，再跨通道聚合得到边界强度图 e。数值越大，越像“在边界上“。
    _, _, e = _conv_sobel(probs)                       # (B,1,H,W)
    # 对 e 轻平滑，抑制噪点；再做幅值归一化到 [0,1]，避免尺度依赖。
    e = _gaussian_blur(e, kernel_size=5, sigma=smooth_sigma_e)
    e = e / (e.amax(dim=(2,3), keepdim=True) + 1e-8)   # [0,1]

    # --- 2) 顶点“软峰值图” k ---
    k = torch.sigmoid(jloc_pred)                       # (B,1,H,W)
    # 轻平滑减少尖锐噪点
    k = _gaussian_blur(k, kernel_size=5, sigma=smooth_sigma_k)
    eps = 1e-8
    k_mass = k.sum(dim=(2, 3), keepdim=True) + eps

    # === A) 顶点贴边损失： (1 - e) × k ===
    # 用 (1−e) 近似“离边界的软距离”。远离边界的像素惩罚大，鼓励把顶点强度往边界靠。
    soft_dist = (1.0 - e).clamp(0, 1)                  # (B,1,H,W)
    if softdist_gamma != 1.0:
        soft_dist = soft_dist.pow(softdist_gamma)      # γ<1 更温和
    loss_edge_vertex = ((soft_dist * k).sum(dim=(2, 3), keepdim=True) / k_mass).mean()
    losses['loss_geom_edge_vertex'] = lambda_edge_vertex * loss_edge_vertex

    # === B) 梯度方向一致性：∇k 与 ∇e 同向 ===
    # 计算两者梯度方向的夹角余弦；在顶点强区域（k 作为权重），惩罚方向不一致（1−cos）。
    # 含义：让顶点“沿着”边界法线/切向关系更稳定，减少沿边乱飘。
    # ∇k 的物理含义：
    # k(x,y)是一个连续的强度场，∇k=[gx_k, gy_k]是局部变化率，指向强度上升最快的方向。
    # 对一个高斯峰：峰周围的 ∇k 径向指向峰心；穿过峰心后方向翻转。
    # ∇e 的物理含义：
    # e 是 mask 的边界强度，在边上形成一条高响应脊线；
    # ∇e 在理想情况下近似边的法线方向，在边两侧会方向翻转。
    # 因为 ∇k 在峰心两侧会翻向、∇e 在边两侧也可能翻向，所以用 ∣cos∣ 更匹配几何直觉。
    gx_k, gy_k, _ = _conv_sobel(k)
    gx_e, gy_e, _ = _conv_sobel(e)

    num = (gx_k * gx_e + gy_k * gy_e).sum(dim=1, keepdim=True)
    den = torch.sqrt((gx_k**2 + gy_k**2).sum(dim=1, keepdim=True) + 1e-8) * \
          torch.sqrt((gx_e**2 + gy_e**2).sum(dim=1, keepdim=True) + 1e-8)
    # 计算 ∇k 与 ∇e的夹角余弦
    # +1（cos=1, cos_vis=1）：两者同向（平行且方向一致）。
    # 0（cos=0, cos_vis=0.5）：两者正交或至少一方梯度近 0（方向“无意义”）。
    # -1（cos=-1, cos_vis=0）：两者反向（平行但方向相反）。
    cos_sim = torch.clamp(num / (den + 1e-8), -1.0, 1.0)  # ∈[-1,1]
    cos_col = cos_sim.abs()  # 共线一致性 ∈[0,1]

    # 只在强响应顶点区域加强方向项（可选）
    if k_weight_thresh is not None:
        gate = (k > k_weight_thresh).float()
        weight = k * gate
        mass = weight.sum(dim=(2, 3), keepdim=True) + 1e-8
        loss_dir = (((1.0 - cos_col) * weight).sum(dim=(2, 3), keepdim=True) / mass).mean()
    else:
        loss_dir = (((1.0 - cos_col) * k).sum(dim=(2, 3), keepdim=True) / k_mass).mean()

    losses['loss_geom_dir'] = lambda_dir * loss_dir

    # --- 可视化（每 N 次） ---
    if (iteration is not None) and (output_dir is not None) and (visualize_every is not None):
        if iteration % visualize_every == 0:
            save_dir = os.path.join(output_dir, "geom_debug")
            os.makedirs(save_dir, exist_ok=True)
            it_tag = f"{int(iteration):08d}"

            # e, k, soft_dist, edge_term, cos_sim 可视化（彩色）
            # edge_term: 这个反映的是顶点强相应但离边界远的区域。
            # 理想状态：
            # - 整体偏暗，越暗越好，说明大多数顶点都贴在边界带上（乘完接近 0）。
            # 不理想：
            # - 内部或远离边界的区域长期存在大块亮斑（= 顶点老是跑到面内部）。
            # - 沿着边界出现持续的细亮环（顶点总是偏离边缘 1–2 px 没贴上）。这通常表示 e 边界带太窄或 λ_edge 太小/训练不够。
            # - 几乎全黑同时 k 也变得很弱（顶点数量塌缩，被“压没”）。
            # -- 如果 edge_term 变黑但 k 的总能量也在急降，说明是“把峰压没了”，需要减小 λ_edge 或把 (1−e) 改成 (1−e)^0.5。
            # cos_vis: 把 cos(∇k, ∇e) 映射到 [0, 1] (越亮越同向)。
            # 理想状态：
            # - 在顶点活跃的带状区域，cos_vis 明显更亮（0.7 以上更佳），说明 ∇k 与 ∇e 方向一致。
            save_heatmap_color(e, os.path.join(save_dir, f"e_{it_tag}.png"),
                               cmap="jet", norm="minmax", value_range=(0.0, 1.0))
            save_heatmap_color(k, os.path.join(save_dir, f"k_{it_tag}.png"),
                               cmap="jet", norm="minmax", value_range=(0.0, 1.0))
            save_heatmap_color(soft_dist, os.path.join(save_dir, f"softdist_{it_tag}.png"),
                               cmap="jet", norm="minmax", value_range=(0.0, 1.0))
            save_heatmap_color(soft_dist * k, os.path.join(save_dir, f"edge_term_{it_tag}.png"),
                               cmap="jet", norm="minmax", value_range=(0.0, 1.0))

            save_heatmap_color(cos_col, os.path.join(save_dir, f"cos_col_{it_tag}.png"),
                               cmap="jet", norm="minmax", value_range=(0.0, 1.0))

    with torch.no_grad():
        losses['dbg_k_sum'] = k.sum().detach()  # 理想是 k 下探
        losses['dbg_edge_kmean'] = ((soft_dist * k).sum() / (k.sum() + 1e-8)).detach()  # 理想是数值越小越贴边
        losses['dbg_cos_kmean'] = ((cos_col * k).sum() / (k.sum() + 1e-8)).detach()  # 理想是越接近1越对齐

    return losses

# ------------------------------
# “边带监督版”顶点损失
# ------------------------------
# e_gt / e_pred 是 edge 的热力图，来源：
# - 对 one-hot（GT）或 softmax 概率（Pred）逐类做 Sobel：得到每类梯度；
# - 跨类合成幅值，再高斯平滑，最后归一到 [0,1]。
# 这会形成沿边界的一条脊线，但有非零宽度，宽度由：
# - 预测边界“软硬”（概率过渡陡/缓）
# - sigma_e（你设置的边平滑）
# 共同决定。随后你再：
# - 阈值 e > e_thresh（阈值越低越“粗”）
# - 膨胀 r 像素（2r+1 的核）
# 得到二值 band。
# ❗所以 band 的“厚度”≈“热力图阈值后的厚度 + 2r”。
def jloc_loss_edge_band(
    jloc_pred,             # (B,1,H,W) 顶点 logits
    mask_pred_logits,      # (B,C,H,W) 分割 logits（用于 Pred 边）
    gt_mask_long,          # (B,H,W)   GT 分割标签
    junc_target,           # (B,1,H,W) GT 顶点热力图 [0,1]
    iteration=None,
    r=2,                   # 边带膨胀半径(px)
    e_thresh=0.3,          # 边强度阈值(用于二值边)
    sigma_e=1.2,           # 边平滑
    alpha_schedule=(1.0, 0.5, 10000),  # α: 1→0.5, 前 10k 线性
    detach_pred_until=5000,
    out_weight=0.05,
    soft_band=True,        # True 用连续权重；False 用二值边带
    # 可视化
    output_dir=None,
    visualize_every=None
):
    """
    只在混合的边带(GT+Pred)内监督顶点；带外轻抑制。
    返回: dict(mse=..., dbg_k_inband_ratio=..., dbg_band_coverage=..., dbg_tgt_inband_ratio=...)
    """
    eps = 1e-8
    B, _, H, W = jloc_pred.shape
    C = mask_pred_logits.shape[1]

    # --- 1) 计算 GT/Pred 的边强度 e ∈ [0,1]（复用 _conv_sobel/_gaussian_blur） ---
    with torch.no_grad():
        gt_onehot = F.one_hot(gt_mask_long, num_classes=C).permute(0,3,1,2).float()
        _, _, e_gt = _conv_sobel(gt_onehot)                        # (B,1,H,W)
        e_gt = _gaussian_blur(e_gt, kernel_size=5, sigma=sigma_e)
        e_gt = e_gt / (e_gt.amax(dim=(2,3), keepdim=True) + eps)

    probs = F.softmax(mask_pred_logits, dim=1)
    _, _, e_pred = _conv_sobel(probs)                              # (B,1,H,W)
    e_pred = _gaussian_blur(e_pred, kernel_size=5, sigma=sigma_e)
    e_pred = e_pred / (e_pred.amax(dim=(2,3), keepdim=True) + eps)

    # --- 2) 边带构造：二值或连续（软） ---
    def make_band(e):
        if soft_band:
            band = e.clone()                                       # 连续权重
        else:
            band = (e > e_thresh).float()                          # 二值
        if r > 0:
            k = 2 * r + 1
            band = F.max_pool2d(band, kernel_size=k, stride=1, padding=r)
        return band.clamp(0, 1)

    band_gt   = make_band(e_gt)
    band_pred = make_band(e_pred)

    # α 课程式混合（早期更信 GT，后期纳入 Pred）
    a0, a1, T = alpha_schedule
    if iteration is None:
        alpha = a1
    else:
        s = max(0.0, min(1.0, float(iteration) / max(1, int(T))))
        alpha = a0 + s * (a1 - a0)

    # 早期不让 Pred 带反传，稳定训练
    if iteration is not None and iteration < detach_pred_until:
        band_pred = band_pred.detach()

    band_mix = torch.clamp(alpha * band_gt + (1.0 - alpha) * band_pred, 0.0, 1.0)  # (B,1,H,W)

    # --- 3) 带内加权 MSE（逐样本归一，一次权重），带外轻抑制 ---
    k_pred   = torch.sigmoid(jloc_pred)            # (B,1,H,W), 0~1
    k_target = junc_target.clamp(0, 1)

    # 只在 band_mix 区域内回归顶点热力图 → 这个区域由 GT 边带和 Pred 边带混合得到。
    err2    = (k_pred - k_target) ** 2
    weight  = band_mix                              # (B,1,H,W)
    mass_in = weight.sum(dim=(2,3), keepdim=True) + eps
    mse_in_per = (err2 * weight).sum(dim=(2,3), keepdim=True) / mass_in
    mse_in  = mse_in_per.mean()                     # 平均到 batch

    # mse_out：带外只做一个很弱的 线性惩罚（权重 out_weight 很小），避免背景区域出现虚高激励。
    mse_out = out_weight * (k_pred * (1.0 - band_mix)).mean()

    loss = mse_in + mse_out

    # --- 4) 诊断指标 ---
    with torch.no_grad():
        k_sum = k_pred.sum()
        k_in  = (k_pred * band_mix).sum()
        dbg_k_inband_ratio  = k_in / (k_sum + eps)         # 顶点能量在带内的比例（↑好）
        dbg_band_coverage   = band_mix.mean()              # 边带覆盖比例
        tgt_sum = k_target.sum()
        tgt_in  = (k_target * band_mix).sum()
        dbg_tgt_inband_ratio = tgt_in / (tgt_sum + eps)    # 目标能量落带比例（≥0.7更稳）

    # --- 5) 可视化（每 N 次） ---
    if (output_dir is not None) and (visualize_every is not None) and (iteration is not None):
        if int(iteration) % int(visualize_every) == 0:
            save_dir = os.path.join(output_dir, "edge_band_debug")
            os.makedirs(save_dir, exist_ok=True)
            tag = f"{int(iteration):08d}"

            # 仅保存 batch 的第一张，避免IO暴增
            e_gt_1    = e_gt[0:1]
            e_pred_1  = e_pred[0:1]
            band_gt_1   = band_gt[0:1]
            band_pred_1 = band_pred[0:1]
            band_mix_1  = band_mix[0:1]
            k_pred_1  = k_pred[0:1]
            k_tgt_1   = k_target[0:1]

            # 统一 [0,1] 映射，彩色更易读
            save_heatmap_color(e_gt_1,   os.path.join(save_dir, f"e_gt_{tag}.png"),   cmap="jet", norm="minmax", value_range=(0,1))
            save_heatmap_color(e_pred_1, os.path.join(save_dir, f"e_pred_{tag}.png"), cmap="jet", norm="minmax", value_range=(0,1))
            save_heatmap_color(band_gt_1,   os.path.join(save_dir, f"band_gt_{tag}.png"),   cmap="jet", norm="minmax", value_range=(0,1))
            save_heatmap_color(band_pred_1, os.path.join(save_dir, f"band_pred_{tag}.png"), cmap="jet", norm="minmax", value_range=(0,1))
            save_heatmap_color(band_mix_1,  os.path.join(save_dir, f"band_mix_{tag}.png"),  cmap="jet", norm="minmax", value_range=(0,1))
            save_heatmap_color(k_pred_1,    os.path.join(save_dir, f"k_pred_{tag}.png"),    cmap="jet", norm="minmax", value_range=(0,1))
            save_heatmap_color(k_tgt_1,     os.path.join(save_dir, f"k_tgt_{tag}.png"),     cmap="jet", norm="minmax", value_range=(0,1))
            save_heatmap_color(k_pred_1 * band_mix_1, os.path.join(save_dir, f"k_pred_inband_{tag}.png"),
                               cmap="jet", norm="minmax", value_range=(0,1))

    return {
        'mse': loss,
        'dbg_k_inband_ratio':  dbg_k_inband_ratio,
        'dbg_band_coverage':   dbg_band_coverage,
        'dbg_tgt_inband_ratio': dbg_tgt_inband_ratio
    }


# ---------------------------
# 顶点热力图损失（集成 BCE-Focal / MSE / focal-MSE）
# ---------------------------
def junction_loss(
    pred,                    # (B,1,H,W) — logits
    target,                  # (B,1,H,W) — [0,1] 的GT热图
    use_bce_focal=False,     # True→走 BCE-Focal；False→走 MSE / focal-MSE
    alpha_bce=0.25,          # Focal BCE 的 alpha
    focal_gamma=2.0,         # Focal BCE 的 gamma
    use_kl=False,
    use_focal=False,         # False: MSE；True: focal-MSE（仅在 use_bce_focal=False 时生效）
    alpha_mse=2.0,               # focal-MSE 指数
    tau=1.0,                 # 温度：用于 sigmoid(logits/tau) 或 BCE-Focal 的 logits/tau
    apply_sigmoid=True,      # 仅 MSE / focal-MSE 分支使用
    reduction='mean',
    eps=1e-8
):
    target = target.clamp(0.0, 1.0)
    loss_dict = {}

    if use_bce_focal:
        fbce = bce_focal_with_logits(
            logits=pred, target=target,
            alpha=alpha_bce, gamma=focal_gamma, tau=tau, reduction=reduction
        )
        loss_dict['bce_focal'] = fbce

        if use_kl:
            prob = torch.sigmoid(pred / tau)
            prob_norm = prob / (prob.sum(dim=(2, 3), keepdim=True) + eps)
            tgt_norm = target / (target.sum(dim=(2, 3), keepdim=True) + eps)
            kl = (prob_norm * (prob_norm.add(eps).log() - tgt_norm.add(eps).log())).sum(dim=(1, 2, 3)).mean()
            loss_dict['kl'] = kl
        return loss_dict

    # ---- MSE / focal-MSE 分支（保留以便A/B）----
    pred_prob_map = torch.sigmoid(pred / tau) if apply_sigmoid else pred.clamp(0.0, 1.0)

    if use_focal:
        # 你已有的 focal_mse_loss 可直接复用；这里给一个最简版本参考：
        # weight = target.pow(alpha_mse)
        # mse = (weight * (pred_prob_map - target).pow(2)).mean()
        mse_focal = focal_mse_loss(pred_prob_map, target, alpha=alpha_mse)  # 复用你现成实现
        loss_dict['mse_focal'] = mse_focal
    else:
        mse = F.mse_loss(pred_prob_map, target, reduction=reduction)
        loss_dict['mse'] = mse

    if use_kl:
        prob_norm = pred_prob_map / (pred_prob_map.sum(dim=(2, 3), keepdim=True) + eps)
        tgt_norm = target / (target.sum(dim=(2, 3), keepdim=True) + eps)
        kl = (prob_norm * (prob_norm.add(eps).log() - tgt_norm.add(eps).log())).sum(dim=(1, 2, 3)).mean()
        loss_dict['kl'] = kl

    return loss_dict

# ---------------------------
# 独立：BCE-Focal（logits 版）
# ---------------------------
def bce_focal_with_logits(
    logits,              # (B,1,H,W) — 未过 sigmoid
    target,              # (B,1,H,W) — 软标签 ∈[0,1]
    alpha: float = 0.25, # 类平衡系数（正类）
    gamma: float = 2.0,  # Focal 指数
    tau: float = 1.0,    # 温度：>1 更平滑，<1 更尖
    reduction: str = 'mean',
    eps: float = 1e-8
):
    """
    标准 Focal BCE（软标签版）：
      BCE = BCEWithLogits(logits/tau, target)
      p   = sigmoid(logits/tau)
      pt  = p*target + (1-p)*(1-target)
      α_t = alpha*target + (1-alpha)*(1-target)
      FL  = α_t * (1-pt)^gamma * BCE
    """
    if tau != 1.0:
        logits = logits / tau

    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    p   = torch.sigmoid(logits)
    pt  = p * target + (1.0 - p) * (1.0 - target)
    mod = (1.0 - pt).clamp_min(eps).pow(gamma)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)

    loss = alpha_t * mod * bce
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    elif reduction == 'none':
        return loss
    else:
        raise ValueError(f'Unsupported reduction: {reduction}')

def focal_mse_loss(pred, target, alpha=2.0, beta=2.0, w_pos=1.0, w_neg=0.2, from_logits=True, eps=1e-8):
    """
    双边 Focal-MSE：
      - 前景权重:  w_pos * target^alpha
      - 背景权重:  w_neg * (1 - target)^beta
    """
    if from_logits:
        pred = pred.sigmoid()
    target = target.clamp(0., 1.)

    err2 = (pred - target) ** 2
    weight = w_pos * (target ** alpha) + w_neg * ((1 - target) ** beta)

    # 归一化到权重和，稳定训练
    loss = (weight * err2).sum() / (weight.sum() + eps)
    return loss

# -------------------------------
# --- peakiness（峰值尖锐度）约束 ---
# -------------------------------
def neighbor_max_exclude_center(logits):
    """
    logits: [B,1,H,W]
    返回每个像素 3x3 邻域（排除自身后的）最大 logit：nb_max，形状同 logits
    """
    B, C, H, W = logits.shape
    # unfold: [B, C*9, H*W]
    patches = F.unfold(logits, kernel_size=3, padding=1)     # 3x3 邻域
    patches = patches.view(B, C, 9, H*W)                     # [B,1,9,H*W]
    # 中心索引为 4（按行主序：0..8）
    patches[:, :, 4, :] = float('-inf')                      # 排除中心
    nb_max = patches.max(dim=2).values.view(B, C, H, W)      # 去中心后的最大邻居
    return nb_max

def peakiness_loss(
    pred_logits,    # [B,1,H,W] 未过 sigmoid
    target,         # [B,1,H,W] ∈[0,1] 的 GT 热图
    margin_logit=0.1,  # 峰心至少比最强邻居高多少
    t_pos=0.9,      # 仅在 target>=t_pos 的“近峰区域”施加约束
    use_soft_weight=False, # 若为 True，用 target**beta 软权重替代硬掩膜
    beta=2.0,       # 软权重指数
    reduction='mean',
    eps=1e-8
):
    """
    在峰心处，让该像素的 logit 明显 高于 其 8 邻域中最强的邻居:
    logit(i)≥ max_j∈N(i)∖{i} logit(j) + margin
    """
    # Step 1: 约束区域/权重
    if use_soft_weight:
        weight = target.clamp(0, 1).pow(beta)                # 软权重
    else:
        weight = (target >= t_pos).to(pred_logits.dtype)     # 硬掩膜 (0/1)

    # Step 2: 邻域最大（排除中心）
    # 对每个像素 (y,x)，nb_max[y,x] = 去掉中心后，它 3×3 邻域里最大的那个邻居的 logit。
    nb_max = neighbor_max_exclude_center(pred_logits)  # (B,1,H,W），每个位置给的是“我周围最强竞争者的高度

    # Step 3: hinge（logit >= nb_max + margin）
    # pred_logits[y,x] - nb_max[y,x] = 峰优势（local peak margin）：中心相对最强邻居高出多少。
    # 大于 0：中心是明确的局部峰（越大越尖）。
    # 约等于 0：平台/平顶，中心和邻居差不多高。
    # 小于 0：中心还不如邻居高，峰不在这里或 ridge/糊片。
    hinge = F.relu(nb_max + margin_logit - pred_logits)            # [B,1,H,W]
    # 当前仅当 pred_logits[y, x] - (nb_max[y,x] + margin) 时才有惩罚

    # Step 4: 聚合
    if reduction == 'mean':
        denom = weight.sum().clamp_min(eps) if not use_soft_weight else weight.numel()
        return (weight * hinge).sum() / denom
    elif reduction == 'sum':
        return (weight * hinge).sum()
    elif reduction == 'none':
        return weight * hinge
    else:
        raise ValueError(f'Unsupported reduction: {reduction}')


def peakiness_loss_logits_v2(
    pred_logits, target,        # pred 未过 sigmoid；target ∈[0,1]
    margin_logit=0.1,           # 小的 logit 间隔
    t_pos=0.9,                  # 只在很靠近峰心的区域施约束
    beta=2.0,                   # 谷深权重的指数
    eps=1e-8
):
    # 邻域最大（排中心）
    nb_pred = neighbor_max_exclude_center(pred_logits)      # logits 域
    nb_tgt  = neighbor_max_exclude_center(target)           # 概率域

    # 谷深权重：谷越深（target - nb_tgt 越大），权重越大；极近双峰的谷浅→权重小
    w = (target - nb_tgt).clamp_min(0.0).pow(beta)
    w = torch.where(target >= t_pos, w, torch.zeros_like(w))

    # hinge 在 logits 域
    hinge = F.relu(nb_pred - pred_logits + margin_logit)

    # 归一化聚合
    return (w * hinge).sum() / (w.sum() + eps)


def _to_uint8_normalized(x: torch.Tensor,
                         mode: str = "minmax",
                         percent: float = 1.0,
                         value_range=None) -> np.ndarray:
    """
    x: (B,1,H,W) / (1,H,W) / (H,W) torch.Tensor → uint8(H,W), 0..255
    mode:
      - "minmax": 线性归一化到 [0,1]
      - "percentile": 用 (p, 100-p) 百分位裁剪后再归一化
    value_range: (lo, hi) 手动指定归一化范围；优先级最高
    """
    if x.dim() == 4: x = x[0,0]
    elif x.dim() == 3: x = x[0]
    x = x.detach().float().cpu().numpy()

    if value_range is not None:
        lo, hi = value_range
    elif mode == "percentile":
        p = float(percent)
        lo, hi = np.percentile(x, p), np.percentile(x, 100 - p)
    else:  # minmax
        lo, hi = x.min(), x.max()

    x = np.clip(x, lo, hi)
    x = (x - lo) / (hi - lo + 1e-8)
    return (x * 255.0).astype(np.uint8)

_COLORMAPS = {
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "cool": cv2.COLORMAP_COOL,
    "parula": cv2.COLORMAP_PARULA if hasattr(cv2, "COLORMAP_PARULA") else cv2.COLORMAP_JET,
    "turbo": cv2.COLORMAP_TURBO if hasattr(cv2, "COLORMAP_TURBO") else cv2.COLORMAP_JET,
}

def save_heatmap_color(x: torch.Tensor, path: str,
                       cmap: str = "jet",
                       norm: str = "minmax",
                       percent: float = 1.0,
                       value_range=None,
                       add_legend: bool = False):
    """
    将单通道张量保存为彩色热力图（jet/turbo/viridis...）
    - add_legend=True 时会在右侧拼一个颜色条（用 OpenCV 简易实现）
    """
    arr = _to_uint8_normalized(x, mode=norm, percent=percent, value_range=value_range)
    cm = _COLORMAPS.get(cmap.lower(), cv2.COLORMAP_JET)
    color = cv2.applyColorMap(arr, cm)

    if add_legend:
        # 简易颜色条
        h = arr.shape[0]
        bar = np.linspace(255, 0, h, dtype=np.uint8)[:, None]
        bar = np.repeat(bar, 16, axis=1)
        bar_color = cv2.applyColorMap(bar, cm)
        color = np.concatenate([color, bar_color], axis=1)

    cv2.imwrite(path, color)