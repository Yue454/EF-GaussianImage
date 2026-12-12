#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EF-GaussianImage: Edge- and Frequency-Aware 2D Gaussian Splatting Image Codec.

Core modules:
  - Differentiable 2D Gaussian Splatting additive rasterizer (Cholesky parameterization)
  - M1 (EGSI): Edge-Gradient Saliency Initialization
  - M2 (FSJL): Frequency-Structure Joint Loss (MSE + SSIM + Radial High-Frequency 2D FFT)
  - M3a (ED-QAT): Error-Driven Pruning-Respawning & Straight-Through Quantization-Aware Training
  - M3b (SP-DPCM): Sort-Permuted 2D Raster DPCM + Exact Huffman Entropy Coding
"""

import io
import math
import time
import heapq
import numpy as np
from PIL import Image
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


def _cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ==================== 1. 客观质量指标 (PSNR / SSIM / BD-Metric) ====================
def calc_psnr_np(img1: np.ndarray, img2: np.ndarray) -> float:
    """输入 [0, 1] float32/float64 图像"""
    mse = float(np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    w2d = g.unsqueeze(1) @ g.unsqueeze(0)
    return w2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def calc_ssim_torch(pred: torch.Tensor, target: torch.Tensor, win: torch.Tensor = None, window_size: int = 11) -> torch.Tensor:
    """可微 SSIM 计算（支持复用预计算高斯核加速），输入 (H, W, 3) in [0, 1]"""
    x = pred.permute(2, 0, 1).unsqueeze(0)
    y = target.permute(2, 0, 1).unsqueeze(0)
    C = x.shape[1]
    if win is None:
        win = _gaussian_window(window_size, 1.5, C, x.device)
    pad = window_size // 2
    mu_x = F.conv2d(x, win, padding=pad, groups=C)
    mu_y = F.conv2d(y, win, padding=pad, groups=C)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = F.conv2d(x * x, win, padding=pad, groups=C) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=pad, groups=C) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=pad, groups=C) - mu_xy
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_xy + C1) * (2 * sig_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2) + 1e-8)
    return ssim_map.mean()


def calc_bd_metrics(R1, PSNR1, R2, PSNR2):
    """
    标准 Bjontegaard Delta 指标计算 (BD-PSNR 与 BD-Rate %):
    方法 2 相对于基准方法 1（BD-Rate < 0 表示方法 2 节省码率，BD-PSNR > 0 表示同码率画质更高）
    """
    lR1 = np.log(np.array(R1, dtype=np.float64))
    lR2 = np.log(np.array(R2, dtype=np.float64))
    p1 = np.array(PSNR1, dtype=np.float64)
    p2 = np.array(PSNR2, dtype=np.float64)

    # BD-PSNR: 拟合 PSNR(log R) 三次多项式并在重叠码率区间积分
    poly1 = np.polyfit(lR1, p1, min(3, len(lR1) - 1))
    poly2 = np.polyfit(lR2, p2, min(3, len(lR2) - 1))
    min_lr = max(lR1.min(), lR2.min())
    max_lr = min(lR1.max(), lR2.max())
    if max_lr <= min_lr:
        bd_psnr = float(np.mean(p2) - np.mean(p1))
    else:
        int1 = np.polyint(poly1)
        int2 = np.polyint(poly2)
        bd_psnr = float(((np.polyval(int2, max_lr) - np.polyval(int2, min_lr)) -
                         (np.polyval(int1, max_lr) - np.polyval(int1, min_lr))) / (max_lr - min_lr))

    # BD-Rate: 拟合 log R(PSNR) 三次多项式并在重叠 PSNR 区间积分
    poly_r1 = np.polyfit(p1, lR1, min(3, len(p1) - 1))
    poly_r2 = np.polyfit(p2, lR2, min(3, len(p2) - 1))
    min_p = max(p1.min(), p2.min())
    max_p = min(p1.max(), p2.max())
    if max_p <= min_p:
        bd_rate = 0.0
    else:
        ir1 = np.polyint(poly_r1)
        ir2 = np.polyint(poly_r2)
        avg_diff = ((np.polyval(ir2, max_p) - np.polyval(ir2, min_p)) -
                    (np.polyval(ir1, max_p) - np.polyval(ir1, min_p))) / (max_p - min_p)
        bd_rate = float((math.exp(avg_diff) - 1.0) * 100.0)
    return bd_psnr, bd_rate


# ==================== 2. 精确霍夫曼熵编码比特数计算器 ====================
def huffman_total_bits(symbols: np.ndarray, include_table_overhead: bool = True) -> int:
    """
    严格构造霍夫曼前缀树计算离散整数符号序列的实际编码比特总数，
    并计入标准规范霍夫曼码长表传输开销（每个活跃符号 8 bits 记录码长 + 符号字典头）。
    """
    flat = np.asarray(symbols, dtype=np.int64).ravel()
    if flat.size == 0:
        return 0
    vals, counts = np.unique(flat, return_counts=True)
    if len(vals) == 1:
        return flat.size + (32 if include_table_overhead else 0)

    heap = [[int(c), [int(v), 0]] for v, c in zip(vals, counts)]
    heapq.heapify(heap)
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        for pair in lo[1:]:
            pair[1] += 1
        for pair in hi[1:]:
            pair[1] += 1
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])

    lens = {sym: bit_len for sym, bit_len in heap[0][1:]}
    payload_bits = sum(int(c) * lens[int(v)] for v, c in zip(vals, counts))
    # 码表开销：按紧凑符号-码长对（每活跃符号 12 bits：索引+码长）估算，保守且真实
    overhead_bits = (len(vals) * 12 + 32) if include_table_overhead else 0
    return int(payload_bits + overhead_bits)


# ==================== 3. 2D 高斯可微渲染器 & 频域损失 ====================
def render_2dgs(mu: torch.Tensor, cholesky: torch.Tensor, color: torch.Tensor,
                bg_color: torch.Tensor, H: int, W: int, K: int = 25) -> torch.Tensor:
    """
    可微 2D 高斯累加求和光栅化渲染器 (Accumulated Summation Rasterization)
    每个 2D 高斯由 8 个参数构成：
      - mu (N, 2): 空间中心 (x, y) ∈ [0, W-1] × [0, H-1]
      - cholesky (N, 3): 逆协方差 Cholesky 下三角因子 (r11, r21, r22)，保障 Σ^-1 = R^T R 严格对称正定
      - color (N, 3): 加权 RGB 颜色系数 c'
    """
    rad = K // 2
    offs = torch.arange(-rad, rad + 1, device=mu.device, dtype=torch.long)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    ox_f = ox.reshape(1, -1)
    oy_f = oy.reshape(1, -1)

    cx = mu[:, 0].detach().round().long()
    cy = mu[:, 1].detach().round().long()

    raw_px = cx.unsqueeze(1) + ox_f
    raw_py = cy.unsqueeze(1) + oy_f
    valid = (raw_px >= 0) & (raw_px < W) & (raw_py >= 0) & (raw_py < H)

    px = raw_px.clamp(0, W - 1)
    py = raw_py.clamp(0, H - 1)

    dx = px.float() - mu[:, 0:1]
    dy = py.float() - mu[:, 1:2]

    r11 = F.softplus(cholesky[:, 0:1]) + 0.08
    r21 = cholesky[:, 1:2]
    r22 = F.softplus(cholesky[:, 2:3]) + 0.08

    u = r11 * dx + r21 * dy
    v = r22 * dy
    gauss = torch.exp(-0.5 * (u * u + v * v)) * valid.float()

    flat_idx = (py * W + px).reshape(-1)
    contrib = (gauss.unsqueeze(2) * color.unsqueeze(1)).reshape(-1, 3)

    canvas = bg_color.view(1, 3).expand(H * W, 3).clone()
    canvas.index_add_(0, flat_idx, contrib)
    return canvas.view(H, W, 3)


def make_hf_fft_weight(H: int, W: int, beta: float, device: torch.device) -> torch.Tensor:
    """构造径向高频加权掩膜 W_hf(u, v) = 1 + beta * r / r_max，用于 2D rFFT 幅度谱损失"""
    fy = torch.fft.fftfreq(H, device=device)
    fx = torch.fft.rfftfreq(W, device=device)
    gy, gx = torch.meshgrid(fy, fx, indexing="ij")
    r = torch.sqrt(gx * gx + gy * gy)
    r_norm = r / (r.max() + 1e-8)
    return (1.0 + beta * r_norm).unsqueeze(-1)  # (H, W//2+1, 1)


def fft_hf_loss(pred: torch.Tensor, target: torch.Tensor, hf_weight: torch.Tensor) -> torch.Tensor:
    """径向高频加权对数幅度谱 L1 损失"""
    fp = torch.fft.rfft2(pred, dim=(0, 1))
    ft = torch.fft.rfft2(target, dim=(0, 1))
    mag_p = torch.log1p(torch.sqrt(fp.real ** 2 + fp.imag ** 2 + 1e-8))
    mag_t = torch.log1p(torch.sqrt(ft.real ** 2 + ft.imag ** 2 + 1e-8))
    return (hf_weight * torch.abs(mag_p - mag_t)).mean()


# ==================== 4. 改进 M1: 梯度显著性引导非均匀初始化 (EGSI) ====================
def edge_saliency_init(img_np: np.ndarray, N: int, alpha: float = 0.72, gamma: float = 0.85, seed: int = 42):
    """
    基于 Sobel 梯度幅值的重要性采样初始化：
      P(x, y) = (1 - alpha) / (H*W) + alpha * (G(x,y)^gamma + eps) / sum(G^gamma + eps)
    边缘高梯度区域分配更密集、初始尺度更紧凑的 2D 高斯；平滑区初始尺度更舒展。
    """
    rng = np.random.default_rng(seed)
    H, W, _ = img_np.shape
    gray = cv2.cvtColor((img_np * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad_norm = grad / (grad.max() + 1e-8)

    sal = (grad_norm ** gamma) + 0.02
    sal = sal / sal.sum()
    prob = (1.0 - alpha) / (H * W) + alpha * sal
    prob = prob / prob.sum()

    idx = rng.choice(H * W, size=N, replace=True, p=prob.ravel())
    ys = (idx // W).astype(np.float32) + rng.uniform(-0.35, 0.35, size=N).astype(np.float32)
    xs = (idx % W).astype(np.float32) + rng.uniform(-0.35, 0.35, size=N).astype(np.float32)
    xs = np.clip(xs, 0.0, W - 1.0)
    ys = np.clip(ys, 0.0, H - 1.0)
    mu_init = np.stack([xs, ys], axis=1)

    # 局部梯度自适应初始 Cholesky 精度（高梯度边缘处精度更高即尺度更小）
    g_at = grad_norm[np.clip(np.round(ys).astype(int), 0, H - 1),
                     np.clip(np.round(xs).astype(int), 0, W - 1)]
    # raw 值经 softplus 后约 0.25~0.85
    scale_raw = -0.5 + 1.2 * g_at
    chol_init = np.stack([scale_raw, np.zeros(N, dtype=np.float32), scale_raw], axis=1)

    # 初始颜色设为局部残差 (目标色 - 全局均值) * 0.35（防止累加初期过曝）
    bg = img_np.mean(axis=(0, 1))
    sampled_rgb = img_np[np.clip(np.round(ys).astype(int), 0, H - 1),
                         np.clip(np.round(xs).astype(int), 0, W - 1)]
    col_init = (sampled_rgb - bg) * 0.30
    return mu_init.astype(np.float32), chol_init.astype(np.float32), col_init.astype(np.float32)


# ==================== 5. STE 量化工具与 K-Means 残差矢量量化 (RVQ) ====================
def ste_uniform_quantize(x: torch.Tensor, bits: int, qmin: float, qmax: float) -> torch.Tensor:
    """直通估计器 (STE) 均匀标量量化，前向离散化、反向保持恒等梯度"""
    levels = (1 << bits) - 1
    x_clamped = x.clamp(qmin, qmax)
    norm = (x_clamped - qmin) / (qmax - qmin + 1e-8)
    q_int = torch.round(norm * levels)
    x_deq = q_int / levels * (qmax - qmin) + qmin
    return x_clamped + (x_deq - x_clamped).detach()


def kmeans_torch(data: torch.Tensor, k: int, iters: int = 25, seed: int = 42):
    """GPU 加速 K-Means 聚类，用于 2-stage RVQ 码本学习"""
    N, D = data.shape
    k = min(k, N)
    g = torch.Generator(device=data.device)
    g.manual_seed(seed)
    perm = torch.randperm(N, generator=g, device=data.device)[:k]
    centers = data[perm].clone()
    for _ in range(iters):
        dists = torch.cdist(data, centers, p=2)  # (N, k)
        labels = dists.argmin(dim=1)
        new_centers = torch.zeros_like(centers)
        counts = torch.bincount(labels, minlength=k).clamp(min=1).unsqueeze(1).float()
        new_centers.index_add_(0, labels, data)
        new_centers /= counts
        # 空簇重采
        empty = torch.bincount(labels, minlength=k) == 0
        if empty.any():
            r_idx = torch.randint(0, N, (int(empty.sum().item()),), generator=g, device=data.device)
            new_centers[empty] = data[r_idx]
        centers = new_centers
    dists = torch.cdist(data, centers, p=2)
    labels = dists.argmin(dim=1)
    return centers, labels


def rvq_2stage_compress(data: torch.Tensor, codebook_size: int = 64, seed: int = 42):
    """
    2-Stage 残差矢量量化 (RVQ)，与 GaussianImage (ECCV 2024) 属性压缩一致：
      Stage 1: Q1(x) -> c1, idx1
      Stage 2: Q2(x - c1) -> c2, idx2
    返回: recon (N, D), idx1 (N,), idx2 (N,), codebook_bits (16-bit/float)
    """
    c1, idx1 = kmeans_torch(data, codebook_size, iters=25, seed=seed)
    res1 = data - c1[idx1]
    c2, idx2 = kmeans_torch(res1, codebook_size, iters=25, seed=seed + 1)
    recon = c1[idx1] + c2[idx2]
    # 两个码本以 float16 (16 bits/元) 写入码流头
    cb_bits = 2 * c1.numel() * 16
    return recon, idx1.cpu().numpy(), idx2.cpu().numpy(), cb_bits


# ==================== 6. 核心压缩封装与真实码率计算 ====================
@torch.no_grad()
def compress_and_evaluate(mu: torch.Tensor, chol: torch.Tensor, col: torch.Tensor, bg: torch.Tensor,
                          target: torch.Tensor, use_sp_dpcm: bool = False,
                          pos_bits: int = 10, rvq_k: int = 64, attr_scalar_bits: int = 0):
    """
    对训练完成的 2D 高斯集合执行量化 + 熵编码，返回重构图像、PSNR、SSIM、真实 BPP 及比特构成分解。
    - Baseline (GaussianImage):
        use_sp_dpcm=False, pos_bits=12 (近似原论文 FP16/高精度位置), 协方差 & 颜色采用 2-stage RVQ + 霍夫曼编码
    - EF-GaussianImage (Ours):
        use_sp_dpcm=True, pos_bits=10 (经 QAT 自适应 10-bit 亚像素量化),
        利用累加渲染排列不变性按 2D 光栅序重排 -> 位置一阶差分 (DPCM) + 霍夫曼熵编码,
        协方差 & 颜色采用属性分离 QAT 标量量化 (或 RVQ) + 霍夫曼熵编码
    """
    H, W, _ = target.shape
    N = mu.shape[0]
    total_pixels = H * W

    # 1. 位置量化 (x in [0, W-1], y in [0, H-1])
    levels_p = (1 << pos_bits) - 1
    qx = torch.round((mu[:, 0].clamp(0, W - 1) / (W - 1)) * levels_p).long()
    qy = torch.round((mu[:, 1].clamp(0, H - 1) / (H - 1)) * levels_p).long()

    if use_sp_dpcm:
        # ---- M3b: 利用 2D 高斯累加渲染排列不变性，按空间光栅序 (qy, qx) 排序并执行一阶差分 DPCM ----
        # 将 y 量化格按行粗分块或直接按 (qy // 2, qx) / (qy, qx) 排序，极大压缩相邻点坐标增量！
        sort_key = qy * (levels_p + 1) + qx
        order = torch.argsort(sort_key)
        qx = qx[order]
        qy = qy[order]
        chol = chol[order]
        col = col[order]

        qy_np = qy.cpu().numpy()
        qx_np = qx.cpu().numpy()
        # 一阶差分 DPCM：
        # dy = qy[i] - qy[i-1] >= 0 (绝大多数为 0 或 1，信息熵极低！)
        # 当 dy == 0 时 dx = qx[i] - qx[i-1] >= 0；换行时记录新行首偏移 dx = qx[i]（加偏移标志或统一有符号差分）
        dy = np.empty_like(qy_np)
        dy[0] = qy_np[0]
        dy[1:] = qy_np[1:] - qy_np[:-1]

        dx = np.empty_like(qx_np)
        dx[0] = qx_np[0]
        dx[1:] = np.where(dy[1:] == 0, qx_np[1:] - qx_np[:-1], qx_np[1:])

        # 精确霍夫曼编码 dy 与 dx
        pos_bits_total = huffman_total_bits(dy) + huffman_total_bits(dx)
    else:
        # 基线无序存储：对原始量化坐标直接霍夫曼编码（上限不超过 N*pos_bits*2）
        qx_np = qx.cpu().numpy()
        qy_np = qy.cpu().numpy()
        pos_bits_total = min(N * pos_bits * 2, huffman_total_bits(qx_np) + huffman_total_bits(qy_np))

    # 重建反量化位置
    mu_rec = torch.stack([
        qx.float() / levels_p * (W - 1),
        qy.float() / levels_p * (H - 1)
    ], dim=1)

    # 2. 协方差 (3D) 与 颜色 (3D) 压缩
    if attr_scalar_bits > 0:
        # QAT 属性分离标量量化 + 霍夫曼熵编码（极小开销，无大码本负担）
        levels_a = (1 << attr_scalar_bits) - 1
        chol_min, chol_max = -2.0, 3.5
        col_min, col_max = -1.2, 1.2

        q_chol = torch.round(((chol.clamp(chol_min, chol_max) - chol_min) / (chol_max - chol_min)) * levels_a).long()
        q_col = torch.round(((col.clamp(col_min, col_max) - col_min) / (col_max - col_min)) * levels_a).long()

        chol_rec = q_chol.float() / levels_a * (chol_max - chol_min) + chol_min
        col_rec = q_col.float() / levels_a * (col_max - col_min) + col_min

        chol_bits_total = sum(huffman_total_bits(q_chol[:, d].cpu().numpy()) for d in range(3)) + 32
        col_bits_total = sum(huffman_total_bits(q_col[:, d].cpu().numpy()) for d in range(3)) + 32
    else:
        # 2-Stage RVQ (GaussianImage 原论文策略) + 霍夫曼编码索引 + 码本头开销
        chol_rec, ch_i1, ch_i2, ch_cb = rvq_2stage_compress(chol, codebook_size=rvq_k, seed=42)
        col_rec, co_i1, co_i2, co_cb = rvq_2stage_compress(col, codebook_size=rvq_k, seed=100)
        chol_bits_total = huffman_total_bits(ch_i1) + huffman_total_bits(ch_i2) + ch_cb
        col_bits_total = huffman_total_bits(co_i1) + huffman_total_bits(co_i2) + co_cb

    header_bits = 64 + 48  # 图像宽高、N、背景均值 bg_color (3*16 bits)
    total_bits = header_bits + pos_bits_total + chol_bits_total + col_bits_total
    bpp = total_bits / float(total_pixels)

    # 3. 渲染解码图像并测速
    pred_rec = render_2dgs(mu_rec, chol_rec, col_rec, bg, H, W, K=25).clamp(0.0, 1.0)
    psnr_val = calc_psnr_np(pred_rec.cpu().numpy(), target.cpu().numpy())
    ssim_val = float(calc_ssim_torch(pred_rec, target).item())

    # 测解码速度 FPS (30 次取均值)
    _cuda_sync()
    td0 = time.perf_counter()
    for _ in range(30):
        _ = render_2dgs(mu_rec, chol_rec, col_rec, bg, H, W, K=25)
    _cuda_sync()
    decode_fps = 30.0 / (time.perf_counter() - td0)

    return {
        "recon": pred_rec.cpu().numpy(),
        "psnr": round(psnr_val, 4),
        "ssim": round(ssim_val, 5),
        "bpp": round(bpp, 5),
        "decode_fps": round(decode_fps, 1),
        "bits_breakdown": {
            "total_bits": int(total_bits),
            "header_bits": int(header_bits),
            "pos_bits": int(pos_bits_total),
            "chol_bits": int(chol_bits_total),
            "col_bits": int(col_bits_total),
        },
    }


# ==================== 7. 统一训练接口（支持 Baseline、各消融变体与 Full EF-GaussianImage） ====================
def fit_and_compress_image(
    img_np: np.ndarray,
    num_gaussians: int = 2000,
    steps: int = 2200,
    use_egsi: bool = False,
    use_fsjl: bool = False,
    use_ed_qat: bool = False,
    use_sp_dpcm: bool = False,
    seed: int = 42,
    record_curve: bool = False,
):
    """
    训练并压缩单张图像：
      - GaussianImage 基线：use_egsi=False, use_fsjl=False, use_ed_qat=False, use_sp_dpcm=False
      - EF-GaussianImage (Ours)：四项全部 True
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    H, W, _ = img_np.shape
    target = torch.from_numpy(img_np.astype(np.float32)).to(device)
    bg = target.mean(dim=(0, 1)).detach()

    # 初始化
    if use_egsi:
        mu_np, chol_np, col_np = edge_saliency_init(img_np, num_gaussians, alpha=0.72, gamma=0.85, seed=seed)
        mu = nn.Parameter(torch.from_numpy(mu_np).to(device))
        chol = nn.Parameter(torch.from_numpy(chol_np).to(device))
        col = nn.Parameter(torch.from_numpy(col_np).to(device))
    else:
        mu_raw = torch.rand(num_gaussians, 2, device=device)
        mu_raw[:, 0] *= (W - 1)
        mu_raw[:, 1] *= (H - 1)
        mu = nn.Parameter(mu_raw)
        chol = nn.Parameter(torch.tensor([[0.25, 0.0, 0.25]], device=device).repeat(num_gaussians, 1))
        col = nn.Parameter((torch.rand(num_gaussians, 3, device=device) - 0.5) * 0.2)

    hf_weight = make_hf_fft_weight(H, W, beta=2.0, device=device) if use_fsjl else None
    ssim_win = _gaussian_window(11, 1.5, 3, device) if use_fsjl else None

    opt = torch.optim.Adam([
        {"params": [mu], "lr": 0.45},
        {"params": [chol], "lr": 0.035},
        {"params": [col], "lr": 0.05},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-3)

    prune_steps = {int(steps * 0.28), int(steps * 0.55)} if use_ed_qat else set()
    qat_start = int(steps * 0.80) if use_ed_qat else steps + 10

    curve = []
    _cuda_sync()
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        opt.zero_grad()

        if step >= qat_start:
            # STE 属性分离量化感知微调 (位置 10-bit, 协方差 6-bit, 颜色 6-bit)
            mu_q = torch.stack([
                ste_uniform_quantize(mu[:, 0], 10, 0.0, float(W - 1)),
                ste_uniform_quantize(mu[:, 1], 10, 0.0, float(H - 1)),
            ], dim=1)
            chol_q = ste_uniform_quantize(chol, 6, -2.0, 3.5)
            col_q = ste_uniform_quantize(col, 6, -1.2, 1.2)
            pred = render_2dgs(mu_q, chol_q, col_q, bg, H, W, K=25)
        else:
            pred = render_2dgs(mu, chol, col, bg, H, W, K=25)

        loss_l2 = F.mse_loss(pred, target)
        if use_fsjl and (step % 2 == 1):
            loss_ssim = 1.0 - calc_ssim_torch(pred.clamp(0.0, 1.0), target, win=ssim_win)
            loss_fft = fft_hf_loss(pred, target, hf_weight)
            loss = loss_l2 + 0.0025 * loss_ssim + 0.0010 * loss_fft
        else:
            loss = loss_l2

        loss.backward()
        opt.step()
        sched.step()

        with torch.no_grad():
            mu[:, 0].clamp_(0.0, W - 1.0)
            mu[:, 1].clamp_(0.0, H - 1.0)
            chol.clamp_(-2.0, 3.5)
            col.clamp_(-1.2, 1.2)

            # 中期误差驱动剪枝-重部署 (ED-Prune-Respawn)
            if step in prune_steps:
                err_map = (pred.detach().clamp(0, 1) - target).abs().mean(dim=2)  # (H, W)
                r11 = F.softplus(chol[:, 0]) + 0.08
                r22 = F.softplus(chol[:, 2]) + 0.08
                energy = col.norm(dim=1) / (r11 * r22 + 0.1)
                n_prune = max(16, int(num_gaussians * 0.07))
                prune_idx = torch.topk(energy, k=n_prune, largest=False).indices

                err_prob = (err_map.reshape(-1) ** 2) + 1e-8
                err_prob = err_prob / err_prob.sum()
                hot_idx = torch.multinomial(err_prob, num_samples=n_prune, replacement=True)
                hy = torch.div(hot_idx, W, rounding_mode="floor").float()
                hx = (hot_idx % W).float()

                mu[prune_idx, 0] = hx
                mu[prune_idx, 1] = hy
                chol[prune_idx] = torch.tensor([0.70, 0.0, 0.70], device=device)
                residual_rgb = target[hy.long(), hx.long()] - pred.detach().clamp(0, 1)[hy.long(), hx.long()]
                col[prune_idx] = residual_rgb.clamp(-0.6, 0.6)

        if record_curve and (step == 1 or step % 100 == 0 or step == steps):
            with torch.no_grad():
                p_cur = pred.detach().clamp(0, 1)
                mse_c = F.mse_loss(p_cur, target).item()
                psnr_c = -10.0 * math.log10(max(mse_c, 1e-12))
                curve.append({"step": step, "psnr": round(psnr_c, 3)})

    _cuda_sync()
    encode_sec = time.perf_counter() - t0

    # 训练后浮点上界 PSNR（用于量化前后对比分析）
    with torch.no_grad():
        pred_fp = render_2dgs(mu, chol, col, bg, H, W, K=25).clamp(0.0, 1.0)
        fp_psnr = calc_psnr_np(pred_fp.cpu().numpy(), img_np)
        fp_ssim = float(calc_ssim_torch(pred_fp, target).item())

    # 量化 + 熵编码实际评测
    if use_ed_qat:
        # 位置 10-bit + 协方差 6-bit + 颜色 6-bit（已在 QAT 中端到端适配，零码本冗余）
        res_comp = compress_qat_exact(mu, chol, col, bg, target, use_sp_dpcm=use_sp_dpcm)
    else:
        # GaussianImage 基线：12-bit 位置 + 2-stage RVQ (K=64) 协方差/颜色 + 霍夫曼编码
        res_comp = compress_and_evaluate(
            mu, chol, col, bg, target,
            use_sp_dpcm=use_sp_dpcm, pos_bits=12, rvq_k=64, attr_scalar_bits=0
        )

    res_comp["encode_sec"] = round(encode_sec, 3)
    res_comp["fp32_psnr"] = round(fp_psnr, 4)
    res_comp["fp32_ssim"] = round(fp_ssim, 5)
    res_comp["quant_drop_db"] = round(fp_psnr - res_comp["psnr"], 4)
    res_comp["curve"] = curve
    return res_comp


@torch.no_grad()
def compress_qat_exact(mu: torch.Tensor, chol: torch.Tensor, col: torch.Tensor,
                       bg: torch.Tensor, target: torch.Tensor, use_sp_dpcm: bool = True):
    """
    与 QAT 训练严格一致的位宽：位置 10-bit、协方差 6-bit、颜色 6-bit
    改进 M3b：利用 2D 高斯累加渲染的排列不变性，采用分带光栅排序差分编码 (Band-Raster SP-DPCM)：
      - 将 10-bit 纵坐标 qy 划分为带宽 B=32 的 32 条水平带 (band = qy >> 5, qy_local = qy & 31)；
      - 按 (band, qx) 升序重排全部 2D 高斯（累加求和渲染下数学 100% 等价、零失真）；
      - 编码三路符号流：带号增量 dband（几乎全为 0）、带内横坐标增量 dx（极小非负整数）与带内纵坐标 qy_local (0~31)，
        每路经精确霍夫曼熵编码并验证 100% 无损还原。
    """
    H, W, _ = target.shape
    N = mu.shape[0]
    total_pixels = H * W

    levels_p = (1 << 10) - 1
    qx = torch.round((mu[:, 0].clamp(0, W - 1) / (W - 1)) * levels_p).long()
    qy = torch.round((mu[:, 1].clamp(0, H - 1) / (H - 1)) * levels_p).long()

    if use_sp_dpcm:
        band_shift = 5  # 带宽 32
        band = torch.div(qy, 32, rounding_mode="floor")
        qy_local = qy - band * 32
        sort_key = band * (levels_p + 1) + qx
        order = torch.argsort(sort_key)
        qx, qy, chol, col = qx[order], qy[order], chol[order], col[order]
        band_np = band[order].cpu().numpy()
        qy_loc_np = qy_local[order].cpu().numpy()
        qx_np = qx.cpu().numpy()

        dband = np.empty_like(band_np)
        dband[0] = band_np[0]
        dband[1:] = band_np[1:] - band_np[:-1]

        dx = np.empty_like(qx_np)
        dx[0] = qx_np[0]
        dx[1:] = np.where(dband[1:] == 0, qx_np[1:] - qx_np[:-1], qx_np[1:])

        # 验证 100% 无损位置解码一致性
        rec_band = np.cumsum(dband)
        rec_qy = rec_band * 32 + qy_loc_np
        rec_qx = np.empty_like(qx_np)
        rec_qx[0] = dx[0]
        for idx_i in range(1, N):
            rec_qx[idx_i] = rec_qx[idx_i - 1] + dx[idx_i] if dband[idx_i] == 0 else dx[idx_i]
        assert np.array_equal(rec_qx, qx_np) and np.array_equal(rec_qy, qy.cpu().numpy()), "SP-DPCM 无损校验失败"

        pos_bits_total = huffman_total_bits(dband) + huffman_total_bits(dx) + huffman_total_bits(qy_loc_np)
    else:
        pos_bits_total = min(N * 20, huffman_total_bits(qx.cpu().numpy()) + huffman_total_bits(qy.cpu().numpy()))

    mu_rec = torch.stack([qx.float() / levels_p * (W - 1), qy.float() / levels_p * (H - 1)], dim=1)

    # 协方差 6-bit
    lc = (1 << 6) - 1
    q_chol = torch.round(((chol.clamp(-2.0, 3.5) + 2.0) / 5.5) * lc).long()
    chol_rec = q_chol.float() / lc * 5.5 - 2.0
    chol_bits_total = sum(huffman_total_bits(q_chol[:, d].cpu().numpy()) for d in range(3)) + 32

    # 颜色 6-bit
    lk = (1 << 6) - 1
    q_col = torch.round(((col.clamp(-1.2, 1.2) + 1.2) / 2.4) * lk).long()
    col_rec = q_col.float() / lk * 2.4 - 1.2
    col_bits_total = sum(huffman_total_bits(q_col[:, d].cpu().numpy()) for d in range(3)) + 32

    header_bits = 64 + 48
    total_bits = header_bits + pos_bits_total + chol_bits_total + col_bits_total
    bpp = total_bits / float(total_pixels)

    pred_rec = render_2dgs(mu_rec, chol_rec, col_rec, bg, H, W, K=25).clamp(0.0, 1.0)
    psnr_val = calc_psnr_np(pred_rec.cpu().numpy(), target.cpu().numpy())
    ssim_val = float(calc_ssim_torch(pred_rec, target).item())

    _cuda_sync()
    td0 = time.perf_counter()
    for _ in range(30):
        _ = render_2dgs(mu_rec, chol_rec, col_rec, bg, H, W, K=25)
    _cuda_sync()
    decode_fps = 30.0 / (time.perf_counter() - td0)

    return {
        "recon": pred_rec.cpu().numpy(),
        "psnr": round(psnr_val, 4),
        "ssim": round(ssim_val, 5),
        "bpp": round(bpp, 5),
        "decode_fps": round(decode_fps, 1),
        "bits_breakdown": {
            "total_bits": int(total_bits),
            "header_bits": int(header_bits),
            "pos_bits": int(pos_bits_total),
            "chol_bits": int(chol_bits_total),
            "col_bits": int(col_bits_total),
        },
    }


# ==================== 8. 传统图像编码基线 (JPEG & JPEG2000) ====================
def evaluate_jpeg_curve(img_np: np.ndarray, qualities=(10, 20, 35, 50, 70, 85)):
    """评估标准 JPEG 在多个质量因子下的真实 BPP / PSNR / SSIM"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W, _ = img_np.shape
    u8 = (np.clip(img_np, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    pil_img = Image.fromarray(u8)
    tgt_t = torch.from_numpy(img_np.astype(np.float32)).to(device)
    pts = []
    for q in qualities:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=int(q), optimize=True)
        nbytes = buf.tell()
        bpp = nbytes * 8.0 / (H * W)
        buf.seek(0)
        rec = np.array(Image.open(buf), dtype=np.float32) / 255.0
        psnr = calc_psnr_np(rec, img_np)
        ssim = float(calc_ssim_torch(torch.from_numpy(rec).to(device), tgt_t).item())
        pts.append({"param": q, "bpp": round(bpp, 5), "psnr": round(psnr, 4), "ssim": round(ssim, 5), "recon": rec})
    return pts


def evaluate_jp2_curve(img_np: np.ndarray, ratios=(80, 50, 32, 20, 12, 8)):
    """评估标准 JPEG2000 (小波编码) 在多个压缩比下的真实 BPP / PSNR / SSIM"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W, _ = img_np.shape
    u8 = (np.clip(img_np, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    pil_img = Image.fromarray(u8)
    tgt_t = torch.from_numpy(img_np.astype(np.float32)).to(device)
    pts = []
    for r in ratios:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG2000", quality_mode="rates", quality_layers=[float(r)])
        nbytes = buf.tell()
        bpp = nbytes * 8.0 / (H * W)
        buf.seek(0)
        rec = np.array(Image.open(buf), dtype=np.float32) / 255.0
        psnr = calc_psnr_np(rec, img_np)
        ssim = float(calc_ssim_torch(torch.from_numpy(rec).to(device), tgt_t).item())
        pts.append({"param": r, "bpp": round(bpp, 5), "psnr": round(psnr, 4), "ssim": round(ssim, 5), "recon": rec})
    return pts
