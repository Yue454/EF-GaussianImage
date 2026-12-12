#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark runner for EF-GaussianImage vs GaussianImage (ECCV 2024), JPEG, and JPEG2000.

Runs:
  1. Multi-rate R-D evaluation (N in {1000, 2000, 3500, 5000}, 2000 steps)
  2. Modular ablation study (V0..V4 at N=2500 across 6 benchmark scenes)
  3. Bitstream breakdown, visual comparison & 2D FFT spectral error analysis
"""

import os
import sys
import json
import time
import math
import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src import gaussian_codec as gc

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TEST_IMAGES = [
    ("course_kimono_portrait.png", "Kimono-人像"),
    ("course_kimono_house.png", "Kimono-古建"),
    ("course_basketball.png", "Basketball-运动"),
    ("sk_astronaut.png", "Astronaut-高对比"),
    ("sk_coffee.png", "Coffee-静物"),
    ("sk_chelsea.png", "Chelsea-细毛发"),
]


def run_all_experiments():
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(repo_dir, "data", "testset")
    results_dir = os.path.join(repo_dir, "results")
    exp_dir = os.path.join(results_dir, "figures")
    os.makedirs(exp_dir, exist_ok=True)

    # 加载全部 6 张测试图像
    images = {}
    for fname, label in TEST_IMAGES:
        arr = np.array(Image.open(os.path.join(data_dir, fname)).convert("RGB"), dtype=np.float32) / 255.0
        images[fname] = (arr, label)
    print(f"已加载 {len(images)} 张测试图像，统一分辨率 {arr.shape[1]}×{arr.shape[0]}")

    # 图1：测试集总览
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.4), dpi=220)
    for ax, (fname, label) in zip(axes.flat, TEST_IMAGES):
        ax.imshow(images[fname][0])
        ax.set_title(f"{label} ({fname.split('.')[0]})", fontsize=10.5, fontweight="bold")
        ax.axis("off")
    plt.suptitle("多场景标准 RGB 图像测试集总览 (统一分辨率 384×256)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(exp_dir, "fig1_testset_overview.png"), dpi=220)
    plt.close(fig)

    # ==================== 实验一：多码率 R-D 综合对比 ====================
    print("\n[实验一] 正在运行 JPEG / JPEG2000 / GaussianImage (复现) / EF-GaussianImage (改进) 多码率对比...")
    N_list = [1000, 2000, 3500, 5000]
    STEPS = 2000

    jpeg_all = {q: [] for q in (10, 20, 35, 50, 70, 85)}
    jp2_all = {r: [] for r in (80, 50, 32, 20, 12, 8)}
    base_rd = {n: [] for n in N_list}
    ours_rd = {n: [] for n in N_list}
    per_image_n2000 = {}  # 保存每张图在 N=2000 的详细对比与重建图像用于可视化

    for fname, label in TEST_IMAGES:
        img_np = images[fname][0]
        print(f"  -> 图像 {label} ({fname})...")
        j_pts = gc.evaluate_jpeg_curve(img_np)
        for p in j_pts:
            jpeg_all[p["param"]].append({"img": fname, "bpp": p["bpp"], "psnr": p["psnr"], "ssim": p["ssim"]})
        jp_pts = gc.evaluate_jp2_curve(img_np)
        for p in jp_pts:
            jp2_all[p["param"]].append({"img": fname, "bpp": p["bpp"], "psnr": p["psnr"], "ssim": p["ssim"]})

        for n in N_list:
            rec_curve = (fname == "course_kimono_portrait.png" and n == 2000)
            rb = gc.fit_and_compress_image(
                img_np, num_gaussians=n, steps=STEPS,
                use_egsi=False, use_fsjl=False, use_ed_qat=False, use_sp_dpcm=False,
                seed=42, record_curve=rec_curve
            )
            ro = gc.fit_and_compress_image(
                img_np, num_gaussians=n, steps=STEPS,
                use_egsi=True, use_fsjl=True, use_ed_qat=True, use_sp_dpcm=True,
                seed=42, record_curve=rec_curve
            )
            base_rd[n].append({k: v for k, v in rb.items() if k != "recon"})
            ours_rd[n].append({k: v for k, v in ro.items() if k != "recon"})
            print(f"     N={n:4d} | Base: {rb['bpp']:.3f} bpp, {rb['psnr']:.2f} dB, SSIM={rb['ssim']:.4f} | "
                  f"Ours: {ro['bpp']:.3f} bpp, {ro['psnr']:.2f} dB, SSIM={ro['ssim']:.4f} | "
                  f"ΔPSNR={ro['psnr']-rb['psnr']:+.2f}, ΔBPP={ro['bpp']-rb['bpp']:+.3f}")

            if n == 2000:
                # 选与 Ours 码率最接近的 JPEG 质量用于公平视觉对比
                best_j = min(j_pts, key=lambda x: abs(x["bpp"] - ro["bpp"]))
                per_image_n2000[fname] = {
                    "label": label, "orig": img_np,
                    "jpeg": best_j, "base_recon": rb["recon"], "ours_recon": ro["recon"],
                    "base_meta": {k: v for k, v in rb.items() if k not in ("recon", "curve")},
                    "ours_meta": {k: v for k, v in ro.items() if k not in ("recon", "curve")},
                    "base_curve": rb["curve"], "ours_curve": ro["curve"],
                }

    # ==================== 实验二：严格模块化消融实验 (6张图平均, N=2500) ====================
    print("\n[实验二] 正在运行 5 组模块化消融实验 (全部 6 张图像平均, N=2500)...")
    ablation_configs = [
        ("V0_Baseline", "GaussianImage 复现基线", False, False, False, False),
        ("V1_EGSI",     "+ M1 边缘显著初始化",     True,  False, False, False),
        ("V2_FSJL",     "+ M1 + M2 频域结构损失",  True,  True,  False, False),
        ("V3_EDQAT",    "+ M1 + M2 + M3a 重分配与QAT", True, True, True, False),
        ("V4_Full",     "完整 EF-GaussianImage (+M3b SP-DPCM)", True, True, True, True),
    ]
    ablation_results = {cfg[0]: {"name": cfg[1], "items": []} for cfg in ablation_configs}
    for fname, label in TEST_IMAGES:
        img_np = images[fname][0]
        for key, name, m1, m2, m3a, m3b in ablation_configs:
            r = gc.fit_and_compress_image(
                img_np, num_gaussians=2500, steps=STEPS,
                use_egsi=m1, use_fsjl=m2, use_ed_qat=m3a, use_sp_dpcm=m3b, seed=42
            )
            ablation_results[key]["items"].append({k: v for k, v in r.items() if k not in ("recon", "curve")})
        print(f"  消融完成: {label}")

    # ==================== 汇总统计与 BD-PSNR / BD-Rate ====================
    def agg(lst):
        return {
            "bpp": round(float(np.mean([x["bpp"] for x in lst])), 4),
            "psnr": round(float(np.mean([x["psnr"] for x in lst])), 4),
            "ssim": round(float(np.mean([x["ssim"] for x in lst])), 5),
            "fp32_psnr": round(float(np.mean([x["fp32_psnr"] for x in lst])), 4) if "fp32_psnr" in lst[0] else None,
            "quant_drop": round(float(np.mean([x["quant_drop_db"] for x in lst])), 4) if "quant_drop_db" in lst[0] else None,
            "encode_sec": round(float(np.mean([x["encode_sec"] for x in lst])), 2) if "encode_sec" in lst[0] else None,
            "decode_fps": round(float(np.mean([x["decode_fps"] for x in lst])), 1) if "decode_fps" in lst[0] else None,
            "pos_bits": round(float(np.mean([x["bits_breakdown"]["pos_bits"] for x in lst])), 1) if "bits_breakdown" in lst[0] else None,
            "chol_bits": round(float(np.mean([x["bits_breakdown"]["chol_bits"] for x in lst])), 1) if "bits_breakdown" in lst[0] else None,
            "col_bits": round(float(np.mean([x["bits_breakdown"]["col_bits"] for x in lst])), 1) if "bits_breakdown" in lst[0] else None,
        }

    avg_jpeg = [agg(jpeg_all[q]) for q in (10, 20, 35, 50, 70, 85)]
    avg_jp2  = [agg(jp2_all[r])  for r in (80, 50, 32, 20, 12, 8)]
    avg_base = {str(n): agg(base_rd[n]) for n in N_list}
    avg_ours = {str(n): agg(ours_rd[n]) for n in N_list}
    avg_ablation = {k: {"name": v["name"], **agg(v["items"])} for k, v in ablation_results.items()}

    R_b = [avg_base[str(n)]["bpp"] for n in N_list]
    P_b = [avg_base[str(n)]["psnr"] for n in N_list]
    S_b = [avg_base[str(n)]["ssim"] for n in N_list]
    R_o = [avg_ours[str(n)]["bpp"] for n in N_list]
    P_o = [avg_ours[str(n)]["psnr"] for n in N_list]
    S_o = [avg_ours[str(n)]["ssim"] for n in N_list]

    bd_psnr_vs_base, bd_rate_vs_base = gc.calc_bd_metrics(R_b, P_b, R_o, P_o)
    bd_psnr_vs_jp2, bd_rate_vs_jp2 = gc.calc_bd_metrics(
        [x["bpp"] for x in avg_jp2], [x["psnr"] for x in avg_jp2], R_o, P_o
    )

    # ==================== 绘制全部高质量学术图表 ====================
    print("\n[可视化] 正在绘制全部学术图表...")

    # 图2：R-D 曲线对比（PSNR & SSIM）
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=240)
    axes[0].plot([x["bpp"] for x in avg_jpeg], [x["psnr"] for x in avg_jpeg], "--^", color="#7F8C8D", lw=1.6, ms=6, label="JPEG (传统 DCT 编码)")
    axes[0].plot([x["bpp"] for x in avg_jp2],  [x["psnr"] for x in avg_jp2],  "--s", color="#27AE60", lw=1.6, ms=6, label="JPEG2000 (小波变换编码)")
    axes[0].plot(R_b, P_b, "-o", color="#2980B9", lw=2.0, ms=7, label="GaussianImage (ECCV 2024 复现基线)")
    axes[0].plot(R_o, P_o, "-D", color="#E74C3C", lw=2.3, ms=7.5, label="EF-GaussianImage (本文改进方法)")
    axes[0].set_title("(a) 率失真曲线对比：BPP vs PSNR", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("码率 (Bits Per Pixel, BPP)", fontsize=10.5)
    axes[0].set_ylabel("平均峰值信噪比 PSNR (dB)", fontsize=10.5)
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=9.2)
    axes[0].text(0.03, 0.94,
                 f"相对 GaussianImage 基线：\nBD-PSNR = {bd_psnr_vs_base:+.2f} dB\nBD-Rate = {bd_rate_vs_base:+.2f}%",
                 transform=axes[0].transAxes, va="top", fontsize=9.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.38", fc="#FDEDEC", ec="#E74C3C"))

    axes[1].plot([x["bpp"] for x in avg_jpeg], [x["ssim"] for x in avg_jpeg], "--^", color="#7F8C8D", lw=1.6, ms=6, label="JPEG")
    axes[1].plot([x["bpp"] for x in avg_jp2],  [x["ssim"] for x in avg_jp2],  "--s", color="#27AE60", lw=1.6, ms=6, label="JPEG2000")
    axes[1].plot(R_b, S_b, "-o", color="#2980B9", lw=2.0, ms=7, label="GaussianImage (复现基线)")
    axes[1].plot(R_o, S_o, "-D", color="#E74C3C", lw=2.3, ms=7.5, label="EF-GaussianImage (本文改进)")
    axes[1].set_title("(b) 感知结构质量曲线对比：BPP vs SSIM", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("码率 (Bits Per Pixel, BPP)", fontsize=10.5)
    axes[1].set_ylabel("平均结构相似性 SSIM", fontsize=10.5)
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=9.2)

    plt.suptitle("6 场景标准测试集多码率率失真性能综合对比 (N = 1000 ~ 5000)", fontsize=13.2, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(exp_dir, "fig2_rd_curves.png"), dpi=240)
    plt.close(fig)

    # 图3：消融实验 + 训练收敛曲线
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=240)
    ab_keys = ["V0_Baseline", "V1_EGSI", "V2_FSJL", "V3_EDQAT", "V4_Full"]
    ab_labels = ["V0\n基线", "V1\n+边缘初始化", "V2\n+频域损失", "V3\n+重分配QAT", "V4\n+SP-DPCM\n(完整)"]
    ab_psnrs = [avg_ablation[k]["psnr"] for k in ab_keys]
    ab_bpps = [avg_ablation[k]["bpp"] for k in ab_keys]

    x_a = np.arange(len(ab_keys))
    ax_l = axes[0]
    ax_r = ax_l.twinx()
    bars = ax_l.bar(x_a - 0.16, ab_psnrs, width=0.34, color="#3498DB", edgecolor="#1B4F72", label="解码 PSNR (dB)")
    line = ax_r.plot(x_a + 0.16, ab_bpps, "-D", color="#E74C3C", lw=2.2, ms=7, label="真实码率 BPP")
    ax_l.set_xticks(x_a); ax_l.set_xticklabels(ab_labels, fontsize=8.8)
    ax_l.set_ylim(min(ab_psnrs) - 1.0, max(ab_psnrs) + 1.2)
    ax_r.set_ylim(min(ab_bpps) - 0.25, max(ab_bpps) + 0.25)
    ax_l.set_ylabel("解码平均 PSNR (dB)", color="#1F618D", fontsize=10)
    ax_r.set_ylabel("平均真实码率 (BPP)", color="#C0392B", fontsize=10)
    ax_l.set_title("(a) 模块化消融实验结果 (N=2500, 6 图均值)", fontsize=11.5, fontweight="bold")
    for b, v in zip(bars, ab_psnrs):
        ax_l.text(b.get_x() + b.get_width()/2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1B4F72")
    for xi, v in zip(x_a + 0.16, ab_bpps):
        ax_r.text(xi, v + 0.035, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#922B21")
    ax_l.grid(True, axis="y", ls="--", alpha=0.3)
    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax_l.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.8)

    # 收敛曲线
    c_base = per_image_n2000["course_kimono_portrait.png"]["base_curve"]
    c_ours = per_image_n2000["course_kimono_portrait.png"]["ours_curve"]
    axes[1].plot([c["step"] for c in c_base], [c["psnr"] for c in c_base], "--o", ms=4, color="#2980B9", lw=1.8, label="GaussianImage 基线 (均匀随机初始化)")
    axes[1].plot([c["step"] for c in c_ours], [c["psnr"] for c in c_ours], "-D", ms=4, color="#E74C3C", lw=2.0, label="EF-GaussianImage (边缘初始化 + 重分配 + QAT)")
    axes[1].axvline(int(STEPS * 0.28), color="#7F8C8D", ls=":", lw=1.2)
    axes[1].axvline(int(STEPS * 0.55), color="#7F8C8D", ls=":", lw=1.2)
    axes[1].axvline(int(STEPS * 0.80), color="#8E44AD", ls="-.", lw=1.2, label="STE 量化感知微调启动 (80% 步)")
    axes[1].set_title("(b) 训练迭代收敛速度对比 (Kimono-人像, N=2000)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("优化迭代步数 (Iteration Step)", fontsize=10)
    axes[1].set_ylabel("拟合重建 PSNR (dB)", fontsize=10)
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.6)

    plt.tight_layout()
    fig.savefig(os.path.join(exp_dir, "fig3_ablation_and_convergence.png"), dpi=240)
    plt.close(fig)

    # 图4：码流比特构成堆叠柱状图（直观剖析位置码率压降）
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=240)
    x_pos = np.arange(len(N_list))
    w = 0.34
    b_pos = [avg_base[str(n)]["pos_bits"] / 1000.0 for n in N_list]
    b_chl = [avg_base[str(n)]["chol_bits"] / 1000.0 for n in N_list]
    b_col = [avg_base[str(n)]["col_bits"] / 1000.0 for n in N_list]

    o_pos = [avg_ours[str(n)]["pos_bits"] / 1000.0 for n in N_list]
    o_chl = [avg_ours[str(n)]["chol_bits"] / 1000.0 for n in N_list]
    o_col = [avg_ours[str(n)]["col_bits"] / 1000.0 for n in N_list]

    ax.bar(x_pos - w/2 - 0.02, b_pos, w, color="#2E86C1", label="基线 - 位置坐标 μ")
    ax.bar(x_pos - w/2 - 0.02, b_chl, w, bottom=b_pos, color="#5DADE2", label="基线 - 协方差 L (RVQ)")
    ax.bar(x_pos - w/2 - 0.02, b_col, w, bottom=np.array(b_pos)+np.array(b_chl), color="#AED6F1", label="基线 - 颜色 c' (RVQ)")

    ax.bar(x_pos + w/2 + 0.02, o_pos, w, color="#C0392B", label="本文 - 位置 μ (SP-DPCM)")
    ax.bar(x_pos + w/2 + 0.02, o_chl, w, bottom=o_pos, color="#E67E22", label="本文 - 协方差 L (6-bit QAT)")
    ax.bar(x_pos + w/2 + 0.02, o_col, w, bottom=np.array(o_pos)+np.array(o_chl), color="#F9E79F", edgecolor="#B7950B", lw=0.6, label="本文 - 颜色 c' (6-bit QAT)")

    for i in range(len(N_list)):
        tb = b_pos[i] + b_chl[i] + b_col[i]
        to = o_pos[i] + o_chl[i] + o_col[i]
        save_pct = (1.0 - to / tb) * 100.0
        ax.text(x_pos[i] - w/2 - 0.02, tb + 3, f"{tb:.1f}kb", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1B4F72")
        ax.text(x_pos[i] + w/2 + 0.02, to + 3, f"{to:.1f}kb\n(-{save_pct:.1f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#922B21")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"N = {n}" for n in N_list], fontsize=10.5)
    ax.set_ylabel("单图平均压缩码流大小 (kbits)", fontsize=10.5)
    ax.set_title("不同高斯点数下码流比特构成剖析：GaussianImage 基线 vs EF-GaussianImage", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(np.array(b_pos)+np.array(b_chl)+np.array(b_col)) * 1.24)
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(ncol=2, loc="upper left", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(os.path.join(exp_dir, "fig4_bitstream_breakdown.png"), dpi=240)
    plt.close(fig)

    # 图5：视觉重建与高倍率局部放大对比图（选 3 张风格迥异的图）
    vis_list = [
        ("course_kimono_portrait.png", (40, 120, 96, 128)),
        ("course_kimono_house.png",    (50, 120, 96, 128)),
        ("sk_chelsea.png",             (55, 130, 96, 128)),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(15.0, 9.6), dpi=220)
    for row, (fname, (y0, x0, ch, cw)) in enumerate(vis_list):
        d = per_image_n2000[fname]
        items = [
            (d["orig"], f"{d['label']}：原图 (GT)"),
            (d["jpeg"]["recon"], f"JPEG\n{d['jpeg']['bpp']:.3f} bpp | {d['jpeg']['psnr']:.2f} dB"),
            (d["base_recon"], f"GaussianImage 基线\n{d['base_meta']['bpp']:.3f} bpp | {d['base_meta']['psnr']:.2f} dB"),
            (d["ours_recon"], f"EF-GaussianImage (本文)\n{d['ours_meta']['bpp']:.3f} bpp | {d['ours_meta']['psnr']:.2f} dB"),
        ]
        for col_i, (im, title) in enumerate(items):
            # 上下拼接：主图 + 底部右下角插入局部放大块（直接放画中画更学术！）
            vis_im = (np.clip(im, 0, 1) * 255).astype(np.uint8).copy()
            crop = vis_im[y0:y0+ch, x0:x0+cw]
            # 在主图画出红框
            cv2.rectangle(vis_im, (x0, y0), (x0+cw, y0+ch), (255, 50, 50), 2)
            # 在右下角贴 1.25x 放大特写
            zh, zw = 112, 150
            zoom = cv2.resize(crop, (zw, zh), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(zoom, (0, 0), (zw-1, zh-1), (255, 220, 0), 3)
            vis_im[-zh:, -zw:] = zoom
            axes[row, col_i].imshow(vis_im)
            axes[row, col_i].set_title(title, fontsize=9.8, fontweight="bold")
            axes[row, col_i].axis("off")

    plt.suptitle("多场景图像重建视觉质量与局部高频细节放大对比 (N=2000 邻近码率)", fontsize=13.2, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(exp_dir, "fig5_visual_comparison.png"), dpi=220)
    plt.close(fig)

    # 图6：2D FFT 对数幅度谱误差对比（验证频域高频保真度）
    d_spec = per_image_n2000["sk_chelsea.png"]
    def log_fft_mag(rgb):
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        f = np.fft.fftshift(np.fft.fft2(gray))
        return np.log1p(np.abs(f))

    m_gt = log_fft_mag(d_spec["orig"])
    m_base = log_fft_mag(d_spec["base_recon"])
    m_ours = log_fft_mag(d_spec["ours_recon"])
    err_base = np.abs(m_gt - m_base)
    err_ours = np.abs(m_gt - m_ours)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), dpi=220)
    axes[0].imshow(m_gt, cmap="viridis")
    axes[0].set_title("(a) Chelsea 原图 2D 对数幅度谱", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    vmax = max(np.percentile(err_base, 99), np.percentile(err_ours, 99))
    im1 = axes[1].imshow(err_base, cmap="magma", vmin=0, vmax=vmax)
    axes[1].set_title(f"(b) GaussianImage 基线频谱误差\n(全局均差={err_base.mean():.4f})", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    im2 = axes[2].imshow(err_ours, cmap="magma", vmin=0, vmax=vmax)
    axes[2].set_title(f"(c) EF-GaussianImage (本文) 频谱误差\n(全局均差={err_ours.mean():.4f})", fontsize=11, fontweight="bold")
    axes[2].axis("off")
    cbar = fig.colorbar(im2, ax=axes[1:], fraction=0.025, pad=0.02)
    cbar.set_label("对数幅度谱绝对误差", fontsize=9.5)

    plt.suptitle("2D 傅里叶频谱重建保真度对比 (Chelsea 高频毛发场景, N=2000)", fontsize=12.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 0.95, 0.93])
    fig.savefig(os.path.join(exp_dir, "fig6_frequency_spectrum.png"), dpi=220)
    plt.close(fig)

    # 保存全部原始数据 JSON
    final_data = {
        "testset": [{"file": f, "label": l, "resolution": "384x256"} for f, l in TEST_IMAGES],
        "steps": STEPS,
        "N_list": N_list,
        "avg_jpeg": avg_jpeg,
        "avg_jp2": avg_jp2,
        "avg_baseline_rd": avg_base,
        "avg_ours_rd": avg_ours,
        "bd_metrics": {
            "ours_vs_baseline_bd_psnr_db": round(bd_psnr_vs_base, 4),
            "ours_vs_baseline_bd_rate_pct": round(bd_rate_vs_base, 2),
            "ours_vs_jp2_bd_psnr_db": round(bd_psnr_vs_jp2, 4),
            "ours_vs_jp2_bd_rate_pct": round(bd_rate_vs_jp2, 2),
        },
        "ablation_n2500": avg_ablation,
        "per_image_n2000": {
            fn: {"label": v["label"], "base": v["base_meta"], "ours": v["ours_meta"],
                 "jpeg": {"bpp": v["jpeg"]["bpp"], "psnr": v["jpeg"]["psnr"], "ssim": v["jpeg"]["ssim"]}}
            for fn, v in per_image_n2000.items()
        },
        "spectrum_error_chelsea": {
            "baseline_mean_log_err": round(float(err_base.mean()), 5),
            "ours_mean_log_err": round(float(err_ours.mean()), 5),
        },
    }
    with open(os.path.join(results_dir, "all_results.json"), "w", encoding="utf-8") as f:
        json.dump(final_data, f, ensure_ascii=False, indent=2)

    print("\n================= 全部实验完成！核心摘要 =================")
    print("BD-Metrics (EF-GaussianImage vs GaussianImage 基线):", final_data["bd_metrics"])
    print("各码率点均值 (Baseline):", json.dumps(avg_base, ensure_ascii=False))
    print("各码率点均值 (EF-Ours) :", json.dumps(avg_ours, ensure_ascii=False))
    print("消融实验 (N=2500):", json.dumps(avg_ablation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_all_experiments()
