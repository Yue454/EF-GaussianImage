# EF-GaussianImage

**Edge- and Frequency-Aware 2D Gaussian Splatting for High-Efficiency Image Compression**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20Accelerated-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`EF-GaussianImage` is an improved 2D Gaussian Splatting (2DGS) image codec built upon [GaussianImage (ECCV 2024)](https://arxiv.org/abs/2403.08552). By jointly optimizing **edge-guided initialization**, **frequency-structure supervision**, **error-driven pruning with quantization-aware training**, and **permutation-invariant raster differential entropy coding**, it achieves **+1.74 dB BD-PSNR** and **-41.43% BD-Rate** over the reproduced GaussianImage baseline while preserving up to **989.6 FPS** GPU decoding speed.

<p align="center">
  <img src="assets/architecture.png" alt="EF-GaussianImage Architecture" width="96%">
</p>

---

## Key Improvements

| Module | Mechanism | Key Effect |
| :--- | :--- | :--- |
| **M1 · EGSI** | Sobel-gradient power-law sampling ($\alpha=0.72, \gamma=0.85$) + inverse-gradient initial scale assignment | Concentrates primitives along contours from step 0; boosts FP32 PSNR by **+1.12 dB** |
| **M2 · FSJL** | Spatial MSE + SSIM + radial high-frequency weighted 2D FFT magnitude loss | Reduces Chelsea 2D FFT log-spectrum error by **32.4%** (`0.5180 → 0.3501`) |
| **M3a · ED-QAT** | Error-driven pruning/respawning (7% at 28%/55% steps) + Straight-Through QAT (final 20% steps, 10-bit pos / 6-bit attr) | Cuts N=5000 quantization drop by **65.1%** (`5.68 dB → 1.98 dB`) |
| **M3b · SP-DPCM** | Exploits additive 2DGS permutation invariance for 2D raster sorting + first-order DPCM + Huffman coding | Losslessly shrinks coordinate bitrate by **49.3%** (`48.0k → 24.3k bits` at N=2000) |

---

## Benchmark Results

Evaluated on a 6-scene multi-texture 384×256 RGB benchmark (`data/testset/`) using an **NVIDIA RTX 4070 Laptop GPU** (2,000 optimization steps per image).

### 1. Multi-Rate Rate-Distortion & Speed

| Gaussians ($N$) | Method | BPP ↓ | FP32 PSNR | Decoded PSNR ↑ | Quant Drop ↓ | SSIM ↑ | Encode (s) | Decode (FPS) ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1000 | GaussianImage (Baseline) | 0.634 | 28.91 | 28.09 | -0.81 | 0.7794 | 8.4 | 912.9 |
| 1000 | **EF-GaussianImage (Ours)** | **0.439** | 28.77 | **28.18** | **-0.60** | 0.7648 | 13.0 | **989.6** |
| 2000 | GaussianImage (Baseline) | 1.109 | 32.36 | 29.93 | -2.43 | 0.8590 | 8.4 | 918.3 |
| 2000 | **EF-GaussianImage (Ours)** | **0.841** | 31.84 | **30.75** | **-1.09** | 0.8583 | 13.2 | **982.8** |
| 3500 | GaussianImage (Baseline) | 1.821 | 35.21 | 30.94 | -4.27 | 0.8952 | 9.7 | 465.2 |
| 3500 | **EF-GaussianImage (Ours)** | **1.418** | 33.94 | **32.31** | **-1.63** | **0.9006** | 13.2 | 458.5 |
| 5000 | GaussianImage (Baseline) | 2.526 | 37.26 | 31.58 | -5.68 | 0.9113 | 15.7 | 276.6 |
| 5000 | **EF-GaussianImage (Ours)** | **1.965** | 35.13 | **33.15** | **-1.98** | **0.9158** | 17.8 | 275.7 |

- **vs. GaussianImage (Baseline)**: **BD-PSNR = +1.74 dB**, **BD-Rate = -41.43%**
- **vs. JPEG2000 (OpenJPEG)**: BD-PSNR = -0.45 dB, BD-Rate = +6.17% (outperforms JPEG2000 in SSIM across 0.6–1.6 bpp)

<p align="center">
  <img src="assets/rd_curves.png" alt="Rate-Distortion Curves" width="96%">
</p>

### 2. Modular Ablation ($N = 2500$, 6-Scene Mean)

| Variant | BPP ↓ | FP32 PSNR | Decoded PSNR ↑ | Quant Drop ↓ | SSIM ↑ | Pos Bits ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V0` Baseline (GaussianImage) | 1.3466 | 33.44 | 30.41 | -3.04 | 0.8748 | 60.0k |
| `V1` + M1 (EGSI) | 1.3486 | 34.57 | 30.96 | -3.61 | 0.8794 | 60.0k |
| `V2` + M1 + M2 (FSJL) | 1.3485 | 34.24 | 30.94 | -3.30 | **0.8814** | 60.0k |
| `V3` + M1 + M2 + M3a (ED-QAT) | 1.2486 | 32.70 | 31.43 | -1.27 | 0.8793 | 50.0k |
| `V4` **Full EF-GaussianImage (+SP-DPCM)** | **1.0380** | 32.71 | **31.45** | **-1.26** | 0.8787 | **29.3k** |

<p align="center">
  <img src="assets/ablation_convergence.png" alt="Ablation and Convergence" width="96%">
</p>

### 3. Visual & Coordinate Entropy Comparison

<p align="center">
  <img src="assets/visual_comparison.png" alt="Visual Comparison" width="96%">
</p>

<p align="center">
  <img src="assets/spdcm_mechanism.png" alt="SP-DPCM Mechanism and Entropy Collapse" width="96%">
</p>

---

## Project Structure

```text
EF-GaussianImage/
├── src/
│   └── gaussian_codec.py        # Core 2DGS renderer, EGSI, FSJL, ED-QAT, SP-DPCM & Huffman codec
├── run_experiments.py           # Full multi-rate benchmark, ablation & figure generation pipeline
├── data/
│   └── testset/                 # 6 multi-texture 384x256 RGB benchmark images
├── assets/                      # Architecture, R-D curves, ablation & visual comparison figures
├── results/
│   └── all_results.json         # Verified quantitative benchmark metrics
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/Yue454/EF-GaussianImage.git
cd EF-GaussianImage
pip install -r requirements.txt
```

> **Note:** A CUDA-enabled PyTorch installation (e.g., `torch>=1.12+cu113` or `torch>=2.0`) is recommended for fast training and real-time GPU rasterization.

### 2. Encode & Decode a Single Image

```python
import numpy as np
from PIL import Image
from src.gaussian_codec import fit_and_compress_image

img = np.asarray(Image.open("data/testset/sk_chelsea.png").convert("RGB"), dtype=np.float32) / 255.0

res = fit_and_compress_image(
    img,
    num_gaussians=2000,
    steps=2000,
    use_egsi=True,
    use_fsjl=True,
    use_ed_qat=True,
    use_sp_dpcm=True,
)
print(f"BPP: {res['bpp']:.4f} | PSNR: {res['psnr']:.2f} dB | SSIM: {res['ssim']:.4f} | Decode: {res['decode_fps']:.1f} FPS")
```

### 3. Reproduce Full Benchmark & Ablations

```bash
python run_experiments.py
```

Outputs are saved to `results/all_results.json` and figures under `results/figures/`.

---

## References

- Zhang X, Ge X, Xu T, et al. *GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting*. ECCV 2024.
- Li T, Zhang X, Ge X, et al. *GaussianImage++: Boosted Image Representation and Compression with 2D Gaussian Splatting*. AAAI 2026.
- Zhang Y, Li B, Kuznetsov A, et al. *Image-GS: Content-Adaptive Image Representation via 2D Gaussians*. ACM SIGGRAPH 2025.

## License

This project is released under the [MIT License](LICENSE).
