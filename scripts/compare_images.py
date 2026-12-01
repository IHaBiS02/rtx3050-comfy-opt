#!/usr/bin/env python3
"""Compare two output images using PSNR, MAE, max abs diff, and SSIM-like structural correlation."""

import math
import sys
import numpy as np
from PIL import Image


def compare(path_a: str, path_b: str):
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        print(f"Shape mismatch: {a.shape} vs {b.shape}")
        return
    diff = np.abs(a - b)
    mse = float(np.mean((a - b) ** 2))
    mae = float(np.mean(diff))
    max_diff = float(np.max(diff))
    psnr = float("inf") if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)
    # Global Pearson correlation & simplified SSIM
    mu_a, mu_b = a.mean(), b.mean()
    var_a, var_b = a.var(), b.var()
    cov = float(np.mean((a - mu_a) * (b - mu_b)))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    print(f"{path_a} vs {path_b}:")
    print(f"  PSNR={psnr:.2f} dB | MAE={mae:.3f}/255 | MaxDiff={max_diff:.1f}/255 | GlobalSSIM={ssim:.6f}")


if __name__ == "__main__":
    compare(sys.argv[1], sys.argv[2])
