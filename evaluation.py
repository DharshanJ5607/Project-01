"""Quality and compression metrics."""
from __future__ import annotations

import io
from typing import Dict

import numpy as np
from PIL import Image
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity


def count_unique_colors(rgb: np.ndarray) -> int:
    """Number of distinct RGB colours in the image."""
    flat = rgb.reshape(-1, 3).astype(np.uint32)
    packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    return int(np.unique(packed).size)


def compute_metrics(original: np.ndarray, output: np.ndarray, elapsed: float) -> Dict[str, float]:
    """MSE, PSNR (dB), SSIM, unique colours of the output, and processing time."""
    mse = float(mean_squared_error(original, output))
    psnr = float(peak_signal_noise_ratio(original, output, data_range=255))
    h, w = original.shape[:2]
    win = min(7, h, w)
    win -= 1 - win % 2  # SSIM window must be odd
    ssim = float(structural_similarity(original, output, channel_axis=2, data_range=255, win_size=max(win, 3)))
    return {"mse": mse, "psnr": psnr, "ssim": ssim,
            "unique_colors": count_unique_colors(output), "time_s": float(elapsed)}


def to_png_bytes(rgb: np.ndarray) -> bytes:
    """Encode with Pillow using optimize=True."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def compression_report(original: np.ndarray, output: np.ndarray) -> Dict[str, float]:
    """Measured PNG sizes (bytes), % reduction (negative = file got bigger), colour counts."""
    o, q = len(to_png_bytes(original)), len(to_png_bytes(output))
    return {"original_bytes": o, "quantized_bytes": q,
            "reduction_pct": (o - q) / o * 100.0 if o else 0.0,
            "colors_before": count_unique_colors(original),
            "colors_after": count_unique_colors(output)}
