"""Core image-processing functions: block-free, edge-preserving adaptive quantization.

All images are RGB uint8 arrays of shape (H, W, 3) unless stated otherwise.
The importance map is a continuous per-pixel field in [0, 1]; no blocks or tiles
are used anywhere in the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

PREVIEW_MAX_SIDE = 900
KMEANS_SAMPLE_PIXELS = 60_000  # fit KMeans on a pixel subsample, then label every pixel


@dataclass(frozen=True)
class Params:
    """User-facing settings."""
    n_colors: int = 16
    edge_preservation: float = 45.0   # percent
    detail_preservation: float = 35.0  # percent
    smoothing: int = 3                 # 0..10
    edge_threshold: int = 120          # Canny high threshold (50..250)
    n_init: int = 3
    max_iter: int = 30


def quality_to_kmeans(quality: str) -> Tuple[int, int]:
    """Map the quality selector to (n_init, max_iter)."""
    return (5, 50) if quality.lower().startswith("high") else (3, 30)


# --------------------------------------------------------------------------- I/O
def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes to an RGB uint8 array. Raises ValueError if unreadable."""
    if not data:
        raise ValueError("The uploaded file is empty.")
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The file could not be decoded as an image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_for_preview(rgb: np.ndarray, max_side: int = PREVIEW_MAX_SIDE) -> np.ndarray:
    """Downscale so the longest side is at most `max_side` (never upscales)."""
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return rgb
    s = max_side / longest
    return cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def resolution_scale(rgb: np.ndarray) -> float:
    """Scale factor so blur radii look the same at preview and full resolution."""
    return max(1.0, max(rgb.shape[:2]) / PREVIEW_MAX_SIDE)


# ------------------------------------------------------------- importance map
def _normalize(x: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]; all-zero input stays zero."""
    x = x.astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-8 else (x - lo) / (hi - lo)


def compute_edge_map(gray: np.ndarray, threshold: int, scale: float = 1.0) -> np.ndarray:
    """Canny edges, slightly widened and blurred into a smooth map in [0, 1]."""
    sigma = 1.0 * scale
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)                       # Step 2
    edges = cv2.Canny(blurred, threshold * 0.4, float(threshold))         # Step 3
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    edge_map = _normalize(edges.astype(np.float32) / 255.0)               # Step 4
    return _normalize(cv2.GaussianBlur(edge_map, (0, 0), 2.0 * scale))    # Step 7


def compute_detail_map(gray: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """|gray - blurred(gray)|: high where fine texture/detail exists."""
    g = gray.astype(np.float32)
    detail = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2.0 * scale))         # Step 5
    # Robust normalisation: a few extreme pixels must not flatten the whole map.
    detail = np.clip(detail / max(float(np.percentile(detail, 99)), 1e-6), 0, 1)  # Step 6
    return _normalize(cv2.GaussianBlur(detail, (0, 0), 1.5 * scale))      # Step 7


def compute_importance(rgb: np.ndarray, edge_preservation: float, detail_preservation: float,
                       edge_threshold: int, scale: float | None = None
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (importance, edge_map, detail_map), each float32 in [0, 1], shape (H, W)."""
    scale = resolution_scale(rgb) if scale is None else scale
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)                          # Step 1
    edge_map = compute_edge_map(gray, edge_threshold, scale)
    detail_map = compute_detail_map(gray, scale)
    importance = (edge_preservation / 100.0) * edge_map + (detail_preservation / 100.0) * detail_map  # Step 8
    return np.clip(_normalize(importance), 0, 1), edge_map, detail_map


# ---------------------------------------------------------------- quantization
def bilateral_smooth(rgb: np.ndarray, strength: int, scale: float = 1.0) -> np.ndarray:
    """Edge-preserving noise reduction (Step 9). strength 0 disables it."""
    if strength <= 0:
        return rgb
    sigma_color = 10.0 * strength
    sigma_space = 3.0 * strength * scale
    return cv2.bilateralFilter(rgb, d=7 if scale < 2 else 9, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def kmeans_quantize(rgb: np.ndarray, n_colors: int, n_init: int = 3, max_iter: int = 30,
                    seed: int = 0) -> np.ndarray:
    """Global KMeans palette quantization (Step 10).

    The palette is learned from a random pixel subsample (fast on big images) and
    then every pixel is assigned to its nearest palette colour.
    """
    h, w = rgb.shape[:2]
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    n_colors = int(max(2, min(n_colors, len(np.unique(rgb.reshape(-1, 3), axis=0)))))
    rng = np.random.default_rng(seed)
    if len(pixels) > KMEANS_SAMPLE_PIXELS:
        sample = pixels[rng.choice(len(pixels), KMEANS_SAMPLE_PIXELS, replace=False)]
    else:
        sample = pixels
    km = KMeans(n_clusters=n_colors, n_init=n_init, max_iter=max_iter, random_state=seed).fit(sample)
    labels = km.predict(pixels)
    palette = np.clip(np.rint(km.cluster_centers_), 0, 255).astype(np.uint8)
    return palette[labels].reshape(h, w, 3)


def blend_with_importance(quantized: np.ndarray, original: np.ndarray, importance: np.ndarray) -> np.ndarray:
    """output = quantized*(1-importance) + original*importance (Steps 11-12)."""
    imp = importance[..., None].astype(np.float32)
    out = quantized.astype(np.float32) * (1.0 - imp) + original.astype(np.float32) * imp
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def adaptive_quantize(rgb: np.ndarray, p: Params) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full pipeline. Returns (output, importance, edge_map, detail_map)."""
    scale = resolution_scale(rgb)
    importance, edge_map, detail_map = compute_importance(
        rgb, p.edge_preservation, p.detail_preservation, p.edge_threshold, scale)
    smoothed = bilateral_smooth(rgb, p.smoothing, scale)
    quantized = kmeans_quantize(smoothed, p.n_colors, p.n_init, p.max_iter)
    return blend_with_importance(quantized, rgb, importance), importance, edge_map, detail_map


def importance_to_heatmap(importance: np.ndarray) -> np.ndarray:
    """Colourise an importance map (RGB uint8) for display."""
    heat = cv2.applyColorMap((importance * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
