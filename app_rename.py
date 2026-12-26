"""Streamlit UI for Interactive Edge-Preserving Adaptive Image Quantization.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import streamlit as st

import evaluation as ev
import quantization as q

st.set_page_config(page_title="Edge-Preserving Adaptive Quantization", page_icon="🎨", layout="wide")

DEFAULTS = {"n_colors": 16, "edge_pres": 45, "detail_pres": 35, "smoothing": 3,
            "edge_thresh": 120, "quality": "Fast preview", "show_map": False, "compare": False}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def reset_settings() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.pop("full", None)


# ------------------------------------------------------------ cached heavy steps
@st.cache_data(show_spinner=False, max_entries=4)
def cached_decode(data: bytes) -> np.ndarray:
    return q.decode_image(data)


@st.cache_data(show_spinner=False, max_entries=4)
def cached_preview(rgb: np.ndarray) -> np.ndarray:
    return q.resize_for_preview(rgb)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_importance(rgb, edge_pres, detail_pres, edge_thresh):
    return q.compute_importance(rgb, edge_pres, detail_pres, edge_thresh)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_quantized(rgb, smoothing, n_colors, n_init, max_iter):
    return q.kmeans_quantize(q.bilateral_smooth(rgb, smoothing, q.resolution_scale(rgb)),
                             n_colors, n_init, max_iter)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_baseline(rgb, n_colors, n_init, max_iter):
    return q.kmeans_quantize(rgb, n_colors, n_init, max_iter)


# ----------------------------------------------------------------------- header
st.title("Interactive Edge-Preserving Adaptive Image Quantization")
st.write("Upload an image and reduce its colours with KMeans while a smooth, pixel-wise "
         "edge/detail importance map keeps important structure sharp. No blocks or tiles "
         "are used: flat regions get simplified, edges and fine detail are retained.")

# ---------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Controls")
    st.slider("Number of colors", 4, 64, key="n_colors")
    st.slider("Edge preservation (%)", 0, 100, key="edge_pres")
    st.slider("Detail preservation (%)", 0, 100, key="detail_pres")
    st.slider("Smoothing strength", 0, 10, key="smoothing")
    st.slider("Edge sensitivity threshold", 50, 250, key="edge_thresh",
              help="Canny high threshold. Lower = more edges detected.")
    st.radio("Processing quality", ["Fast preview", "High quality"], key="quality", horizontal=True)
    st.toggle("Show edge/importance map", key="show_map")
    st.toggle("Compare with traditional fixed-color quantization", key="compare")
    st.button("Reset settings", on_click=reset_settings, use_container_width=True)

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
if uploaded is None:
    st.info("Upload a JPG, PNG or WEBP image to get started.")
    st.stop()

# ------------------------------------------------------------------- load image
try:
    data = uploaded.getvalue()
    original_full = cached_decode(data)
except Exception as exc:  # unreadable / corrupt file
    st.error(f"Sorry, this image could not be read: {exc}")
    st.stop()

preview = cached_preview(original_full)
n_init, max_iter = q.quality_to_kmeans(st.session_state.quality)
ss = st.session_state

# --------------------------------------------------------------- process preview
try:
    with st.spinner("Processing image…"):
        t0 = time.perf_counter()
        importance, edge_map, detail_map = cached_importance(
            preview, ss.edge_pres, ss.detail_pres, ss.edge_thresh)
        quantized = cached_quantized(preview, ss.smoothing, ss.n_colors, n_init, max_iter)
        output = q.blend_with_importance(quantized, preview, importance)
        elapsed = time.perf_counter() - t0
        baseline = cached_baseline(preview, ss.n_colors, n_init, max_iter) if ss.compare else None
        metrics = ev.compute_metrics(preview, output, elapsed)
except Exception as exc:
    st.error(f"Processing failed: {exc}")
    st.stop()

# ------------------------------------------------------------------------ images
panels = [("Original", preview), ("Adaptive quantized", output)]
if baseline is not None:
    panels.append(("Traditional KMeans (global)", baseline))
if ss.show_map:
    panels.append(("Importance map", q.importance_to_heatmap(importance)))
for col, (title, img) in zip(st.columns(len(panels)), panels):
    with col:
        st.subheader(title)
        st.image(img, use_container_width=True)

# ---------------------------------------------------------------------- metrics
st.subheader("Quality metrics (preview vs. original)")
c = st.columns(5)
c[0].metric("MSE", f"{metrics['mse']:.2f}")
c[1].metric("PSNR", f"{metrics['psnr']:.2f} dB")
c[2].metric("SSIM", f"{metrics['ssim']:.4f}")
c[3].metric("Unique colors", f"{metrics['unique_colors']:,}")
c[4].metric("Processing time", f"{metrics['time_s']:.2f} s")
if baseline is not None:
    bm = ev.compute_metrics(preview, baseline, 0.0)
    st.caption(f"Traditional baseline → MSE {bm['mse']:.2f}, PSNR {bm['psnr']:.2f} dB, "
               f"SSIM {bm['ssim']:.4f}, {bm['unique_colors']} colors.")
st.caption("Because edge/detail pixels keep their original colours, the adaptive output "
           "contains more unique colours than the palette size but scores better on fidelity.")

# ------------------------------------------------------------------ compression
st.subheader("Compression Information")
rep = ev.compression_report(preview, output)
c = st.columns(4)
c[0].metric("Original PNG size", f"{rep['original_bytes'] / 1024:.1f} KB")
c[1].metric("Quantized PNG size", f"{rep['quantized_bytes'] / 1024:.1f} KB")
c[2].metric("Size reduction", f"{rep['reduction_pct']:.1f} %")
c[3].metric("Colors before → after", f"{rep['colors_before']:,} → {rep['colors_after']:,}")
st.caption("Reducing colors does not always guarantee a smaller PNG: sizes above are measured "
           "(Pillow, optimize=True) on the preview image, and a negative reduction means the file grew.")

# --------------------------------------------------------------------- download
st.subheader("Download")
sig = hashlib.md5(repr((uploaded.name, len(data), ss.n_colors, ss.edge_pres, ss.detail_pres,
                        ss.smoothing, ss.edge_thresh)).encode()).hexdigest()
if st.button("Generate full-resolution PNG (high quality)"):
    try:
        with st.spinner("Processing full-resolution image…"):
            t0 = time.perf_counter()
            params = q.Params(ss.n_colors, ss.edge_pres, ss.detail_pres, ss.smoothing,
                              ss.edge_thresh, n_init=5, max_iter=50)
            full_out, *_ = q.adaptive_quantize(original_full, params)
            full_rep = ev.compression_report(original_full, full_out)
            st.session_state["full"] = {"sig": sig, "png": ev.to_png_bytes(full_out), "rep": full_rep,
                                        "time": time.perf_counter() - t0, "shape": full_out.shape}
    except Exception as exc:
        st.error(f"Full-resolution processing failed: {exc}")

full = st.session_state.get("full")
if full and full["sig"] == sig:
    h, w = full["shape"][:2]
    r = full["rep"]
    st.success(f"Ready: {w}×{h}px in {full['time']:.1f}s. PNG {r['original_bytes']/1024:.0f} KB → "
               f"{r['quantized_bytes']/1024:.0f} KB ({r['reduction_pct']:.1f}% reduction).")
    st.download_button("⬇️ Download processed image (PNG)", full["png"],
                       file_name="adaptive_quantized.png", mime="image/png")
else:
    st.caption("Settings changed or no full-resolution render yet: click the button above to render and download.")
