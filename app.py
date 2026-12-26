"""Modern Streamlit UI for Interactive Edge-Preserving Adaptive Image Quantization.

Run with: python -m streamlit run app.py
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import streamlit as st

import evaluation as ev
import quantization as q

st.set_page_config(
    page_title="Adaptive Quantization Studio",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULTS = {
    "n_colors": 16,
    "edge_pres": 45,
    "detail_pres": 35,
    "smoothing": 3,
    "edge_thresh": 120,
    "quality": "Fast preview",
    "show_map": False,
    "compare": False,
}
for _key, _value in DEFAULTS.items():
    st.session_state.setdefault(_key, _value)


def reset_settings() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    st.session_state.pop("full", None)


# ------------------------------ visual system
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root { --ink:#edf1ff; --muted:#9ba8c7; --line:rgba(157,174,218,.16); }
    .stApp {
        background:
          radial-gradient(ellipse at 12% 0%, rgba(91,72,190,.20), transparent 34%),
          radial-gradient(ellipse at 88% 8%, rgba(30,144,190,.13), transparent 30%),
          #0b1020;
        color:var(--ink);
        font-family:'DM Sans',sans-serif;
    }
    [data-testid="stHeader"] { background:rgba(11,16,32,.75); }
    [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#111a31 0%,#0d1427 100%);
        border-right:1px solid var(--line);
    }
    [data-testid="stSidebar"] > div { padding-top:1.5rem; }
    h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
    h1 { font-size:2.35rem !important; line-height:1.12 !important; }
    h2 { font-size:1.45rem !important; }
    h3 { font-size:1.05rem !important; }
    p, label, .stCaption { color:#c1cbe0; }
    .hero {
        padding:1.55rem 1.7rem;
        border:1px solid rgba(160,174,220,.20);
        border-radius:22px;
        background:linear-gradient(120deg,rgba(104,82,214,.22),rgba(24,153,190,.10)),
                   rgba(20,29,53,.72);
        margin-bottom:1.3rem;
    }
    .eyebrow {
        color:#a99bff; text-transform:uppercase; letter-spacing:.16em;
        font-size:.72rem; font-weight:700; margin-bottom:.55rem;
    }
    .hero p { color:#b9c5df; max-width:780px; margin:.55rem 0 0; }
    .section-kicker {
        color:#a99bff; font-size:.72rem; font-weight:700;
        text-transform:uppercase; letter-spacing:.13em; margin-bottom:.25rem;
    }
    .panel {
        background:rgba(19,28,50,.78); border:1px solid var(--line);
        border-radius:18px; padding:1rem 1.1rem;
    }
    .metric-label { color:#9ba8c7; font-size:.78rem; font-weight:600; }
    div[data-testid="stMetric"] {
        background:rgba(19,28,50,.78); border:1px solid var(--line);
        border-radius:15px; padding:13px 15px;
    }
    div[data-testid="stMetric"] label { color:#aab6d2 !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color:#f1f3ff; font-family:'Space Grotesk',sans-serif;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius:11px; border:1px solid rgba(154,137,255,.35);
        background:linear-gradient(110deg,#7159df,#477cdb);
        color:white; font-weight:700; min-height:2.7rem;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color:#b5a8ff; color:white; filter:brightness(1.08);
    }
    [data-testid="stFileUploader"] {
        background:rgba(20,29,53,.55); border:1px dashed rgba(159,148,255,.48);
        border-radius:18px; padding:.65rem;
    }
    [data-testid="stImage"] img { border-radius:13px; }
    hr { border-color:var(--line); }
    .small-note { color:#91a0c2; font-size:.82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------ cached processing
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
    smoothed = q.bilateral_smooth(rgb, smoothing, q.resolution_scale(rgb))
    return q.kmeans_quantize(smoothed, n_colors, n_init, max_iter)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_baseline(rgb, n_colors, n_init, max_iter):
    return q.kmeans_quantize(rgb, n_colors, n_init, max_iter)


# ------------------------------ sidebar controls
with st.sidebar:
    st.markdown("## 🎨 Quantization Studio")
    st.caption("IMAGE PROCESSING WORKSPACE")
    st.markdown("---")
    st.markdown("### ⚙️ Processing controls")
    st.slider("Palette size", 4, 64, key="n_colors",
              help="Number of colours used by the KMeans palette.")
    st.slider("Edge preservation", 0, 100, key="edge_pres",
              help="Higher values retain more original colour around edges.")
    st.slider("Detail preservation", 0, 100, key="detail_pres",
              help="Higher values retain more fine texture.")
    st.slider("Smoothing strength", 0, 10, key="smoothing")
    st.slider("Edge sensitivity", 50, 250, key="edge_thresh",
              help="Lower thresholds detect more edges.")
    st.markdown("---")
    st.markdown("### 🧪 Output options")
    st.radio("Processing quality", ["Fast preview", "High quality"],
             key="quality", horizontal=True)
    st.toggle("Show importance map", key="show_map")
    st.toggle("Compare with standard KMeans", key="compare")
    st.markdown("---")
    st.button("↺  Reset all settings", on_click=reset_settings,
              use_container_width=True)
    st.markdown(
        '<p class="small-note">Block-free processing · Pixel-wise importance · KMeans palette</p>',
        unsafe_allow_html=True,
    )


# ------------------------------ page header
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">SMART IMAGE PROCESSING / WORKSPACE</div>
      <h1>Adaptive Quantization Studio</h1>
      <p>Reduce image colours while preserving the edges and fine details that matter.
      Explore the processed preview, compare methods, inspect quality metrics, and export
      a full-resolution PNG.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

top_left, top_right = st.columns([3, 1])
with top_left:
    st.markdown('<div class="section-kicker">01 / SOURCE IMAGE</div>', unsafe_allow_html=True)
    st.subheader("Upload an image")
    st.caption("Supported formats: JPG, JPEG, PNG and WEBP")
with top_right:
    st.markdown(
        '<div class="panel"><span class="metric-label">WORKFLOW</span>'
        '<h3 style="margin:.35rem 0;color:#f1f3ff">Upload → Process → Export</h3>'
        '<span class="small-note">Adjust settings in the left panel</span></div>',
        unsafe_allow_html=True,
    )

uploaded = st.file_uploader(
    "Choose an image file",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

if uploaded is None:
    st.markdown(
        """
        <div class="panel" style="text-align:center;padding:2.2rem 1rem;margin-top:.7rem">
          <div style="font-size:2.4rem">🖼️</div>
          <h3 style="margin:.45rem 0;color:#edf1ff">Your image workspace is ready</h3>
          <p style="margin:0;color:#9ba8c7">Upload an image above to generate an adaptive
          colour-quantized preview and evaluation report.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ------------------------------ decode
try:
    data = uploaded.getvalue()
    original_full = cached_decode(data)
except Exception as exc:
    st.error(f"Unable to read this image: {exc}")
    st.stop()

preview = cached_preview(original_full)
settings = st.session_state
n_init, max_iter = q.quality_to_kmeans(settings.quality)

# ------------------------------ processing
try:
    with st.spinner("Analysing edges and processing the image..."):
        started = time.perf_counter()
        importance, edge_map, detail_map = cached_importance(
            preview, settings.edge_pres, settings.detail_pres, settings.edge_thresh
        )
        quantized = cached_quantized(
            preview, settings.smoothing, settings.n_colors, n_init, max_iter
        )
        output = q.blend_with_importance(quantized, preview, importance)
        elapsed = time.perf_counter() - started
        baseline = (
            cached_baseline(preview, settings.n_colors, n_init, max_iter)
            if settings.compare else None
        )
        metrics = ev.compute_metrics(preview, output, elapsed)
except Exception as exc:
    st.error(f"Processing failed: {exc}")
    st.stop()

# ------------------------------ preview gallery
st.markdown("---")
st.markdown('<div class="section-kicker">02 / VISUAL RESULTS</div>', unsafe_allow_html=True)
st.subheader("Image comparison")
st.caption(
    f"Preview resolution: {preview.shape[1]:,} × {preview.shape[0]:,} px"
    + (" · Standard KMeans comparison enabled" if baseline is not None else "")
)

panels = [("Original image", preview), ("Adaptive result", output)]
if baseline is not None:
    panels.append(("Standard KMeans", baseline))
if settings.show_map:
    panels.append(("Importance heatmap", q.importance_to_heatmap(importance)))

cols = st.columns(len(panels), gap="medium")
for col, (panel_title, image) in zip(cols, panels):
    with col:
        st.markdown(f"**{panel_title}**")
        st.image(image, use_container_width=True)

# ------------------------------ quality metrics
st.markdown("---")
st.markdown('<div class="section-kicker">03 / QUALITY ANALYSIS</div>', unsafe_allow_html=True)
st.subheader("Output quality")
st.caption("Metrics are calculated on the preview image against the original.")
metric_cols = st.columns(5)
metric_cols[0].metric("MSE", f"{metrics['mse']:.2f}", help="Lower is better.")
metric_cols[1].metric("PSNR", f"{metrics['psnr']:.2f} dB", help="Higher is better.")
metric_cols[2].metric("SSIM", f"{metrics['ssim']:.4f}", help="Closer to 1 is more structurally similar.")
metric_cols[3].metric("Unique colours", f"{metrics['unique_colors']:,}")
metric_cols[4].metric("Processing time", f"{metrics['time_s']:.2f} s")

if baseline is not None:
    baseline_metrics = ev.compute_metrics(preview, baseline, 0.0)
    st.info(
        f"Standard KMeans — MSE {baseline_metrics['mse']:.2f} · "
        f"PSNR {baseline_metrics['psnr']:.2f} dB · "
        f"SSIM {baseline_metrics['ssim']:.4f} · "
        f"{baseline_metrics['unique_colors']:,} colours"
    )
st.caption(
    "The adaptive result blends quantized colours with original edge/detail pixels. "
    "Therefore, its unique-colour count can exceed the selected palette size."
)

# ------------------------------ compression
st.markdown("---")
st.markdown('<div class="section-kicker">04 / FILE ANALYSIS</div>', unsafe_allow_html=True)
st.subheader("Compression report")
report = ev.compression_report(preview, output)
compression_cols = st.columns(4)
compression_cols[0].metric("Original PNG", f"{report['original_bytes'] / 1024:.1f} KB")
compression_cols[1].metric("Processed PNG", f"{report['quantized_bytes'] / 1024:.1f} KB")
compression_cols[2].metric("Size change", f"{report['reduction_pct']:.1f} %")
compression_cols[3].metric(
    "Colour count",
    f"{report['colors_before']:,} → {report['colors_after']:,}",
)
st.caption(
    "PNG sizes are measured on the preview image using Pillow optimization. "
    "A negative reduction means the processed PNG is larger."
)

# ------------------------------ full-resolution export
st.markdown("---")
st.markdown('<div class="section-kicker">05 / EXPORT</div>', unsafe_allow_html=True)
st.subheader("Full-resolution download")
st.write(
    "Generate the final PNG using the current settings. This may take longer for large images."
)
signature = hashlib.md5(
    repr((
        uploaded.name, len(data), settings.n_colors, settings.edge_pres,
        settings.detail_pres, settings.smoothing, settings.edge_thresh,
    )).encode()
).hexdigest()

if st.button("✨ Generate full-resolution PNG", use_container_width=True):
    try:
        with st.spinner("Rendering full-resolution image..."):
            started = time.perf_counter()
            params = q.Params(
                settings.n_colors,
                settings.edge_pres,
                settings.detail_pres,
                settings.smoothing,
                settings.edge_thresh,
                n_init=5,
                max_iter=50,
            )
            full_output, *_ = q.adaptive_quantize(original_full, params)
            full_report = ev.compression_report(original_full, full_output)
            st.session_state["full"] = {
                "sig": signature,
                "png": ev.to_png_bytes(full_output),
                "rep": full_report,
                "time": time.perf_counter() - started,
                "shape": full_output.shape,
            }
    except Exception as exc:
        st.error(f"Full-resolution processing failed: {exc}")

full = st.session_state.get("full")
if full and full["sig"] == signature:
    height, width = full["shape"][:2]
    full_report = full["rep"]
    st.success(
        f"Export ready · {width:,} × {height:,} px · {full['time']:.1f}s · "
        f"{full_report['quantized_bytes'] / 1024:.0f} KB"
    )
    st.download_button(
        "⬇️ Download adaptive_quantized.png",
        full["png"],
        file_name="adaptive_quantized.png",
        mime="image/png",
        use_container_width=True,
    )
else:
    st.caption("Your export will appear here after full-resolution rendering.")

st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#7483a7;font-size:.78rem">'
    'ADAPTIVE QUANTIZATION STUDIO · Edge-preserving · Block-free · KMeans</p>',
    unsafe_allow_html=True,
)
