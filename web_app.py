"""Flask web server for Interactive Edge-Preserving Adaptive Image Quantization.

Run from the `iaq` directory with:
    python web_app.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from PIL import Image

import evaluation as ev
import quantization as q

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB max upload

# Bounded in-memory caches protected by a lock so rapid slider updates stay fast.
_LOCK = threading.Lock()
_IMAGES: OrderedDict[str, Dict[str, Any]] = OrderedDict()
_IMP_CACHE: OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_QUANT_CACHE: OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, list[str]]] = OrderedDict()
_BASE_CACHE: OrderedDict[Tuple[Any, ...], np.ndarray] = OrderedDict()
_EXPORTS: OrderedDict[str, Dict[str, Any]] = OrderedDict()

MAX_IMAGES = 6
MAX_STEP_CACHE = 48
MAX_EXPORTS = 8


def _cache_put(cache: OrderedDict, key: Any, value: Any, max_size: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)


def _rgb_to_data_url(rgb: np.ndarray, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img = Image.fromarray(rgb)
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=92)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_palette_hex(quantized: np.ndarray, limit: int = 32) -> list[str]:
    """Return dominant palette hex colors sorted by frequency."""
    pixels = quantized.reshape(-1, 3)
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    order = np.argsort(-counts)
    colors = colors[order[:limit]]
    return [f"#{int(r):02x}{int(g):02x}{int(b):02x}" for r, g, b in colors]


def _make_sample_image() -> bytes:
    """Create a rich, high-contrast synthetic sample image with gradients, edges, and textures."""
    h, w = 600, 900
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Smooth sunset-to-obsidian sky gradient
    r = 25 + 190 * (1.0 - yy / h) ** 1.4 + 40 * np.sin(xx / 140.0)
    g = 35 + 95 * (1.0 - yy / h) + 55 * np.cos((xx - yy) / 180.0)
    b = 90 + 145 * (yy / h) + 35 * np.sin(xx / 95.0)
    img = np.stack([r, g, b], axis=-1)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Crisp geometric glass-inspired shapes & fine detail
    overlay = img.copy()
    cv2.circle(overlay, (640, 220), 135, (255, 110, 165), -1, lineType=cv2.LINE_AA)
    cv2.circle(overlay, (545, 295), 105, (65, 215, 255), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(overlay, (110, 120), (390, 400), (130, 105, 255), -1)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)

    # Sharp edges, rings, grid lines, and crisp typography
    cv2.circle(img, (640, 220), 135, (255, 255, 255), 3, lineType=cv2.LINE_AA)
    cv2.circle(img, (545, 295), 105, (235, 250, 255), 2, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (110, 120), (390, 400), (245, 245, 255), 3)

    for i in range(6):
        y_line = 165 + i * 38
        cv2.line(img, (140, y_line), (360, y_line), (255, 255, 255), 2 if i % 2 == 0 else 1, cv2.LINE_AA)

    cv2.putText(img, "ADAPTIVE", (132, 470), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, "EDGE + DETAIL", (136, 512), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (160, 240, 255), 2, cv2.LINE_AA)

    # Subtle realistic texture/grain
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 3.5, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def _register_image(data: bytes, filename: str) -> Dict[str, Any]:
    original = q.decode_image(data)
    preview = q.resize_for_preview(original)
    image_id = hashlib.sha256(data).hexdigest()[:16]

    with _LOCK:
        if image_id not in _IMAGES:
            _cache_put(
                _IMAGES,
                image_id,
                {
                    "id": image_id,
                    "filename": filename,
                    "raw_bytes": len(data),
                    "original": original,
                    "preview": preview,
                    "original_preview_url": _rgb_to_data_url(preview),
                },
                MAX_IMAGES,
            )
        entry = _IMAGES[image_id]
        _IMAGES.move_to_end(image_id)

    h_full, w_full = entry["original"].shape[:2]
    h_prev, w_prev = entry["preview"].shape[:2]
    return {
        "image_id": image_id,
        "filename": entry["filename"],
        "full_width": w_full,
        "full_height": h_full,
        "preview_width": w_prev,
        "preview_height": h_prev,
        "raw_bytes": entry["raw_bytes"],
        "original_url": entry["original_preview_url"],
    }


def _parse_params(payload: Dict[str, Any]) -> Dict[str, Any]:
    def _clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
        try:
            return max(lo, min(hi, int(val)))
        except (TypeError, ValueError):
            return default

    def _clamp_float(val: Any, lo: float, hi: float, default: float) -> float:
        try:
            return max(lo, min(hi, float(val)))
        except (TypeError, ValueError):
            return default

    quality = str(payload.get("quality", "Fast preview"))
    if quality not in ("Fast preview", "High quality"):
        quality = "Fast preview"

    return {
        "n_colors": _clamp_int(payload.get("n_colors"), 4, 64, 16),
        "edge_pres": _clamp_float(payload.get("edge_pres"), 0.0, 100.0, 45.0),
        "detail_pres": _clamp_float(payload.get("detail_pres"), 0.0, 100.0, 35.0),
        "smoothing": _clamp_int(payload.get("smoothing"), 0, 10, 3),
        "edge_thresh": _clamp_int(payload.get("edge_thresh"), 50, 250, 120),
        "quality": quality,
        "show_map": bool(payload.get("show_map", False)),
        "compare": bool(payload.get("compare", False)),
    }


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.get("/api/health")
def health() -> Response:
    return jsonify({"status": "ok"})


@app.post("/api/sample")
def load_sample() -> Response:
    data = _make_sample_image()
    meta = _register_image(data, "glass_playground_sample.png")
    return jsonify(meta)


@app.post("/api/upload")
def upload_image() -> Response:
    file = request.files.get("image")
    if file is None:
        return jsonify({"error": "No image file provided."}), 400
    data = file.read()
    try:
        meta = _register_image(data, file.filename or "uploaded_image.png")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Unable to decode image: {exc}"}), 400
    return jsonify(meta)


@app.post("/api/process")
def process_image() -> Response:
    payload = request.get_json(silent=True) or {}
    image_id = payload.get("image_id")
    if not image_id:
        return jsonify({"error": "Missing image_id."}), 400

    with _LOCK:
        entry = _IMAGES.get(image_id)
    if entry is None:
        return jsonify({"error": "Image session expired. Please re-upload your image."}), 404

    preview = entry["preview"]
    p = _parse_params(payload)
    n_init, max_iter = q.quality_to_kmeans(p["quality"])

    t0 = time.perf_counter()

    imp_key = (image_id, p["edge_pres"], p["detail_pres"], p["edge_thresh"])
    with _LOCK:
        imp_res = _IMP_CACHE.get(imp_key)
    if imp_res is None:
        imp_res = q.compute_importance(preview, p["edge_pres"], p["detail_pres"], p["edge_thresh"])
        with _LOCK:
            _cache_put(_IMP_CACHE, imp_key, imp_res, MAX_STEP_CACHE)
    importance, edge_map, detail_map = imp_res

    quant_key = (image_id, p["smoothing"], p["n_colors"], n_init, max_iter)
    with _LOCK:
        quant_res = _QUANT_CACHE.get(quant_key)
    if quant_res is None:
        smoothed = q.bilateral_smooth(preview, p["smoothing"], q.resolution_scale(preview))
        quantized = q.kmeans_quantize(smoothed, p["n_colors"], n_init, max_iter)
        palette = _extract_palette_hex(quantized, limit=p["n_colors"])
        quant_res = (quantized, palette)
        with _LOCK:
            _cache_put(_QUANT_CACHE, quant_key, quant_res, MAX_STEP_CACHE)
    quantized, palette = quant_res

    output = q.blend_with_importance(quantized, preview, importance)
    elapsed = time.perf_counter() - t0

    metrics = ev.compute_metrics(preview, output, elapsed)
    compression = ev.compression_report(preview, output)

    response: Dict[str, Any] = {
        "params": p,
        "output_url": _rgb_to_data_url(output),
        "palette": palette,
        "metrics": metrics,
        "compression": compression,
    }

    if p["compare"]:
        base_key = (image_id, p["n_colors"], n_init, max_iter)
        with _LOCK:
            baseline = _BASE_CACHE.get(base_key)
        if baseline is None:
            baseline = q.kmeans_quantize(preview, p["n_colors"], n_init, max_iter)
            with _LOCK:
                _cache_put(_BASE_CACHE, base_key, baseline, MAX_STEP_CACHE)
        response["baseline_url"] = _rgb_to_data_url(baseline)
        response["baseline_metrics"] = ev.compute_metrics(preview, baseline, 0.0)

    if p["show_map"]:
        response["heatmap_url"] = _rgb_to_data_url(q.importance_to_heatmap(importance))
        response["edge_map_url"] = _rgb_to_data_url(q.importance_to_heatmap(edge_map))
        response["detail_map_url"] = _rgb_to_data_url(q.importance_to_heatmap(detail_map))

    return jsonify(response)


@app.post("/api/export")
def export_full_res() -> Response:
    payload = request.get_json(silent=True) or {}
    image_id = payload.get("image_id")
    if not image_id:
        return jsonify({"error": "Missing image_id."}), 400

    with _LOCK:
        entry = _IMAGES.get(image_id)
    if entry is None:
        return jsonify({"error": "Image session expired. Please re-upload your image."}), 404

    p = _parse_params(payload)
    original_full = entry["original"]

    t0 = time.perf_counter()
    params = q.Params(
        n_colors=p["n_colors"],
        edge_preservation=p["edge_pres"],
        detail_preservation=p["detail_pres"],
        smoothing=p["smoothing"],
        edge_threshold=p["edge_thresh"],
        n_init=5,
        max_iter=50,
    )
    full_out, *_ = q.adaptive_quantize(original_full, params)
    png_bytes = ev.to_png_bytes(full_out)
    rep = ev.compression_report(original_full, full_out)
    elapsed = time.perf_counter() - t0

    token = uuid.uuid4().hex[:12]
    stem = os.path.splitext(entry["filename"])[0] or "adaptive_quantized"
    download_name = f"{stem}_adaptive_quantized.png"

    with _LOCK:
        _cache_put(
            _EXPORTS,
            token,
            {"bytes": png_bytes, "filename": download_name},
            MAX_EXPORTS,
        )

    h, w = full_out.shape[:2]
    return jsonify({
        "token": token,
        "download_url": f"/api/download/{token}",
        "filename": download_name,
        "width": w,
        "height": h,
        "time_s": elapsed,
        "report": rep,
    })


@app.get("/api/download/<token>")
def download_export(token: str) -> Response:
    with _LOCK:
        item = _EXPORTS.get(token)
    if item is None:
        return jsonify({"error": "Export not found or expired."}), 404
    return send_file(
        io.BytesIO(item["bytes"]),
        mimetype="image/png",
        as_attachment=True,
        download_name=item["filename"],
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    app.run(host="127.0.0.1", port=port, debug=False)
