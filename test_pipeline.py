"""Headless sanity test using a synthetic image (no Streamlit needed)."""
import time
import cv2
import numpy as np

import evaluation as ev
import quantization as q

rng = np.random.default_rng(1)
h, w = 480, 640
yy, xx = np.mgrid[0:h, 0:w]
img = np.stack([xx / w * 255, yy / h * 255, (xx + yy) / (h + w) * 255], -1).astype(np.uint8)
cv2.circle(img, (320, 240), 100, (255, 40, 40), -1)
cv2.rectangle(img, (40, 40), (200, 160), (30, 200, 60), 3)
cv2.putText(img, "EDGE", (60, 400), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 4)
img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)

p = q.Params(n_colors=16)
t = time.perf_counter()
out, imp, em, dm = q.adaptive_quantize(img, p)
dt = time.perf_counter() - t
base = q.kmeans_quantize(img, 16)

assert out.shape == img.shape and out.dtype == np.uint8
assert imp.shape == img.shape[:2] and 0 <= imp.min() and imp.max() <= 1
m, bm = ev.compute_metrics(img, out, dt), ev.compute_metrics(img, base, 0)
print("adaptive:", {k: round(v, 3) for k, v in m.items()})
print("baseline:", {k: round(v, 3) for k, v in bm.items()})
assert m["psnr"] > bm["psnr"] and m["ssim"] > bm["ssim"], "adaptive should beat baseline on fidelity"

# Block-artifact check: importance map must be smooth (max neighbour jump small).
jump = max(np.abs(np.diff(imp, axis=0)).max(), np.abs(np.diff(imp, axis=1)).max())
print("max neighbour jump in importance:", round(float(jump), 3))
assert jump < 0.5

# Slider responsiveness: different settings give different outputs.
out2, *_ = q.adaptive_quantize(img, q.Params(n_colors=4, edge_preservation=0, detail_preservation=0))
assert not np.array_equal(out, out2) and ev.count_unique_colors(out2) <= 4
print("report:", ev.compression_report(img, out))
print("ALL TESTS PASSED")
