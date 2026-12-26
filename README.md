# Image_quantization_compression

Image quantization and compression with heatmap and exploration of deep Hue,brightness and contrast

## Interactive Edge-Preserving Adaptive Image Quantization

## Problem statement
Standard colour quantization (e.g. global KMeans) reduces colours uniformly, which blurs edges and destroys
fine detail. Block-based adaptive schemes protect detail but introduce visible rectangular artifacts.

## Proposed solution
A **block-free** pipeline: a smooth, pixel-wise importance map (edges + local detail) decides, per pixel,
how much of the original colour to keep versus the quantized colour. Flat regions are simplified; edges and
detail stay sharp, with continuous transitions.

## Features
- Upload JPG / JPEG / PNG / WEBP, live sliders, fast preview (max 900 px) and full-resolution download
- Edge/importance map visualisation and side-by-side comparison with traditional global KMeans
- Metrics: MSE, PSNR, SSIM, unique colours, processing time
- Compression report with measured PNG sizes (Pillow `optimize=True`)
- Reset button, spinners, friendly error messages, caching of expensive steps

## Installation
```bash
pip install -r requirements.txt
```
## Run
### Web Application (Glass Playground UI)
```bash
python web_app.py
```
Then open `http://127.0.0.1:5050` in your browser.

### Legacy Streamlit UI
```bash
streamlit run app.py
```
Headless self-test: `python test_pipeline.py`

## Sliders
| Slider | Meaning |
|---|---|
| Number of colors (4-64) | KMeans palette size |
| Edge preservation (0-100%) | Weight of the Canny edge map in the importance map |
| Detail preservation (0-100%) | Weight of the local-detail map |
| Smoothing (0-10) | Bilateral filter strength before quantization |
| Edge sensitivity (50-250) | Canny high threshold (low = 0.4 x high); lower detects more edges |
| Processing quality | Fast: KMeans n_init=3, max_iter=30. High: n_init=5, max_iter=50 |

## Algorithm
1. Grayscale -> small Gaussian blur -> Canny edges -> normalise to [0,1]
2. Detail map = |gray - Gaussian(gray)|, normalised (99th-percentile clipped so outliers don't flatten it)
3. Both maps blurred slightly so no boundaries appear
4. `importance = (edge% * edge_map) + (detail% * detail_map)`, re-normalised to [0,1]
5. Optional bilateral filter, then KMeans quantization (palette fitted on a pixel subsample, all pixels labelled)
6. `output = quantized * (1 - importance) + original * importance`, clipped to uint8

Blur radii scale with image size so full-resolution output matches the preview look.

## Evaluation metrics
MSE and PSNR (dB) measure pixel error; SSIM (`channel_axis=2`, `data_range=255`) measures structural
similarity; unique colours and PNG file sizes measure simplification and compression.

## Limitations
- Blending keeps original colours at edges, so the output has more unique colours than the palette size.
- Because of that, PNG size does not always shrink; it must be measured (noisy photos may even grow).
- Canny thresholds are global; very noisy images may need more smoothing or a higher threshold.
- KMeans is CPU-bound; full-resolution rendering of very large images can take several seconds.

## Future improvements
Perceptual (Lab) colour space clustering, dithering in flat regions, multi-scale importance maps,
palette export, GPU acceleration, batch processing.
