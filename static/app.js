(() => {
  const DEFAULTS = {
    n_colors: 16,
    edge_pres: 45,
    detail_pres: 35,
    smoothing: 3,
    edge_thresh: 120,
    quality: "Fast preview",
    show_map: false,
    compare: false,
  };

  const state = {
    imageId: null,
    viewMode: "grid",
    splitLeftSource: "original",
    splitPct: 50,
    lastData: null,
    debounceTimer: null,
    activeRequestId: 0,
    ...DEFAULTS,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  const sliders = [
    { id: "n_colors", format: (v) => `${v} colors` },
    { id: "edge_pres", format: (v) => `${v}%` },
    { id: "detail_pres", format: (v) => `${v}%` },
    { id: "smoothing", format: (v) => `${v}` },
    { id: "edge_thresh", format: (v) => `${v}` },
  ];

  function showError(msg) {
    const el = $("errorBanner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  }

  function setBusy(busy, label = "Processing") {
    const pill = $("pipelineStatePill");
    const veil = $("processingVeil");
    pill.textContent = busy ? label : "Ready";
    pill.classList.toggle("busy", busy);
    if (state.imageId) {
      veil.classList.toggle("hidden", !busy);
    }
  }

  function syncControlUI() {
    sliders.forEach(({ id, format }) => {
      const input = $(id);
      input.value = state[id];
      $(`val_${id}`).textContent = format(state[id]);
    });
    $("show_map").checked = state.show_map;
    $("compare").checked = state.compare;
    document.querySelectorAll("[data-quality]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.quality === state.quality);
    });
  }

  function invalidateExport() {
    $("exportResultBox").classList.add("hidden");
  }

  function scheduleProcess(immediate = false) {
    if (!state.imageId) return;
    invalidateExport();
    clearTimeout(state.debounceTimer);
    if (immediate) {
      runProcess();
    } else {
      state.debounceTimer = setTimeout(runProcess, 130);
    }
  }

  async function runProcess() {
    if (!state.imageId) return;
    const reqId = ++state.activeRequestId;
    setBusy(true, "Quantizing…");
    showError("");

    try {
      const res = await fetch("/api/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_id: state.imageId,
          n_colors: state.n_colors,
          edge_pres: state.edge_pres,
          detail_pres: state.detail_pres,
          smoothing: state.smoothing,
          edge_thresh: state.edge_thresh,
          quality: state.quality,
          show_map: state.show_map || state.viewMode === "maps",
          compare: state.compare || state.splitLeftSource === "baseline",
        }),
      });
      const data = await res.json();
      if (reqId !== state.activeRequestId) return;
      if (!res.ok) {
        throw new Error(data.error || "Processing failed");
      }
      state.lastData = data;
      renderResults(data);
    } catch (err) {
      if (reqId === state.activeRequestId) {
        showError(err.message);
      }
    } finally {
      if (reqId === state.activeRequestId) {
        setBusy(false);
      }
    }
  }

  function renderResults(data) {
    $("resultsStage").classList.remove("hidden");
    $("imgAdaptive").src = data.output_url;
    $("adaptiveTimeTag").textContent = `${data.metrics.time_s.toFixed(2)}s`;

    // Baseline card
    const showBaseline = Boolean(state.compare && data.baseline_url);
    $("cardBaseline").classList.toggle("hidden", !showBaseline);
    if (data.baseline_url) {
      $("imgBaseline").src = data.baseline_url;
    }

    // Importance heatmap card
    const showHeatmap = Boolean(state.show_map && data.heatmap_url);
    $("cardHeatmap").classList.toggle("hidden", !showHeatmap);
    if (data.heatmap_url) {
      $("imgHeatmap").src = data.heatmap_url;
      $("mapCombinedImg").src = data.heatmap_url;
      $("mapEdgeImg").src = data.edge_map_url;
      $("mapDetailImg").src = data.detail_map_url;
    }

    // Split view sync
    $("splitRightImg").src = data.output_url;
    if (state.splitLeftSource === "baseline" && data.baseline_url) {
      $("splitLeftImg").src = data.baseline_url;
      $("splitLeftBadge").textContent = "Standard KMeans";
    } else {
      $("splitLeftImg").src = $("imgOriginal").src;
      $("splitLeftBadge").textContent = "Original";
    }

    // Palette swatches
    const strip = $("swatchStrip");
    strip.innerHTML = "";
    (data.palette || []).forEach((hex) => {
      const chip = document.createElement("span");
      chip.className = "swatch-chip";
      chip.innerHTML = `<span class="swatch-dot" style="background:${hex}"></span><span>${hex.toUpperCase()}</span>`;
      strip.appendChild(chip);
    });
    $("paletteNote").textContent = `${(data.palette || []).length} dominant centroids`;

    // Metrics
    const m = data.metrics;
    const bm = data.baseline_metrics;
    $("mMse").textContent = m.mse.toFixed(2);
    $("mPsnr").textContent = `${m.psnr.toFixed(2)} dB`;
    $("mSsim").textContent = m.ssim.toFixed(4);
    $("mColors").textContent = m.unique_colors.toLocaleString();
    $("mTime").textContent = `${m.time_s.toFixed(2)} s`;

    const mseSub = $("mMseDelta");
    const psnrSub = $("mPsnrDelta");
    const ssimSub = $("mSsimDelta");
    mseSub.classList.remove("win");
    psnrSub.classList.remove("win");
    ssimSub.classList.remove("win");

    if (bm) {
      mseSub.textContent = `KMeans: ${bm.mse.toFixed(2)}`;
      psnrSub.textContent = `KMeans: ${bm.psnr.toFixed(2)} dB`;
      ssimSub.textContent = `KMeans: ${bm.ssim.toFixed(4)}`;
      if (m.mse < bm.mse) mseSub.classList.add("win");
      if (m.psnr > bm.psnr) psnrSub.classList.add("win");
      if (m.ssim > bm.ssim) ssimSub.classList.add("win");
    } else {
      mseSub.textContent = "Lower is sharper";
      psnrSub.textContent = "Higher is better";
      ssimSub.textContent = "Structural fidelity (0–1)";
    }

    // Compression report
    const c = data.compression;
    $("cOrigKb").textContent = `${(c.original_bytes / 1024).toFixed(1)} KB`;
    $("cQuantKb").textContent = `${(c.quantized_bytes / 1024).toFixed(1)} KB`;
    $("cReduction").textContent = `${c.reduction_pct.toFixed(1)}%`;
    $("cColorsFlow").textContent = `${c.colors_before.toLocaleString()} → ${c.colors_after.toLocaleString()}`;
  }

  function applyLoadedImage(meta) {
    state.imageId = meta.image_id;
    $("dropzoneEmpty").classList.add("hidden");
    $("fileBar").classList.remove("hidden");
    $("fileNameLabel").textContent = meta.filename;
    $("fileDimsLabel").textContent =
      `Full: ${meta.full_width.toLocaleString()} × ${meta.full_height.toLocaleString()} px · ` +
      `Preview: ${meta.preview_width.toLocaleString()} × ${meta.preview_height.toLocaleString()} px`;
    $("origDimsTag").textContent = `${meta.preview_width} × ${meta.preview_height}`;
    $("imgOriginal").src = meta.original_url;
    $("btnExportFull").disabled = false;
    invalidateExport();
    runProcess();
  }

  async function uploadFile(file) {
    if (!file) return;
    showError("");
    setBusy(true, "Uploading…");
    try {
      const form = new FormData();
      form.append("image", file);
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      applyLoadedImage(data);
    } catch (err) {
      setBusy(false);
      showError(err.message);
    }
  }

  async function loadSampleImage() {
    showError("");
    setBusy(true, "Loading sample…");
    try {
      const res = await fetch("/api/sample", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Could not load sample image");
      applyLoadedImage(data);
    } catch (err) {
      setBusy(false);
      showError(err.message);
    }
  }

  async function exportFullResolution() {
    if (!state.imageId) return;
    const btn = $("btnExportFull");
    btn.disabled = true;
    setBusy(true, "Full-res render…");
    showError("");

    try {
      const res = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_id: state.imageId,
          n_colors: state.n_colors,
          edge_pres: state.edge_pres,
          detail_pres: state.detail_pres,
          smoothing: state.smoothing,
          edge_thresh: state.edge_thresh,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Full-resolution render failed");

      const kb = (data.report.quantized_bytes / 1024).toFixed(0);
      $("exportMetaText").textContent =
        `Ready · ${data.width.toLocaleString()} × ${data.height.toLocaleString()} px · ` +
        `${data.time_s.toFixed(1)}s · ${kb} KB (${data.report.reduction_pct.toFixed(1)}% change)`;
      const link = $("btnDownloadLink");
      link.href = data.download_url;
      link.download = data.filename;
      $("exportResultBox").classList.remove("hidden");
    } catch (err) {
      showError(err.message);
    } finally {
      btn.disabled = false;
      setBusy(false);
    }
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    document.querySelectorAll("[data-view]").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === mode);
    });
    $("gridViewport").classList.toggle("hidden", mode !== "grid");
    $("splitViewport").classList.toggle("hidden", mode !== "split");
    $("mapsViewport").classList.toggle("hidden", mode !== "maps");

    if (mode === "maps" && state.imageId && (!state.lastData || !state.lastData.heatmap_url)) {
      runProcess();
    }
  }

  function updateSplitPosition(clientX) {
    const stage = $("splitStage");
    const rect = stage.getBoundingClientRect();
    if (!rect.width) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    state.splitPct = pct;
    $("splitLeftClip").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    $("splitDivider").style.left = `${pct}%`;
  }

  // Bind sliders
  sliders.forEach(({ id, format }) => {
    $(id).addEventListener("input", (e) => {
      state[id] = Number(e.target.value);
      $(`val_${id}`).textContent = format(state[id]);
      scheduleProcess(false);
    });
  });

  // Bind toggles
  $("show_map").addEventListener("change", (e) => {
    state.show_map = e.target.checked;
    scheduleProcess(true);
  });
  $("compare").addEventListener("change", (e) => {
    state.compare = e.target.checked;
    scheduleProcess(true);
  });

  // Quality selector
  document.querySelectorAll("[data-quality]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.quality = btn.dataset.quality;
      syncControlUI();
      scheduleProcess(true);
    });
  });

  // Backdrop & glass playground controls
  document.querySelectorAll("[data-set-backdrop]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.body.dataset.backdrop = btn.dataset.setBackdrop;
      document.querySelectorAll("[data-set-backdrop]").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
    });
  });

  document.querySelectorAll("[data-set-glass]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.body.dataset.glass = btn.dataset.setGlass;
      document.querySelectorAll("[data-set-glass]").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
    });
  });

  // View mode pills
  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view));
  });

  // Split left source
  document.querySelectorAll("[data-split-left]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.splitLeftSource = btn.dataset.splitLeft;
      document.querySelectorAll("[data-split-left]").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      if (state.splitLeftSource === "baseline" && (!state.lastData || !state.lastData.baseline_url)) {
        runProcess();
      } else if (state.lastData) {
        renderResults(state.lastData);
      }
    });
  });

  // Split pointer dragging
  let draggingSplit = false;
  const splitStage = $("splitStage");
  splitStage.addEventListener("pointerdown", (e) => {
    draggingSplit = true;
    splitStage.setPointerCapture(e.pointerId);
    updateSplitPosition(e.clientX);
  });
  splitStage.addEventListener("pointermove", (e) => {
    if (draggingSplit) updateSplitPosition(e.clientX);
  });
  splitStage.addEventListener("pointerup", () => { draggingSplit = false; });
  splitStage.addEventListener("pointercancel", () => { draggingSplit = false; });

  // File upload & drag/drop
  const fileInput = $("fileInput");
  $("btnBrowse").addEventListener("click", () => fileInput.click());
  $("btnReplaceFile").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) uploadFile(e.target.files[0]);
    fileInput.value = "";
  });

  const dropzone = $("uploadDropzone");
  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadFile(file);
  });

  // Sample & reset & export buttons
  $("btnSampleHero").addEventListener("click", loadSampleImage);
  $("btnSampleTop").addEventListener("click", loadSampleImage);
  $("btnResetTop").addEventListener("click", () => {
    Object.assign(state, DEFAULTS);
    syncControlUI();
    scheduleProcess(true);
  });
  $("btnExportFull").addEventListener("click", exportFullResolution);

  syncControlUI();
})();
