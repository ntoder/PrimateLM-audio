/*
 * The interactive demo on the "Interactive Demo" page. Everything runs in the
 * visitor's browser - audio never leaves their computer.
 * Uses PrimateLMCore (primatelm.js) and TensorFlow.js (loaded from a CDN).
 */
(function () {
  "use strict";

  let modelPromise = null;   // load the model once, the first time it's needed
  const TFJS_URL = "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";

  // Load TensorFlow.js only when the demo is used (it's ~1.4 MB).
  function loadScript(url) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = url; s.onload = resolve;
      s.onerror = () => reject(new Error("could not load " + url));
      document.head.appendChild(s);
    });
  }

  function modelBaseUrl() {
    const s = document.querySelector('script[src*="primatelm.js"]');
    return new URL("../assets/model/", s.src).href;
  }

  function getModel(setStatus) {
    if (!modelPromise) {
      setStatus("Loading the model (about 9 MB, only the first time)…");
      modelPromise = (window.tf ? Promise.resolve() : loadScript(TFJS_URL))
        .then(() => PrimateLMCore.PrimateLM.load(window.tf, modelBaseUrl()))
        .catch((e) => {
        modelPromise = null;
        throw e;
      });
    }
    return modelPromise;
  }

  // Decode any audio file the browser understands, then mix to mono and
  // resample to 16 kHz with an OfflineAudioContext.
  async function decodeTo16k(arrayBuffer) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    // Decode straight to 16 kHz when the browser allows it (avoids resampling twice).
    let ctx;
    try { ctx = new Ctx({ sampleRate: PrimateLMCore.SR }); } catch (e) { ctx = new Ctx(); }
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    ctx.close();
    const SR = PrimateLMCore.SR;
    const length = Math.max(1, Math.ceil(decoded.duration * SR));
    const off = new OfflineAudioContext(1, length, SR);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);   // more channels are mixed down to mono
    src.start();
    const rendered = await off.startRendering();
    return rendered.getChannelData(0).slice();
  }

  const fmt = (s) => { s = Math.round(s); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

  // Colour for spectrogram brightness (0..1): dark purple -> orange -> pale yellow.
  function colour(t) {
    const stops = [[0, 0, 4], [80, 18, 123], [182, 54, 121], [251, 136, 97], [252, 253, 191]];
    t = Math.min(0.9999, Math.max(0, t)) * (stops.length - 1);
    const i = Math.floor(t), f = t - i, a = stops[i], b = stops[i + 1];
    return [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * f));
  }

  function drawSpectrogram(canvas, logMel, seconds, detections, model) {
    const { data, frames, bands } = logMel;
    const W = canvas.clientWidth || 700, H = 180;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr; canvas.height = H * dpr;
    const g = canvas.getContext("2d");
    g.scale(dpr, dpr);
    // brightness range: top 99.5% of values minus 7 (log units)
    const sorted = Array.from(data).sort((a, b) => a - b);
    const hi = sorted[Math.floor(sorted.length * 0.995)] || 0, lo = hi - 7;
    const img = g.createImageData(W, H);
    const shownFrames = Math.min(frames, Math.round(seconds * 100));
    for (let x = 0; x < W; x++) {
      const f = Math.min(shownFrames - 1, Math.floor((x / W) * shownFrames));
      for (let y = 0; y < H; y++) {
        const b = Math.min(bands - 1, Math.floor(((H - 1 - y) / H) * bands));
        const [r, gg, bb] = colour((data[f * bands + b] - lo) / (hi - lo));
        const k = (y * W + x) * 4;
        img.data[k] = r; img.data[k + 1] = gg; img.data[k + 2] = bb; img.data[k + 3] = 255;
      }
    }
    g.putImageData(img, 0, 0);
    // detections: green bars + labels along the top
    g.font = "12px sans-serif";
    for (const d of detections) {
      const x0 = (d.start / seconds) * W, x1 = (Math.min(d.end, seconds) / seconds) * W;
      g.fillStyle = "rgba(102,187,106,0.95)"; g.fillRect(x0, 0, Math.max(2, x1 - x0), 8);
      const name = model.nice(d.label).split(" (")[0].replace(/[^\x20-\x7E]/g, "").trim();
      g.fillStyle = "rgba(27,94,32,0.85)"; g.fillRect(x0, 10, g.measureText(name).width + 8, 17);
      g.fillStyle = "#fff"; g.fillText(name, x0 + 4, 23);
    }
    // time axis ticks
    g.fillStyle = "rgba(255,255,255,0.85)";
    const step = seconds > 60 ? 10 : seconds > 20 ? 5 : 1;
    for (let t = step; t < seconds; t += step) g.fillText(fmt(t), (t / seconds) * W + 2, H - 4);
  }

  function setup(root) {
    if (root.dataset.ready) return;
    root.dataset.ready = "1";
    const $ = (sel) => root.querySelector(sel);
    const status = $(".plm-status"), player = $("audio"), results = $(".plm-results");
    const analyseBtn = $(".plm-analyse"), recordBtn = $(".plm-record");
    const threshold = $(".plm-threshold"), minWin = $(".plm-minwin");
    let current = null;   // { name, buffer: ArrayBuffer }
    const setStatus = (t) => { status.textContent = t; };

    function useAudio(name, buffer, blob) {
      current = { name, buffer };
      player.src = URL.createObjectURL(blob || new Blob([buffer]));
      player.hidden = false;
      analyseBtn.disabled = false;
      setStatus(`Ready: ${name}. Press Analyse.`);
      results.hidden = true;
    }

    // Upload
    $(".plm-file").addEventListener("change", async (e) => {
      const f = e.target.files[0];
      if (f) useAudio(f.name, await f.arrayBuffer(), f);
    });

    // Examples
    root.querySelectorAll(".plm-example").forEach((btn) => btn.addEventListener("click", async () => {
      setStatus("Loading example…");
      const r = await fetch(btn.dataset.src);
      const buf = await r.arrayBuffer();
      useAudio(btn.textContent.trim(), buf, new Blob([buf], { type: "audio/flac" }));
      analyse();
    }));

    // Microphone. Noise suppression is OFF: it would treat animal calls as noise!
    let recorder = null, chunks = [];
    recordBtn.addEventListener("click", async () => {
      if (recorder && recorder.state === "recording") { recorder.stop(); return; }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
        recorder = new MediaRecorder(stream);
        chunks = [];
        recorder.ondataavailable = (e) => chunks.push(e.data);
        recorder.onstop = async () => {
          stream.getTracks().forEach((t) => t.stop());
          recordBtn.textContent = "🎙️ Record";
          const blob = new Blob(chunks, { type: recorder.mimeType });
          useAudio("your recording", await blob.arrayBuffer(), blob);
        };
        recorder.start();
        recordBtn.textContent = "⏹ Stop recording";
        setStatus("Recording… press Stop when done.");
      } catch (e) {
        setStatus("Could not use the microphone: " + e.message);
      }
    });

    threshold.addEventListener("input", () => { $(".plm-threshold-val").textContent = Math.round(threshold.value * 100) + "%"; });
    analyseBtn.addEventListener("click", () => analyse());
    [threshold, minWin].forEach((el) => el.addEventListener("change", () => { if (root._last) render(root._last); }));

    async function analyse() {
      if (!current) return;
      analyseBtn.disabled = true;
      try {
        const model = await getModel(setStatus);
        setStatus("Decoding audio…");
        let wave = await decodeTo16k(current.buffer.slice(0));
        const MAX = 300 * PrimateLMCore.SR;
        const cut = wave.length > MAX;
        if (cut) wave = wave.slice(0, MAX);
        if (wave.length < 0.5 * PrimateLMCore.SR) throw new Error("the recording is shorter than half a second");
        setStatus("Listening…");
        const t0 = performance.now();
        const res = await model.predictWindows(wave);
        res.ms = performance.now() - t0;
        res.cut = cut;
        res.model = model;
        root._last = res;
        render(res);
      } catch (e) {
        console.error(e);
        setStatus("Something went wrong: " + e.message);
      } finally {
        analyseBtn.disabled = false;
      }
    }

    function render(res) {
      const model = res.model;
      const dets = model.detections(res.windows, +threshold.value, +minWin.value);
      // top 3 bars
      $(".plm-top3").innerHTML = model.overall(res.windows).slice(0, 3).map(([c, p]) => `
        <div class="plm-bar"><span class="plm-bar-label">${model.nice(c)}</span>
          <span class="plm-bar-track"><span class="plm-bar-fill" style="width:${(p * 100).toFixed(1)}%"></span></span>
          <span class="plm-bar-val">${(p * 100).toFixed(0)}%</span></div>`).join("");
      // timeline
      $(".plm-timeline").innerHTML = dets.length
        ? dets.map((d) => `<li><strong>${model.nice(d.label)}</strong> at ${fmt(d.start)}–${fmt(d.end)} (peak ${(d.confidence * 100).toFixed(0)}%)</li>`).join("")
        : `<li>No calls detected (needs ≥ ${Math.round(threshold.value * 100)}% in ${minWin.value}+ windows in a row). Mostly background.</li>`;
      // windows table
      $(".plm-windows tbody").innerHTML = res.windows.map((w) =>
        `<tr><td>${fmt(w.start)}–${fmt(w.end)}</td><td>${model.nice(w.label)}</td><td>${(w.confidence * 100).toFixed(0)}%</td></tr>`).join("");
      results.hidden = false;
      drawSpectrogram($(".plm-spec"), res.logMel, res.seconds, dets, model);
      setStatus(`Done: ${res.seconds.toFixed(1)} s analysed in ${res.windows.length} windows (${(res.ms / 1000).toFixed(1)} s on your device)` +
        (res.cut ? " — only the first 5 minutes were analysed." : "."));
    }
  }

  function init() { document.querySelectorAll("#plm-demo").forEach(setup); }
  // Material for MkDocs loads pages without a full reload; document$ fires on every page.
  if (window.document$) window.document$.subscribe(init);
  else document.addEventListener("DOMContentLoaded", init);
})();
