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

  const fmt = (s) => { s = Math.round(s); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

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
        let wave = await PrimateLMCore.decodeTo16k(current.buffer.slice(0));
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
      PrimateLMCore.drawSpectrogram($(".plm-spec"), res.logMel, res.seconds,
        dets.map((d) => ({ start: d.start, end: d.end, text: model.nice(d.label).split(" (")[0] })));
      setStatus(`Done: ${res.seconds.toFixed(1)} s analysed in ${res.windows.length} windows (${(res.ms / 1000).toFixed(1)} s on your device)` +
        (res.cut ? " — only the first 5 minutes were analysed." : "."));
    }
  }

  function init() { document.querySelectorAll("#plm-demo").forEach(setup); }
  // Material for MkDocs loads pages without a full reload; document$ fires on every page.
  if (window.document$) window.document$.subscribe(init);
  else document.addEventListener("DOMContentLoaded", init);
})();
