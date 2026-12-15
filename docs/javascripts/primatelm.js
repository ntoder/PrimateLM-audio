/*
 * PrimateLM-audio in the browser.
 *
 * This file does the same maths as model/embed.py + model/predict.py, but in
 * JavaScript, so the docs website can classify audio without any server:
 *
 *   audio -> 16 kHz mono -> log-mel spectrogram -> 0.96 s patches
 *         -> YAMNet (TensorFlow.js) -> 1,024-number embeddings
 *         -> average into 2-second windows (1 s step)
 *         -> our classifier (standardise + small MLP) -> probabilities
 *
 * Model files are made by `python model/export_web.py`.
 * tools/check_web_model.mjs checks this file gives the same numbers as Python.
 */
(function (root) {
  "use strict";

  const SR = 16000;
  const YAMNET_FRAME_HOP = 0.48;   // seconds between YAMNet patches
  const YAMNET_FRAME_LEN = 0.96;   // seconds per patch

  // ---------------------------------------------------------------- FFT ---
  // A small radix-2 FFT (512 points). Re-uses its tables between calls.
  function makeFFT(n) {
    const levels = Math.log2(n);
    const rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < levels; b++) r = (r << 1) | ((i >>> b) & 1);
      rev[i] = r;
    }
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      cos[i] = Math.cos((2 * Math.PI * i) / n);
      sin[i] = Math.sin((2 * Math.PI * i) / n);
    }
    const re = new Float64Array(n), im = new Float64Array(n);
    // Returns the magnitude of bins 0..n/2 of the real input `x` (length n).
    return function magnitude(x, out) {
      for (let i = 0; i < n; i++) { re[rev[i]] = x[i]; im[rev[i]] = 0; }
      for (let size = 2; size <= n; size *= 2) {
        const half = size / 2, step = n / size;
        for (let start = 0; start < n; start += size) {
          for (let k = 0; k < half; k++) {
            const a = start + k, b = a + half;
            const c = cos[k * step], s = -sin[k * step];
            const tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
            re[b] = re[a] - tr; im[b] = im[a] - ti;
            re[a] += tr; im[a] += ti;
          }
        }
      }
      for (let i = 0; i <= n / 2; i++) out[i] = Math.hypot(re[i], im[i]);
      return out;
    };
  }

  // ------------------------------------------------- log-mel spectrogram ---
  // Same as YAMNet's features.py: pad, STFT (25 ms Hann window, 10 ms hop,
  // 512-point FFT), mel filter, log(mel + 0.001).
  function padWaveform(wave) {
    const minLen = Math.round((0.96 + 0.025 - 0.010) * SR);   // 15600 samples
    const hop = Math.round(0.48 * SR);                        // 7680 samples
    let n = Math.max(wave.length, minLen);
    n = minLen + hop * Math.ceil((n - minLen) / hop);
    if (n === wave.length) return wave;
    const out = new Float32Array(n);
    out.set(wave);
    return out;
  }

  function logMel(wave, mel) {
    const win = mel.window, hop = mel.hop, nfft = mel.fft, nb = nfft / 2 + 1;
    const nMel = mel.matrix[0].length;
    const nFrames = wave.length < win ? 0 : 1 + Math.floor((wave.length - win) / hop);
    const hann = new Float64Array(win);
    for (let i = 0; i < win; i++) hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / win); // periodic
    const fft = makeFFT(nfft);
    const frame = new Float64Array(nfft), mag = new Float64Array(nb);
    const out = new Float32Array(nFrames * nMel);
    for (let f = 0; f < nFrames; f++) {
      const off = f * hop;
      for (let i = 0; i < win; i++) frame[i] = wave[off + i] * hann[i];
      for (let i = win; i < nfft; i++) frame[i] = 0;               // zero-pad to 512
      fft(frame, mag);
      for (let m = 0; m < nMel; m++) {
        let s = 0;
        for (let b = 0; b < nb; b++) s += mag[b] * mel.matrix[b][m];
        out[f * nMel + m] = Math.log(s + mel.log_offset);
      }
    }
    return { data: out, frames: nFrames, bands: nMel };
  }

  // ----------------------------------------------------- YAMNet + windows ---
  async function yamnetEmbeddings(tf, yamnet, lm, mel, onProgress) {
    const P = mel.patch_frames, H = mel.patch_hop_frames, B = lm.bands;
    const nPatches = lm.frames < P ? 0 : 1 + Math.floor((lm.frames - P) / H);
    const patches = new Float32Array(nPatches * P * B);
    for (let p = 0; p < nPatches; p++) patches.set(lm.data.subarray(p * H * B, (p * H + P) * B), p * P * B);
    const out = [];
    const BATCH = 32;   // run a few patches at a time to keep memory low
    for (let s = 0; s < nPatches; s += BATCH) {
      const n = Math.min(BATCH, nPatches - s);
      const x = tf.tensor3d(patches.subarray(s * P * B, (s + n) * P * B), [n, P, B]);
      const y = yamnet.predict(x);
      const arr = await y.data();
      x.dispose(); y.dispose();
      for (let i = 0; i < n; i++) out.push(arr.slice(i * 1024, (i + 1) * 1024));
      if (onProgress) onProgress((s + n) / nPatches);
      await tf.nextFrame();   // let the page repaint (progress bar)
    }
    return out;
  }

  // 2-second windows, 1-second step: average the YAMNet frames whose centre
  // is inside each window (identical to YamnetEmbedder.windows in Python).
  // frameScores (optional): YAMNet's own per-frame sound-class scores, averaged the same way.
  function windows(frames, numSamples, windowS, hopS, frameScores) {
    const centres = frames.map((_, i) => i * YAMNET_FRAME_HOP + YAMNET_FRAME_LEN / 2);
    const duration = Math.max(numSamples / SR, windowS);
    const out = [];
    const make = (start, end, idx) => ({ start, end, embedding: mean(idx.map((i) => frames[i])),
      scores: frameScores ? mean(idx.map((i) => frameScores[i])) : null });
    for (let start = 0; start + windowS <= duration + 1e-6; start += hopS) {
      const idx = [];
      centres.forEach((c, i) => { if (c >= start && c < start + windowS) idx.push(i); });
      if (idx.length) out.push(make(start, start + windowS, idx));
    }
    if (!out.length) out.push(make(0, duration, frames.map((_, i) => i)));
    return out;
  }

  // ------------------------------------------------- "is it an animal?" gate ---
  // YAMNet's own last layer, only for the sound classes the gate watches
  // (speech, music, pets, machines): score = sigmoid(embedding . W + b). Same as model/gate.py.
  function gateFrameScores(gate, frame) {
    const out = gate.b.slice();
    for (let i = 0; i < frame.length; i++) {
      const xi = frame[i], row = gate.W[i];
      for (let j = 0; j < out.length; j++) out[j] += xi * row[j];
    }
    return out.map((v) => 1 / (1 + Math.exp(-v)));
  }

  // Returns the group name ("human_voice", ...) or null if it may be an animal.
  function gateDecision(gate, scores) {
    let best = null, bestMargin = 1.0;
    for (const [g, cols] of Object.entries(gate.groups)) {
      const m = Math.max(...cols.map((c) => scores[c])) / gate.thresholds[g];
      if (m >= bestMargin) { best = g; bestMargin = m; }
    }
    return best;
  }

  function mean(vectors) {
    const m = new Float64Array(vectors[0].length);
    for (const v of vectors) for (let i = 0; i < m.length; i++) m[i] += v[i];
    for (let i = 0; i < m.length; i++) m[i] /= vectors.length;
    return m;
  }

  // ------------------------------------------------------------ classifier ---
  // StandardScaler, then MLP: hidden = relu(x W1 + b1), probs = softmax(h W2 + b2)
  function classify(clf, emb) {
    let x = Array.from(emb, (v, i) => (v - clf.mean[i]) / clf.scale[i]);
    clf.layers.forEach((layer, li) => {
      const out = layer.b.slice();
      for (let i = 0; i < x.length; i++) {
        const xi = x[i], row = layer.W[i];
        if (xi === 0) continue;
        for (let j = 0; j < out.length; j++) out[j] += xi * row[j];
      }
      x = li < clf.layers.length - 1 ? out.map((v) => Math.max(0, v)) : out;
    });
    const mx = Math.max(...x), e = x.map((v) => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  // ----------------------------------------------------------- the model ---
  class PrimateLM {
    constructor(tf, yamnet, mel, clf) {
      Object.assign(this, { tf, yamnet, mel, clf });
      this.classes = clf.classes;
    }

    // onProgress (optional) gets a number from 0 to 1 while the weights download.
    static async load(tf, baseUrl, loadJSON, onProgress) {
      loadJSON = loadJSON || ((u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + ": " + r.status); return r.json(); }));
      const [yamnet, mel, clf] = await Promise.all([
        tf.loadLayersModel(baseUrl + "yamnet/model.json", onProgress ? { onProgress } : undefined),
        loadJSON(baseUrl + "mel.json"),
        loadJSON(baseUrl + "classifier.json"),
      ]);
      return new PrimateLM(tf, yamnet, mel, clf);
    }

    nice(label) { return this.clf.label_names[label] || (this.clf.gate && this.clf.gate.names[label]) || label; }

    // wave: Float32Array, 16 kHz mono. Returns per-window predictions + the log-mel (for drawing).
    // onProgress (optional) gets a number from 0 to 1 as the audio is processed.
    async predictWindows(wave, onProgress) {
      const padded = padWaveform(wave);
      const lm = logMel(padded, this.mel);
      const frames = await yamnetEmbeddings(this.tf, this.yamnet, lm, this.mel, onProgress);
      const gate = this.clf.gate;
      const frameScores = gate ? frames.map((f) => gateFrameScores(gate, f)) : null;
      const ws = windows(frames, wave.length, this.clf.window_seconds, this.clf.hop_seconds, frameScores);
      const preds = ws.map((w) => {
        const p = classify(this.clf, w.embedding);
        const i = p.indexOf(Math.max(...p));
        const probs = {};
        this.classes.forEach((c, k) => { probs[c] = p[k]; });
        // speech / music / pets / machines: say so instead of forcing an animal label
        const notAnimal = gate ? gateDecision(gate, w.scores) : null;
        return { start: w.start, end: w.end, label: notAnimal || this.classes[i], confidence: p[i], probs, notAnimal };
      });
      return { windows: preds, logMel: lm, seconds: wave.length / SR };
    }

    // Share of windows that sound like speech / music / pets / machines: { human_voice: 0.8, ... }
    notAnimalShare(windows) {
      const out = {};
      windows.forEach((w) => { if (w.notAnimal) out[w.notAnimal] = (out[w.notAnimal] || 0) + 1 / windows.length; });
      return out;
    }

    // Average of window probabilities (how the per-clip test scores were measured).
    overall(windows) {
      return this.classes
        .map((c) => [c, windows.reduce((s, w) => s + w.probs[c], 0) / windows.length])
        .sort((a, b) => b[1] - a[1]);
    }

    // Same rules as predict.py: threshold, N windows in a row, merge touching stretches.
    detections(windows, threshold = 0.6, minWindows = 2) {
      const runs = [];
      let prevKept = false;
      for (const w of windows) {
        const keep = !w.notAnimal && w.label !== "background" && w.confidence >= threshold;
        const last = runs[runs.length - 1];
        if (keep && prevKept && last && last.label === w.label && w.start <= last.end) {
          last.end = w.end; last.confidence = Math.max(last.confidence, w.confidence); last.n += 1;
        } else if (keep) {
          runs.push({ label: w.label, start: w.start, end: w.end, confidence: w.confidence, n: 1 });
        }
        prevKept = keep;
      }
      const merged = [];
      for (const d of runs.filter((r) => r.n >= minWindows)) {
        const last = merged[merged.length - 1];
        if (last && last.label === d.label && d.start <= last.end) {
          last.end = Math.max(last.end, d.end); last.confidence = Math.max(last.confidence, d.confidence);
        } else merged.push({ ...d });
      }
      return merged;
    }
  }

  // ------------------------------------------------ browser-only helpers ---
  const fmtTime = (s) => { s = Math.round(s); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

  // Decode any audio file the browser understands, then mix to mono and
  // resample to 16 kHz with an OfflineAudioContext.
  async function decodeTo16k(arrayBuffer) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    // Decode straight to 16 kHz when the browser allows it (avoids resampling twice).
    let ctx;
    try { ctx = new Ctx({ sampleRate: SR }); } catch (e) { ctx = new Ctx(); }
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    ctx.close();
    const length = Math.max(1, Math.ceil(decoded.duration * SR));
    const off = new OfflineAudioContext(1, length, SR);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);   // more channels are mixed down to mono
    src.start();
    const rendered = await off.startRendering();
    return rendered.getChannelData(0).slice();
  }

  // Colour for spectrogram brightness (0..1): dark purple -> orange -> pale yellow.
  function colour(t) {
    const stops = [[0, 0, 4], [80, 18, 123], [182, 54, 121], [251, 136, 97], [252, 253, 191]];
    t = Math.min(0.9999, Math.max(0, t)) * (stops.length - 1);
    const i = Math.floor(t), f = t - i, a = stops[i], b = stops[i + 1];
    return [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * f));
  }

  function drawSpectrogram(canvas, logMel, seconds, marks = [], height = 180) {
    const { data, frames, bands } = logMel;
    const W = canvas.clientWidth || 700, H = height;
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
    // marks (e.g. detections): green bars + labels along the top
    g.font = "12px sans-serif";
    for (const d of marks) {
      const x0 = (d.start / seconds) * W, x1 = (Math.min(d.end, seconds) / seconds) * W;
      g.fillStyle = "rgba(102,187,106,0.95)"; g.fillRect(x0, 0, Math.max(2, x1 - x0), 8);
      const name = (d.text || "").replace(/[^\x20-\x7E]/g, "").trim();
      g.fillStyle = "rgba(27,94,32,0.85)"; g.fillRect(x0, 10, g.measureText(name).width + 8, 17);
      g.fillStyle = "#fff"; g.fillText(name, x0 + 4, 23);
    }
    // time axis ticks
    g.fillStyle = "rgba(255,255,255,0.85)";
    const step = seconds > 60 ? 10 : seconds > 20 ? 5 : 1;
    for (let t = step; t < seconds; t += step) g.fillText(fmtTime(t), (t / seconds) * W + 2, H - 4);
  }

  const api = { PrimateLM, logMel, padWaveform, windows, classify, SR, decodeTo16k, drawSpectrogram, fmtTime };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PrimateLMCore = api;
})(typeof window !== "undefined" ? window : globalThis);
