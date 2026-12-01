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
  async function yamnetEmbeddings(tf, yamnet, lm, mel) {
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
      await tf.nextFrame();   // let the page repaint (progress bar)
    }
    return out;
  }

  // 2-second windows, 1-second step: average the YAMNet frames whose centre
  // is inside each window (identical to YamnetEmbedder.windows in Python).
  function windows(frames, numSamples, windowS, hopS) {
    const centres = frames.map((_, i) => i * YAMNET_FRAME_HOP + YAMNET_FRAME_LEN / 2);
    const duration = Math.max(numSamples / SR, windowS);
    const out = [];
    for (let start = 0; start + windowS <= duration + 1e-6; start += hopS) {
      const idx = [];
      centres.forEach((c, i) => { if (c >= start && c < start + windowS) idx.push(i); });
      if (idx.length) out.push({ start, end: start + windowS, embedding: mean(idx.map((i) => frames[i])) });
    }
    if (!out.length) out.push({ start: 0, end: duration, embedding: mean(frames) });
    return out;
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

    static async load(tf, baseUrl, loadJSON) {
      loadJSON = loadJSON || ((u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + ": " + r.status); return r.json(); }));
      const [yamnet, mel, clf] = await Promise.all([
        tf.loadLayersModel(baseUrl + "yamnet/model.json"),
        loadJSON(baseUrl + "mel.json"),
        loadJSON(baseUrl + "classifier.json"),
      ]);
      return new PrimateLM(tf, yamnet, mel, clf);
    }

    nice(label) { return this.clf.label_names[label] || label; }

    // wave: Float32Array, 16 kHz mono. Returns per-window predictions + the log-mel (for drawing).
    async predictWindows(wave) {
      const padded = padWaveform(wave);
      const lm = logMel(padded, this.mel);
      const frames = await yamnetEmbeddings(this.tf, this.yamnet, lm, this.mel);
      const ws = windows(frames, wave.length, this.clf.window_seconds, this.clf.hop_seconds);
      const preds = ws.map((w) => {
        const p = classify(this.clf, w.embedding);
        const i = p.indexOf(Math.max(...p));
        const probs = {};
        this.classes.forEach((c, k) => { probs[c] = p[k]; });
        return { start: w.start, end: w.end, label: this.classes[i], confidence: p[i], probs };
      });
      return { windows: preds, logMel: lm, seconds: wave.length / SR };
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
        const keep = w.label !== "background" && w.confidence >= threshold;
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

  const api = { PrimateLM, logMel, padWaveform, windows, classify, SR };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PrimateLMCore = api;
})(typeof window !== "undefined" ? window : globalThis);
