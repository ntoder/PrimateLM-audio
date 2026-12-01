// Check that the browser model (docs/javascripts/primatelm.js) gives the same
// answers as Python. Run from the repo folder:
//   npm install --no-save @tensorflow/tfjs@4.22.0
//   python -c "import soundfile as sf; w,sr=sf.read('demo/examples/01_gibbon.flac'); sf.write('check.wav', w, sr, subtype='FLOAT')"
//   node tools/check_web_model.mjs check.wav
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const tf = require("@tensorflow/tfjs");
await tf.ready();
const { PrimateLM } = require("../docs/javascripts/primatelm.js");

const base = "docs/assets/model/";
// Let TensorFlow.js read model files from disk instead of a web server.
const loadJSON = async (p) => JSON.parse(fs.readFileSync(p, "utf8"));
const tfDisk = Object.create(tf);   // same TensorFlow.js, but loadLayersModel reads files
Object.defineProperty(tfDisk, "loadLayersModel", { value: async (url) => {
  const modelJson = JSON.parse(fs.readFileSync(url, "utf8"));
  const dir = path.dirname(url);
  const buffers = modelJson.weightsManifest.flatMap((g) => g.paths.map((p) => fs.readFileSync(path.join(dir, p))));
  const all = Buffer.concat(buffers);
  const weightData = all.buffer.slice(all.byteOffset, all.byteOffset + all.byteLength);
  const specs = modelJson.weightsManifest.flatMap((g) => g.weights);
  return tf.loadLayersModel(tf.io.fromMemory({ modelTopology: modelJson.modelTopology, weightSpecs: specs, weightData }));
} });

// Minimal WAV reader (32-bit float or 16-bit PCM, mono, 16 kHz).
function readWav(file) {
  const b = fs.readFileSync(file);
  let off = 12, fmt, data;
  while (off < b.length) {
    const id = b.toString("ascii", off, off + 4), size = b.readUInt32LE(off + 4);
    if (id === "fmt ") fmt = { format: b.readUInt16LE(off + 8), rate: b.readUInt32LE(off + 12), bits: b.readUInt16LE(off + 22) };
    if (id === "data") data = b.subarray(off + 8, off + 8 + size);
    off += 8 + size + (size % 2);
  }
  if (fmt.rate !== 16000) throw new Error("expected 16 kHz");
  if (fmt.bits === 32) return new Float32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.length));
  const out = new Float32Array(data.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = data.readInt16LE(i * 2) / 32768;
  return out;
}

const model = await PrimateLM.load(tfDisk, base, loadJSON);
const wave = readWav(process.argv[2]);
const t0 = Date.now();
const res = await model.predictWindows(wave);
const ms = Date.now() - t0;
const check = JSON.parse(fs.readFileSync(base + "check.json", "utf8"));

let maxDiff = 0, sameTop = 0;
res.windows.forEach((w, i) => {
  const py = check.window_probs[i];
  check.classes.forEach((c, k) => { maxDiff = Math.max(maxDiff, Math.abs(w.probs[c] - py[k])); });
  if (check.classes[py.indexOf(Math.max(...py))] === w.label) sameTop++;
});
console.error(`windows: JS ${res.windows.length}, Python ${check.window_probs.length}`);
console.error(`same top label in ${sameTop}/${check.window_probs.length} windows; max probability difference ${maxDiff.toFixed(4)}`);
console.error("overall (JS):", model.overall(res.windows).slice(0, 3).map(([c, p]) => `${c} ${(p * 100).toFixed(1)}%`).join(", "));
console.error("detections (JS):", JSON.stringify(model.detections(res.windows).map((d) => [d.label, d.start, d.end])));
console.error(`analysis took ${ms} ms in Node (pure-JS TensorFlow, slower than a browser with WebGL)`);
if (sameTop !== check.window_probs.length || maxDiff > 0.05) { console.error("MISMATCH"); process.exit(1); }
console.error("OK: browser model matches Python");
