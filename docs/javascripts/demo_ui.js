/*
 * The interactive demo on the "Interactive Demo" page. Everything runs in the
 * visitor's browser - audio never leaves their computer.
 * Uses PrimateLMCore (primatelm.js) and TensorFlow.js (loaded from a CDN).
 *
 * The page has three steps: 1) choose a sound, 2) identify it, 3) the answer.
 */
(function () {
  "use strict";

  let modelPromise = null;   // load the model once, the first time it's needed
  const TFJS_URL = "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
  const MAX_SECONDS = 300;   // analyse at most 5 minutes

  // Friendly icon + short name for each class the model knows.
  const ICON = { gibbon: "🐒", bonobo: "🦍", macaque: "🐒", marmoset: "🐒", indri: "🐾",
    great_argus: "🦚", helmeted_hornbill: "🐦", rhinoceros_hornbill: "🐦", background: "🌳",
    human_voice: "🗣️", music: "🎵", pet_or_farm_animal: "🐕", machine_or_vehicle: "🚗" };
  const SHORT = { gibbon: "Gibbon", bonobo: "Bonobo / chimpanzee (great ape)", macaque: "Macaque monkey",
    marmoset: "Marmoset monkey", indri: "Indri (a lemur)",
    great_argus: "Great argus (a bird)", helmeted_hornbill: "Helmeted hornbill (a bird)",
    rhinoceros_hornbill: "Rhinoceros hornbill (a bird)", background: "No call (forest background)",
    human_voice: "Human voice", music: "Music", pet_or_farm_animal: "Pet or farm animal", machine_or_vehicle: "Machine or vehicle" };
  const PRIMATES = new Set(["gibbon", "bonobo", "macaque", "marmoset", "indri"]);
  const name = (c) => SHORT[c] || c;

  // Load TensorFlow.js only when the demo is used (it's ~1.4 MB).
  function loadScript(url) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = url; s.onload = resolve;
      s.onerror = () => reject(new Error("could not load TensorFlow.js. Check your internet connection and try again."));
      document.head.appendChild(s);
    });
  }

  function modelBaseUrl() {
    const s = document.querySelector('script[src*="primatelm.js"]');
    return new URL("../assets/model/", s.src).href;
  }

  function getModel(onProgress) {
    if (!modelPromise) {
      modelPromise = (window.tf ? Promise.resolve() : loadScript(TFJS_URL))
        .then(() => PrimateLMCore.PrimateLM.load(window.tf, modelBaseUrl(), null, onProgress))
        .catch((e) => { modelPromise = null; throw e; });
    }
    return modelPromise;
  }

  const fmt = (s) => { s = Math.round(s); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
  const pct = (p) => `${Math.round(p * 100)}%`;
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function setup(root) {
    if (root.dataset.ready) return;
    root.dataset.ready = "1";
    const $ = (sel) => root.querySelector(sel);
    const status = $(".plm-status"), player = $("audio"), results = $(".plm-results");
    const analyseBtn = $(".plm-analyse"), recordBtn = $(".plm-record"), drop = $(".plm-drop");
    const progress = $(".plm-progress"), bar = $(".plm-progress-bar"), chosen = $(".plm-chosen");
    const threshold = $(".plm-threshold"), minWin = $(".plm-minwin");
    let current = null;   // { name, buffer: ArrayBuffer }

    const setStatus = (t, isError) => { status.textContent = t; status.classList.toggle("plm-error", !!isError); };
    const setProgress = (f) => {
      if (f == null) { progress.hidden = true; return; }
      progress.hidden = false; bar.style.width = `${Math.round(f * 100)}%`;
    };

    function useAudio(name, buffer, blob) {
      current = { name, buffer };
      if (player.src) URL.revokeObjectURL(player.src);
      player.src = URL.createObjectURL(blob || new Blob([buffer]));
      player.hidden = false;
      chosen.innerHTML = `Chosen: <b>${esc(name)}</b>`;
      analyseBtn.disabled = false;
      results.hidden = true;
      root._last = null;
      setStatus("");
    }

    // ---- Step 1: choose a sound ----
    const fileInput = $(".plm-file");
    async function useFile(f) {
      if (!f) return;
      if (f.type && !f.type.startsWith("audio") && !f.type.startsWith("video")) {
        setStatus(`"${f.name}" doesn't look like an audio file. Try a WAV, FLAC or MP3.`, true); return;
      }
      useAudio(f.name, await f.arrayBuffer(), f);
      analyse();   // start straight away: one less click
    }
    fileInput.addEventListener("change", (e) => useFile(e.target.files[0]));
    // Drag and drop onto the box
    ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("plm-over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("plm-over")));
    drop.addEventListener("drop", (e) => { e.preventDefault(); useFile(e.dataTransfer.files[0]); });
    // Keyboard users: Enter or Space opens the file picker
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });

    // Examples: load and analyse in one click
    root.querySelectorAll(".plm-example").forEach((btn) => btn.addEventListener("click", async () => {
      root.querySelectorAll(".plm-example").forEach((b) => b.classList.toggle("plm-selected", b === btn));
      setStatus("Loading the example…");
      try {
        const r = await fetch(btn.dataset.src);
        if (!r.ok) throw new Error(`the example could not be downloaded (${r.status})`);
        const buf = await r.arrayBuffer();
        const tricky = btn.querySelector(".plm-ex-tag") ? " (tricky)" : "";
        useAudio(`example: ${btn.dataset.name}${tricky}`, buf, new Blob([buf], { type: "audio/flac" }));
        analyse();
      } catch (e) {
        setStatus("Something went wrong: " + e.message, true);
      }
    }));

    // Microphone. Noise suppression is OFF: it would treat animal calls as noise!
    let recorder = null, chunks = [], timer = null;
    const recLabel = $(".plm-record-label"), recSub = $(".plm-record-sub");
    recordBtn.addEventListener("click", async () => {
      if (recorder && recorder.state === "recording") { recorder.stop(); return; }
      if (!navigator.mediaDevices || !window.MediaRecorder) {
        setStatus("This browser can't record audio. Try Chrome, Edge or Firefox, or upload a file instead.", true); return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
        recorder = new MediaRecorder(stream);
        chunks = [];
        recorder.ondataavailable = (e) => chunks.push(e.data);
        recorder.onstop = async () => {
          clearInterval(timer);
          stream.getTracks().forEach((t) => t.stop());
          recordBtn.classList.remove("plm-recording");
          recLabel.textContent = "Record with your microphone";
          recSub.textContent = "Hold your phone or laptop near the sound";
          const blob = new Blob(chunks, { type: recorder.mimeType });
          useAudio("your recording", await blob.arrayBuffer(), blob);
          analyse();
        };
        recorder.start();
        const t0 = Date.now();
        recordBtn.classList.add("plm-recording");
        recLabel.textContent = "⏹ Stop recording";
        const tick = () => {
          const s = (Date.now() - t0) / 1000;
          recSub.textContent = `Recording… ${fmt(s)}` + (s < 4 ? " (record at least a few seconds)" : "");
          if (s >= MAX_SECONDS) recorder.stop();
        };
        tick(); timer = setInterval(tick, 500);
        setStatus("");
      } catch (e) {
        setStatus("Could not use the microphone. Check that you allowed microphone access for this page. (" + e.message + ")", true);
      }
    });

    // ---- Settings ----
    threshold.addEventListener("input", () => { $(".plm-threshold-val").textContent = pct(threshold.value); });
    [threshold, minWin].forEach((el) => el.addEventListener("change", () => { if (root._last) render(root._last); }));

    // ---- Step 2: identify ----
    analyseBtn.addEventListener("click", () => analyse());

    async function analyse() {
      if (!current) return;
      analyseBtn.disabled = true;
      results.hidden = true;
      try {
        if (!modelPromise) setStatus("Downloading the model (about 9 MB, only the first time)…");
        const model = await getModel((f) => setProgress(f * 0.5));
        setProgress(0.5);
        setStatus("Reading the audio…");
        let wave = await PrimateLMCore.decodeTo16k(current.buffer.slice(0)).catch(() => {
          throw new Error("your browser couldn't read this file. Try converting it to WAV or MP3.");
        });
        const cut = wave.length > MAX_SECONDS * PrimateLMCore.SR;
        if (cut) wave = wave.slice(0, MAX_SECONDS * PrimateLMCore.SR);
        if (wave.length < 0.5 * PrimateLMCore.SR) throw new Error("the recording is too short. Use at least 2 seconds of sound.");
        setStatus("Listening…");
        const t0 = performance.now();
        const res = await model.predictWindows(wave, (f) => setProgress(0.5 + f * 0.5));
        res.ms = performance.now() - t0;
        res.cut = cut;
        res.model = model;
        root._last = res;
        render(res);
        results.scrollIntoView({ behavior: "smooth", block: "start" });
      } catch (e) {
        console.error(e);
        setStatus("Sorry, that didn't work: " + e.message, true);
      } finally {
        setProgress(null);
        analyseBtn.disabled = !current;
      }
    }

    // Jump the audio player to a moment and play it.
    function playFrom(t) {
      player.currentTime = t;
      player.play().catch(() => {});
    }

    // ---- Step 3: the answer ----
    function render(res) {
      const model = res.model;
      // A 2-second clip only has 1 window, so never ask for more windows than there are.
      const need = Math.min(+minWin.value, res.windows.length);
      const dets = model.detections(res.windows, +threshold.value, need);
      const overall = model.overall(res.windows);
      const calls = dets.filter((d) => d.label !== "background");
      const primates = calls.filter((d) => PRIMATES.has(d.label));
      const birds = [...new Set(calls.filter((d) => !PRIMATES.has(d.label)).map((d) => d.label))];
      const when = (list) => list.map((d) => `${fmt(d.start)}–${fmt(d.end)}`).join(", ");
      const notAnimal = Object.entries(model.notAnimalShare(res.windows)).sort((a, b) => b[1] - a[1]);
      const mostlyNotAnimal = notAnimal.length && notAnimal[0][1] >= 0.5;

      // The headline: a plain-language answer.
      let icon, head, sub;
      if (primates.length) {
        const kinds = [...new Set(primates.map((d) => d.label))];
        icon = ICON[kinds[0]];
        head = kinds.length === 1 ? `${name(kinds[0])} heard!` : "Primates heard!";
        sub = kinds.map((k) => `${name(k)} at ${when(primates.filter((d) => d.label === k))}`).join("; ") + "." +
          (birds.length ? ` Also heard: ${birds.map(name).join(", ")}.` : "") +
          (notAnimal.length ? ` Parts of the recording sound like ${notAnimal.map(([g]) => name(g).toLowerCase()).join(" / ")}.` : "");
      } else if (mostlyNotAnimal) {
        const g = notAnimal[0][0];
        icon = ICON[g]; head = `That sounds like ${g === "human_voice" ? "a human voice" : name(g).toLowerCase()}, not a wild animal`;
        sub = `${pct(notAnimal[0][1])} of the recording sounds like ${name(g).toLowerCase()}. ` +
          "Try a recording of a real animal, or play one from the Call Library with your speaker close to the microphone.";
      } else if (birds.length) {
        icon = ICON[birds[0]]; head = "No primate, but a bird is calling";
        sub = birds.map((c) => `${name(c)} at ${when(calls.filter((d) => d.label === c))}`).join("; ") + ".";
      } else if (overall[0][0] === "background") {
        icon = "🌳"; head = "No calls heard";
        sub = "This sounds like background noise, or an animal the model doesn't know.";
      } else {
        icon = "🤔"; head = "Not sure";
        sub = `It might be a ${name(overall[0][0])}, but the model isn't sure enough to count it as a call. Try a longer or clearer recording.`;
      }
      $(".plm-verdict").className = "plm-verdict" + (primates.length ? " plm-yes" : "");
      $(".plm-verdict").innerHTML = `<span class="plm-verdict-icon">${icon}</span><div><div class="plm-verdict-head">${head}</div><div>${sub}</div></div>`;

      // How sure: top 3 for the whole recording
      $(".plm-top3").innerHTML = overall.slice(0, 3).map(([c, p]) => `
        <div class="plm-bar"><span class="plm-bar-label">${ICON[c] || ""} ${name(c)}</span>
          <span class="plm-bar-track"><span class="plm-bar-fill" style="width:${(p * 100).toFixed(1)}%"></span></span>
          <span class="plm-bar-val">${pct(p)}</span></div>`).join("") +
        `<p class="plm-help">Averaged over the whole recording. A long recording with one short call can still be mostly "no call".</p>`;

      // Timeline: each detection with a play button
      $(".plm-timeline").innerHTML = calls.length
        ? calls.map((d) => `<li><button class="plm-play" type="button" data-t="${d.start}" title="Play this part">▶ ${fmt(d.start)}–${fmt(d.end)}</button>
            ${ICON[d.label]} <strong>${name(d.label)}</strong> <span class="plm-muted">(up to ${pct(d.confidence)} sure)</span></li>`).join("")
        : `<li class="plm-muted">No calls found. A call counts when the model is at least ${pct(threshold.value)} sure in ${need} piece${need > 1 ? "s" : ""} in a row (change this under Settings).</li>`;
      $(".plm-timeline").querySelectorAll(".plm-play").forEach((b) => b.addEventListener("click", () => playFrom(+b.dataset.t)));

      // Every window
      $(".plm-windows tbody").innerHTML = res.windows.map((w) =>
        `<tr><td><a href="#" data-t="${w.start}">${fmt(w.start)}–${fmt(w.end)}</a></td><td>${ICON[w.label] || ""} ${name(w.label)}</td><td>${w.notAnimal ? "–" : pct(w.confidence)}</td></tr>`).join("");
      $(".plm-windows tbody").querySelectorAll("a").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); playFrom(+a.dataset.t); }));

      results.hidden = false;
      const canvas = $(".plm-spec");
      PrimateLMCore.drawSpectrogram(canvas, res.logMel, res.seconds,
        calls.map((d) => ({ start: d.start, end: d.end, text: name(d.label).split(" (")[0] })));
      canvas.onclick = (e) => {
        const r = canvas.getBoundingClientRect();
        playFrom(Math.max(0, (e.clientX - r.left) / r.width * res.seconds));
      };

      setStatus(`Analysed ${res.seconds.toFixed(1)} seconds of audio in ${(res.ms / 1000).toFixed(1)} s.` +
        (res.cut ? " Only the first 5 minutes were analysed." : ""));
    }
  }

  function init() { document.querySelectorAll("#plm-demo").forEach(setup); }
  // Material for MkDocs loads pages without a full reload; document$ fires on every page.
  if (window.document$) window.document$.subscribe(init);
  else document.addEventListener("DOMContentLoaded", init);
})();
