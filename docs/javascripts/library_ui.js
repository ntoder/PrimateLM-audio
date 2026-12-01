/*
 * Call Library page: draw each recording's spectrogram in the browser the
 * first time it is played (so the page doesn't download 25 recordings at once).
 * Uses the same spectrogram maths as the model (PrimateLMCore in primatelm.js).
 */
(function () {
  "use strict";
  let melPromise = null;

  function melSettings() {
    if (!melPromise) {
      const s = document.querySelector('script[src*="primatelm.js"]');
      melPromise = fetch(new URL("../assets/model/mel.json", s.src)).then((r) => r.json());
    }
    return melPromise;
  }

  // Try each <source> of the <audio> element until one can be downloaded.
  async function fetchAudio(audio) {
    const urls = Array.from(audio.querySelectorAll("source")).map((s) => s.src);
    if (audio.getAttribute("src")) urls.unshift(audio.src);
    for (const url of urls) {
      try {
        const r = await fetch(url, { mode: "cors" });
        if (r.ok) return await r.arrayBuffer();
      } catch (e) { /* try the next one */ }
    }
    throw new Error("could not download the audio");
  }

  async function draw(card) {
    const canvas = card.querySelector("canvas.call-spec");
    const note = card.querySelector(".call-spec-note");
    note.textContent = "Drawing spectrogram…";
    try {
      const [mel, buf] = await Promise.all([melSettings(), fetchAudio(card.querySelector("audio"))]);
      const wave = await PrimateLMCore.decodeTo16k(buf);
      const lm = PrimateLMCore.logMel(PrimateLMCore.padWaveform(wave), mel);
      canvas.hidden = false;
      PrimateLMCore.drawSpectrogram(canvas, lm, wave.length / PrimateLMCore.SR, [], 120);
      note.textContent = "Spectrogram: time →, pitch ↑ (low to high), brightness = loudness.";
    } catch (e) {
      note.textContent = "Spectrogram unavailable (" + e.message + ").";
    }
  }

  function init() {
    document.querySelectorAll(".call-card").forEach((card) => {
      if (card.dataset.ready) return;
      card.dataset.ready = "1";
      const audio = card.querySelector("audio");
      audio.addEventListener("play", () => {
        // pause every other recording on the page
        document.querySelectorAll(".call-card audio").forEach((a) => { if (a !== audio) a.pause(); });
        if (!card.dataset.drawn) { card.dataset.drawn = "1"; draw(card); }
      });
    });
  }

  if (window.document$) window.document$.subscribe(init);
  else document.addEventListener("DOMContentLoaded", init);
})();
