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
      note.textContent = "Picture of the sound: time runs left to right, high sounds are at the top, brighter means louder.";
    } catch (e) {
      note.textContent = "The picture of the sound couldn't be drawn, but you can still listen.";
      console.warn(e);
    }
  }

  // Search box + Monkeys/Apes/Lemurs buttons: hide the cards that don't match.
  function setupFilter() {
    const bar = document.querySelector(".call-toolbar");
    if (!bar || bar.dataset.ready) return;
    bar.dataset.ready = "1";
    bar.hidden = false;   // only shown when this script runs
    const input = bar.querySelector("input"), count = bar.querySelector(".call-count");
    const cards = Array.from(document.querySelectorAll(".call-card"));
    let group = "all";
    function apply() {
      const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
      let shown = 0;
      cards.forEach((c) => {
        const text = c.textContent.toLowerCase();
        const ok = (group === "all" || c.dataset.group === group) && words.every((w) => text.includes(w));
        c.hidden = !ok;
        if (ok) shown++;
      });
      // hide a group's heading when none of its cards are showing
      document.querySelectorAll(".call-grid").forEach((g) => {
        const any = Array.from(g.querySelectorAll(".call-card")).some((c) => !c.hidden);
        g.hidden = !any;
        const head = document.querySelector(`.call-group[data-group="${g.dataset.group}"]`);
        if (head) head.hidden = !any;
      });
      count.textContent = shown === cards.length ? `${shown} calls` : `${shown} of ${cards.length} calls`;
      document.querySelector(".call-none").hidden = shown > 0;
    }
    input.addEventListener("input", apply);
    bar.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      group = b.dataset.filter;
      bar.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      apply();
    }));
    apply();
  }

  function init() {
    setupFilter();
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
