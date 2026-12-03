# Interactive Demo

## Try it: is there a gibbon in this recording?

Pick a sound, and the model tells you **what is calling and when**. Everything runs inside your browser: your audio is never uploaded, and you don't need an account.

<div id="plm-demo">
  <div class="plm-step"><span class="plm-num">1</span> Choose a sound</div>
  <div class="plm-pick">
    <label class="plm-drop" tabindex="0">
      <span class="plm-drop-icon">📁</span>
      <span><b>Drop an audio file here</b><br><small>or click to choose one (WAV, FLAC, MP3, M4A…)</small></span>
      <input class="plm-file" type="file" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a">
    </label>
    <button class="plm-record" type="button">
      <span class="plm-drop-icon">🎙️</span>
      <span><b class="plm-record-label">Record with your microphone</b><br><small class="plm-record-sub">Hold your phone or laptop near the sound</small></span>
    </button>
  </div>
  <div class="plm-examples-title">…or try an example recording from the rainforest:</div>
  <div class="plm-examples">
      <button class="plm-example" data-src="../assets/examples/01_gibbon.flac" data-name="Gibbon song"><span class="plm-ex-icon">🐒</span><span class="plm-ex-name">Gibbon song</span></button>
      <button class="plm-example" data-src="../assets/examples/02_gibbon.flac" data-name="Gibbon song"><span class="plm-ex-icon">🐒</span><span class="plm-ex-name">Gibbon song</span><span class="plm-ex-tag" title="The model gets this one wrong. Can you hear why?">tricky</span></button>
      <button class="plm-example" data-src="../assets/examples/03_great_argus.flac" data-name="Great argus (bird)"><span class="plm-ex-icon">🦚</span><span class="plm-ex-name">Great argus (bird)</span></button>
      <button class="plm-example" data-src="../assets/examples/04_great_argus.flac" data-name="Great argus (bird)"><span class="plm-ex-icon">🦚</span><span class="plm-ex-name">Great argus (bird)</span><span class="plm-ex-tag" title="The model gets this one wrong. Can you hear why?">tricky</span></button>
      <button class="plm-example" data-src="../assets/examples/05_helmeted_hornbill.flac" data-name="Helmeted hornbill"><span class="plm-ex-icon">🐦</span><span class="plm-ex-name">Helmeted hornbill</span></button>
      <button class="plm-example" data-src="../assets/examples/06_helmeted_hornbill.flac" data-name="Helmeted hornbill"><span class="plm-ex-icon">🐦</span><span class="plm-ex-name">Helmeted hornbill</span><span class="plm-ex-tag" title="The model gets this one wrong. Can you hear why?">tricky</span></button>
      <button class="plm-example" data-src="../assets/examples/07_rhinoceros_hornbill.flac" data-name="Rhinoceros hornbill"><span class="plm-ex-icon">🐦</span><span class="plm-ex-name">Rhinoceros hornbill</span></button>
      <button class="plm-example" data-src="../assets/examples/08_rhinoceros_hornbill.flac" data-name="Rhinoceros hornbill"><span class="plm-ex-icon">🐦</span><span class="plm-ex-name">Rhinoceros hornbill</span><span class="plm-ex-tag" title="The model gets this one wrong. Can you hear why?">tricky</span></button>
      <button class="plm-example" data-src="../assets/examples/09_background.flac" data-name="Forest, no call"><span class="plm-ex-icon">🌳</span><span class="plm-ex-name">Forest, no call</span></button>
      <button class="plm-example" data-src="../assets/examples/10_background.flac" data-name="Forest, no call"><span class="plm-ex-icon">🌳</span><span class="plm-ex-name">Forest, no call</span><span class="plm-ex-tag" title="The model gets this one wrong. Can you hear why?">tricky</span></button>
  </div>

  <div class="plm-step"><span class="plm-num">2</span> Listen and identify</div>
  <div class="plm-chosen">No sound chosen yet.</div>
  <audio controls hidden></audio>
  <button class="plm-analyse" type="button" disabled>🔍 Identify the sound</button>
  <div class="plm-progress" hidden><div class="plm-progress-bar"></div></div>
  <div class="plm-status" role="status" aria-live="polite"></div>

  <div class="plm-results" hidden>
    <div class="plm-step"><span class="plm-num">3</span> The answer</div>
    <div class="plm-verdict"></div>
    <h4>How sure is the model?</h4>
    <div class="plm-top3"></div>
    <h4>When was each call?</h4>
    <ul class="plm-timeline"></ul>
    <h4>Picture of the sound <small>(click it to play from that moment)</small></h4>
    <canvas class="plm-spec" title="Click to play from here"></canvas>
    <p class="plm-help">Time runs left to right, low sounds are at the bottom and high sounds at the top, and brighter means louder. Green bars along the top mark detected calls.</p>
    <details><summary>Show the answer for every 2-second piece</summary>
      <table class="plm-windows"><thead><tr><th>Time</th><th>Best guess</th><th>Sure</th></tr></thead><tbody></tbody></table>
    </details>
  </div>

  <details class="plm-advanced"><summary>⚙️ Settings (for experiments)</summary>
    <p>A call is only reported when the model is at least this sure, in this many 2-second pieces in a row. Lower values find more calls but give more false alarms.</p>
    <div class="plm-row">
      <label>How sure it must be: <input class="plm-threshold" type="range" min="0.3" max="0.95" step="0.05" value="0.6"> <b class="plm-threshold-val">60%</b></label>
      <label>Pieces in a row: <select class="plm-minwin"><option>1</option><option selected>2</option><option>3</option><option>4</option></select></label>
    </div>
  </details>
</div>

!!! tip "Tips for good results"
    - The model knows **five sounds**: the Northern grey gibbon, three Bornean birds, and "no call". Any other animal will be called one of these, so a monkey from the zoo may come out as "gibbon" or "no call".
    - Use **WAV or FLAC** if you can. MP3 compression changes the scores a little (see [Usage](usage.md#limits-please-read)).
    - The first time, the page downloads the model (about 9 MB). After that, a 10-second clip takes a few seconds.
    - Examples marked **tricky** are ones the model gets *wrong*. Can you hear why?

<small>Example audio: Clink & Hamid Ahmad, [Zenodo 10.5281/zenodo.14213067](https://doi.org/10.5281/zenodo.14213067), CC-BY-4.0.</small>

??? note "Is this the same model as the Python version?"
    Yes. The browser runs the same YAMNet network (converted to TensorFlow.js) and the same trained classifier, exported by `python model/export_web.py`. On the example clips it gives the same answers as the Python demo, to within half a percent.

## The Python (Gradio) version

The same demo also exists as a Python app, which is handy for longer files and for the Hugging Face Space.

### Run it on your laptop

```bash
pip install -r demo/requirements.txt
python demo/app.py
```

Open <http://127.0.0.1:7860>. The first start downloads YAMNet's weights (15 MB). Microphone recording works on `localhost` and on Hugging Face (browsers only allow the mic on secure pages).

### Deploy to Hugging Face Spaces

1. Create a free account at [huggingface.co](https://huggingface.co) and a **New Space** (SDK: *Gradio*, hardware: *CPU basic*).
2. Build the Space folder and upload it:

```bash
python demo/prepare_space.py
pip install huggingface_hub
huggingface-cli login
huggingface-cli upload <your-username>/PrimateLM-audio build/space . --repo-type=space
```

The Space installs `requirements.txt`, downloads YAMNet on first start, and runs `demo/app.py`. Build takes a few minutes. On our 4-core test machine the model needs about 0.1 s for a 10-second clip and 0.25 s for a minute of audio (plus drawing the spectrogram); the free 2-core Space will be somewhat slower.
