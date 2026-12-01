# Interactive Demo

## Try PrimateLM-audio — right here

Upload a recording, record with your microphone, or click an example. **The model runs inside your browser**: nothing is uploaded anywhere, and no server or account is needed. The first analysis downloads the model (about 9 MB); after that it's instant.

<div id="plm-demo">
  <div class="plm-row">
    <label class="plm-upload">📁 Upload audio<input class="plm-file" type="file" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a"></label>
    <button class="plm-record">🎙️ Record</button>
    <button class="plm-analyse" disabled>Analyse</button>
  </div>
  <div class="plm-row" aria-label="Example clips">
    <small>Examples from the test set (5 right, 5 wrong):</small>
    <button class="plm-example" data-src="../assets/examples/01_gibbon.flac">gibbon #01</button>
    <button class="plm-example" data-src="../assets/examples/02_gibbon.flac">gibbon #02</button>
    <button class="plm-example" data-src="../assets/examples/03_great_argus.flac">great argus #03</button>
    <button class="plm-example" data-src="../assets/examples/04_great_argus.flac">great argus #04</button>
    <button class="plm-example" data-src="../assets/examples/05_helmeted_hornbill.flac">helmeted hornbill #05</button>
    <button class="plm-example" data-src="../assets/examples/06_helmeted_hornbill.flac">helmeted hornbill #06</button>
    <button class="plm-example" data-src="../assets/examples/07_rhinoceros_hornbill.flac">rhinoceros hornbill #07</button>
    <button class="plm-example" data-src="../assets/examples/08_rhinoceros_hornbill.flac">rhinoceros hornbill #08</button>
    <button class="plm-example" data-src="../assets/examples/09_background.flac">background #09</button>
    <button class="plm-example" data-src="../assets/examples/10_background.flac">background #10</button>
  </div>
  <audio controls hidden></audio>
  <div class="plm-row plm-settings">
    <label>Confidence threshold <input class="plm-threshold" type="range" min="0.3" max="0.95" step="0.05" value="0.6"> <span class="plm-threshold-val">60%</span></label>
    <label>Windows in a row <select class="plm-minwin"><option>1</option><option selected>2</option><option>3</option><option>4</option></select></label>
  </div>
  <div class="plm-status" role="status">Pick some audio to start.</div>
  <div class="plm-results" hidden>
    <h4>Top 3 for the whole recording</h4>
    <div class="plm-top3"></div>
    <h4>Spectrogram <small>(green bars = detections)</small></h4>
    <canvas class="plm-spec"></canvas>
    <h4>Timeline</h4>
    <ul class="plm-timeline"></ul>
    <details><summary>Every 2-second window</summary>
      <table class="plm-windows"><thead><tr><th>Time</th><th>Top label</th><th>Confidence</th></tr></thead><tbody></tbody></table>
    </details>
  </div>
</div>

<small>Example audio: Clink & Hamid Ahmad, [Zenodo 10.5281/zenodo.14213067](https://doi.org/10.5281/zenodo.14213067), CC-BY-4.0.</small>

!!! note "Same model as the Python version"
    The browser runs the same YAMNet network (converted to TensorFlow.js) and the same trained classifier, exported by `python model/export_web.py`. On the example clips it gives the same answers as the Python demo. Audio from other sample rates is resampled by your browser, which can shift scores by a percent or two.

## How to use it

1. **Load audio:** upload a WAV, FLAC or MP3 file, record from your microphone, or click one of the 10 example clips.
2. **Press Analyse** (examples analyse automatically).
3. **Top 3:** the three most likely labels for the whole recording. This is the average over all 2-second windows.
4. **Spectrogram:** a picture of the sound (time left to right, pitch bottom to top, loudness as brightness). Green bars along the top mark detections. Gibbon great calls show up as bright, rising and falling lines in the lower part.
5. **Timeline:** for longer recordings, a list like *"Northern grey gibbon at 0:07–0:13"*. A detection needs the confidence threshold in at least 2 windows in a row (both adjustable above).

!!! tip "Use WAV or FLAC if you can"
    MP3 compression measurably changes the model's scores (see [Usage](usage.md#limits-please-read)).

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
