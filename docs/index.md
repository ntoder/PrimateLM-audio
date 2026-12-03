# PrimateLM-audio

<div class="resource-links" markdown>
[:fontawesome-brands-github: Code](https://github.com/ntoder/PrimateLM-audio){target=_blank} <span class="sep">·</span>
[:material-database: Dataset](datasets.md) <span class="sep">·</span>
[:material-brain: Model](how_it_works.md) <span class="sep">·</span>
[:material-play-circle: Demo](demo.md)
</div>

<div class="plm-cta">
  <a class="plm-cta-main" href="demo/"><span class="plm-cta-icon">🎧</span><span><b>Try the demo</b><br><small>Upload, record or pick a sound. Is a gibbon calling?</small></span></a>
  <a href="call_library/"><span class="plm-cta-icon">📚</span><span><b>Listen to monkey calls</b><br><small>25 recordings and what they mean</small></span></a>
  <a href="how_it_works/"><span class="plm-cta-icon">🧠</span><span><b>How it works</b><br><small>The model, the data and how well it does</small></span></a>
</div>

## Updates

<div class="update-box">
  <span class="update-date">2026-12-03</span>
  Easier to use: the <a href="demo/">demo</a> now has three clear steps, drag-and-drop, a recording timer, a progress bar and a plain answer ("Gibbon heard at 0:07–0:13") with play buttons for each call. The <a href="call_library/">Call Library</a> has search and Monkeys / Apes / Lemurs filters.
</div>
<div class="update-box">
  <span class="update-date">2026-12-01</span>
  New <a href="call_library/">Call Library</a>: 25 openly licensed recordings of monkeys, apes and lemurs, each with a plain-English "translation" of what researchers think the call means, and the source it comes from.
</div>
<div class="update-box">
  <span class="update-date">2026-12-01</span>
  The <a href="demo/">Interactive Demo</a> now runs <b>directly on this website</b>: the model works inside your browser (TensorFlow.js), so you can upload, record or try examples with no server or account. It gives the same answers as the Python version.
</div>
<div class="update-box">
  <span class="update-date">2026-11-25</span>
  The <a href="demo/">Interactive Demo</a> (Gradio: upload or record audio, spectrogram, top-3, detection timeline) and the <a href="robot/">Raspberry Pi live detector</a> (stdout, MQTT, HTTP) are ready. Both were tested on recordings; the Pi itself is next.
</div>
<div class="update-box">
  <span class="update-date">2026-11-25</span>
  First model trained: YAMNet embeddings + a small MLP. On held-out recordings it labels <b>85% of clips correctly</b> (gibbon F1 0.82), and 80% in a forest it never heard. See <a href="how_it_works/#results">results</a> and <a href="examples/">examples</a>.
</div>
<div class="update-box">
  <span class="update-date">2026-11-24</span>
  Project started. The docs site skeleton is up. Dataset download, training and the live demo are next — see <a href="https://github.com/ntoder/PrimateLM-audio/blob/main/PROGRESS.md">PROGRESS.md</a> for where we are.
</div>

## Overview

PrimateLM-audio is a school robotics team project that listens to forest audio and says **which primate is calling, or that no primate is calling**. It is inspired by [NatureLM-audio](https://github.com/earthspecies/NatureLM-audio), a large audio-language model for bioacoustics. We can't train or host a model that big, so we built a small, honest version of the same idea: a pretrained audio model turns sound into numbers, and a small classifier we train ourselves turns those numbers into a label.

```mermaid
flowchart LR
    A[🎙️ Microphone<br/>or audio file] --> B[Resample to 16 kHz<br/>2-second windows]
    B --> C[Log-mel<br/>spectrogram]
    C --> D[YAMNet<br/>pretrained audio<br/>embedding model]
    D -->|1024-number<br/>embedding| E[Small classifier<br/>trained by us]
    E --> F[Label + confidence<br/>e.g. gibbon 0.93]
```

Key capabilities:

- **Primate call detection:** tells primate calls apart from other forest sounds and background noise, including a dedicated "no primate" class.
- **Runs on a laptop CPU:** no GPU needed for training or inference; the trained classifier file is small enough to ship with the demo.
- **Long recordings:** a sliding 2-second window turns a long file into a timeline of detections ("gibbon call at 0:04–0:06").
- **Try it in the browser:** the [demo](demo.md) runs right on this website. Upload or record audio and get a plain answer, a spectrogram and a timeline of calls.
- **Robot-ready:** a Raspberry Pi 4 script listens through a USB microphone and publishes detections over stdout, MQTT or HTTP.
- **Honest evaluation:** every number on this site comes from a held-out test set, with per-class scores and a confusion matrix.
