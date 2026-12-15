"""Export the model so it can run INSIDE A WEB BROWSER (no server needed).

The docs website is "static" - GitHub Pages can only send files, it can't run
Python. So we convert everything the browser needs into files it can load:

  docs/assets/model/yamnet/        YAMNet's neural network in TensorFlow.js format
  docs/assets/model/mel.json       the mel filter matrix (spectrogram -> 64 mel bands)
  docs/assets/model/classifier.json our trained classifier (scaler + MLP weights)
  docs/assets/model/check.json     a test clip's expected numbers, so the JS can be checked

The JavaScript in docs/javascripts/primatelm.js then does the same maths as
model/embed.py + model/predict.py.

This needs the `tensorflowjs` package, which is best installed in its own
virtual environment (it wants a slightly different TensorFlow version):

    python3.11 -m venv .venv-web
    .venv-web/bin/pip install tensorflowjs==4.22.0 protobuf==6.31.1 scikit-learn==1.9.1 soundfile==0.14.0 scipy==1.17.1
    (protobuf 6.31.1 is needed because of a version clash inside tensorflowjs's dependencies)
    .venv-web/bin/python model/export_web.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # tensorflowjs works with Keras 2
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
import tensorflow as tf
import tensorflowjs as tfjs
from tf_keras import Model, layers

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import gate  # noqa: E402
from model.config import ARTIFACTS_DIR, LABEL_NAMES, ROOT  # noqa: E402
from model.embed import ensure_yamnet_weights, load_audio  # noqa: E402
from model.yamnet import params as yamnet_params  # noqa: E402
from model.yamnet import yamnet as yamnet_lib  # noqa: E402

OUT = ROOT / "docs" / "assets" / "model"


def export_yamnet(p) -> Model:
    """Build YAMNet WITHOUT its spectrogram front-end: input = one 0.96 s patch of
    log-mel spectrogram (96 frames x 64 bands), output = the 1,024-number embedding.
    The browser computes the spectrogram itself (simple maths, see primatelm.js)."""
    patch = layers.Input(shape=(p.patch_frames, p.patch_bands), name="patch")
    _scores, embedding = yamnet_lib.yamnet(patch, p)
    model = Model(patch, embedding, name="yamnet_embedding")
    # Load the pretrained weights by layer name (the 521-class head is unused but present).
    model.load_weights(str(ensure_yamnet_weights()), by_name=True)
    # YAMNet's layer names contain "/" (e.g. "layer1/conv/bn"). The converter saves
    # through HDF5, where "/" means "sub-folder", and weights get lost. So we rebuild
    # the same network with "_" instead of "/" in every name and copy the weights over.
    from tf_keras.models import clone_model

    def renamed(layer):
        cfg = layer.get_config()
        cfg["name"] = layer.name.replace("/", "_")
        return layer.__class__.from_config(cfg)

    clean = clone_model(model, clone_function=renamed)
    for src, dst in zip(model.layers, clean.layers):
        dst.set_weights(src.get_weights())
    model = clean
    # float16 halves the download (about 7 MB) with a negligible change in results.
    tfjs.converters.save_keras_model(model, str(OUT / "yamnet"), quantization_dtype_map={"float16": "*"})
    return model


def export_mel(p) -> None:
    """Save the 257 x 64 matrix that turns an FFT magnitude spectrum into mel bands,
    computed by TensorFlow itself so the browser matches Python exactly."""
    fft_len = 512
    mel = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=p.mel_bands, num_spectrogram_bins=fft_len // 2 + 1,
        sample_rate=p.sample_rate, lower_edge_hertz=p.mel_min_hz, upper_edge_hertz=p.mel_max_hz).numpy()
    (OUT / "mel.json").write_text(json.dumps({
        "sample_rate": p.sample_rate, "window": 400, "hop": 160, "fft": fft_len,
        "patch_frames": p.patch_frames, "patch_hop_frames": 48, "log_offset": p.log_offset,
        "matrix": np.round(mel, 7).tolist()}))


def yamnet_head_columns(columns: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """YAMNet's own last layer (1,024 -> 521 sound classes), but only the columns
    the "not an animal" gate needs, so the browser download stays small."""
    import h5py
    with h5py.File(ensure_yamnet_weights(), "r") as f:
        found = {}
        f.visititems(lambda n, o: found.setdefault(n.split("/")[-1], o[()]) if isinstance(o, h5py.Dataset) and "logits" in n else None)
    kernel = next(v for k, v in found.items() if k.startswith("kernel"))
    bias = next(v for k, v in found.items() if k.startswith("bias"))
    return kernel[:, columns], bias[columns]


def export_classifier() -> dict:
    """Save the StandardScaler + MLP weights (and the gate) as plain numbers."""
    bundle = joblib.load(ARTIFACTS_DIR / "classifier.joblib")
    pipe = bundle["model"]
    scaler, mlp = pipe.steps[0][1], pipe.steps[-1][1]
    assert isinstance(mlp, MLPClassifier) and mlp.activation == "relu"
    data = {
        "classes": list(map(str, mlp.classes_)),
        "label_names": {k: v for k, v in LABEL_NAMES.items()},
        "mean": np.round(scaler.mean_, 6).tolist(),
        "scale": np.round(scaler.scale_, 6).tolist(),
        "layers": [{"W": np.round(W, 7).tolist(), "b": np.round(b, 7).tolist()}
                   for W, b in zip(mlp.coefs_, mlp.intercepts_)],
        "window_seconds": bundle["window_seconds"], "hop_seconds": bundle["hop_seconds"],
    }
    thresholds = gate.load()
    if thresholds:
        cols = sorted({i for idx in gate.GROUPS.values() for i in idx})
        W, b = yamnet_head_columns(cols)
        data["gate"] = {
            "thresholds": thresholds, "names": gate.GROUP_NAMES,
            "groups": {g: [cols.index(i) for i in idx] for g, idx in gate.GROUPS.items()},  # positions in W/b
            "W": np.round(W, 6).tolist(), "b": np.round(b, 6).tolist(),
        }
    (OUT / "classifier.json").write_text(json.dumps(data))
    return bundle


def export_check(bundle) -> None:
    """Run the full PYTHON pipeline on one example clip and save the answers, so
    tools/check_web_model.mjs can confirm the browser version gives the same result."""
    from model.embed import YamnetEmbedder
    wave = load_audio(ROOT / "demo" / "examples" / "01_gibbon.flac")
    windows = YamnetEmbedder().windows(wave)
    probs = bundle["model"].predict_proba(np.stack([w.embedding for w in windows]))
    thresholds = gate.load()
    (OUT / "check.json").write_text(json.dumps({
        "file": "demo/examples/01_gibbon.flac",
        "first_window_embedding_head": np.round(windows[0].embedding[:8], 5).tolist(),
        "window_probs": np.round(probs, 5).tolist(),
        "window_not_animal": gate.apply(np.stack([w.scores for w in windows]), thresholds) if thresholds else None,
        "window_gate_scores": {g: np.round(v, 5).tolist() for g, v in gate.group_scores(np.stack([w.scores for w in windows])).items()},
        "classes": list(map(str, bundle["model"].classes_))}))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = yamnet_params.Params()
    export_yamnet(p)
    export_mel(p)
    bundle = export_classifier()
    export_check(bundle)
    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"Exported web model to {OUT} ({total:.1f} MB)")
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(OUT)}  {f.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
