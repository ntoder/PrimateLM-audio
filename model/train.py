"""Train the PrimateLM-audio classifier from scratch and write an evaluation report.

Run from the repo folder (after `python model/download_data.py`):
    python model/train.py

Steps:
  1. Find all clips and split them 70/15/15 by recording (see dataset.py).
  2. Cut every clip into 2-second windows (1 s step) and get a YAMNet embedding
     for each window. This is the slow part (a few minutes), so results are
     cached in data/cache/ and reused next time.
  3. Train two small classifiers on the TRAIN windows:
       - logistic regression (straight-line boundaries)
       - a small MLP neural network (one hidden layer)
     and keep whichever scores better on the VALIDATION set.
  4. Score the chosen model ONCE on the TEST set, plus the extra Maliau test set
     from a different forest. Write model/artifacts/eval_report.md, metrics.json
     and confusion-matrix images.
  5. Save the classifier to model/artifacts/classifier.joblib.
"""
from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import evaluate as ev  # noqa: E402
from model.config import (ARTIFACTS_DIR, CACHE_DIR, DATA_DIR, HOP_SECONDS, LABEL_NAMES,  # noqa: E402
                          LABELS, MIX_SNR_DB, PRIMATE_LABELS, SAMPLE_RATE, WINDOW_SECONDS)
from model.dataset import (SEED, Clip, extra_species_clips, generalisation_clips,  # noqa: E402
                           maliau_clips, split_by_recording, training_clips)
from model.embed import YamnetEmbedder, load_audio  # noqa: E402
from model import gate  # noqa: E402


# ---------------------------------------------------------------------------
# Step 2: embeddings (with a cache so re-running is fast)
# ---------------------------------------------------------------------------
_EMBEDDER: YamnetEmbedder | None = None


def get_embedder() -> YamnetEmbedder:
    """Load YAMNet only once, and only if we actually need it."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = YamnetEmbedder()
    return _EMBEDDER


class NoisePool:
    """Rainforest background clips used to place short zoo/lab calls into a
    realistic sound scene. Each split uses ONLY its own background clips, so no
    test audio sneaks into training."""

    def __init__(self, clips: list[Clip], max_clips: int = 60):
        bg = [c for c in clips if c.label == "background" and not c.mix and "trainingclips" in str(c.path)]
        rng = np.random.default_rng(SEED)
        self.paths = [bg[i].path for i in rng.permutation(len(bg))[:max_clips]] if bg else []
        self._cache: dict = {}

    def segment(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if not self.paths:
            return np.zeros(n, np.float32)
        p = self.paths[rng.integers(len(self.paths))]
        if p not in self._cache:
            self._cache[p] = load_audio(p)
        w = self._cache[p]
        if len(w) < n:
            w = np.tile(w, n // max(len(w), 1) + 1)
        start = rng.integers(0, len(w) - n + 1)
        return w[start:start + n].astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def mixed_wave(clip: Clip, pool: NoisePool) -> np.ndarray:
    """Place a call into rainforest background at a random loudness (3-30 dB
    above the background). Short calls get a 2-second scene with the call at a
    random position. Always the same result for the same clip (seeded)."""
    rng = np.random.default_rng(zlib.crc32(clip.path.name.encode()) + SEED)
    call = load_audio(clip.path)
    call = call - call.mean()
    n = max(len(call), int(WINDOW_SECONDS * SAMPLE_RATE))
    out = pool.segment(n, rng)
    at = rng.integers(0, n - len(call) + 1)
    snr = rng.uniform(*MIX_SNR_DB)
    # loudness of the call itself: use its loudest 50 ms parts, not the silent gaps
    frames = call[: len(call) // 800 * 800].reshape(-1, 800) if len(call) >= 800 else call[None]
    call_level = np.sqrt(np.mean(np.sort(np.mean(frames ** 2, axis=1))[-max(1, len(frames) // 2):])) + 1e-9
    noise = out * (call_level / (rms(out) * 10 ** (snr / 20)))
    noise[at:at + len(call)] += call
    peak = np.abs(noise).max()
    return (noise / peak * rng.uniform(0.2, 0.9)).astype(np.float32) if peak > 0 else noise


def embed_clips(clips: list[Clip], name: str, pool: NoisePool | None = None):
    """Return (X, y, clip_id, S): one row per 2-second window.
    X = embeddings (n_windows, 1024), y = label of the clip the window came from,
    clip_id = index of that clip in `clips` (used to combine windows per clip),
    S = YAMNet's own scores for the classes our "not an animal" gate watches."""
    cache = CACHE_DIR / f"v2_{name}_w{WINDOW_SECONDS}_h{HOP_SECONDS}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        if list(d["paths"]) == [str(c.path) for c in clips]:
            print(f"  using cached embeddings: {cache.name}")
            return d["X"], d["y"], d["clip_id"], d["S"]

    embedder = get_embedder()
    X, y, clip_id, S = [], [], [], []
    t0 = time.time()
    for i, clip in enumerate(clips):
        wave = mixed_wave(clip, pool) if (clip.mix and pool is not None) else load_audio(clip.path)
        for w in embedder.windows(wave):
            X.append(w.embedding); y.append(clip.label); clip_id.append(i); S.append(w.scores)
        if (i + 1) % 200 == 0 or i + 1 == len(clips):
            print(f"  {name}: {i + 1}/{len(clips)} clips ({time.time() - t0:.0f}s)")
    X, y, clip_id = np.array(X, dtype=np.float32), np.array(y), np.array(clip_id)
    S = np.array(S, dtype=np.float16)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y, clip_id=clip_id, S=S, paths=np.array([str(c.path) for c in clips]))
    return X, y, clip_id, S


# ---------------------------------------------------------------------------
# Step 3: the two candidate classifiers
# ---------------------------------------------------------------------------
def balanced(X, y):
    """Repeat windows of rare classes so every class has about as many training
    windows as the biggest one (the MLP has no class_weight option)."""
    rng = np.random.default_rng(SEED)
    classes, counts = np.unique(y, return_counts=True)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), counts.max(), replace=True) for c in classes])
    return X[idx], y[idx]


class BalancedMLP(MLPClassifier):
    """An MLP that trains on class-balanced data (see balanced())."""

    def fit(self, X, y):
        return super().fit(*balanced(X, np.asarray(y)))


def candidates():
    """Both models first standardise each of the 1,024 numbers (mean 0, std 1),
    which helps them train. Both give rare classes (like the indri) as much
    weight as common ones."""
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000, random_state=SEED)),
        "mlp": make_pipeline(
            StandardScaler(),
            BalancedMLP(hidden_layer_sizes=(256,), alpha=1e-2, early_stopping=True,
                        max_iter=300, random_state=SEED)),
    }


def false_alarm_table(model, X, y, clip_id) -> list[dict]:
    """For the robot: how often does BACKGROUND audio trigger a detection, and how
    many primate windows do we catch, at different confidence thresholds?
    'two_in_a_row' requires two back-to-back windows from the same clip with the
    same label, like model/predict.py does."""
    probs = model.predict_proba(X)
    top, conf = model.classes_[probs.argmax(1)], probs.max(1)
    bg = y == "background"
    prim = np.isin(y, list(PRIMATE_LABELS))
    same_as_prev = np.r_[False, (top[1:] == top[:-1]) & (clip_id[1:] == clip_id[:-1])]
    rows = []
    for th in (0.6, 0.8, 0.9):
        fa = bg & (top != "background") & (conf >= th)
        fa2 = fa & np.r_[False, fa[:-1]] & same_as_prev
        rows.append({"threshold": th,
                     "false_alarm_single": float(fa.sum() / max(bg.sum(), 1)),
                     "false_alarm_two_in_a_row": float(fa2.sum() / max(bg.sum(), 1)),
                     "primate_window_recall": float(((top == y) & (conf >= th) & prim).sum() / max(prim.sum(), 1))})
    return rows


def evaluate_set(model, X, y, clip_id, clips):
    """Score at two levels: every 2-second window, and every whole clip."""
    probs = model.predict_proba(X)
    classes = model.classes_
    win_pred = classes[probs.argmax(axis=1)]
    ids, clip_pred = ev.clip_predictions(probs, clip_id, classes)
    clip_true = np.array([clips[i].label for i in ids])
    present = [l for l in LABELS if l in set(clip_true)]
    return {
        "window": ev.scores(list(y), list(win_pred), present),
        "clip": ev.scores(list(clip_true), list(clip_pred), present),
        "_clip_true": clip_true, "_clip_pred": clip_pred, "_clip_ids": ids,
        "_probs": probs,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ---- Step 1: clips and split
    print("1) Finding clips and splitting by recording / by animal ...")
    all_clips = training_clips() + extra_species_clips()
    splits = split_by_recording(all_clips)
    extra = maliau_clips()
    gen = generalisation_clips()
    sets = {**splits, "maliau": extra, "primavoice": gen["primavoice"], "chimpanzee": gen["chimpanzee"]}
    for name, cl in sets.items():
        counts = {l: sum(c.label == l for c in cl) for l in sorted({c.label for c in cl})}
        print(f"  {name:10s} {len(cl):5d} clips  {counts}")

    # ---- Step 2: embeddings (short zoo/lab calls are placed into forest background
    # from the SAME split; the extra test sets use test-split background)
    print("2) Computing YAMNet embeddings for 2-second windows ...")
    pools = {n: NoisePool(splits[n]) for n in splits}
    pools.update({"maliau": None, "primavoice": pools["test"], "chimpanzee": None})
    data = {name: embed_clips(cl, name, pools[name]) for name, cl in sets.items()}

    # ---- Step 3: train both candidates, pick the best on validation
    print("3) Training classifiers ...")
    Xtr, ytr, _, Str = data["train"]
    best_name, best_model, best_f1, val_results = None, None, -1.0, {}
    for name, model in candidates().items():
        model.fit(Xtr, ytr)
        r = evaluate_set(model, *data["val"][:3], splits["val"])
        val_results[name] = {"window": r["window"], "clip": r["clip"]}
        f1 = r["clip"]["macro_f1"]
        print(f"  {name:20s} val clip macro-F1 = {f1:.3f}   val window accuracy = {r['window']['accuracy']:.3f}")
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1
    print(f"  -> keeping {best_name}")

    # ---- Step 3b: the "is this even an animal?" gate, tuned on TRAINING windows only
    thresholds = gate.tune_thresholds(Str.astype(np.float32))
    gate.save(thresholds)
    print("  gate thresholds:", {k: round(v, 3) for k, v in thresholds.items()})

    # ---- Step 4: final scores on test sets (used ONCE, never for choosing)
    print("4) Scoring on the held-out test sets ...")
    test = evaluate_set(best_model, *data["test"][:3], splits["test"])
    mal = evaluate_set(best_model, *data["maliau"][:3], extra)
    for name, r in [("test", test), ("maliau", mal)]:
        print(f"  {name:6s} clip accuracy {r['clip']['accuracy']:.3f}  macro-F1 {r['clip']['macro_f1']:.3f}"
              f" | window accuracy {r['window']['accuracy']:.3f}  macro-F1 {r['window']['macro_f1']:.3f}")
    generalisation = generalisation_results(best_model, data, sets, thresholds)
    gate_test = gate_rates(data["test"][3], data["test"][1], thresholds)
    print("  other-lab clips:", json.dumps(generalisation["summary"]))
    print("  gate on test animals:", json.dumps(gate_test))

    ev.plot_confusion(test["_clip_true"], test["_clip_pred"], LABELS,
                      "Test set - per clip", ARTIFACTS_DIR / "confusion_matrix.png")
    ev.plot_confusion(mal["_clip_true"], mal["_clip_pred"], LABELS,
                      "Maliau Basin (new forest) - per clip", ARTIFACTS_DIR / "confusion_matrix_maliau.png")

    # ---- Step 5: save model + reports
    joblib.dump({
        "model": best_model, "model_type": best_name, "labels": LABELS,
        "label_names": LABEL_NAMES, "window_seconds": WINDOW_SECONDS, "hop_seconds": HOP_SECONDS,
    }, ARTIFACTS_DIR / "classifier.joblib", compress=3)

    def public(r):  # drop the helper arrays that start with "_"
        return {k: v for k, v in r.items() if not k.startswith("_")}

    def info(f):
        p = DATA_DIR / f
        return json.loads(p.read_text()) if p.exists() else {}

    metrics = {
        "model_type": best_name, "dataset": info("dataset_info.json"), "extra_datasets": info("extra_dataset_info.json"),
        "split_counts": {n: {l: sum(c.label == l for c in cl) for l in LABELS}
                         for n, cl in [*splits.items(), ("maliau", extra)]},
        "window_counts": {n: int(len(d[0])) for n, d in data.items()},
        "validation": val_results, "test": public(test), "maliau": public(mal),
        "generalisation": generalisation, "gate": {"thresholds": thresholds, "test_animals": gate_test},
        "false_alarms": {"test": false_alarm_table(best_model, *data["test"][:3]),
                         "maliau": false_alarm_table(best_model, *data["maliau"][:3])},
        "train_seconds": round(time.time() - t_start),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ARTIFACTS_DIR / "eval_report.md").write_text(make_report(metrics))

    # Save which test clips were used, so make_examples.py can pick honest examples.
    np.savez(ARTIFACTS_DIR / "test_predictions.npz",
             paths=np.array([str(splits["test"][i].path.relative_to(DATA_DIR)) for i in test["_clip_ids"]]),
             true=test["_clip_true"], pred=test["_clip_pred"],
             mix=np.array([splits["test"][i].mix for i in test["_clip_ids"]]))
    size_kb = (ARTIFACTS_DIR / "classifier.joblib").stat().st_size / 1024
    print(f"5) Saved classifier ({size_kb:.0f} KB) and report to {ARTIFACTS_DIR}")
    print(f"Done in {time.time() - t_start:.0f}s")


def gate_rates(S, y, thresholds) -> dict:
    """Share of windows the gate rejects as 'not an animal', per true label."""
    rejected = np.array([g is not None for g in gate.apply(S.astype(np.float32), thresholds)])
    return {l: float(rejected[y == l].mean()) for l in sorted(set(y))}


def generalisation_results(model, data, sets, thresholds) -> dict:
    """Recordings from other labs / the wild, never used for training or choosing."""
    out = {"primavoice": {}, "chimpanzee": {}}
    X, y, cid, S = data["primavoice"]
    probs = model.predict_proba(X)
    ids, clip_pred = ev.clip_predictions(probs, cid, model.classes_)
    clip_true = np.array([sets["primavoice"][i].label for i in ids])
    rejected = np.array([g is not None for g in gate.apply(S.astype(np.float32), thresholds)])
    clip_rejected = np.array([rejected[cid == i].mean() >= 0.5 for i in ids])
    for cat in ("macaque", "marmoset", "human", "nonvocal"):
        m = clip_true == cat
        preds = clip_pred[m]
        out["primavoice"][cat] = {
            "clips": int(m.sum()),
            "correct_species": float((preds == cat).mean()) if cat in LABELS else None,
            "said_some_primate": float(np.isin(preds, list(PRIMATE_LABELS)).mean()),
            "rejected_by_gate": float(clip_rejected[m].mean()),
            "predictions": {k: int(v) for k, v in zip(*np.unique(preds, return_counts=True))},
        }
    Xc, yc, cidc, Sc = data["chimpanzee"]
    pc = model.predict_proba(Xc)
    ids_c, pred_c = ev.clip_predictions(pc, cidc, model.classes_)
    out["chimpanzee"] = {"clips": len(ids_c), "predictions": {k: int(v) for k, v in zip(*np.unique(pred_c, return_counts=True))},
                         "window_top": {k: int(v) for k, v in zip(*np.unique(model.classes_[pc.argmax(1)], return_counts=True))}}
    pv = out["primavoice"]
    out["summary"] = {
        "macaque_correct": pv["macaque"]["correct_species"], "marmoset_correct": pv["marmoset"]["correct_species"],
        "human_rejected": pv["human"]["rejected_by_gate"], "nonvocal_rejected": pv["nonvocal"]["rejected_by_gate"],
        "chimp_as_great_ape": out["chimpanzee"]["predictions"].get("bonobo", 0) / max(out["chimpanzee"]["clips"], 1),
    }
    return out


def pct_or_dash(x) -> str:
    """0.75 -> '75%', None -> '-'"""
    return "-" if x is None else f"{x:.0%}"


def make_report(m: dict) -> str:
    """Write the human-readable evaluation report (Markdown)."""
    t, mal, g = m["test"], m["maliau"], m["generalisation"]
    split_rows = "\n".join(
        f"| {n} | " + " | ".join(str(m["split_counts"][n][l]) for l in LABELS)
        + f" | {sum(m['split_counts'][n].values())} | {m['window_counts'][n]} |"
        for n in ["train", "val", "test", "maliau"])
    val_rows = "\n".join(
        f"| {n} | {v['clip']['macro_f1']:.3f} | {v['clip']['accuracy']:.3f} | {v['window']['accuracy']:.3f} |"
        for n, v in m["validation"].items())
    fa_rows = "\n".join(
        f"| {name} | {r['threshold']} | {r['false_alarm_single']:.1%} | {r['false_alarm_two_in_a_row']:.1%} "
        f"| {r['primate_window_recall']:.1%} |"
        for name in ("test", "maliau") for r in m["false_alarms"][name])
    srcs = "\n".join(f"- **{k}:** {v['title']} - {', '.join(v['creators'][:3])}{' et al.' if len(v['creators']) > 3 else ''}, "
                     f"[doi:{v['doi']}](https://doi.org/{v['doi']}), {v['license']}" for k, v in m["extra_datasets"].items())
    pv_rows = "\n".join(
        f"| {cat} | {r['clips']} | {pct_or_dash(r['correct_species'])} "
        f"| {r['said_some_primate']:.0%} | {r['rejected_by_gate']:.0%} | {', '.join(f'{k} {v}' for k, v in r['predictions'].items())} |"
        for cat, r in g["primavoice"].items())
    gate_rows = "\n".join(f"| {l} | {r:.1%} |" for l, r in m["gate"]["test_animals"].items())
    th_rows = ", ".join(f"{k} {v:.2f}" for k, v in m["gate"]["thresholds"].items())
    return f"""# Evaluation report

Generated by `python model/train.py`. All numbers are on data the model never trained on.

**Chosen model:** `{m['model_type']}` on top of frozen YAMNet embeddings (2-second windows, 1-second hop).

## Data

- **Borneo:** {m['dataset'].get('title', '?')} - {', '.join(m['dataset'].get('creators', []))},
  DOI {m['dataset'].get('doi', '?')}, license {m['dataset'].get('license', '?')}. Gibbon, three birds, background.
{srcs}

Splits keep every field recording, and every individual zoo/lab animal, in ONE split.
Short zoo/lab calls are placed into rainforest background from the same split at a
random loudness (3-30 dB above the background). `maliau` is a separate Borneo test
set from a different forest, recorded a year later.

| Split | {' | '.join(LABELS)} | Clips | Windows |
|---|{'---|' * len(LABELS)}---|---|
{split_rows}

## Model selection (validation set)

| Model | Clip macro-F1 | Clip accuracy | Window accuracy |
|---|---|---|---|
{val_rows}

## Test set (same sources as training, different recordings / animals)

| Level | Accuracy | Macro-F1 |
|---|---|---|
| Per clip (average of its windows) | **{t['clip']['accuracy']:.3f}** | **{t['clip']['macro_f1']:.3f}** |
| Per 2-second window | {t['window']['accuracy']:.3f} | {t['window']['macro_f1']:.3f} |

Per-class scores (per clip):

{ev.markdown_table(t['clip'], LABEL_NAMES)}

![Confusion matrix](confusion_matrix.png)

## Recordings from somewhere else (the honest test)

**PrimaVoice** (Bodin et al. 2025, CC-BY-4.0): 500 ms clips from *different labs*,
placed into forest background like the training calls. Human voices and non-vocal
sounds should be rejected by the "not an animal" gate.

| Category | Clips | Right species | Said "some primate" | Rejected as "not an animal" | Predictions |
|---|---|---|---|---|---|
{pv_rows}

**Wild chimpanzee** (Budongo, Uganda; {g['chimpanzee']['clips']} recordings): the model only ever heard zoo bonobos.
Clip predictions: {g['chimpanzee']['predictions']}; per-window top labels: {g['chimpanzee']['window_top']}.

## Extra test - Maliau Basin (new forest, never seen)

| Level | Accuracy | Macro-F1 |
|---|---|---|
| Per clip | **{mal['clip']['accuracy']:.3f}** | **{mal['clip']['macro_f1']:.3f}** |
| Per 2-second window | {mal['window']['accuracy']:.3f} | {mal['window']['macro_f1']:.3f} |

{ev.markdown_table(mal['clip'], LABEL_NAMES)}

![Confusion matrix Maliau](confusion_matrix_maliau.png)

## The "is this even an animal?" gate

YAMNet's own sound labels (speech, music, pets, machines). Thresholds, tuned so at
most 1% of TRAINING animal/forest windows are rejected: {th_rows}.
Share of TEST windows wrongly rejected, per true label:

| True label | Rejected as "not an animal" |
|---|---|
{gate_rows}

## Detection settings (for the demo and robot)

Share of BACKGROUND 2-second windows that would wrongly trigger a detection, and
share of primate windows correctly caught, at each confidence threshold.

| Test set | Threshold | False alarms (1 window) | False alarms (2 in a row) | Primate windows caught |
|---|---|---|---|---|
{fa_rows}

We use threshold 0.6 with 2 windows in a row by default.

## Caveats

- Window labels are inherited from the clip: a 2-second window inside a "gibbon"
  clip may actually be a pause between calls, so window scores are pessimistic.
- Bonobo, macaque and marmoset calls come from zoos and labs, the gibbon and birds
  from wild Borneo forest. Placing the zoo calls into forest background helps, but
  the model can still partly learn "where was this recorded" instead of "who is calling".
  The PrimaVoice and chimpanzee tests above show how well it carries over.
- The indri class has few recordings, so its scores swing a lot.
- Many primates are NOT in the model (howler monkeys, capuchins, baboons...). They will be
  called the closest known class, or "background".
"""


if __name__ == "__main__":
    main()
