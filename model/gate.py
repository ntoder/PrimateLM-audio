"""The "is this even an animal?" check.

Our classifier only knows a handful of animals. If you play it your own voice, a
song or a dog barking, it still has to pick one of them, so it says something
silly like "gibbon". To avoid that, we also look at YAMNet's OWN answer. YAMNet
was trained by Google on two million YouTube clips and knows 521 everyday sound
types: speech, music, dogs, cars, typing...

If YAMNet is confident the sound is one of the everyday (non-wildlife) types
below, we report that ("Human voice - not an animal") instead of a primate.

How confident is "confident"? Some primate calls can look a bit like speech or
screaming to YAMNet. train.py measures how often each group fires on our own
animal recordings and picks a threshold for each group where it almost never
fires on real animals (at most 1% of windows). Those thresholds are saved in
model/artifacts/gate.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# YAMNet class numbers (see model/yamnet/yamnet_class_map.csv) for each group.
# Screams, shouts, cries, grunts and pants are deliberately NOT here: monkeys
# and apes make those too.
GROUPS = {
    "human_voice": [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 24, 25, 26, 27, 28, 29, 30, 31, 32, 35],
    "music": [132, 133, 134, 135, 137, 138, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,
              162, 163, 164, 165, 166, 167, 168, 169, 170, 177, 183, 184, 185, 186, 189, 190, 196, 197, 198],
    "pet_or_farm_animal": list(range(68, 103)),
    "machine_or_vehicle": [294, 300, 301, 302, 310, 315, 320, 321, 322, 323, 329, 330, 331, 333, 337, 340, 341,
                           342, 343, 346, 348, 353, 358, 362, 363, 371, 378, 379, 380, 382, 383, 384, 385, 389,
                           390, 392, 400, 401, 405, 406, 407, 409, 412, 413, 418, 419, 518, 519],
}
GROUP_NAMES = {
    "human_voice": "Human voice (not an animal) 🗣️",
    "music": "Music (not an animal) 🎵",
    "pet_or_farm_animal": "Pet or farm animal (not a primate) 🐕",
    "machine_or_vehicle": "Machine or vehicle (not an animal) 🚗",
}
MIN_THRESHOLD = 0.25        # never fire below this YAMNet score
MAX_ANIMAL_FIRE_RATE = 0.01  # at most 1% of our animal windows may be rejected
GATE_FILE = Path(__file__).resolve().parent / "artifacts" / "gate.json"


def group_scores(scores: np.ndarray) -> dict[str, np.ndarray]:
    """scores: (n_windows, 521) YAMNet scores -> {group: (n_windows,) best score in that group}."""
    scores = np.atleast_2d(np.asarray(scores, dtype=np.float32))
    return {g: scores[:, idx].max(axis=1) for g, idx in GROUPS.items()}


def tune_thresholds(animal_scores: np.ndarray) -> dict[str, float]:
    """Pick each group's threshold so that it rejects at most 1% of windows of
    real animal / forest audio (from the TRAINING split only)."""
    out = {}
    for g, s in group_scores(animal_scores).items():
        out[g] = float(max(MIN_THRESHOLD, np.quantile(s, 1 - MAX_ANIMAL_FIRE_RATE)))
    return out


def apply(scores: np.ndarray, thresholds: dict[str, float]) -> list[str | None]:
    """For each window: the rejected group's name, or None if it may be an animal.
    If several groups fire, the one furthest above its threshold wins."""
    gs = group_scores(scores)
    n = len(next(iter(gs.values())))
    out: list[str | None] = []
    for i in range(n):
        margin = {g: gs[g][i] / thresholds[g] for g in GROUPS}
        best = max(margin, key=margin.get)
        out.append(best if margin[best] >= 1.0 else None)
    return out


def save(thresholds: dict[str, float]) -> None:
    GATE_FILE.write_text(json.dumps({"thresholds": thresholds, "groups": GROUPS, "names": GROUP_NAMES}, indent=2))


def load() -> dict[str, float] | None:
    return json.loads(GATE_FILE.read_text())["thresholds"] if GATE_FILE.exists() else None
