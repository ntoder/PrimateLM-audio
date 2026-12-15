"""Shared settings for PrimateLM-audio.

Every part of the project (training, demo, robot) imports these values, so the
model always sees audio prepared in exactly the same way.
"""
from pathlib import Path

# ---- Folders -------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent        # the repo folder
DATA_DIR = ROOT / "data"                             # downloaded audio (git-ignored)
RAW_DIR = DATA_DIR / "raw"                           # unzipped dataset files
CACHE_DIR = DATA_DIR / "cache"                       # saved YAMNet embeddings
ARTIFACTS_DIR = ROOT / "model" / "artifacts"         # trained model + reports (committed)
YAMNET_DIR = DATA_DIR / "yamnet"                     # YAMNet weights (downloaded)
EXTRA_DIR = RAW_DIR / "extra"                        # extra primate species (download_extra.py)

# ---- Audio ---------------------------------------------------------------
SAMPLE_RATE = 16_000      # YAMNet expects 16,000 samples per second, mono
WINDOW_SECONDS = 2.0      # the model looks at 2 seconds at a time
HOP_SECONDS = 1.0         # sliding window step: 1 s = 50% overlap
DETECTION_THRESHOLD = 0.6 # below this confidence we say "uncertain"
MIN_WINDOWS_IN_A_ROW = 2  # a detection needs this many back-to-back windows (halves false alarms)

# ---- Dataset -------------------------------------------------------------
# Borneo loud-calls dataset, Clink & Hamid Ahmad, Zenodo, CC-BY-4.0.
ZENODO_RECORD = "14213067"
ZENODO_FILES = ["trainingclips.zip", "testclipsmaliau.zip"]

# Where the unzipped clips live. Each has one sub-folder per class.
TRAIN_CLIPS_DIR = RAW_DIR / "trainingclips" / "trainingclips"     # Danum Valley, 2018
EXTRA_TEST_DIR = RAW_DIR / "testclipsmaliau" / "testclipsmaliau"   # Maliau Basin, 2019 (different forest!)

# Dataset folder name -> short label used by the model.
FOLDER_TO_LABEL = {
    "female.gibbon": "gibbon",
    "long.argus": "great_argus",
    "hornbill.helmeted": "helmeted_hornbill",
    "hornbill.rhino": "rhinoceros_hornbill",
    "noise": "background",
}
# Extra primate species (model/download_extra.py): folder in data/raw/extra -> label
EXTRA_FOLDER_TO_LABEL = {
    "bonobo": "bonobo",
    "macaque": "macaque",
    "marmoset": "marmoset",
    "indri": "indri",
    "marmoset_noise": "background",
}
# Fixed order used everywhere (primates first, then birds, then background).
LABELS = ["gibbon", "bonobo", "macaque", "marmoset", "indri",
          "great_argus", "helmeted_hornbill", "rhinoceros_hornbill", "background"]

# Short label -> friendly name for the demo, docs and robot output.
LABEL_NAMES = {
    "gibbon": "Gibbon 🐒",
    "bonobo": "Bonobo / chimpanzee (great ape) 🦍",
    "macaque": "Macaque monkey 🐒",
    "marmoset": "Marmoset monkey 🐒",
    "indri": "Indri (lemur) 🐾",
    "great_argus": "Great argus pheasant (bird)",
    "helmeted_hornbill": "Helmeted hornbill (bird)",
    "rhinoceros_hornbill": "Rhinoceros hornbill (bird)",
    "background": "Background / no call",
}
PRIMATE_LABELS = {"gibbon", "bonobo", "macaque", "marmoset", "indri"}   # count as "primate detected"

# Short recordings (zoo/lab calls under 2 s) are placed into real rainforest
# background at a random loudness, so the model learns the CALL, not the room.
MIX_SNR_DB = (3.0, 30.0)   # call loudness above the background, in decibels
