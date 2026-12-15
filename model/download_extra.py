"""Download MORE primate species, so the model knows more than one primate.

The first dataset (download_data.py) only has one primate: the Northern grey
gibbon. That meant ANY other monkey sound was forced into "gibbon" or "no call".
This script adds openly licensed recordings of four more primates:

  bonobo     Bonobo Voice (zoo recordings of 35 bonobos)          CC-BY-4.0
  macaque    Rhesus macaque "coo" calls from 8 monkeys             CC0
  marmoset   MarmAudio (common marmosets in a lab colony)          CC-BY-4.0
  indri      Indri lemur roars from Madagascar rainforest          CC-BY-4.0

plus two small sets used only for TESTING (never for training):
  primavoice   500 ms clips of human voices, macaques, marmosets and non-vocal
               sounds, from a different lab -> do macaque/marmoset still work on
               somebody else's recordings? Does a human voice get rejected?
  chimpanzee   3 recordings of a wild chimpanzee in Uganda -> does a model that
               only heard bonobos recognise their close cousin?

Some of these archives are huge (the marmoset one is 59 GB!). We don't download
them whole: a zip file has a table of contents at its end, so we read that
table over the internet and then fetch only the few hundred clips we want.

Every license is checked against Zenodo before anything is downloaded.

Run from the repo folder:
    python model/download_extra.py
"""
from __future__ import annotations

import json
import random
import re
import shutil
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.config import DATA_DIR, EXTRA_DIR  # noqa: E402

HEADERS = {"User-Agent": "educational-bioacoustics-client/0.1 (python-urllib)"}
ALLOWED_LICENSES = {"cc-by-4.0", "cc-zero", "cc0-1.0"}
SEED = 42

# Each source: Zenodo record, file, which class, how to pick clips, how to group them.
# "group" = who/where the clip came from. Clips from the same group always stay in
# the same train/val/test split (same idea as "split by recording" in dataset.py).
SOURCES = [
    {"name": "bonobo", "record": "24280589", "file": "BonoboVoice1.0.0.zip", "label": "bonobo",
     "pattern": r"^calls/.+\.wav$", "per_group": 25, "total": 700,
     "group": lambda n: re.match(r"([A-Z]+)", Path(n).name).group(1)},          # bonobo's name code
    {"name": "macaque", "record": "4945428", "file": "Fukushima2015.zip", "label": "macaque",
     "pattern": r"^dataupload/[A-Z]+/.+\.wav$", "per_group": 85, "total": 700,
     "group": lambda n: n.split("/")[1]},                                      # monkey's name code
    {"name": "marmoset", "record": "17191682", "file": "Vocalizations.zip", "label": "marmoset",
     "pattern": r"^Vocalizations/.+\.flac$", "per_group": 12, "total": 700,
     "group": lambda n: n.split("/")[1]},                                      # recording batch
    {"name": "marmoset_noise", "record": "17191682", "file": "Noise_Examples.zip", "label": "background",
     "pattern": r"\.wav$", "per_group": 10, "total": 10,
     "group": lambda n: "marmoset_lab_noise"},
    {"name": "primavoice", "record": "15297317", "file": "Human_Macaque_Marmoset_NonVocal_Localizer.zip",
     "label": None, "pattern": r"Localizer/.+\.wav$", "per_group": 1000, "total": 1000,
     "group": lambda n: "primavoice"},
]
# Small records whose files are downloaded directly (not zips).
DIRECT = [
    {"name": "indri", "record": "18760471", "label": "indri",
     "group": lambda n: re.match(r"(.*_\d{4}-\d\d-\d\d_\d{6})", Path(n).stem).group(1)},  # one recording
    {"name": "chimpanzee", "record": "14726651", "label": "chimpanzee", "group": lambda n: "budongo"},
]


def record_meta(record: str) -> dict:
    req = urllib.request.Request(f"https://zenodo.org/api/records/{record}", headers=HEADERS)
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def check_license(meta: dict) -> dict:
    lic = (meta["metadata"].get("license") or {}).get("id", "unknown")
    title = meta["metadata"]["title"]
    print(f"\n{title[:80]}\n  license: {lic}   doi: {meta['doi']}")
    if lic not in ALLOWED_LICENSES:
        sys.exit(f"Stopping: license '{lic}' is not on our approved list.")
    return {"title": title, "creators": [c["name"] for c in meta["metadata"]["creators"]],
            "doi": meta["doi"], "license": lic, "url": f"https://zenodo.org/records/{meta['id']}"}


def pick(names: list[str], group_of, per_group: int, total: int) -> list[str]:
    """Choose clips fairly: at most `per_group` from each group, `total` overall,
    always the same choice (fixed random seed)."""
    rng = random.Random(SEED)
    by_group = defaultdict(list)
    for n in sorted(names):
        by_group[group_of(n)].append(n)
    chosen = []
    for g in sorted(by_group):
        items = by_group[g]
        rng.shuffle(items)
        chosen += items[:per_group]
    rng.shuffle(chosen)
    return sorted(chosen[:total])


def safe_name(group: str, member: str) -> str:
    return f"{group}__{re.sub(r'[^A-Za-z0-9._-]+', '_', Path(member).name)}"


def main() -> None:
    from remotezip import RemoteZip   # reads single files out of a zip on a web server

    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    credits = {}
    for src in SOURCES:
        info = check_license(record_meta(src["record"]))
        credits[src["name"]] = info
        out = EXTRA_DIR / src["name"]
        done_flag = out / ".complete"
        if done_flag.exists():
            print("  already downloaded")
            continue
        url = f"https://zenodo.org/api/records/{src['record']}/files/{src['file']}/content"
        with RemoteZip(url, headers=HEADERS) as z:
            names = [i.filename for i in z.infolist() if re.search(src["pattern"], i.filename)]
            chosen = pick(names, src["group"], src["per_group"], src["total"])
            print(f"  {len(names)} clips in archive -> downloading {len(chosen)}")
            out.mkdir(parents=True, exist_ok=True)
            for k, n in enumerate(chosen, 1):
                dest = out / safe_name(src["group"](n), n)
                if not dest.exists():
                    dest.write_bytes(z.read(n))
                if k % 100 == 0 or k == len(chosen):
                    print(f"\r  {k}/{len(chosen)}", end="", flush=True)
            print()
        done_flag.write_text("ok")

    for src in DIRECT:
        meta = record_meta(src["record"])
        credits[src["name"]] = check_license(meta)
        out = EXTRA_DIR / src["name"]
        out.mkdir(parents=True, exist_ok=True)
        for f in meta["files"]:
            if not f["key"].lower().endswith(".wav"):
                continue
            dest = out / safe_name(src["group"](f["key"]), f["key"])
            if not dest.exists():
                req = urllib.request.Request(f["links"]["self"], headers=HEADERS)
                with urllib.request.urlopen(req) as r, open(dest, "wb") as w:
                    shutil.copyfileobj(r, w)
        print(f"  {len(list(out.glob('*.wav')))} files")

    (DATA_DIR / "extra_dataset_info.json").write_text(json.dumps(credits, indent=2))
    print(f"\nDone. Extra audio is in {EXTRA_DIR}")


if __name__ == "__main__":
    main()
