"""Build the "Call Library" page: primate sounds and what researchers think they mean.

    python tools/build_call_library.py

For every entry in CALLS below, this script:
  1. asks Wikimedia Commons for the file's license and author, and STOPS if the
     license isn't one we accept (so we never publish audio we may not use),
  2. links the recording straight from Wikimedia Commons (an MP3 copy that
     Commons makes of every audio file, plus the original as a backup), so
     visitors' browsers stream it from Wikimedia - nothing is copied into our repo,
  3. writes docs/call_library.md with a card per call. The spectrogram is drawn
     live in the browser when someone presses play (docs/javascripts/library_ui.js).

If the Wikimedia API is busy, the script falls back to tools/call_library_sources.json,
a dated snapshot of the same license/author information.

About "translations": monkeys don't have words we can translate. What we CAN
say is what situation a call is given in, as published by researchers who
watched the animals (e.g. Campbell's monkeys give "krak" after seeing a
leopard). Every meaning below names its source. When the source of a recording
doesn't say what kind of call it is, we say "unknown" instead of guessing.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent

OUT_DIR = ROOT / "docs" / "assets" / "library"
PAGE = ROOT / "docs" / "call_library.md"
SNAPSHOT = ROOT / "tools" / "call_library_sources.json"
API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "educational-bioacoustics-client/0.1 (python-urllib)"
ALLOWED = {"CC0", "Public domain", "CC BY 2.5", "CC BY 3.0", "CC BY 4.0", "CC BY-SA 3.0", "CC BY-SA 4.0"}
MAX_SECONDS = 30

# ---------------------------------------------------------------------------
# Sources for the meanings
# ---------------------------------------------------------------------------
SRC = {
    "ouattara2009": ("Ouattara, Lemasson & Zuberbühler (2009). Campbell's monkeys use affixation to alter call meaning. PLOS ONE.",
                     "https://doi.org/10.1371/journal.pone.0007808"),
    "schel2013": ("Schel et al. (2013). Chimpanzee alarm call production meets key criteria for intentionality. PLOS ONE.",
                  "https://doi.org/10.1371/journal.pone.0076674"),
    "fedurek2017": ("Fedurek, Zuberbühler & Semple (2017). Trade-offs in the production of animal vocal sequences: insights from the structure of wild chimpanzee pant hoots. Frontiers in Zoology. (Source of this recording.)",
                    "https://doi.org/10.1186/s12983-017-0235-8"),
    "macedonia1993": ("Macedonia (1993). The vocal repertoire of the ringtailed lemur (Lemur catta). Folia Primatologica 61: 186–217.",
                      "https://doi.org/10.1159/000156749"),
    "howler": ("Oliveira & Ades (2004). Long-distance calls in Neotropical primates. Anais da Academia Brasileira de Ciências 76: 393–398.",
               "https://www.scielo.br/j/aabc/a/3sdDbcxkKHVTBNnphsWrxKP/?lang=en"),
    "seyfarth1980": ("Seyfarth, Cheney & Marler (1980). Monkey responses to three different alarm calls. Science 210: 801–803.",
                     "https://doi.org/10.1126/science.7433999"),
    "gibbon_song": ("Clarke, Reichard & Zuberbühler (2006). The syntax and meaning of wild gibbon songs. PLOS ONE.",
                    "https://doi.org/10.1371/journal.pone.0000073"),
    "uploader": ("Description by the recordist on Wikimedia Commons.", None),
}

# ---------------------------------------------------------------------------
# The library. group, species, call name, Commons file, translation, details, sources
# ---------------------------------------------------------------------------
CALLS = [
    # ---- Campbell's monkey: the best-understood "vocabulary" of any monkey
    dict(group="Monkeys", species="Campbell's monkey", latin="Cercopithecus campbelli", call="“Krak”",
         file="Campbell's-Monkeys-Use-Affixation-to-Alter-Call-Meaning-pone.0007808.s003.ogg",
         translation="“Leopard!”",
         details="Given only after detecting a leopard.", sources=["ouattara2009"]),
    dict(group="Monkeys", species="Campbell's monkey", latin="Cercopithecus campbelli", call="“Krak-oo”",
         file="Campbell's-Monkeys-Use-Affixation-to-Alter-Call-Meaning-pone.0007808.s004.ogg",
         translation="“Watch out, something's up.”",
         details="A general alert given to almost any disturbance. Adding “-oo” to “krak” makes the meaning broader, a bit like a suffix in human language.",
         sources=["ouattara2009"]),
    dict(group="Monkeys", species="Campbell's monkey", latin="Cercopithecus campbelli", call="“Hok”",
         file="Campbell's-Monkeys-Use-Affixation-to-Alter-Call-Meaning-pone.0007808.s001.ogg",
         translation="“Eagle!”",
         details="Almost only given when a crowned eagle is present.", sources=["ouattara2009"]),
    dict(group="Monkeys", species="Campbell's monkey", latin="Cercopithecus campbelli", call="“Hok-oo”",
         file="Campbell's-Monkeys-Use-Affixation-to-Alter-Call-Meaning-pone.0007808.s002.ogg",
         translation="“Trouble up in the trees!”",
         details="Given to disturbances in the canopy: eagles, neighbouring groups, once even a flying squirrel. Males make a threat posture and flash their eyelids while calling.",
         sources=["ouattara2009"]),
    dict(group="Monkeys", species="Campbell's monkey", latin="Cercopithecus campbelli", call="“Wak-oo”",
         file="Campbell's-Monkeys-Use-Affixation-to-Alter-Call-Meaning-pone.0007808.s005.ogg",
         translation="“Something flying overhead.”",
         details="Given to the same events as “hok-oo” (eagles, other flying animals, Diana monkey eagle alarms), but not to neighbouring groups.",
         sources=["ouattara2009"]),
    dict(group="Monkeys", species="Campbell's monkey", latin="Cercopithecus campbelli", call="“Boom”",
         file="Campbell's-Monkeys-Use-Affixation-to-Alter-Call-Meaning-pone.0007808.s006.ogg",
         translation="“Not a predator; listen up.”",
         details="Used in non-predator situations: a falling branch or tree, starting or stopping group travel, disputes with neighbours.",
         sources=["ouattara2009"]),
    # ---- other monkeys
    dict(group="Monkeys", species="Brown woolly monkey", latin="Lagothrix lagothricha", call="Alarm call (troop)",
         file="Brown woolly monkey alarm call.wav",
         translation="“Danger!”",
         details="A troop shouting an alarm call in Tiputini, Ecuador. The recording doesn't say what the danger was.",
         sources=["uploader"]),
    dict(group="Monkeys", species="Yellow baboon", latin="Papio cynocephalus", call="Male alarm bark",
         file="Yellow Baboon (Papio cynocephalus) (W PAPIO CYNOCEPHALUS R1 C1).ogg",
         translation="“Danger!”",
         details="A male giving his alarm call from a lookout high in a mango tree, Kenya.",
         sources=["uploader"]),
    dict(group="Monkeys", species="Mantled howler monkey", latin="Alouatta palliata", call="Howls / roars",
         file="Mantled Howler Monkey (Alouatta palliata) (W ALOUATTA PALLIATA R1 C2).ogg",
         translation="“This is our group, over here.”",
         details="Howler roars are among the loudest calls of any land animal and are aimed at other groups; they are thought to help groups keep their distance. Recorded in Santa Rosa National Park, Costa Rica.",
         sources=["howler"]),
    dict(group="Monkeys", species="Vervet monkey", latin="Chlorocebus pygerythrus", call="Calls (type not recorded)",
         file="Vervet Monkey (Chlorocebus pygerythrus) (W CERCOPITHECUS AETHIOPS R2 C2).ogg",
         translation="Unknown for this recording",
         details="Vervets are famous for having different alarm calls for leopards, eagles and snakes, and other vervets react differently to each (run up a tree, look up, look down). (Later research has debated how “word-like” these calls really are.) This recording's source doesn't say which call it is, so we don't translate it. Recorded at Lake Naivasha, Kenya, with birds in the background.",
         sources=["seyfarth1980", "uploader"]),
    dict(group="Monkeys", species="Azara's night monkey", latin="Aotus azarae", call="Calls (type not recorded)",
         file="Night Monkey (Aotus azarae) (W AOTUS AZARAE R1 C1).ogg",
         translation="Unknown for this recording",
         details="Night monkeys are the only monkeys active at night. The source of this recording (Tambopata, Peru) doesn't describe the call, so we don't guess its meaning.",
         sources=["uploader"]),
    # ---- apes
    dict(group="Apes", species="Chimpanzee", latin="Pan troglodytes", call="Alarm “hoo”",
         file="Chimpanzee-Alarm-Call-Production-Meets-Key-Criteria-for-Intentionality-pone.0076674.s005.oga",
         translation="“Careful, there's a snake.”",
         details="Wild chimpanzees gave this when they found a model python. They called more when friends who hadn't seen the snake arrived, looked back and forth between the snake and the listener, and only stopped once others were safe — signs of a deliberate warning.",
         sources=["schel2013"]),
    dict(group="Apes", species="Chimpanzee", latin="Pan troglodytes", call="“Waa” bark",
         file="Chimpanzee-Alarm-Call-Production-Meets-Key-Criteria-for-Intentionality-pone.0076674.s006.oga",
         translation="“Snake! Look out!” (more alarmed)",
         details="A louder, more alarmed call from the same python experiments, also aimed at friends who hadn't seen the danger.",
         sources=["schel2013"]),
    dict(group="Apes", species="Chimpanzee", latin="Pan troglodytes", call="Soft “hoo”",
         file="Chimpanzee-Alarm-Call-Production-Meets-Key-Criteria-for-Intentionality-pone.0076674.s004.oga",
         translation="“Hm, something there.” (low alarm)",
         details="The quietest of the three call types in the python experiments. Unlike the other two, it did not show the signs of a deliberate warning to others.",
         sources=["schel2013"]),
    dict(group="Apes", species="Chimpanzee", latin="Pan troglodytes", call="Pant-hoot",
         file="Pant-hoot call made by a male chimpanzee.ogg",
         translation="“I'm here — let's get together.”",
         details="A long, four-part call by an adult male that carries far through the forest. Researchers generally see pant-hoots as long-distance calls that help chimpanzees keep in touch with group members who are out of sight; each male's pant-hoot is also individually recognisable.",
         sources=["fedurek2017"]),
    dict(group="Apes", species="Northern grey gibbon", latin="Hylobates funereus", call="Female great call",
         local="demo/examples/01_gibbon.flac",
         translation="“This is our territory, and he's my mate.”",
         details="The rising, whooping song a female sings, usually as part of a duet with her mate. This is the call our model was trained to detect. Recorded at Danum Valley, Borneo.",
         sources=["gibbon_song"],
         credit=("Clink & Hamid Ahmad (2024), Zenodo", "https://doi.org/10.5281/zenodo.14213067", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")),
    dict(group="Apes", species="Pileated gibbon", latin="Hylobates pileatus", call="Song",
         file="Hylobates-pileatus-pileated-gibbon-calling-singing-1.oga",
         translation="“This is our territory.”",
         details="Wild gibbons singing in Khao Yai National Park, Thailand. Gibbon songs are used to keep out intruders and attract or keep a mate. In the same park, white-handed gibbons were found to rearrange the notes of their song to warn others about predators.",
         sources=["gibbon_song"]),
    dict(group="Apes", species="Western hoolock gibbon", latin="Hoolock hoolock", call="Song",
         file="Hoolock Gibbon Call.ogg",
         translation="“This is our territory.”",
         details="Recorded in Hoollongapar Gibbon Sanctuary, Assam, India — the only ape species found in India.",
         sources=["gibbon_song"]),
    dict(group="Apes", species="Siamang", latin="Symphalangus syndactylus", call="Pair duet",
         file="Black-gibbons-sumatra-2022.ogg",
         translation="“We're a pair, and this is our place.”",
         details="Siamangs have a throat sac that makes their duets booming and loud. Recorded wild near Lake Toba, Sumatra.",
         sources=["gibbon_song"]),
    # ---- lemurs
    dict(group="Lemurs", species="Ring-tailed lemur", latin="Lemur catta", call="Rasp",
         file="Lemur catta--rasp.ogg",
         translation="“Bird of prey!”",
         details="An alarm call for aerial predators such as hawks.",
         sources=["macedonia1993"]),
    dict(group="Lemurs", species="Ring-tailed lemur", latin="Lemur catta", call="Yaps",
         file="Lemur catta--yaps1.ogg",
         translation="“Predator on the ground — gang up on it!”",
         details="A mobbing call given at carnivores such as the fossa; the group calls together at the predator.",
         sources=["macedonia1993"]),
    dict(group="Lemurs", species="Ring-tailed lemur", latin="Lemur catta", call="Moan",
         file="Lemur catta--moan1.ogg",
         translation="“Stay together.”",
         details="Thought to keep the group together in calm to moderately excited situations.",
         sources=["macedonia1993"]),
    dict(group="Lemurs", species="Ring-tailed lemur", latin="Lemur catta", call="Clicks",
         file="Lemur catta--clicks1.ogg",
         translation="“I'm over here.”",
         details="A quiet “location marker” that draws attention to the caller.",
         sources=["macedonia1993"]),
    dict(group="Lemurs", species="Ring-tailed lemur", latin="Lemur catta", call="Howl",
         file="Lemur catta--howl1.ogg",
         translation="“Our group is here.”",
         details="A male advertisement call; with females calling back, howls advertise where the group is.",
         sources=["macedonia1993"]),
    dict(group="Lemurs", species="Ring-tailed lemur", latin="Lemur catta", call="Purr",
         file="Lemur catta--purr1.ogg",
         translation="“All good.”",
         details="Appears to express contentment, for example during grooming, and may signal friendly intent up close.",
         sources=["macedonia1993"]),
]


# ---------------------------------------------------------------------------
def get(url: str) -> bytes:
    """Polite download: one request at a time, retry if Wikimedia says 'slow down'."""
    for attempt in range(5):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(int(e.headers.get("Retry-After", 20)) + 2)
    raise RuntimeError(f"too many retries for {url}")


def commons_info(titles: list[str]) -> dict:
    """License, author and file link for each Commons file (live, or from the snapshot)."""
    info = {}
    try:
        for i in range(0, len(titles), 20):
            q = urllib.parse.urlencode({"action": "query", "prop": "imageinfo", "format": "json",
                                        "iiprop": "url|extmetadata", "titles": "|".join("File:" + t for t in titles[i:i + 20])})
            data = json.loads(get(f"{API}?{q}"))
            norm = {n["to"]: n["from"] for n in data["query"].get("normalized", [])}
            for p in data["query"]["pages"].values():
                ii = p["imageinfo"][0]
                m = ii["extmetadata"]
                text = lambda k: re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", m.get(k, {}).get("value", "")))).strip()
                artist = text("Artist") or ("British Library" if "British Library" in text("Credit") else "unknown")
                title = norm.get(p["title"], p["title"])[5:]
                info[title] = {"url": ii["url"].split("?")[0], "page": ii["descriptionurl"],
                               "license": text("LicenseShortName"), "license_url": text("LicenseUrl"), "artist": artist}
            time.sleep(2)
        print("  (license information checked live with Wikimedia Commons)")
    except (OSError, RuntimeError, KeyError, json.JSONDecodeError) as e:
        snap = json.loads(SNAPSHOT.read_text())
        print(f"  Wikimedia API unavailable ({e}); using the snapshot checked on {snap['checked']}")
        info = {t: snap["files"][t] for t in titles}
    return info


def commons_mp3(url: str) -> str:
    """Commons makes an MP3 copy of every audio file. Its address follows a fixed pattern:
    .../commons/3/3c/Name.ogg -> .../commons/transcoded/3/3c/Name.ogg/Name.ogg.mp3"""
    head, name = url.rsplit("/", 1)
    return head.replace("/wikipedia/commons/", "/wikipedia/commons/transcoded/") + f"/{name}/{name}.mp3"


def mime_of(url: str) -> str:
    ext = url.rsplit(".", 1)[-1].lower()
    return {"ogg": "audio/ogg", "oga": "audio/ogg", "wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}.get(ext, "")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def save_local_mp3(path: Path, name: str) -> None:
    """Our own clip (from the training dataset): save the first 30 s as MP3."""
    wave, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = wave[: MAX_SECONDS * sr].mean(axis=1)
    mono = mono / (np.abs(mono).max() or 1.0) * 0.9
    sf.write(OUT_DIR / f"{name}.mp3", mono, sr, format="MP3")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    titles = [c["file"] for c in CALLS if "file" in c]
    print(f"Checking licenses for {len(titles)} Commons files ...")
    info = commons_info(titles)

    cards_by_group: dict[str, list[str]] = {}
    licenses_used = set()
    for c in CALLS:
        name = slug(f"{c['species']}-{c['call']}")
        if "file" in c:
            meta = info[c["file"]]
            if meta["license"] not in ALLOWED:
                sys.exit(f"STOP: {c['file']} has license '{meta['license']}', which we don't accept.")
            sources = [(commons_mp3(meta["url"]), "audio/mpeg"), (meta["url"], mime_of(meta["url"]))]
            credit = (meta["artist"], meta["page"], meta["license"], meta["license_url"])
            edits = "Streamed from Wikimedia Commons."
        else:
            save_local_mp3(ROOT / c["local"], name)
            sources = [(f"../assets/library/{name}.mp3", "audio/mpeg")]
            credit = c["credit"]
            edits = f"First {MAX_SECONDS} s, converted to MP3."
        licenses_used.add(credit[2])
        print(f"  {c['species']:24s} {c['call']:28s} {credit[2]}")

        src_html = "<br>".join(
            (f'<a href="{SRC[s][1]}" target="_blank" rel="noopener">{SRC[s][0]}</a>' if SRC[s][1] else SRC[s][0])
            for s in c["sources"])
        unknown = c["translation"].startswith("Unknown")
        cards_by_group.setdefault(c["group"], []).append(f"""<div class="call-card" id="{name}" data-group="{c['group']}">
  <div class="call-head"><strong>{c['species']}</strong> <em>{c['latin']}</em></div>
  <div class="call-name">{c['call']}</div>
  <audio controls preload="none">{"".join(f'<source src="{u}" type="{t}">' for u, t in sources)}</audio>
  <canvas class="call-spec" hidden></canvas><div class="call-spec-note">Press ▶ to listen and see a picture of the sound.</div>
  <div class="call-translation{' unknown' if unknown else ''}"><span>Translation</span> {c['translation']}</div>
  <p>{c['details']}</p>
  <div class="call-meta"><b>Meaning from:</b> {src_html}</div>
  <div class="call-meta"><b>Recording:</b> <a href="{credit[1]}" target="_blank" rel="noopener">{credit[0]}</a>,
    <a href="{credit[3]}" target="_blank" rel="noopener">{credit[2]}</a>. {edits}</div>
</div>""")

    intro = """# Call Library

Primate calls and **what they mean**, as best scientists can tell. Press ▶ on any card to hear the call and see a picture of the sound, then read the "translation". Use the search box to find an animal or a meaning (try *leopard* or *snake*).

??? info "What does a “translation” mean here?"
    Monkeys and apes don't have words or grammar that we can translate. What researchers *can* do is watch which situation each call is given in, and how other animals react to it. For example, Campbell's monkeys give “krak” only after spotting a leopard, so we translate it as *“Leopard!”*. The quoted translations are our plain-English summaries of those findings, and every card names its source. When a recording's source doesn't say what kind of call it is, we write **Unknown** instead of guessing.

??? note "Can our model recognise these calls?"
    PrimateLM-audio's classifier was trained on one primate, the Northern grey gibbon. It **cannot** recognise the other species on this page yet. The library is for listening and learning, and a starting point if your team adds more species to the model.

"""
    group_intros = {
        "Monkeys": "Campbell's monkeys have the best-studied call “vocabulary” of any monkey: adding the ending *-oo* changes a call's meaning.",
        "Apes": "Gibbons and siamangs sing loud songs, often as male–female duets. Chimpanzees adjust their alarm calls depending on who is listening.",
        "Lemurs": "Lemurs aren't monkeys; they're a separate, older branch of primates from Madagascar. Ring-tailed lemurs have one of the largest call repertoires of any lemur. These recordings are by Joseph Macedonia, who described that repertoire.",
    }
    # Search box + filter buttons (made to work by docs/javascripts/library_ui.js).
    body = """<div class="call-toolbar" hidden>
  <input type="search" placeholder="🔍 Search: animal, call or meaning…" aria-label="Search the calls">
  <button type="button" class="on" data-filter="all">All</button>
  <button type="button" data-filter="Monkeys">🐒 Monkeys</button>
  <button type="button" data-filter="Apes">🦍 Apes</button>
  <button type="button" data-filter="Lemurs">🐾 Lemurs</button>
  <span class="call-count"></span>
</div>
<p class="call-none" hidden>No calls match your search.</p>

"""
    for group in ["Monkeys", "Apes", "Lemurs"]:
        body += f"<div class=\"call-group\" data-group=\"{group}\" markdown>\n\n## {group}\n\n{group_intros[group]}\n\n</div>\n<div class=\"call-grid\" data-group=\"{group}\">\n" + "\n".join(cards_by_group[group]) + "\n</div>\n\n"
    footer = f"""## Credits and licenses

All recordings are openly licensed ({', '.join(sorted(licenses_used))}). Each card links to the original file, its author and its license. Recordings from Wikimedia Commons are played directly from Commons, unchanged. The Northern grey gibbon clip comes from the dataset our model was trained on. This page is generated by `python tools/build_call_library.py`, which checks every license with Wikimedia Commons (or a dated snapshot of that check, `tools/call_library_sources.json`) and refuses any license not on its approved list.
"""
    PAGE.write_text(intro + body + footer)
    print(f"Wrote {PAGE} with {len(CALLS)} calls")


if __name__ == "__main__":
    main()
