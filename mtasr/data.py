"""Data discovery, resampling and TextGrid parsing."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = PROJECT_ROOT / "ear1"
WAV16_ROOT = PROJECT_ROOT / "data" / "ear1_16k"
REF_ROOT = PROJECT_ROOT / "data" / "refs"


@dataclass
class Utterance:
    speaker: str
    start: float
    end: float
    text: str


@dataclass
class Recording:
    session: str
    mic: str            # e.g. "D1", "R1"
    raw_wav: Path
    textgrid: Path | None

    @property
    def key(self) -> str:
        return f"{self.session}_{self.mic}"

    @property
    def wav16(self) -> Path:
        return WAV16_ROOT / self.session / f"{self.mic}.wav"

    @property
    def ref_json(self) -> Path:
        return REF_ROOT / f"{self.key}.json"


def discover(raw_root: Path = RAW_ROOT) -> List[Recording]:
    """Find <session>/<mic>.{wav,WAV} (+ matching .TextGrid), case-insensitively."""
    recs = []
    for sess in sorted(p for p in Path(raw_root).iterdir() if p.is_dir()):
        files = {f.name.lower(): f for f in sess.iterdir() if f.is_file()}
        for lname, f in sorted(files.items()):
            if not lname.endswith(".wav"):
                continue
            stem = f.name[: -len(".wav")]
            tg = files.get(stem.lower() + ".textgrid")
            recs.append(Recording(sess.name, stem.upper(), f, tg))
    return recs


def resample_16k(src: Path, dst: Path, force: bool = False) -> Path:
    """Convert to 16 kHz mono 16-bit PCM WAV (cached)."""
    dst = Path(dst)
    if dst.exists() and not force and dst.stat().st_size > 1000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.wav")
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1",
               "-ar", "16000", "-sample_fmt", "s16", str(tmp)]
    else:
        cmd = ["sox", str(src), "-r", "16000", "-c", "1", "-b", "16", str(tmp)]
    subprocess.run(cmd, check=True)
    os.replace(tmp, dst)
    return dst


# ---------------------------------------------------------------- TextGrid
_NUM = r"([-+0-9.eE]+)"


def _read_text(path: Path) -> str:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "gb18030"):
        try:
            txt = raw.decode(enc)
            if "TextGrid" in txt:
                return txt.replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def parse_textgrid(path: Path, keep_empty: bool = False) -> Dict[str, List[Utterance]]:
    """Parse a Praat long-format TextGrid. Returns {tier_name: [Utterance,...]}.

    Only IntervalTiers are returned. Praat escapes '"' inside text as '""'.
    """
    txt = _read_text(path)
    tiers: Dict[str, List[Utterance]] = {}
    # split into items
    item_re = re.compile(r'^\s*item \[\d+\]:\s*$', re.M)
    starts = [m.end() for m in item_re.finditer(txt)]
    bounds = starts + [len(txt)]
    interval_re = re.compile(
        r'intervals \[\d+\]:\s*\n\s*xmin = ' + _NUM + r'\s*\n\s*xmax = ' + _NUM +
        r'\s*\n\s*text = "((?:[^"]|"")*)"', re.S)
    for i, st in enumerate(starts):
        block = txt[st:bounds[i + 1]]
        cls = re.search(r'class = "([^"]*)"', block)
        name = re.search(r'name = "((?:[^"]|"")*)"', block)
        if not cls or cls.group(1) != "IntervalTier":
            continue
        tname = name.group(1).replace('""', '"').strip()
        utts = []
        for m in interval_re.finditer(block):
            t = m.group(3).replace('""', '"').strip()
            if not t and not keep_empty:
                continue
            utts.append(Utterance(tname, float(m.group(1)), float(m.group(2)), t))
        tiers[tname] = utts
    return tiers


def load_reference(rec_or_path) -> List[Utterance]:
    """Flat, time-sorted list of non-empty reference utterances."""
    if isinstance(rec_or_path, Recording):
        if rec_or_path.ref_json.exists():
            d = json.loads(rec_or_path.ref_json.read_text("utf-8"))
            return [Utterance(**u) for u in d["utterances"]]
        path = rec_or_path.textgrid
    else:
        path = Path(rec_or_path)
    tiers = parse_textgrid(path)
    utts = [u for lst in tiers.values() for u in lst]
    return sorted(utts, key=lambda u: (u.start, u.end))


def save_reference(rec: Recording) -> dict:
    tiers = parse_textgrid(rec.textgrid)
    utts = sorted([u for l in tiers.values() for u in l], key=lambda u: (u.start, u.end))
    d = {"session": rec.session, "mic": rec.mic, "textgrid": str(rec.textgrid),
         "speakers": {k: len(v) for k, v in tiers.items()},
         "utterances": [asdict(u) for u in utts]}
    rec.ref_json.parent.mkdir(parents=True, exist_ok=True)
    rec.ref_json.write_text(json.dumps(d, ensure_ascii=False, indent=1), "utf-8")
    return d


def find_recording(key_or_path: str) -> Recording | None:
    """Look up a recording by '<session>_<mic>' key."""
    for r in discover():
        if r.key == key_or_path or r.key.lower() == key_or_path.lower():
            return r
    return None
