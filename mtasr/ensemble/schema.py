"""Unified hypothesis schema (one JSON object per line).

Keys (exactly): session, device, speaker, start, end, text, confidence, system, provenance.
- session:   e.g. "20260909-1"
- device:    "D1" | "R1"   (two microphones; always handled as separate tracks)
- speaker:   system-local speaker label (e.g. "SPK_01"; reference: "P011")
- start/end: seconds (float)
- text:      raw text as produced by the system (NOT normalised; may be "" or null)
- confidence: float in [0, 1] or null when the system does not provide one
- system:    system name (= hyps/<system>/ directory name; "reference" for the references)
- provenance: dict (run_name, diarizer, asr, separator, enhance, model ids, ...; null if unknown)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from ..data import PROJECT_ROOT, Utterance
from ..segments import Segment

HYPS_ROOT = PROJECT_ROOT / "hyps"
RESULTS_ROOT = PROJECT_ROOT / "results"
PHASE1_ROOT = RESULTS_ROOT / "phase1"
SESSIONS = ["20260909-1", "20260909-6", "20260915-6"]
DEVICES = ["D1", "R1"]
KEYS = ["session", "device", "speaker", "start", "end", "text", "confidence", "system", "provenance"]
REFERENCE = "reference"
BASELINE = "funasr_campplus__paraformer__none"
# hyps/<name>/ directories written by other tools (never overwritten by export.py)
EXTERNAL_HYPS = {"moss_transcribe_diarize"}
# results/<run>/ that duplicate an external hyps dir (skipped in export when the external dir exists)
RESULT_ALIASES = {"moss_transcribe_diarize__e2e": "moss_transcribe_diarize"}
# systems that are expected eventually; used to mark "missing at run time" in tables
EXPECTED_SYSTEM_PATTERNS = {"moss_transcribe_diarize": "end-to-end MOSS transcribe+diarize",
                            "pixit": "pyannote PixIT joint diarization+separation"}


@dataclass
class Hyp:
    session: str
    device: str
    speaker: str
    start: float
    end: float
    text: Optional[str]
    confidence: Optional[float]
    system: str
    provenance: Optional[dict] = field(default=None, repr=False)

    @property
    def dur(self) -> float:
        return self.end - self.start

    @property
    def recording(self) -> str:
        return f"{self.session}_{self.device}"

    def to_json(self) -> str:
        return json.dumps({k: getattr(self, k) for k in KEYS}, ensure_ascii=False)

    def to_segment(self) -> Segment:
        return Segment(self.start, self.end, self.speaker, self.text or "")

    def to_utterance(self) -> Utterance:
        return Utterance(self.speaker, self.start, self.end, self.text or "")

    def replace(self, **kw) -> "Hyp":
        d = asdict(self)
        d.update(kw)
        return Hyp(**d)

    @classmethod
    def from_dict(cls, d: dict) -> "Hyp":
        missing = [k for k in KEYS if k not in d and k != "provenance"]
        if missing:
            raise ValueError(f"hypothesis line misses keys {missing}: {d}")
        return cls(session=str(d["session"]), device=str(d["device"]), speaker=str(d["speaker"]),
                   start=float(d["start"]), end=float(d["end"]), text=d.get("text"),
                   confidence=None if d.get("confidence") is None else float(d["confidence"]),
                   system=str(d["system"]), provenance=d.get("provenance"))


def write_jsonl(hyps: Iterable[Hyp], path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for h in hyps:
            f.write(h.to_json() + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> List[Hyp]:
    out = []
    for line in Path(path).read_text("utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(Hyp.from_dict(json.loads(line)))
    return out


def split_recording(key: str):
    sess, dev = key.rsplit("_", 1)
    return sess, dev


def list_systems(root: Path = HYPS_ROOT, include_reference: bool = False) -> List[str]:
    if not Path(root).exists():
        return []
    out = []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir() or not any(d.glob("*.jsonl")):
            continue
        if d.name == REFERENCE and not include_reference:
            continue
        out.append(d.name)
    # an alias run is only used when its external counterpart does not exist
    return [s for s in out if not (s in RESULT_ALIASES and RESULT_ALIASES[s] in out)]


def load_system(system: str, root: Path = HYPS_ROOT) -> Dict[str, List[Hyp]]:
    """{recording_key: [Hyp, ...]} for one system (unparsable files are skipped with a warning)."""
    out = {}
    for p in sorted((Path(root) / system).glob("*.jsonl")):
        try:
            out[p.stem] = read_jsonl(p)
        except Exception as ex:  # concurrent writers: partially written files
            print(f"[schema] WARNING: cannot read {p}: {ex!r}")
    return out


def load_all(root: Path = HYPS_ROOT, include_reference: bool = True) -> Dict[str, Dict[str, List[Hyp]]]:
    return {s: load_system(s, root) for s in list_systems(root, include_reference)}


def load_dataframe(root: Path = HYPS_ROOT, include_reference: bool = True):
    """Tidy pandas DataFrame over all systems: one row per segment."""
    import pandas as pd
    rows = []
    for sysname, recs in load_all(root, include_reference).items():
        for key, hyps in recs.items():
            for h in hyps:
                d = {k: getattr(h, k) for k in KEYS if k != "provenance"}
                d["system_dir"] = sysname
                d["recording"] = key
                d["run_name"] = (h.provenance or {}).get("run_name")
                rows.append(d)
    df = pd.DataFrame(rows, columns=KEYS[:-1] + ["system_dir", "recording", "run_name"])
    if len(df):
        df["dur"] = df["end"] - df["start"]
    return df


def load_reference(key: str, root: Path = HYPS_ROOT) -> List[Hyp]:
    p = Path(root) / REFERENCE / f"{key}.jsonl"
    if p.exists():
        return read_jsonl(p)
    # fall back to data/refs
    from ..data import REF_ROOT
    sess, dev = split_recording(key)
    d = json.loads((REF_ROOT / f"{key}.json").read_text("utf-8"))
    return [Hyp(sess, dev, u["speaker"], u["start"], u["end"], u["text"], None, REFERENCE, None)
            for u in d["utterances"]]


def recordings() -> List[str]:
    return [f"{s}_{d}" for s in SESSIONS for d in DEVICES]


def uses_reference(system: str, hyps: Dict[str, List[Hyp]] | None = None) -> bool:
    """True when the system used reference information at inference time (oracle diarization /
    oracle speaker count). Such systems are reported but flagged; complementarity/fusion exclude
    systems with oracle *segmentation* (diarizer == 'oracle')."""
    return system.startswith("oracle__")


def uses_oracle_nspk(system: str) -> bool:
    return "nspk-oracle" in system
