"""Oracle diarization: return the reference utterances (with reference speaker labels).

Used to measure the ASR ceiling given perfect diarization. The wav path
``.../<session>/<mic>.wav`` is mapped to ``data/refs/<session>_<mic>.json``.
The normal pipeline post-processing (same-speaker merge, drop-short, split-long)
and ASR still run on these segments.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from .base import Diarizer
from ..data import REF_ROOT
from ..segments import Segment


def ref_json_for(wav_path: str, ref_root: Path = REF_ROOT) -> Path:
    p = Path(wav_path)
    cands = [ref_root / f"{p.parent.name}_{p.stem.upper()}.json", ref_root / f"{p.stem}.json"]
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(f"oracle diarizer: no reference JSON for {wav_path} (tried {cands})")


class OracleDiarizer(Diarizer):
    name = "oracle"

    def __init__(self, ref_root: str | None = None, **kw):
        self.ref_root = Path(ref_root) if ref_root else REF_ROOT

    def diarize(self, wav_16k_path: str, num_speakers: Optional[int] = None) -> List[Segment]:
        d = json.loads(ref_json_for(wav_16k_path, self.ref_root).read_text("utf-8"))
        return [Segment(float(u["start"]), float(u["end"]), u["speaker"])
                for u in d["utterances"] if u["end"] > u["start"]]
