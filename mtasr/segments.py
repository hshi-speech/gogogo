"""Segment dataclass and post-processing helpers."""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional, List


@dataclass
class Segment:
    start: float
    end: float
    speaker: str
    text: Optional[str] = None

    @property
    def dur(self) -> float:
        return self.end - self.start

    def to_dict(self):
        return asdict(self)


def sort_segments(segs: List[Segment]) -> List[Segment]:
    return sorted(segs, key=lambda s: (s.start, s.end, s.speaker))


def merge_same_speaker(segs: List[Segment], max_gap: float = 0.5) -> List[Segment]:
    """Merge consecutive segments of the same speaker whose gap < max_gap (per speaker)."""
    by_spk = {}
    for s in sort_segments(segs):
        by_spk.setdefault(s.speaker, []).append(s)
    out = []
    for spk, lst in by_spk.items():
        cur = Segment(lst[0].start, lst[0].end, spk, lst[0].text)
        for s in lst[1:]:
            if s.start - cur.end < max_gap:
                cur.end = max(cur.end, s.end)
            else:
                out.append(cur)
                cur = Segment(s.start, s.end, spk, s.text)
        out.append(cur)
    return sort_segments(out)


def split_long(segs: List[Segment], max_len: float = 30.0) -> List[Segment]:
    """Split segments longer than max_len into equal pieces each <= max_len."""
    import math
    out = []
    for s in segs:
        if s.dur <= max_len:
            out.append(s)
            continue
        n = math.ceil(s.dur / max_len)
        step = s.dur / n
        for i in range(n):
            out.append(Segment(s.start + i * step, s.start + (i + 1) * step, s.speaker, None))
    return out


def drop_short(segs: List[Segment], min_len: float = 0.2) -> List[Segment]:
    return [s for s in segs if s.dur >= min_len]


def postprocess(segs: List[Segment], max_gap=0.5, max_len=30.0, min_len=0.2):
    """Returns (merged, asr_segments): merged is used for DER, asr_segments for ASR."""
    merged = drop_short(merge_same_speaker(segs, max_gap), min_len)
    return merged, split_long(merged, max_len)


def relabel(segs: List[Segment]) -> List[Segment]:
    """Rename speakers to SPK_01.. in order of first appearance."""
    mapping = {}
    for s in sort_segments(segs):
        if s.speaker not in mapping:
            mapping[s.speaker] = f"SPK_{len(mapping) + 1:02d}"
    return [Segment(s.start, s.end, mapping[s.speaker], s.text) for s in segs]
