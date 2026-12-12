"""Shared helpers: tables, edit distance, time/char spreading, per-recording caches."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

from rapidfuzz.distance import Levenshtein

from ..textnorm import tokenize
from .schema import (PHASE1_ROOT, BASELINE, EXPECTED_SYSTEM_PATTERNS, list_systems, uses_reference)


def edit_distance(a: Sequence, b: Sequence) -> int:
    return Levenshtein.distance(a, b)


def char_similarity(a: Sequence, b: Sequence) -> float:
    """1 - normalised Levenshtein distance on normalised characters (0..1)."""
    if not a and not b:
        return 1.0
    return 1.0 - Levenshtein.distance(a, b) / max(len(a), len(b))


def spread_chars(start: float, end: float, text) -> list:
    """[(time, char)] with the segment's normalised characters spread uniformly over its span
    (same convention as mtasr.evaluate.compute_cer_overlap and tcpCER)."""
    toks = tokenize(text or "")
    n = len(toks)
    return [(start + (i + 0.5) * (end - start) / n, c) for i, c in enumerate(toks)]


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def intersect_len(ivs_a, ivs_b) -> float:
    """Total length of the intersection of two sorted disjoint interval lists."""
    i = j = 0
    tot = 0.0
    while i < len(ivs_a) and j < len(ivs_b):
        a0, a1 = ivs_a[i]
        b0, b1 = ivs_b[j]
        lo, hi = max(a0, b0), min(a1, b1)
        if hi > lo:
            tot += hi - lo
        if a1 < b1:
            i += 1
        else:
            j += 1
    return tot


def iou(a0, a1, b0, b1) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    uni = max(a1, b1) - min(a0, b0)
    return inter / uni if uni > 0 else 0.0


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isnan(v):
            return "-"
        return f"{v:.{nd}f}"
    return str(v)


def md_table(df, float_nd=2) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c], float_nd) for c in cols) + " |")
    return "\n".join(lines)


def presence_note(systems: List[str]) -> str:
    """Markdown note listing which systems were present at run time and which expected ones were not."""
    lines = [f"Systems present at run time ({len(systems)}): " + ", ".join(f"`{s}`" for s in systems) + "."]
    for pat, desc in EXPECTED_SYSTEM_PATTERNS.items():
        if not any(pat in s for s in systems):
            lines.append(f"**MISSING at run time:** `{pat}*` ({desc}) — no hypotheses found; "
                         f"results for it are unavailable, not zero.")
    return "\n\n".join(lines)


def analysis_systems(all_systems: List[str] | None = None) -> List[str]:
    """Systems used for complementarity / fusion: deployable systems only, i.e. everything except
    oracle-segmentation runs (oracle__*) and runs given the oracle speaker count (*nspk-oracle*)."""
    from .schema import uses_oracle_nspk
    systems = all_systems if all_systems is not None else list_systems()
    return [s for s in systems if not uses_reference(s) and not uses_oracle_nspk(s)]


def excluded_note(all_systems: List[str]) -> str:
    ex = [s for s in all_systems if s not in analysis_systems(all_systems)]
    return ("Excluded from this analysis because they use reference information at inference time "
            "(oracle segmentation or oracle #speakers; reported only in systems_*.md): "
            + (", ".join(f"`{s}`" for s in ex) or "none") + ".")


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), "utf-8")
    tmp.replace(path)


def short(s: str, n=38) -> str:
    """Compact system name for matrices/plots."""
    t = (s.replace("funasr_campplus", "campp").replace("__paraformer", "/para")
         .replace("__sensevoice", "/sv").replace("__whisper_large_v3", "/whisper")
         .replace("pyannote_community1", "pyc1").replace("pyannote31", "py31")
         .replace("__none", "").replace("__nspk-oracle", "[nspk-or]").replace("overlap_ss-", "ss-")
         .replace("mossformer2_ss16k", "moss2").replace("embcluster", "emb"))
    return t if len(t) <= n else t[: n - 1] + "…"
