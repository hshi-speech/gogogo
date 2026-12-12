"""Metrics: DER (pyannote.metrics), speaker-agnostic CER, cpCER and tcpCER (meeteval)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List

from .data import Utterance
from .segments import Segment
from .textnorm import tokenize


def _annotation(items, uri):
    from pyannote.core import Annotation, Segment as PSeg
    ann = Annotation(uri=uri)
    for i, (st, en, spk) in enumerate(items):
        if en > st:
            ann[PSeg(st, en), i] = spk
    return ann


def compute_der(ref: List[Utterance], hyp: List[Segment], collar=0.25, skip_overlap=False):
    from pyannote.metrics.diarization import DiarizationErrorRate
    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    r = _annotation([(u.start, u.end, u.speaker) for u in ref], "f")
    h = _annotation([(s.start, s.end, s.speaker) for s in hyp], "f")
    d = metric(r, h, detailed=True)
    tot = d["total"]
    return {
        "DER": d["diarization error rate"],
        "miss": d["missed detection"] / tot if tot else 0.0,
        "FA": d["false alarm"] / tot if tot else 0.0,
        "confusion": d["confusion"] / tot if tot else 0.0,
        "ref_speech_s": tot,
    }


def _chars(texts):
    return " ".join(c for t in texts for c in tokenize(t))


def compute_cer(ref: List[Utterance], hyp: List[Segment]):
    import meeteval
    r = _chars(u.text for u in sorted(ref, key=lambda u: u.start))
    h = _chars(s.text or "" for s in sorted(hyp, key=lambda s: s.start))
    e = meeteval.wer.siso_word_error_rate(r, h)
    return {"CER": e.error_rate, "CER_errors": e.errors, "ref_chars": e.length,
            "CER_ins": e.insertions, "CER_del": e.deletions, "CER_sub": e.substitutions}


def _per_speaker(items):
    d = {}
    for st, spk, txt in sorted(items, key=lambda x: x[0]):
        d.setdefault(spk, []).append(txt)
    return {k: _chars(v) for k, v in d.items()}


def compute_cpcer(ref: List[Utterance], hyp: List[Segment]):
    import meeteval
    R = _per_speaker([(u.start, u.speaker, u.text) for u in ref])
    H = _per_speaker([(s.start, s.speaker, s.text or "") for s in hyp])
    rk, hk = sorted(R), sorted(H)
    e = meeteval.wer.cp_word_error_rate([R[k] for k in rk], [H[k] for k in hk])
    assign = {}
    for ri, hi in e.assignment:
        if ri is not None:
            assign[rk[ri]] = hk[hi] if hi is not None else None
    return {"cpCER": e.error_rate, "cpCER_errors": e.errors, "cpCER_ins": e.insertions,
            "cpCER_del": e.deletions, "cpCER_sub": e.substitutions,
            "missed_speaker": e.missed_speaker, "falarm_speaker": e.falarm_speaker,
            "speaker_assignment": assign}


def compute_tcpcer(ref: List[Utterance], hyp: List[Segment], collar=5.0):
    import meeteval

    def seglst(items):
        out = []
        for st, en, spk, txt in items:
            w = _chars([txt])
            if w:
                out.append(dict(session_id="f", speaker=spk, start_time=st, end_time=en, words=w))
        return out
    R = seglst([(u.start, u.end, u.speaker, u.text) for u in ref])
    H = seglst([(s.start, s.end, s.speaker, s.text or "") for s in hyp])
    e = meeteval.wer.tcpwer(R, H, collar=collar)["f"]
    return {"tcpCER": e.error_rate, "tcpCER_errors": e.errors}


def _union(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def overlap_stats(ref: List[Utterance]) -> dict:
    """Reference speech time (union of utterances), time with >= 2 speakers active, ratio."""
    ev = []
    for u in ref:
        if u.end > u.start:
            ev += [(u.start, 1), (u.end, -1)]
    ev.sort()
    speech = ovl = 0.0
    n, prev = 0, None
    for t, d in ev:
        if prev is not None:
            if n >= 1:
                speech += t - prev
            if n >= 2:
                ovl += t - prev
        n += d
        prev = t
    return {"speech_s": round(speech, 2), "overlap_s": round(ovl, 2),
            "overlap_pct": round(100 * ovl / speech, 2) if speech else 0.0}


def overlap_flags(ref: List[Utterance]) -> List[bool]:
    """An utterance is 'overlapped' if any utterance of another speaker intersects it."""
    order = sorted(range(len(ref)), key=lambda i: ref[i].start)
    flags = [False] * len(ref)
    for a_pos, i in enumerate(order):
        u = ref[i]
        for j in order[a_pos + 1:]:
            v = ref[j]
            if v.start >= u.end:
                break
            if v.speaker != u.speaker and v.end > u.start:
                flags[i] = flags[j] = True
    return flags


def compute_cer_overlap(ref: List[Utterance], hyp: List[Segment]) -> dict:
    """Speaker-agnostic CER on the overlapped / non-overlapped reference subsets.

    A reference utterance is 'overlapped' if any other-speaker utterance intersects it.
    Approximation for the hypothesis side: the characters of each hypothesis segment are
    spread uniformly over the segment's time span (as tcpCER does), and each character is
    assigned to the subset whose reference region (union of that subset's utterance
    intervals) contains its time; the overlapped region wins ties, and characters outside
    both regions are ignored. (Assigning whole segments by their midpoint, which we tried
    first, is far too coarse here because diarised segments are up to 30 s long.)"""
    import bisect
    import meeteval
    from .textnorm import tokenize
    flags = overlap_flags(ref)
    reg = {True: _union([(u.start, u.end) for u, f in zip(ref, flags) if f]),
           False: _union([(u.start, u.end) for u, f in zip(ref, flags) if not f])}
    starts = {k: [a for a, _ in v] for k, v in reg.items()}

    def inside(k, t):
        i = bisect.bisect_right(starts[k], t) - 1
        return i >= 0 and reg[k][i][0] <= t <= reg[k][i][1]
    hyp_chars = {True: [], False: []}
    for s in sorted(hyp, key=lambda s: s.start):
        toks = tokenize(s.text or "")
        n = len(toks)
        for i, c in enumerate(toks):
            t = s.start + (i + 0.5) * (s.end - s.start) / n
            if inside(True, t):
                hyp_chars[True].append(c)
            elif inside(False, t):
                hyp_chars[False].append(c)
    out = {}
    for k, name in ((True, "CER_ovl"), (False, "CER_nonovl")):
        r = _chars(u.text for u, f in sorted(zip(ref, flags), key=lambda x: x[0].start) if f == k)
        if not r:
            out[name] = math.nan
            continue
        e = meeteval.wer.siso_word_error_rate(r, " ".join(hyp_chars[k]))
        out[name] = e.error_rate
        out[name + "_ref_chars"] = e.length
    out["n_ref_utt_ovl"] = int(sum(flags))
    return out


def evaluate_file(ref: List[Utterance], merged: List[Segment], asr_segs: List[Segment]) -> dict:
    m = {"n_ref_spk": len({u.speaker for u in ref}), "n_hyp_spk": len({s.speaker for s in merged}),
         "n_ref_utt": len(ref), "n_hyp_seg": len(asr_segs)}
    m.update(compute_der(ref, merged))
    m.update(compute_cer(ref, asr_segs))
    m.update(compute_cpcer(ref, asr_segs))
    m.update({"ref_" + k: v for k, v in overlap_stats(ref).items()})
    m.update(compute_cer_overlap(ref, asr_segs))
    try:
        m.update(compute_tcpcer(ref, asr_segs))
    except Exception as ex:  # optional metric
        m["tcpCER"] = math.nan
        m["tcpCER_error"] = repr(ex)
    return m


def evaluate_dir(file_dir: Path, ref: List[Utterance]) -> dict:
    from .pipeline import read_rttm
    file_dir = Path(file_dir)
    merged = read_rttm(file_dir / "diarization.rttm")
    asr_segs = [Segment(**d) for d in json.loads((file_dir / "segments.json").read_text("utf-8"))]
    m = evaluate_file(ref, merged, asr_segs)
    meta_p = file_dir / "run_meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text("utf-8"))
        m["time_diarization_s"] = meta.get("time_diarization_s")
        m["time_asr_s"] = meta.get("time_asr_s")
        m["num_speakers_mode"] = meta.get("num_speakers_mode")
        m["time_enhance_s"] = meta.get("time_enhance_s")
        m["time_total_s"] = meta.get("time_total_s")
        if meta.get("enhance"):
            m["enhance"] = meta["enhance"]
    (file_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), "utf-8")
    return m
