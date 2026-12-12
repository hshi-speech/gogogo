"""Speaker-aware fusion of multi-speaker hypotheses (plugin interface + baseline fusers).

Interface (see docs/phase1_fusion.md):

    class Fuser:
        name: str
        def fuse(self, hyps_by_system: dict[str, list[Hyp]], anchor: str) -> FusionResult

    FusionResult(segments: list[Hyp], unmatched: list[Hyp], log: dict)

`hyps_by_system` holds the hypotheses of ONE recording (one session, one device) for every system
taking part; the anchor must be one of its keys. Fusers never see the reference. D1 and R1 are
never mixed: `check_single_track` raises if the input spans several recordings.

Every non-anchor segment that does not end up in the output is returned in `unmatched` with
provenance["reason"]; the driver writes it to results/phase1/fusion/.../unmatched.jsonl.

    python -m mtasr.ensemble.fusion [--jobs 16]
"""
from __future__ import annotations

import argparse
import bisect
import functools
import hashlib
import itertools
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..textnorm import tokenize
from .common import (char_similarity, edit_distance, intersect_len, iou, spread_chars, union,
                     write_json, md_table, presence_note, analysis_systems, excluded_note, short)
from .schema import (Hyp, HYPS_ROOT, PHASE1_ROOT, BASELINE, DEVICES, SESSIONS, list_systems,
                     read_jsonl, write_jsonl, load_reference)

FUSION_ROOT = PHASE1_ROOT / "fusion"


# =============================================================== interface
@dataclass
class FusionResult:
    segments: List[Hyp]
    unmatched: List[Hyp]
    log: dict = field(default_factory=dict)


class Fuser:
    """Base class. Subclasses set `name`, accept their parameters as keyword arguments (stored in
    self.params) and implement fuse()."""
    name = "base"
    defaults: dict = {}

    def __init__(self, **params):
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise TypeError(f"{self.name}: unknown parameters {sorted(unknown)}")
        self.params = {**self.defaults, **params}

    @property
    def label(self) -> str:
        diff = {k: v for k, v in self.params.items() if self.defaults.get(k) != v}
        return self.name + ("[" + ",".join(f"{k}={v}" for k, v in diff.items()) + "]" if diff else "")

    def fuse(self, hyps_by_system: Dict[str, List[Hyp]], anchor: str) -> FusionResult:
        raise NotImplementedError


def check_single_track(hyps_by_system):
    recs = {h.recording for hs in hyps_by_system.values() for h in hs}
    if len(recs) > 1:
        raise ValueError(f"fusion input spans several recordings/devices {sorted(recs)}; D1 and R1 "
                         "must be fused separately")
    return next(iter(recs), None)


def _out(h: Hyp, fuser: str, **extra) -> Hyp:
    """Copy of h for fusion output/unmatched, with compact provenance."""
    prov = {"fuser": fuser, "source_system": h.system,
            "source_speaker": (h.provenance or {}).get("source_speaker", h.speaker)}
    prov.update(extra)
    return Hyp(h.session, h.device, h.speaker, h.start, h.end, h.text, h.confidence,
               f"fusion:{fuser}", prov)


# =============================================================== speaker alignment
def speaker_alignment(anchor_hyps: List[Hyp], other_hyps: List[Hyp]):
    """Hungarian matching of the other system's speakers onto the anchor's speakers maximising the
    total temporal overlap (time only). Pairs with zero overlap are not matched.
    Returns (mapping {other_spk: anchor_spk | None}, overlap table {other_spk: {anchor_spk: s}})."""
    from scipy.optimize import linear_sum_assignment
    A = defaultdict(list)
    O = defaultdict(list)
    for h in anchor_hyps:
        A[h.speaker].append((h.start, h.end))
    for h in other_hyps:
        O[h.speaker].append((h.start, h.end))
    a_spk, o_spk = sorted(A), sorted(O)
    Au = {k: union(v) for k, v in A.items()}
    Ou = {k: union(v) for k, v in O.items()}
    ov = np.zeros((len(o_spk), len(a_spk)))
    for i, o in enumerate(o_spk):
        for j, a in enumerate(a_spk):
            ov[i, j] = intersect_len(Ou[o], Au[a])
    mapping = {o: None for o in o_spk}
    if len(o_spk) and len(a_spk):
        rows, cols = linear_sum_assignment(-ov)
        for i, j in zip(rows, cols):
            if ov[i, j] > 0:
                mapping[o_spk[i]] = a_spk[j]
    table = {o: {a: round(float(ov[i, j]), 2) for j, a in enumerate(a_spk)} for i, o in enumerate(o_spk)}
    return mapping, table


def align_all(hyps_by_system, anchor):
    """Relabel every non-anchor system onto the anchor's speakers.
    Returns (aligned {sys: [Hyp with anchor speaker]}, unmatched {sys: [Hyp]}, log)."""
    aligned, unmatched, log = {}, {}, {}
    for s, hs in hyps_by_system.items():
        if s == anchor:
            continue
        mp, tab = speaker_alignment(hyps_by_system[anchor], hs)
        log[s] = {"mapping": mp, "overlap_s": tab}
        al, un = [], []
        for h in hs:
            prov = {"source_speaker": h.speaker}
            if mp.get(h.speaker) is None:
                un.append(Hyp(h.session, h.device, h.speaker, h.start, h.end, h.text, h.confidence,
                              h.system, prov))
            else:
                al.append(Hyp(h.session, h.device, mp[h.speaker], h.start, h.end, h.text,
                              h.confidence, h.system, prov))
        aligned[s], unmatched[s] = al, un
    return aligned, unmatched, log


class _Index:
    """Per-speaker interval index for fast overlap queries."""

    def __init__(self, hyps):
        self.by = defaultdict(list)
        for h in hyps:
            self.by[h.speaker].append(h)
        self.starts = {}
        self.maxdur = {}
        for k, v in self.by.items():
            v.sort(key=lambda h: (h.start, h.end))
            self.starts[k] = [h.start for h in v]
            self.maxdur[k] = max((h.dur for h in v), default=0.0)

    def query(self, spk, a, b):
        if spk not in self.by:
            return []
        lst, st = self.by[spk], self.starts[spk]
        lo = bisect.bisect_left(st, a - self.maxdur[spk] - 1e-9)
        hi = bisect.bisect_left(st, b)
        return [h for h in lst[lo:hi] if h.end > a and h.start < b]


def _unmatched_out(unmatched, fuser, reason="speaker_not_aligned_to_anchor"):
    return [_out(h, fuser, reason=reason) for hs in unmatched.values() for h in hs]


def _clipped_candidates(anchor_seg, aligned_idx, min_cover):
    """For each other system: characters of its aligned same-speaker segments whose spread time
    lies inside the anchor span, if those segments cover >= min_cover of the anchor span.
    Returns {sys: (chars, weight or None, [source segs])}."""
    out = {}
    a, b = anchor_seg.start, anchor_seg.end
    if b <= a:
        return out
    for s, idx in aligned_idx.items():
        segs = idx.query(anchor_seg.speaker, a, b)
        if not segs:
            continue
        cover = intersect_len(union([(h.start, h.end) for h in segs]), [[a, b]]) / (b - a)
        if cover < min_cover:
            continue
        chars = [c for h in segs for t, c in spread_chars(h.start, h.end, h.text) if a <= t <= b]
        confs = [h.confidence for h in segs]
        w = float(np.mean(confs)) if all(c is not None for c in confs) else None
        out[s] = (chars, w, segs)
    return out


def _used_report(aligned, used_ids, fuser, reason):
    return [_out(h, fuser, reason=reason) for hs in aligned.values() for h in hs if id(h) not in used_ids]


# =============================================================== fusers
class AnchorOnly(Fuser):
    name = "anchor_only"

    def fuse(self, hyps_by_system, anchor):
        check_single_track(hyps_by_system)
        n_other = sum(len(hs) for s, hs in hyps_by_system.items() if s != anchor)
        # no alignment is attempted, so nothing is 'unmatched'; other systems are ignored by definition
        return FusionResult([_out(h, self.name) for h in hyps_by_system[anchor]], [],
                            {"anchor": anchor, "n_other_segments_ignored_by_definition": n_other})


class GlobalSpeakerAlignment(Fuser):
    """Output = anchor unchanged; the product is the alignment (log) and the unmatched speakers."""
    name = "global_speaker_alignment"

    def fuse(self, hyps_by_system, anchor):
        check_single_track(hyps_by_system)
        aligned, unmatched, log = align_all(hyps_by_system, anchor)
        return FusionResult([_out(h, self.name) for h in hyps_by_system[anchor]],
                            _unmatched_out(unmatched, self.name), {"anchor": anchor, "alignment": log})


class RoverChar(Fuser):
    """Character ROVER with the anchor as backbone.

    Per anchor segment, every other system whose aligned same-speaker segments cover >= min_cover of
    the anchor span contributes the characters (spread uniformly over its segments) falling inside
    the span. Each contribution is aligned to the anchor characters with a Levenshtein backtrace
    (star/progressive alignment onto the backbone): every anchor character is a slot (filled by a
    character or a deletion) and every gap between anchor characters is a null-slot that may receive
    an inserted string. Votes per slot: weighted by `confidence` when ALL contributing segments carry
    one, otherwise uniform; ties -> anchor. Output text is normalised characters."""
    name = "rover_char"
    defaults = {"min_cover": 0.5}

    def fuse(self, hyps_by_system, anchor):
        from rapidfuzz.distance import Levenshtein
        check_single_track(hyps_by_system)
        aligned, unmatched, alog = align_all(hyps_by_system, anchor)
        idx = {s: _Index(v) for s, v in aligned.items()}
        out, used, n_changed = [], set(), 0
        all_conf = all(h.confidence is not None for hs in hyps_by_system.values() for h in hs)
        for h in hyps_by_system[anchor]:
            cands = _clipped_candidates(h, idx, self.params["min_cover"])
            base = tokenize(h.text)
            if not cands:
                out.append(_out(h, self.name, n_voters=1))
                continue
            wa = h.confidence if all_conf and h.confidence is not None else 1.0
            slots = [defaultdict(float) for _ in base]
            gaps = [defaultdict(float) for _ in range(len(base) + 1)]
            for i, c in enumerate(base):
                slots[i][c] += wa
            for g in gaps:
                g[""] += wa
            for s, (chars, w, segs) in cands.items():
                used.update(id(x) for x in segs)
                w = w if (all_conf and w is not None) else 1.0
                sub = list(base)  # default: will be overwritten
                fill = [None] * len(base)
                ins = [""] * (len(base) + 1)
                for op in Levenshtein.opcodes(base, chars):
                    if op.tag in ("equal", "replace"):
                        for k in range(op.src_end - op.src_start):
                            fill[op.src_start + k] = chars[op.dest_start + k]
                    elif op.tag == "delete":
                        for k in range(op.src_start, op.src_end):
                            fill[k] = ""
                    elif op.tag == "insert":
                        ins[op.src_start] += "".join(chars[op.dest_start:op.dest_end])
                for i, f in enumerate(fill):
                    slots[i][f if f is not None else ""] += w
                for i, x in enumerate(ins):
                    gaps[i][x] += w

            def vote(tally, anchor_val):
                best = max(tally.values())
                win = [k for k, v in tally.items() if abs(v - best) < 1e-12]
                return anchor_val if anchor_val in win else sorted(win)[0]
            res = []
            for i in range(len(base) + 1):
                res.append(vote(gaps[i], ""))
                if i < len(base):
                    res.append(vote(slots[i], base[i]))
            text = "".join(res)
            if text != "".join(base):
                n_changed += 1
            out.append(_out(h.replace(text=text), self.name, n_voters=1 + len(cands)))
        un = _unmatched_out(unmatched, self.name) + _used_report(aligned, used, self.name,
                                                                  "aligned_but_no_anchor_coverage")
        return FusionResult(out, un, {"anchor": anchor, "n_anchor_segments_changed": n_changed,
                                      "confidence_weighted": all_conf, "alignment": alog})


class Medoid(Fuser):
    """Per anchor segment: among the anchor text and the clipped aligned candidates (as in
    rover_char), select the one minimising the summed edit distance to all others; ties -> anchor."""
    name = "medoid"
    defaults = {"min_cover": 0.5}

    def fuse(self, hyps_by_system, anchor):
        check_single_track(hyps_by_system)
        aligned, unmatched, alog = align_all(hyps_by_system, anchor)
        idx = {s: _Index(v) for s, v in aligned.items()}
        out, used, picks = [], set(), defaultdict(int)
        for h in hyps_by_system[anchor]:
            cands = _clipped_candidates(h, idx, self.params["min_cover"])
            for _, (_, _, segs) in cands.items():
                used.update(id(x) for x in segs)
            texts = [(anchor, tokenize(h.text))] + [(s, c[0]) for s, c in cands.items()]
            cost = [sum(edit_distance(t, u) for _, u in texts) for _, t in texts]
            best = min(cost)
            j = 0 if cost[0] == best else cost.index(best)
            picks[texts[j][0]] += 1
            out.append(_out(h if j == 0 else h.replace(text="".join(texts[j][1])), self.name,
                            selected_from=texts[j][0]))
        un = _unmatched_out(unmatched, self.name) + _used_report(aligned, used, self.name,
                                                                  "aligned_but_no_anchor_coverage")
        return FusionResult(out, un, {"anchor": anchor, "picks": dict(picks), "alignment": alog})


class Conservative(Fuser):
    """Anchor + non-anchor segments that (i) belong to a speaker aligned to the anchor, (ii) overlap
    the anchor's segments of that speaker by <= max_anchor_overlap of their own duration, and
    (iii) are supported by >= m non-anchor systems (itself included) whose aligned same-speaker
    segments have time IoU >= iou and normalised char similarity >= sim. Anchor content is never
    deleted. Among agreeing candidates the one from the earliest system in `order` (default: input
    order) is added once."""
    name = "conservative"
    defaults = {"m": 2, "max_anchor_overlap": 0.2, "iou": 0.5, "sim": 0.7}

    def fuse(self, hyps_by_system, anchor):
        check_single_track(hyps_by_system)
        p = self.params
        aligned, unmatched, alog = align_all(hyps_by_system, anchor)
        a_idx = _Index(hyps_by_system[anchor])
        idx = {s: _Index(v) for s, v in aligned.items()}
        sys_order = [s for s in hyps_by_system if s != anchor]
        cands, overlapping, unsupported = [], 0, []
        for s in sys_order:
            for h in aligned[s]:
                toks = tokenize(h.text)
                if h.dur <= 0 or not toks:
                    continue
                ov = intersect_len(union([(x.start, x.end) for x in a_idx.query(h.speaker, h.start, h.end)]),
                                   [[h.start, h.end]]) / h.dur
                if ov > p["max_anchor_overlap"]:
                    overlapping += 1  # matched to anchor content -> anchor kept
                    continue
                support = [s]
                for s2 in sys_order:
                    if s2 == s:
                        continue
                    for x in idx[s2].query(h.speaker, h.start, h.end):
                        if iou(h.start, h.end, x.start, x.end) >= p["iou"] and \
                                char_similarity(toks, tokenize(x.text)) >= p["sim"]:
                            support.append(s2)
                            break
                if len(support) >= p["m"]:
                    cands.append((-(len(support)), sys_order.index(s), h, toks))
                else:
                    unsupported.append(h)
        cands.sort(key=lambda x: (x[0], x[1], x[2].start))
        added, added_idx = [], defaultdict(list)
        for _, _, h, toks in cands:
            dup = any(iou(h.start, h.end, y.start, y.end) >= p["iou"] and
                      char_similarity(toks, tokenize(y.text)) >= p["sim"] for y in added_idx[h.speaker])
            if dup:
                continue
            added.append(h)
            added_idx[h.speaker].append(h)
        out = [_out(h, self.name) for h in hyps_by_system[anchor]] + \
              [_out(h, self.name, added=True) for h in added]
        un = _unmatched_out(unmatched, self.name) + \
            [_out(h, self.name, reason="new_content_insufficient_support") for h in unsupported]
        return FusionResult(out, un, {"anchor": anchor, "n_added": len(added),
                                      "n_supported_but_duplicate": len(cands) - len(added),
                                      "n_overlapping_anchor_kept_anchor": overlapping, "alignment": alog})


class Union(Fuser):
    """ANALYSIS BOUND, expected to raise insertions: union of all systems' segments after speaker
    alignment; unaligned speakers are kept as extra speakers '<system>:<speaker>'. Near-duplicates
    (same aligned speaker, IoU >= iou and char similarity >= sim) are removed, keeping the anchor's
    segment, else the one with more characters."""
    name = "union"
    defaults = {"iou": 0.5, "sim": 0.7}

    def fuse(self, hyps_by_system, anchor):
        check_single_track(hyps_by_system)
        p = self.params
        aligned, unmatched, alog = align_all(hyps_by_system, anchor)
        pool = [(0, h) for h in hyps_by_system[anchor]]
        pool += [(1, h) for hs in aligned.values() for h in hs]
        extra = []
        for s, hs in unmatched.items():
            for h in hs:
                extra.append(h.replace(speaker=f"{s}:{h.speaker}"))
        pool += [(1, h) for h in extra]
        toks = {id(h): tokenize(h.text) for _, h in pool}
        pool.sort(key=lambda x: (x[0], -len(toks[id(x[1])]), -x[1].dur))
        kept = defaultdict(list)
        out, removed = [], []
        for pri, h in pool:
            t = toks[id(h)]
            dup = None
            if pri:
                for y in kept[h.speaker]:
                    if iou(h.start, h.end, y.start, y.end) >= p["iou"] and char_similarity(t, toks[id(y)]) >= p["sim"]:
                        dup = y
                        break
            if dup is not None:  # matched to a kept segment (not 'unmatched'); counted in the log
                removed.append(h)
                continue
            kept[h.speaker].append(h)
            out.append(_out(h, self.name))
        un = _unmatched_out(unmatched, self.name, "speaker_not_aligned_kept_as_extra_speaker")
        return FusionResult(out, un, {"anchor": anchor, "n_removed_duplicates": len(removed),
                                      "n_extra_speaker_segments": len(extra), "alignment": alog})


FUSERS = {"anchor_only": AnchorOnly, "global_speaker_alignment": GlobalSpeakerAlignment,
          "rover_char": RoverChar, "conservative": Conservative, "union": Union, "medoid": Medoid}


def default_fusers():
    """Fusers run by the driver, all with fixed (untuned) parameters. conservative[m=1] is a fixed
    variant reported separately (it is the only way conservative can add anything in pairwise mode,
    where only one non-anchor system exists); it was not selected on data."""
    return [AnchorOnly(), GlobalSpeakerAlignment(), RoverChar(), Conservative(), Conservative(m=1),
            Union(), Medoid()]


# =============================================================== driver
@functools.lru_cache(maxsize=None)
def _load(system, key):
    return tuple(read_jsonl(HYPS_ROOT / system / f"{key}.jsonl"))


@functools.lru_cache(maxsize=None)
def _ref(key):
    return tuple(h.to_utterance() for h in load_reference(key))


def _sig(segs):
    h = hashlib.md5()
    for x in sorted(segs, key=lambda x: (x.speaker, x.start, x.end)):
        h.update(f"{x.speaker}|{x.start:.3f}|{x.end:.3f}|{''.join(tokenize(x.text))}\n".encode())
    return h.hexdigest()


def cpcer_hungarian(ref, hyp):
    """Exact cpCER for inputs with > 20 speakers (meeteval refuses those): Hungarian assignment on
    Levenshtein distances with 'unassigned' options (ref -> all deletions, hyp -> all insertions);
    S/I/D of matched pairs from meeteval's siso. Equals meeteval's cp_word_error_rate (checked in
    tests on <= 20-speaker inputs) up to tie-breaking between equal-cost assignments."""
    import meeteval
    from scipy.optimize import linear_sum_assignment
    from .. import evaluate as EV
    R = EV._per_speaker([(u.start, u.speaker, u.text) for u in ref])
    H = EV._per_speaker([(s.start, s.speaker, s.text or "") for s in hyp])
    rk, hk = sorted(R), sorted(H)
    rt = [R[k].split() for k in rk]
    ht = [H[k].split() for k in hk]
    nr, nh = len(rk), len(hk)
    big = nr + nh
    C = np.zeros((big, big))
    for i in range(nr):
        for j in range(nh):
            C[i, j] = edit_distance(rt[i], ht[j])
        C[i, nh:] = len(rt[i])           # ref unassigned
    for j in range(nh):
        C[nr:, j] = len(ht[j])           # hyp unassigned
    rows, cols = linear_sum_assignment(C)
    S = I = D = 0
    assign = {}
    for i, j in zip(rows, cols):
        if i < nr and j < nh:
            e = meeteval.wer.siso_word_error_rate(R[rk[i]], H[hk[j]])
            S, I, D = S + e.substitutions, I + e.insertions, D + e.deletions
            assign[rk[i]] = hk[j]
        elif i < nr:
            D += len(rt[i])
            assign[rk[i]] = None
        elif j < nh:
            I += len(ht[j])
    n = sum(len(t) for t in rt)
    return {"cpCER": (S + I + D) / n, "cpCER_sub": S, "cpCER_ins": I, "cpCER_del": D,
            "speaker_assignment": assign}


def score_segments(key, segs):
    from .. import evaluate as EV
    from ..segments import Segment
    ref = list(_ref(key))
    hs = [Segment(h.start, h.end, h.speaker, h.text or "") for h in segs]
    if len({h.speaker for h in hs}) > 20:
        m = cpcer_hungarian(ref, hs)
    else:
        m = EV.compute_cpcer(ref, hs)
    n_ref = len({u.speaker for u in ref})
    n_hyp = len({h.speaker for h in hs})
    return {"cpCER": m["cpCER"], "S": m["cpCER_sub"], "I": m["cpCER_ins"], "D": m["cpCER_del"],
            "n_hyp_spk": n_hyp, "spk_count_err": n_hyp - n_ref}


def _safe(s):
    return s.replace("/", "_").replace("[", "_").replace("]", "").replace("=", "-").replace(",", "_")


def _task(args):
    """One (recording, anchor, partner|ALL) group; runs every fuser."""
    key, anchor, partner, systems, write_fused, anchor_tag = args
    hbs = {s: list(_load(s, key)) for s in systems}
    hbs = {anchor: hbs[anchor], **{s: v for s, v in hbs.items() if s != anchor}}
    rows, sig_cache = [], {}
    anchor_sig = None
    group_un, group_log = {}, {}
    for f in default_fusers():
        r = f.fuse(hbs, anchor)
        sig = _sig(r.segments)
        if f.name == "anchor_only":
            anchor_sig = sig
        if sig not in sig_cache:
            sig_cache[sig] = score_segments(key, r.segments)
        m = dict(sig_cache[sig])
        n_un_spk = sum(1 for h in r.unmatched if (h.provenance or {}).get("reason", "").startswith("speaker_not_aligned"))
        log = {k: v for k, v in r.log.items() if k != "alignment"}
        log.update(params=f.params, systems=systems, metrics=m, identical_to_anchor_only=(sig == anchor_sig))
        if write_fused:  # full layout: fusion/<fuser>/<anchor>/<partner|ALL>/<key>/
            d = FUSION_ROOT / _safe(f.label) / _safe(anchor_tag) / _safe(partner) / key
            d.mkdir(parents=True, exist_ok=True)
            write_jsonl(r.unmatched, d / "unmatched.jsonl")
            if sig != anchor_sig or (f.name == "anchor_only" and partner == "ALL"):
                write_jsonl(r.segments, d / "fused.jsonl")
            if f.name == "global_speaker_alignment":
                write_json(d / "alignment.json", r.log.get("alignment"))
            write_json(d / "log.json", log)
        else:  # compact layout for the other pairwise groups: one deduplicated file per group
            for h in r.unmatched:
                k2 = (h.provenance["source_system"], h.provenance["source_speaker"], h.start, h.end, h.text)
                if k2 not in group_un:
                    group_un[k2] = h.replace(system="fusion:pairwise",
                                             provenance={**h.provenance, "fuser": [], "reason": {}})
                group_un[k2].provenance["fuser"].append(f.label)
                group_un[k2].provenance["reason"][f.label] = h.provenance.get("reason")
            group_log[f.label] = log
        rows.append({"fuser": f.label, "anchor": anchor, "anchor_tag": anchor_tag, "partner": partner,
                     "recording": key, "session": key.rsplit("_", 1)[0], "device": key.rsplit("_", 1)[1],
                     "n_unmatched_speaker_segs": n_un_spk, "n_unmatched_segs": len(r.unmatched),
                     "n_out_segs": len(r.segments), **m})
    if not write_fused:
        d = FUSION_ROOT / "pairwise_compact" / _safe(anchor) / _safe(partner) / key
        d.mkdir(parents=True, exist_ok=True)
        write_jsonl(group_un.values(), d / "unmatched.jsonl")
        write_json(d / "log.json", group_log)
    return rows


def _system_means(device, systems, sessions):
    from .score import SCORE_CACHE
    out = {}
    for s in systems:
        v = []
        for sess in sessions:
            for dev in ([device] if device else DEVICES):
                p = SCORE_CACHE / s / f"{sess}_{dev}.json"
                if p.exists():
                    v.append(json.loads(p.read_text("utf-8"))["cpCER"])
        if len(v) == len(sessions) * (1 if device else len(DEVICES)):
            out[s] = float(np.mean(v)) * 100
    return out


def choose_anchors(systems):
    """baseline; best in-sample (all sessions, both devices, same anchor for D1 and R1);
    best leave-one-session-out (per held-out session, best on the other sessions, both devices)."""
    full = _system_means(None, systems, SESSIONS)
    best_in = min(full, key=full.get)
    loso = {}
    for held in SESSIONS:
        rest = [s for s in SESSIONS if s != held]
        m = _system_means(None, systems, rest)
        loso[held] = min(m, key=m.get)
    return {"baseline": BASELINE if BASELINE in systems else None, "best_insample": best_in,
            "best_loso": loso, "means": full}


def run_all(jobs=16):
    import pandas as pd
    all_systems = list_systems()
    systems = analysis_systems(all_systems)
    # only systems with every recording
    systems = [s for s in systems if all((HYPS_ROOT / s / f"{k}.jsonl").exists()
                                         for k in [f"{a}_{b}" for a in SESSIONS for b in DEVICES])]
    anchors = choose_anchors(systems)
    write_json(PHASE1_ROOT / "fusion_anchors.json", anchors)
    import shutil  # outputs are fully regenerated (cheap) so that no stale combination survives
    if FUSION_ROOT.exists():
        shutil.rmtree(FUSION_ROOT)
    tasks = []
    named = {anchors["best_insample"], anchors["baseline"]} - {None}
    for dev in DEVICES:
        for sess in SESSIONS:
            key = f"{sess}_{dev}"
            # all-system mode
            for tag, a in (("baseline", anchors["baseline"]), ("best_insample", anchors["best_insample"]),
                           ("best_loso", anchors["best_loso"][sess])):
                if a:
                    tasks.append((key, a, "ALL", systems, True, f"{tag}={a}"))
            # pairwise mode: all ordered pairs
            for a, b in itertools.permutations(systems, 2):
                tasks.append((key, a, b, [a, b], a in named, a))
    rows = []
    with ProcessPoolExecutor(jobs) as ex:
        for r in ex.map(_task, tasks, chunksize=2):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(PHASE1_ROOT / "fusion_all_runs.csv", index=False)
    return df, anchors, all_systems, systems


def _oracles(device):
    """pairwise (mean and per recording) and all-system oracle numbers from section 3."""
    import pandas as pd
    pw = pd.read_csv(PHASE1_ROOT / f"pairwise_oracle_{device}.csv", index_col=0)
    comp = json.loads((PHASE1_ROOT / f"complementarity_{device}.json").read_text("utf-8"))
    cache = json.loads((PHASE1_ROOT / "cache" / "complementarity" / f"pairwise_{device}.json").read_text("utf-8"))
    per = {}
    for ck, v in cache.items():
        k, a, b = ck.split("|")
        per[(k, a, b)] = per[(k, b, a)] = v["cpCER"] * 100
    allo = {k: v["cpCER"] * 100 for k, v in comp["all_oracle"].items()}
    return pw, per, allo, comp["all_oracle_mean"]


def write_tables(df, anchors, all_systems, systems):
    import pandas as pd
    for dev in DEVICES:
        d = df[df.device == dev].copy()
        pw, per, allo, allo_mean = _oracles(dev)
        d["cpCER"] *= 100

        def oracle_row(r):
            if r.partner == "ALL":
                return allo.get(r.recording, math.nan)
            return per.get((r.recording, r.anchor, r.partner), math.nan)
        d["oracle_cpCER"] = d.apply(oracle_row, axis=1)
        d["oracle_kind"] = np.where(d.partner == "ALL", "all-system ORACLE", "pairwise ORACLE")
        anchor_cp = {(r.recording, r.anchor): r.cpCER for r in d[d.fuser == "anchor_only"].itertuples()}
        d["anchor_cpCER"] = [anchor_cp.get((r.recording, r.anchor), math.nan) for r in d.itertuples()]
        d["delta_vs_anchor"] = d.cpCER - d.anchor_cpCER
        cols = ["fuser", "anchor_tag", "partner", "session", "cpCER", "S", "I", "D", "spk_count_err",
                "n_unmatched_speaker_segs", "n_unmatched_segs", "anchor_cpCER", "delta_vs_anchor",
                "oracle_cpCER", "oracle_kind"]
        d[cols].sort_values(["partner", "anchor_tag", "fuser", "session"]).to_csv(PHASE1_ROOT / f"fusion_{dev}.csv", index=False)
        g = d.groupby(["fuser", "anchor_tag", "partner"], as_index=False)
        mean = g.agg(cpCER=("cpCER", "mean"), S=("S", "mean"), I=("I", "mean"), D=("D", "mean"),
                     spk_count_err=("spk_count_err", "mean"), n_unmatched_speaker_segs=("n_unmatched_speaker_segs", "mean"),
                     n_unmatched_segs=("n_unmatched_segs", "mean"), anchor_cpCER=("anchor_cpCER", "mean"),
                     delta_vs_anchor=("delta_vs_anchor", "mean"), oracle_cpCER=("oracle_cpCER", "mean"),
                     n_sessions=("session", "nunique"))
        mean.to_csv(PHASE1_ROOT / f"fusion_{dev}_mean.csv", index=False)
        allm = mean[mean.partner == "ALL"].sort_values(["anchor_tag", "cpCER"])
        named = {anchors["baseline"], anchors["best_insample"]}
        pm = mean[(mean.partner != "ALL") & (mean.anchor_tag.isin(named))].copy()
        # pairwise summary per fuser x anchor: best partner and mean over partners
        summ = []
        for (fu, at), gg in mean[mean.partner != "ALL"].groupby(["fuser", "anchor_tag"]):
            b = gg.loc[gg.cpCER.idxmin()]
            same = bool((gg.delta_vs_anchor.abs() < 1e-9).all())
            summ.append({"fuser": fu, "anchor": at, "anchor_cpCER": b.anchor_cpCER, "mean_over_partners": gg.cpCER.mean(),
                         "best_partner": "(all partners: output = anchor)" if same else b.partner, "best_pair_cpCER": b.cpCER, "pair_ORACLE_for_best_partner": b.oracle_cpCER,
                         "n_partners_improving": int((gg.delta_vs_anchor < -1e-9).sum()), "n_partners": len(gg)})
        summ = pd.DataFrame(summ)
        summ.to_csv(PHASE1_ROOT / f"fusion_{dev}_pairwise_summary.csv", index=False)
        s_named = summ[summ.anchor.isin(named)].sort_values(["anchor", "fuser"])
        L = [f"# Fusion results — device {dev}", "",
             presence_note(all_systems), "", excluded_note(all_systems), "",
             f"Fusion pool ({len(systems)} systems with all 6 recordings): " + ", ".join(f"`{s}`" for s in systems) + ".", "",
             "All parameters at their defaults (m=2, IoU 0.5, char-sim 0.7, anchor-overlap 0.2, min_cover 0.5, "
             "uniform votes — no system provides confidences). **No tuning was done**, so there are no "
             "cross-validated numbers; `conservative[m=1]` is a fixed variant, not tuned. Identical parameters on D1 and R1.", "",
             "Anchors: `baseline` = " + f"`{anchors['baseline']}`; `best_insample` = `{anchors['best_insample']}` "
             "(lowest mean cpCER over all 3 sessions x both devices — **selected on the evaluation data, in-sample**); "
             "`best_loso` = per held-out session, the best system on the other two sessions (both devices): "
             + ", ".join(f"{k}: `{v}`" for k, v in anchors["best_loso"].items()) + ".", "",
             "Columns: cpCER %, S/I/D counts, speaker-count error (n_hyp - n_ref) — all means over the 3 sessions. "
             "n_unmatched_speaker_segs = non-anchor segments whose speaker did not align to an anchor speaker; "
             "n_unmatched_segs = everything written to unmatched.jsonl (unaligned-speaker segments + aligned content with no anchor counterpart [rover/medoid] or unsupported new content [conservative]). "
             "**oracle_cpCER is an ORACLE** (reference-aware candidate selection from section 3: the pairwise "
             "ORACLE for the pair, the all-system ORACLE for ALL).", "",
             "## All-system mode", "", md_table(allm.drop(columns=["partner"])), "",
             "## Pairwise mode — summary over all partners", "",
             "Per fuser x anchor: mean over partners, best partner, and the pairwise ORACLE for that best pair. "
             "In pairwise mode rover_char / medoid / conservative (m=2) cannot change the anchor by construction "
             "(2 uniform voters -> ties go to the anchor; medoid of 2 is a tie; m=2 needs two non-anchor systems).", "",
             md_table(s_named), "",
             f"All anchors: `fusion_{dev}_pairwise_summary.csv`; every (fuser, anchor, partner, session) row: `fusion_{dev}.csv`.", "",
             "## Pairwise mode — named anchors, every partner (means over sessions)", "",
             md_table(pm[pm.fuser.isin(["union", "conservative[m=1]"])].sort_values(["anchor_tag", "fuser", "cpCER"])), ""]
        (PHASE1_ROOT / f"fusion_{dev}.md").write_text("\n".join(L) + "\n", "utf-8")


def alignment_tables(anchors, systems):
    """Readable alignment tables for the named anchors (all-system mode)."""
    L = ["# Global speaker alignment (time-overlap Hungarian; no audio)", ""]
    for dev in DEVICES:
        for sess in SESSIONS:
            key = f"{sess}_{dev}"
            for tag in ("baseline", "best_insample"):
                a = anchors[tag]
                p = FUSION_ROOT / "global_speaker_alignment" / _safe(f"{tag}={a}") / "ALL" / key / "alignment.json"
                if not p.exists():
                    continue
                al = json.loads(p.read_text("utf-8"))
                L += [f"## {key} — anchor {tag} = `{a}`", "", "| system | mapping (system spk -> anchor spk; None = unmatched) |", "|---|---|"]
                for s, v in al.items():
                    L.append(f"| {short(s, 60)} | " + ", ".join(f"{k}->{m}" for k, m in v["mapping"].items()) + " |")
                L.append("")
    (PHASE1_ROOT / "fusion_alignment.md").write_text("\n".join(L) + "\n", "utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--tables-only", action="store_true", help="rebuild tables from fusion_all_runs.csv")
    a = ap.parse_args(argv)
    if a.tables_only:
        import pandas as pd
        df = pd.read_csv(PHASE1_ROOT / "fusion_all_runs.csv")
        anchors = json.loads((PHASE1_ROOT / "fusion_anchors.json").read_text("utf-8"))
        all_systems = list_systems()
        systems = sorted(set(df.anchor))
        write_tables(df, anchors, all_systems, systems)
        return
    df, anchors, all_systems, systems = run_all(a.jobs)
    write_tables(df, anchors, all_systems, systems)
    alignment_tables(anchors, systems)
    print(f"[fusion] {len(df)} rows; anchors: {anchors['baseline']} | in-sample best {anchors['best_insample']} | "
          f"LOSO {anchors['best_loso']}")


if __name__ == "__main__":
    main()
