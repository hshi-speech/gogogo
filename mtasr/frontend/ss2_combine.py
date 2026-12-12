"""Combine MOSS outputs on the two MossFormer2_SS_16K streams of ONE device into one hypothesis.

Inputs (same device only): hyps/moss__fe-ss2-s1/<id>.jsonl, hyps/moss__fe-ss2-s2/<id>.jsonl
(speakers prefixed s1_/s2_), stream audio data/frontend/ss2/<session>/<device>.s{1,2}.wav and, for
mixlinked, the same device's baseline mixture hypothesis hyps/moss_transcribe_diarize/<id>.jsonl.
No reference is read.

  moss__fe-ss2-union      all segments of both streams, stream-distinct speakers
  moss__fe-ss2-linked     cross-stream speaker merge when the ERes2NetV2 centroid cosine > 0.6
                          (greedy one-to-one, highest cosine first; embeddings from the stream audio)
  moss__fe-ss2-mixlinked  each stream speaker -> the mixture-MOSS speaker with the largest same-time
                          overlap (summed segment intersection); no overlap -> stays a new speaker

    .venv/bin/python -m mtasr.frontend.ss2_combine [--recs ...] [--tau 0.6]
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from ..ensemble.schema import HYPS_ROOT, RESULTS_ROOT, read_jsonl, write_jsonl, recordings
from .views import out_paths

log = logging.getLogger("ss2_combine")
SR = 16000
MIX = "moss_transcribe_diarize"
S1, S2 = "moss__fe-ss2-s1", "moss__fe-ss2-s2"


def overlap(a, b):
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def centroids(hyps, wav, embedder, min_s=1.0, max_segs=40):
    """speaker -> L2-normalised mean of per-segment embeddings (segments >= min_s, longest first,
    each cropped to <= 15 s); falls back to all segments if a speaker has none >= min_s."""
    by = defaultdict(list)
    for h in hyps:
        by[h.speaker].append(h)
    out, info = {}, {}
    for spk, lst in by.items():
        lst = sorted(lst, key=lambda h: -h.dur)
        use = [h for h in lst if h.dur >= min_s][:max_segs] or lst[:max_segs]
        clips = [wav[int(h.start * SR):int(min(h.end, h.start + 15.0) * SR)] for h in use]
        clips = [c for c in clips if len(c) > int(0.1 * SR)]
        if not clips:
            continue
        e = embedder.embed(clips)
        c = e.mean(0)
        out[spk] = c / (np.linalg.norm(c) + 1e-9)
        info[spk] = {"n_segs": len(clips), "speech_s": round(sum(len(c) for c in clips) / SR, 1)}
    return out, info


def build(key, embedder, tau=0.6):
    sess, dev = key.rsplit("_", 1)
    p1, p2 = HYPS_ROOT / S1 / f"{key}.jsonl", HYPS_ROOT / S2 / f"{key}.jsonl"
    if not (p1.exists() and p2.exists()):
        log.warning("missing stream hyps for %s", key)
        return None
    h1, h2 = read_jsonl(p1), read_jsonl(p2)
    both = sorted(h1 + h2, key=lambda h: (h.start, h.end, h.speaker))
    base_prov = {"frontend": "ss2 (MossFormer2_SS_16K, whole-file 8 s/1 s stitching)",
                 "streams": [str(p1), str(p2)], "device_only": dev}
    report = {"recording": key}
    # union
    name = "moss__fe-ss2-union"
    write_jsonl([h.replace(system=name, provenance=dict(base_prov, combine="union")) for h in both],
                HYPS_ROOT / name / f"{key}.jsonl")
    # linked (embeddings from each stream's own audio)
    w1, _ = sf.read(str(out_paths("ss2", sess, dev)[0]), dtype="float32")
    w2, _ = sf.read(str(out_paths("ss2", sess, dev)[1]), dtype="float32")
    c1, i1 = centroids(h1, w1, embedder)
    c2, i2 = centroids(h2, w2, embedder)
    pairs = sorted(((float(c1[a] @ c2[b]), a, b) for a in c1 for b in c2), reverse=True)
    used1, used2, mapping = set(), set(), {}
    for cos, a, b in pairs:
        if cos <= tau:
            break
        if a in used1 or b in used2:
            continue
        used1.add(a); used2.add(b)
        mapping[b] = a  # s2 speaker takes the s1 label
    name = "moss__fe-ss2-linked"
    write_jsonl([h.replace(speaker=mapping.get(h.speaker, h.speaker), system=name,
                           provenance=dict(base_prov, combine="linked", embedder="eres2netv2_zh", tau=tau,
                                           orig_speaker=h.speaker)) for h in both],
                HYPS_ROOT / name / f"{key}.jsonl")
    report["linked"] = {"tau": tau, "merges": mapping, "centroid_info": {**i1, **i2},
                        "cosine_matrix": {a: {b: round(float(c1[a] @ c2[b]), 3) for b in c2} for a in c1}}
    # mixlinked (same device's mixture MOSS hypothesis)
    mix = read_jsonl(HYPS_ROOT / MIX / f"{key}.jsonl")
    ov = defaultdict(lambda: defaultdict(float))
    for h in both:
        for m in mix:
            if m.end > h.start and m.start < h.end:
                ov[h.speaker][m.speaker] += overlap(h, m)
    mmap = {}
    for spk in {h.speaker for h in both}:
        if ov[spk]:
            best = max(ov[spk].items(), key=lambda kv: kv[1])
            if best[1] > 0:
                mmap[spk] = best[0]
    name = "moss__fe-ss2-mixlinked"
    write_jsonl([h.replace(speaker=mmap.get(h.speaker, h.speaker), system=name,
                           provenance=dict(base_prov, combine="mixlinked", mixture_hyp=MIX,
                                           orig_speaker=h.speaker)) for h in both],
                HYPS_ROOT / name / f"{key}.jsonl")
    report["mixlinked"] = {"mapping": mmap,
                           "overlap_s": {s: {m: round(v, 1) for m, v in d.items()} for s, d in ov.items()}}
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--recs", nargs="+", default=recordings())
    ap.add_argument("--tau", type=float, default=0.6)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from ..speaker.embedding import get_embedder
    emb = get_embedder("eres2netv2_zh")
    reports = []
    for k in a.recs:
        r = build(k, emb, a.tau)
        if r:
            reports.append(r)
            log.info("%s: linked merges %s; mixlinked %s", k, r["linked"]["merges"], r["mixlinked"]["mapping"])
    out = RESULTS_ROOT / "phase2" / "frontend" / "ss2_linking.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reports, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
