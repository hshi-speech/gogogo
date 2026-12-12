"""Phase 2 R6: ASR-level ensembling on the adopted best (`moss-diarg__nemotron3__beam2__M3-diar+c0.05`).

Pre-registration: results/phase2/asr_ens/PREREG.md (copied into results.md). All decision code is reference-free and
per recording (D1 and R1 never combined); references are read only by the scorer (p2score / mtasr.evaluate) and by
the ORACLE change-accuracy helper (`oracle_changes`, dev analysis).

  R6-B  clean-segment ROVER: FireRedASR2-AED / Qwen3-ASR-1.7B (clean_seg_workers, own venvs) and SenseVoice (seg_asr
        runner, main venv) on the anchor's non-overlapped >= 1 s segments, then char-ROVER / agreement variants.
  R6-C  Nemotron-anchored per-speaker char-ROVER across 13 whole-file MOSS decodes (speakers of every decode
        Hungarian-mapped onto the Nemotron-3 speakers with diar_guided's helpers; diar_guided is used as a library).
  R6-D  chunked MOSS (moss__chunk600) re-linked per chunk onto Nemotron speakers; + adopted centroid step; voter in R6-C.

    .venv/bin/python -m mtasr.ensemble.asr_ens gpu-b            # R6-B candidate ASR (GPU, one recording / process)
    .venv/bin/python -m mtasr.ensemble.asr_ens r6b
    .venv/bin/python -m mtasr.ensemble.asr_ens r6d-link         # writes hyps/moss-chunk600-nemolink__hung
    .venv/bin/python -m mtasr.ensemble.asr_ens r6d-embed        # ERes2Net-aug on chunk600 segments (GPU <= 2.5 GB)
    .venv/bin/python -m mtasr.ensemble.asr_ens r6d
    .venv/bin/python -m mtasr.ensemble.asr_ens r6c              # includes the P4 (+chunk600) voter family
    .venv/bin/python -m mtasr.ensemble.asr_ens report
"""
from __future__ import annotations

import argparse
import bisect
import functools
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT, WAV16_ROOT
from ..textnorm import tokenize
from .common import char_similarity, md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, read_jsonl, write_jsonl, recordings, split_recording
from . import p2score as P
from . import clean_seg_asr as CS

ANCHOR = "moss-diarg__nemotron3__beam2__M3-diar+c0.05"
SEGSYS = "moss__beam2"
NEMO = "nemotron3"
OUT = RESULTS_ROOT / "phase2" / "asr_ens"
BCACHE = RESULTS_ROOT / "phase2" / "clean_seg_asr" / "beam2"
PAD = 0.2
NEED_FREE_GB = 8.0
WORKER_BATCH = {"fireredasr2": (8, 120), "qwen3asr": (16, 240)}   # keeps peak alloc well under 7 GB
L_GRID = [1.0, 2.0, 3.0, 5.0]
CHUNK = "moss__chunk600"
NEMOLINK = "moss-chunk600-nemolink__hung"
NEMOLINK_C = "moss-chunk600-nemolink__hung+c0.05"
PREFIX = "moss-asrens"
RECS = recordings()


@functools.lru_cache(maxsize=None)
def load(system, key):
    return tuple(read_jsonl(HYPS_ROOT / system / f"{key}.jsonl"))


def toks(t):
    return tokenize(t or "")


# ===================================================================== R6-B: candidate ASR (GPU) ====
def b_targets(key, L=1.0):
    hs = load(ANCHOR, key)
    fl = CS.clean_flags(list(hs))
    return [i for i, h in enumerate(hs) if fl[i] and h.dur >= L]


def bcache(model, key):
    return BCACHE / f"{model}-pad{PAD:g}" / f"{key}.json"


def _sig(key):
    hs = load(ANCHOR, key)
    return [[i, hs[i].start, hs[i].end] for i in b_targets(key)]


def _cached(model, key):
    p = bcache(model, key)
    return p.exists() and json.loads(p.read_text("utf-8")).get("sig") == _sig(key)


def _log_gpu(rec):
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def run_worker(model, key):
    """One recording per process (worker in its own venv)."""
    if _cached(model, key):
        print(f"[asr_ens] {model} {key}: cached", flush=True)
        return
    cfg = CS.MODELS[model]
    hs = load(ANCHOR, key)
    sess, dev = split_recording(key)
    wav = str(WAV16_ROOT / sess / f"{dev}.wav")
    idx = b_targets(key)
    tmp = BCACHE / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{model}-{key}-in.json", tmp / f"{model}-{key}-out.json"
    inp.write_text(json.dumps({"pad": PAD, "items": [{"id": str(i), "wav": wav, "start": hs[i].start,
                                                      "end": hs[i].end} for i in idx]}), "utf-8")
    waited = CS.wait_gpu(NEED_FREE_GB)
    mb, ma = WORKER_BATCH[model]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma)]
    print("[asr_ens] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    items = {it["id"]: {"text": it["text"], "confidence": it["confidence"]} for it in res["items"]}
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    write_json(bcache(model, key), {"sig": _sig(key), "items": items, "meta": meta, "pad": PAD})
    _log_gpu({"model": model, "key": key, "n_segs": len(idx), **meta})


def run_sensevoice_one(key):
    """SenseVoice-Small via the R1-B1 funasr runner (main venv), same crops (pad 0.2)."""
    import torch
    from .seg_asr import Runner, crops
    hs = load(ANCHOR, key)
    idx = b_targets(key)
    t0 = time.time()
    r = Runner("sensevoice")
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    res = r.run(crops(key, [hs[i] for i in idx], pad=PAD))
    wall = time.time() - t1
    meta = {"model": "iic/SenseVoiceSmall (funasr, mtasr registry 'sensevoice')", "load_s": round(load_s, 1),
            "wall_s": round(wall, 1), "audio_s": round(sum(hs[i].dur + 2 * PAD for i in idx), 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "pad": PAD}
    items = {str(i): {"text": t, "confidence": c} for i, (t, c) in zip(idx, res)}
    write_json(bcache("sensevoice", key), {"sig": _sig(key), "items": items, "meta": meta, "pad": PAD})
    _log_gpu({"model": "sensevoice", "key": key, "n_segs": len(idx), **meta, "process_wall_s": round(time.time() - t0, 1)})


def gpu_b():
    OUT.mkdir(parents=True, exist_ok=True)
    for model in ("fireredasr2", "qwen3asr"):
        for key in RECS:
            run_worker(model, key)
    for key in RECS:
        if _cached("sensevoice", key):
            continue
        CS.wait_gpu(NEED_FREE_GB)
        subprocess.run([sys.executable, "-m", "mtasr.ensemble.asr_ens", "sv-one", "--key", key], check=True,
                       cwd=str(PROJECT_ROOT))


def cand(model, key):
    c = json.loads(bcache(model, key).read_text("utf-8"))
    assert c["sig"] == _sig(key), (model, key)
    return {int(i): v["text"] or "" for i, v in c["items"].items()}


# ============================================================== shared: change stats, ORACLE ====
def with_texts(anc, new, system, **prov):
    """new: {i: normalised text}; replaces where the normalised text differs."""
    out = []
    for i, h in enumerate(anc):
        t = new.get(i)
        if t is not None and list(t) != toks(h.text):
            out.append(h.replace(text=t, system=system, provenance={**(h.provenance or {}), **prov,
                                                                      "asr_ens_orig_text": h.text}))
        else:
            out.append(h.replace(system=system))
    return out


def change_stats(anc, hyps):
    n_seg = n_ch = 0
    for a, h in zip(anc, hyps):
        if a.text != h.text:
            d = Levenshtein.distance(toks(a.text), toks(h.text))
            if d:
                n_seg += 1
                n_ch += d
    return n_seg, n_ch


def oracle_changes(key, anc, hyps):
    """ORACLE/dev: per changed segment, semi-global edit distance of old/new text vs the reference chars of all
    speakers in [start-1, end+1] (clean_seg_asr.seg_targets / semiglobal)."""
    ch = [i for i, (a, h) in enumerate(zip(anc, hyps)) if a.text != h.text and toks(a.text) != toks(h.text)]
    if not ch:
        return dict(o_improved=0, o_worse=0, o_equal=0, o_net=0, o_changed=0)
    tg = CS.seg_targets(key, [(anc[i].start, anc[i].end) for i in ch], ctx=1.0)
    imp = wor = eq = net = cc = 0
    for i, t in zip(ch, tg):
        o, n = toks(anc[i].text), toks(hyps[i].text)
        eo, en = CS.semiglobal(o, t["window"]), CS.semiglobal(n, t["window"])
        net += en - eo
        cc += Levenshtein.distance(o, n)
        imp += en < eo; wor += en > eo; eq += en == eo
    return dict(o_improved=imp, o_worse=wor, o_equal=eq, o_net=net, o_changed=cc)


def _score_task(args):
    name, key, hyps = args
    from .. import evaluate as EV
    from .schema import load_reference
    m = P.score(name, key, hyps, fast=True)
    cer = EV.compute_cer([h.to_utterance() for h in load_reference(key)], [h.to_segment() for h in hyps])["CER"]
    return name, key, m["cpCER"], cer


def score_many(items, jobs=12):
    """items: [(name, key, hyps)] -> {(name, key): (cpCER, CER)} (p2score fast cpCER + mtasr.evaluate CER)."""
    with ProcessPoolExecutor(jobs) as ex:
        return {(n, k): (c, e) for n, k, c, e in ex.map(_score_task, items, chunksize=2)}


def evaluate_family(fam, variants, write=True, oracle=True):
    """variants: {cfg: {key: hyps}} -> rows (in-sample per cfg + LOSO composite), grid, selection."""
    items = [(f"{fam}__{c}", k, list(hs)) for c, per in variants.items() for k, hs in per.items()]
    sc = score_many(items)
    grid = {c: {k: sc[(f"{fam}__{c}", k)][0] for k in RECS} for c in variants}
    sel = CS.loso_shared(grid)
    rows = []
    for c, per in variants.items():
        name = f"{fam}__{c}"
        for k in RECS:
            hs = per[k]
            if write:
                write_jsonl([h.replace(system=name) for h in hs], HYPS_ROOT / name / f"{k}.jsonl")
            ns, nc = change_stats(load(ANCHOR, k), hs)
            rows.append(dict(family=fam, system=name, cfg=c, kind="in-sample", recording=k,
                             device=split_recording(k)[1], session=split_recording(k)[0],
                             cpCER=100 * grid[c][k], CER=100 * sc[(name, k)][1], n_seg_changed=ns, chars_changed=nc))
    name = f"{fam}__loso"
    for k in RECS:
        c = sel[split_recording(k)[0]]
        hs = [h.replace(system=name) for h in variants[c][k]]
        if write:
            write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
        ns, nc = change_stats(load(ANCHOR, k), hs)
        r = dict(family=fam, system=name, cfg=c, kind="LOSO", recording=k, device=split_recording(k)[1],
                 session=split_recording(k)[0], cpCER=100 * grid[c][k], CER=100 * sc[(f"{fam}__{c}", k)][1],
                 n_seg_changed=ns, chars_changed=nc)
        if oracle:
            r.update(oracle_changes(k, load(ANCHOR, k), hs))
        rows.append(r)
    return rows, grid, sel


def anchor_scores():
    items = [(ANCHOR, k, list(load(ANCHOR, k))) for k in RECS]
    sc = score_many(items)
    return {k: (100 * sc[(ANCHOR, k)][0], 100 * sc[(ANCHOR, k)][1]) for k in RECS}


# ======================================================================== R6-B: variants ====
def r6b():
    from .seg_fusion import rover
    fam = f"{PREFIX}__cleanrover"
    variants = defaultdict(dict)
    for k in RECS:
        anc = list(load(ANCHOR, k))
        fr, qw, sv = cand("fireredasr2", k), cand("qwen3asr", k), cand("sensevoice", k)
        for L in L_GRID:
            ok = b_targets(k, L)
            r3 = {i: "".join(rover(toks(anc[i].text), [toks(fr[i]), toks(qw[i])], 1.5, [1.0, 1.0])) for i in ok}
            r4 = {i: "".join(rover(toks(anc[i].text), [toks(fr[i]), toks(qw[i]), toks(sv[i])], 2.0, [1.0] * 3))
                  for i in ok}
            ag = {}
            for i in ok:
                f, q, m = toks(fr[i]), toks(qw[i]), toks(anc[i].text)
                if f and q and char_similarity(f, q) >= 0.8 and char_similarity(f, m) < 0.6 and char_similarity(q, m) < 0.6:
                    ag[i] = "".join(f)
            variants[f"rover3w1.5-L{L:g}"][k] = with_texts(anc, r3, f"{fam}__rover3w1.5-L{L:g}", r6b="rover3w1.5", L=L)
            variants[f"rover4w2-L{L:g}"][k] = with_texts(anc, r4, f"{fam}__rover4w2-L{L:g}", r6b="rover4w2", L=L)
            variants[f"segagree-L{L:g}"][k] = with_texts(anc, ag, f"{fam}__segagree-L{L:g}", r6b="segagree", L=L)
    rows, grid, sel = evaluate_family(fam, dict(variants))
    # in-sample ORACLE change accuracy for every config (dev)
    orc = []
    for c, per in variants.items():
        for k in RECS:
            orc.append(dict(cfg=c, recording=k, **oracle_changes(k, list(load(ANCHOR, k)), per[k])))
    seg_cer = b_segment_cer()
    write_json(OUT / "r6b.json", {"rows": rows, "grid": grid, "sel": sel, "oracle_in_sample": orc, "seg_cer": seg_cer})
    print(json.dumps(sel))


def b_segment_cer():
    """ORACLE/dev: speaker-agnostic CER on the R6-B segment set (time-window reference target, R3-D definition)."""
    out = []
    for k in RECS:
        anc = load(ANCHOR, k)
        idx = b_targets(k)
        tg = CS.seg_targets(k, [(anc[i].start, anc[i].end) for i in idx])
        sysx = {"moss_beam2": {i: anc[i].text or "" for i in idx}}
        for m in ("fireredasr2", "qwen3asr", "sensevoice"):
            sysx[m] = cand(m, k)
        for i, t in zip(idx, tg):
            row = dict(recording=k, device=split_recording(k)[1], i=i, dur=anc[i].dur, n_ref=len(t["target"]))
            for s, tx in sysx.items():
                row[s] = Levenshtein.distance(toks(tx[i]), t["target"])
            out.append(row)
    return out


# ================================================= R6-C: Nemotron-anchored per-speaker ROVER ====
DECODES = {"beam2": "moss__beam2", "greedy": "moss_transcribe_diarize",
           **{f"s{i}": f"moss__sampleT0.7_s{i}" for i in range(6)},
           **{v: f"moss__fe-{v}" for v in ("wpe10", "wpe20", "wpe10_blk30", "lufs23", "peaknorm")}}
SEEDS = [f"s{i}" for i in range(6)]
VIEWS = ["wpe10", "wpe20", "wpe10_blk30", "lufs23", "peaknorm"]
POOLS = {"P1": ["greedy"] + SEEDS, "P2": ["greedy"] + VIEWS, "P3": ["greedy"] + SEEDS + VIEWS,
         "P4": ["greedy"] + SEEDS + VIEWS + ["chunk"]}      # voters besides the anchor (= beam2 text)
W = {"w": {"anchor": 2.0, "greedy": 1.5}, "u": {"anchor": 1.0, "greedy": 1.0}}
RULES = {"plur": 1, "k2": 2, "k3": 3}


def _dg():
    from . import diar_guided as dg
    return dg


def nemo_of(system, key, labels=None):
    """Per segment: the Nemotron speaker column its (Hungarian-mapped) label corresponds to, or None."""
    dg = _dg()
    hs = list(load(system, key))
    labels = labels if labels is not None else [h.speaker for h in hs]
    D = dg.diar(NEMO, key)
    A = D.seg_matrix(hs)
    Wc, spk = dg.cooc(A, labels)
    mp = dg.hungarian(Wc, list(range(D.K)), spk)
    inv = {s: k for k, s in mp.items()}
    return [inv.get(l) for l in labels]


def chunk_nemo(key):
    """chunk voter: labels are 'N<k>' Nemotron columns already."""
    return [int(h.speaker[1:]) if h.speaker.startswith("N") else None for h in load(NEMOLINK, key)]


def decode_segs(name, key):
    if name == "chunk":
        hs, nm = list(load(NEMOLINK, key)), chunk_nemo(key)
    else:
        hs, nm = list(load(DECODES[name], key)), nemo_of(DECODES[name], key)
    order = sorted(range(len(hs)), key=lambda i: hs[i].start)
    return [hs[i] for i in order], [nm[i] for i in order]


def candidates(a, b, n, segs, nm, starts, maxdur):
    """Candidate chars of one decode for an anchor span [a, b] on Nemotron speaker n (rule in PREREG.md)."""
    if n is None or b <= a:
        return None
    pieces = []
    hi = bisect.bisect_left(starts, b)
    lo = bisect.bisect_left(starts, a - maxdur)
    for j in range(lo, hi):
        h = segs[j]
        if nm[j] != n or h.end <= a:
            continue
        ov = min(b, h.end) - max(a, h.start)
        if ov <= 0:
            continue
        dj = h.end - h.start
        cs = toks(h.text)
        if dj > 0 and ov >= 0.5 * dj:
            pieces.append((h.start, cs))
        elif ov >= 0.5 * (b - a) and cs:
            m = len(cs)
            pieces.append((h.start, [c for t, c in enumerate(cs) if a <= h.start + (t + 0.5) * dj / m <= b]))
    if not pieces:
        return None
    pieces.sort(key=lambda x: x[0])
    return [c for _, p in pieces for c in p]


def align(base, chars):
    """Levenshtein star alignment to the anchor (as seg_fusion.rover): fill[i] (char / '' = deletion), ins[g]."""
    fill = [None] * len(base)
    ins = [""] * (len(base) + 1)
    for op in Levenshtein.opcodes(base, chars):
        if op.tag in ("equal", "replace"):
            for t in range(op.src_end - op.src_start):
                fill[op.src_start + t] = chars[op.dest_start + t]
        elif op.tag == "delete":
            for t in range(op.src_start, op.src_end):
                fill[t] = ""
        elif op.tag == "insert":
            ins[op.src_start] += "".join(chars[op.dest_start:op.dest_end])
    return [f if f is not None else "" for f in fill], ins


def vote(base, voters, w_anchor, k_min, sub_only):
    """voters: [(fill, ins, weight)]. Weighted plurality per slot / gap, ties -> anchor option; a non-anchor
    winner needs >= k_min supporting non-anchor voters; sub_only: deletions / insertions never applied."""
    res = []
    for g in range(len(base) + 1):
        if not sub_only and voters:
            tw, tc = defaultdict(float), defaultdict(int)
            tw[""] += w_anchor
            for _, ins, w in voters:
                tw[ins[g]] += w
                tc[ins[g]] += 1
            res.append(_pick(tw, tc, "", k_min))
        if g < len(base):
            a = base[g]
            tw, tc = defaultdict(float), defaultdict(int)
            tw[a] += w_anchor
            for fill, _, w in voters:
                if sub_only and fill[g] == "":
                    continue
                tw[fill[g]] += w
                tc[fill[g]] += 1
            res.append(_pick(tw, tc, a, k_min))
    return "".join(res)


def _pick(tw, tc, av, k_min):
    best = max(tw.values())
    win = [o for o, v in tw.items() if abs(v - best) < 1e-9]
    if av in win:
        return av
    o = sorted(win)[0]
    return o if tc[o] >= k_min else av


def c_prepare(key, voters_all):
    """Per anchor segment: base chars, and per decode its (fill, ins) alignment or None (abstain)."""
    anc = list(load(ANCHOR, key))
    an = nemo_of(ANCHOR, key)
    prep = {"base": [toks(h.text) for h in anc], "al": {}, "n_abstain": {}}
    for d in voters_all:
        segs, nm = decode_segs(d, key)
        starts = [h.start for h in segs]
        maxdur = max((h.end - h.start for h in segs), default=0.0)
        al = []
        for h, n, base in zip(anc, an, prep["base"]):
            cs = candidates(h.start, h.end, n, segs, nm, starts, maxdur)
            al.append(None if cs is None else align(base, cs))
        prep["al"][d] = al
        prep["n_abstain"][d] = sum(x is None for x in al)
    prep["anchor_unmapped"] = sum(n is None for n in an)
    return prep


def c_fuse(key, prep, pool, wk, rule, ops, system):
    anc = list(load(ANCHOR, key))
    w = W[wk]
    new = {}
    for i, base in enumerate(prep["base"]):
        vs = [(prep["al"][d][i][0], prep["al"][d][i][1], w.get(d, 1.0)) for d in POOLS[pool]
              if prep["al"][d][i] is not None]
        if not vs:
            continue
        new[i] = vote(base, vs, w["anchor"], RULES[rule], ops == "sub")
    return with_texts(anc, new, system, r6c=f"{pool}-{wk}-{rule}-{ops}")


def mapping_diag(names):
    """Reference-free: per decode, share of its chars on a Hungarian-mapped speaker; voter abstention."""
    rows = []
    for k in RECS:
        for d in names:
            segs, nm = decode_segs(d, k)
            tot = sum(len(toks(h.text)) for h in segs) or 1
            on = sum(len(toks(h.text)) for h, n in zip(segs, nm) if n is not None)
            rows.append(dict(recording=k, decode=d, n_spk=len({h.speaker for h in segs}),
                             mapped_char_share=round(on / tot, 4)))
    return rows


def r6c(with_chunk=True):
    voters = ["greedy"] + SEEDS + VIEWS + (["chunk"] if with_chunk else [])
    preps = {k: c_prepare(k, voters) for k in RECS}
    abst = {k: {"anchor_unmapped_segs": p["anchor_unmapped"], "n_anchor_segs": len(p["base"]), **p["n_abstain"]}
            for k, p in preps.items()}
    cfgs = [(p, wk, r, o) for p in ("P1", "P2", "P3") for wk in W for r in RULES for o in ("indel", "sub")]
    cfgs4 = [("P4", wk, r, o) for wk in W for r in RULES for o in ("indel", "sub")]
    out = {"abstain": abst, "mapping": mapping_diag(voters)}
    fams = {f"{PREFIX}__nemorover": cfgs}
    if with_chunk:
        fams[f"{PREFIX}__nemorover-chunk"] = cfgs4
    allvars = {}
    for fam, cl in fams.items():
        variants = {}
        for (p, wk, r, o) in cl:
            c = f"{p}-{wk}-{r}-{o}"
            variants[c] = {k: c_fuse(k, preps[k], p, wk, r, o, f"{fam}__{c}") for k in RECS}
        allvars[fam] = variants
        rows, grid, sel = evaluate_family(fam, variants)
        orc = [dict(cfg=c, recording=k, **oracle_changes(k, list(load(ANCHOR, k)), per[k]))
               for c, per in variants.items() for k in RECS]
        out[fam] = {"rows": rows, "grid": grid, "sel": sel, "oracle_in_sample": orc}
        print(fam, json.dumps(sel), flush=True)
    if with_chunk:   # union family R6-C ∪ P4 (48); hyps of the members already written
        fam = f"{PREFIX}__nemorover-union"
        union = {**allvars[f"{PREFIX}__nemorover"], **allvars[f"{PREFIX}__nemorover-chunk"]}
        rows, grid, sel = evaluate_family(fam, union, write=False)
        name = f"{fam}__loso"
        for k in RECS:
            c = sel[split_recording(k)[0]]
            write_jsonl([h.replace(system=name) for h in union[c][k]], HYPS_ROOT / name / f"{k}.jsonl")
        out[fam] = {"rows": [r for r in rows if r["kind"] == "LOSO"], "sel": sel}
        print(fam, json.dumps(sel), flush=True)
    write_json(OUT / "r6c.json", out)


# =========================================================================== R6-D: chunk600 ====
def chunk_index(key):
    """Chunk of every chunk600 output segment (decoder's dedup rule: midpoint in [lo, hi))."""
    raw = json.loads((RESULTS_ROOT / CHUNK / key / "raw_output.json").read_text("utf-8"))
    off = raw.get("offset_s", 0.0) or 0.0
    ch = [(off + c["chunk_start_s"], off + c["chunk_end_s"]) for c in raw["chunks"]]
    out = []
    for h in load(CHUNK, key):
        c = (h.start + h.end) / 2
        for k, (s, e) in enumerate(ch):
            lo = -1e9 if k == 0 else (s + ch[k - 1][1]) / 2
            hi = 1e9 if k == len(ch) - 1 else (ch[k + 1][0] + e) / 2
            if lo <= c < hi:
                out.append(k)
                break
    assert len(out) == len(load(CHUNK, key)), key
    return out, ch


def nemolink(key):
    dg = _dg()
    hs = list(load(CHUNK, key))
    ck, spans = chunk_index(key)
    D = dg.diar(NEMO, key)
    A = D.seg_matrix(hs)
    local = [f"{c}|{h.speaker}" for c, h in zip(ck, hs)]
    lab = [None] * len(hs)
    info = []
    for c in range(len(spans)):
        idx = [i for i in range(len(hs)) if ck[i] == c]
        if not idx:
            continue
        Wc, spk = dg.cooc(A[idx], [local[i] for i in idx])
        mp = dg.hungarian(Wc, list(range(D.K)), spk)
        inv = {s: f"N{k}" for k, s in mp.items()}
        merged = {}
        for j, s in enumerate(spk):
            if s not in inv:
                if Wc[:, j].max() > 0:
                    inv[s] = f"N{int(np.argmax(Wc[:, j]))}"
                    merged[s] = inv[s]
                else:
                    inv[s] = "X" + s.replace("|", "_")
        for i in idx:
            lab[i] = inv[local[i]]
        info.append({"chunk": c, "span": spans[c], "map": inv, "merged": merged})
    return lab, info


def r6d_link():
    infos = {}
    for k in RECS:
        lab, info = nemolink(k)
        hs = [h.replace(speaker=l, system=NEMOLINK, provenance={**(h.provenance or {}), "chunk600_label": h.speaker,
                                                               "nemolink": "hungarian per chunk"})
              for h, l in zip(load(CHUNK, k), lab)]
        write_jsonl(hs, HYPS_ROOT / NEMOLINK / f"{k}.jsonl")
        infos[k] = info
    write_json(OUT / "r6d_link.json", infos)
    load.cache_clear()


def r6d_embed():
    from . import reattr2_anchor as RA2
    t = RA2.embed_aug([NEMOLINK])
    _log_gpu({"model": "eres2net_aug_zh embeddings", "system": NEMOLINK, **{k: v for k, v in t.items()}})
    print(t)


def r6d():
    dg = _dg()
    dg.set_segments(NEMOLINK, {})
    for k in RECS:
        lab = [h.speaker for h in load(NEMOLINK, k)]
        new = dg.centroid_step(k, lab, 0.05)
        hs = [h.replace(speaker=l, system=NEMOLINK_C) for h, l in zip(load(NEMOLINK, k), new)]
        write_jsonl(hs, HYPS_ROOT / NEMOLINK_C / f"{k}.jsonl")
    load.cache_clear()
    systems = [CHUNK, NEMOLINK, NEMOLINK_C, "moss_transcribe_diarize", SEGSYS]
    rows = []
    full = {}
    for s in systems:
        for k in RECS:
            m = P.score(s, k, list(load(s, k)))
            full[(s, k)] = m
            rows.append(dict(system=s, recording=k, device=split_recording(k)[1], cpCER=100 * m["cpCER"],
                             CER=100 * m["CER"], DER=100 * m["DER"], n_hyp_spk=m["n_hyp_spk"]))
    grid = {s: {k: full[(s, k)]["cpCER"] for k in RECS} for s in (NEMOLINK, NEMOLINK_C)}
    sel = CS.loso_shared(grid)
    for k in RECS:
        s = sel[split_recording(k)[0]]
        rows.append(dict(system="moss-chunk600-nemolink__loso", sel=s, recording=k, device=split_recording(k)[1],
                         cpCER=100 * grid[s][k], CER=100 * full[(s, k)]["CER"]))
    write_json(OUT / "r6d.json", {"rows": rows, "sel": sel})
    for k in RECS:
        s = sel[split_recording(k)[0]]
        write_jsonl([h.replace(system="moss-chunk600-nemolink__loso") for h in load(s, k)],
                    HYPS_ROOT / "moss-chunk600-nemolink__loso" / f"{k}.jsonl")



# ============================================================================= report ====
def _mean(rows, dev, col="cpCER"):
    v = [r[col] for r in rows if r["device"] == dev]
    return float(np.mean(v)) if v else float("nan")


def verdict(loso_rows, base):
    """Pre-registered rule: LOSO <= anchor on both tracks and no recording worse by > 0.3 pp."""
    d1, r1 = _mean(loso_rows, "D1"), _mean(loso_rows, "R1")
    bd1, br1 = np.mean([base[k][0] for k in RECS if k.endswith("D1")]), np.mean([base[k][0] for k in RECS if k.endswith("R1")])
    worst = max(r["cpCER"] - base[r["recording"]][0] for r in loso_rows)
    ok = d1 <= bd1 + 1e-9 and r1 <= br1 + 1e-9 and worst <= 0.3 + 1e-9
    return ok, d1, r1, worst


def _family_tables(fam, data, base, lines, csv_rows, title):
    import pandas as pd
    rows = data["rows"]
    ins = [r for r in rows if r["kind"] == "in-sample"]
    loso = [r for r in rows if r["kind"] == "LOSO"]
    orc = pd.DataFrame(data.get("oracle_in_sample", []))
    t = []
    for c in dict.fromkeys(r["cfg"] for r in ins):
        rr = [r for r in ins if r["cfg"] == c]
        d = dict(cfg=c, D1=_mean(rr, "D1"), R1=_mean(rr, "R1"), CER_D1=_mean(rr, "D1", "CER"), CER_R1=_mean(rr, "R1", "CER"))
        for r in rr:
            d[r["recording"].replace("2026", "")] = r["cpCER"]
        d["seg_changed"] = sum(r["n_seg_changed"] for r in rr)
        d["chars_changed"] = sum(r["chars_changed"] for r in rr)
        if len(orc):
            o = orc[orc.cfg == c]
            d["O_impr/worse"] = f"{int(o.o_improved.sum())}/{int(o.o_worse.sum())}"
            d["O_net_err"] = int(o.o_net.sum())
            ch = int(o.o_changed.sum())
            d["O_acc"] = (ch - int(o.o_net.sum())) / (2 * ch) if ch else float("nan")
        t.append(d)
    lines += [f"#### {title}: in-sample, all configs (cpCER %, per recording, changed chars; O_* = ORACLE dev)", "",
              md_table(pd.DataFrame(t)), ""]
    ok, d1, r1, worst = verdict(loso, base)
    lt = []
    for r in loso:
        lt.append(dict(recording=r["recording"], selected=r["cfg"], cpCER=r["cpCER"], anchor=base[r["recording"]][0],
                       delta=r["cpCER"] - base[r["recording"]][0], CER=r["CER"], anchor_CER=base[r["recording"]][1],
                       seg_changed=r["n_seg_changed"], chars_changed=r["chars_changed"],
                       O_impr=r.get("o_improved"), O_worse=r.get("o_worse"), O_net_err=r.get("o_net")))
    lines += [f"#### {title}: LOSO composite (`{fam}__loso`)", "", md_table(pd.DataFrame(lt)), "",
              f"LOSO mean: **D1 {d1:.2f} / R1 {r1:.2f}** (anchor 32.44 / 32.33); worst recording delta {worst:+.2f} pp "
              f"→ **{'ADOPT' if ok else 'NOT ADOPTED'}** under the pre-registered rule.", ""]
    for r in rows:
        csv_rows.append(dict(r, family=fam))
    return ok, d1, r1, worst


def _peaks(g):
    pk = {}
    for x in g:
        m = str(x.get("model")).split("/")[-1].split(" ")[0]
        v = x.get("peak_mem_gb", x.get("_peak_alloc_gb"))
        if v is not None:
            pk[m] = max(pk.get(m, 0.0), float(v))
    return pk


def report():
    import pandas as pd
    base = anchor_scores()
    lines = ["# R6 — ASR-level ensembling on the adopted best (R6-B / R6-C / R6-D)", ""]
    pre = (OUT / "PREREG.md").read_text("utf-8").split("\n", 1)[1]
    interp = (OUT / "interpretation.md").read_text("utf-8") if (OUT / "interpretation.md").exists() else ""
    lines += [interp, "", "## Pre-registration (written before any R6 run; unchanged)", pre, ""]
    lines += ["## Anchor", "", md_table(pd.DataFrame([dict(recording=k, cpCER=base[k][0], CER=base[k][1]) for k in RECS])), ""]
    csv_rows, verdicts = [], {}
    # R6-B
    b = json.loads((OUT / "r6b.json").read_text("utf-8"))
    sc = pd.DataFrame(b["seg_cer"])
    lines += ["## R6-B clean-segment ROVER", "",
              "#### Speaker-agnostic CER on the R6-B segment set (ORACLE/dev; time-window reference target, R3-D definition)", ""]
    t = []
    for dev in ("D1", "R1", "all"):
        for L in (1.0, 2.0, 5.0):
            g = sc[(sc.dur >= L) & ((sc.device == dev) | (dev == "all"))]
            d = dict(device=dev, min_len=L, n_seg=len(g), ref_chars=int(g.n_ref.sum()))
            for m in ("moss_beam2", "fireredasr2", "qwen3asr", "sensevoice"):
                d[m] = 100 * g[m].sum() / max(1, g.n_ref.sum())
            t.append(d)
    lines += [md_table(pd.DataFrame(t)), ""]
    verdicts["R6-B"] = _family_tables(f"{PREFIX}__cleanrover", b, base, lines, csv_rows, "R6-B")
    # R6-C
    c = json.loads((OUT / "r6c.json").read_text("utf-8"))
    lines += ["## R6-C Nemotron-anchored per-speaker char-ROVER across MOSS decodes", "",
              "#### Reference-free mapping diagnostics: share of each decode's characters on a Hungarian-mapped Nemotron "
              "speaker; voter abstentions per recording (anchor segments with no candidate from that decode)", ""]
    mp = pd.DataFrame(c["mapping"]).pivot(index="decode", columns="recording", values="mapped_char_share")
    lines += [md_table(mp.reset_index()), "", md_table(pd.DataFrame(c["abstain"]).T.reset_index()), ""]
    verdicts["R6-C"] = _family_tables(f"{PREFIX}__nemorover", c[f"{PREFIX}__nemorover"], base, lines, csv_rows, "R6-C")
    # R6-D
    d = json.loads((OUT / "r6d.json").read_text("utf-8"))
    lines += ["## R6-D chunked MOSS re-linked by Nemotron", ""]
    dt = pd.DataFrame(d["rows"])
    piv = dt[~dt.system.str.endswith("loso")].pivot(index="system", columns="recording", values="cpCER")
    piv["D1"] = piv[[k for k in RECS if k.endswith("D1")]].mean(1)
    piv["R1"] = piv[[k for k in RECS if k.endswith("R1")]].mean(1)
    cer = dt[~dt.system.str.endswith("loso")].pivot(index="system", columns="recording", values="CER")
    piv["CER_D1"] = cer[[k for k in RECS if k.endswith("D1")]].mean(1)
    piv["CER_R1"] = cer[[k for k in RECS if k.endswith("R1")]].mean(1)
    spk = dt[~dt.system.str.endswith("loso")].pivot(index="system", columns="recording", values="n_hyp_spk")
    piv["n_spk"] = ["/".join(str(int(x)) for x in spk.loc[s, RECS]) for s in piv.index]
    lines += ["#### Standalone (in-sample; no tuned parameter except the {link, link+c0.05} family choice)", "",
              md_table(piv.reset_index()), ""]
    lo = [dict(r, kind="LOSO", n_seg_changed=0, chars_changed=0) for r in d["rows"] if r["system"].endswith("loso")]
    ok, d1, r1, worst = verdict(lo, base)
    lines += [f"LOSO over {{link, link+c0.05}}: selections {d['sel']}; **D1 {d1:.2f} / R1 {r1:.2f}**, worst recording "
              f"delta vs anchor {worst:+.2f} pp → **{'ADOPT' if ok else 'NOT ADOPTED'}**.", ""]
    verdicts["R6-D standalone"] = (ok, d1, r1, worst)
    verdicts["R6-D voter (P4, 12)"] = _family_tables(f"{PREFIX}__nemorover-chunk", c[f"{PREFIX}__nemorover-chunk"], base,
                                                     lines, csv_rows, "R6-D voter: P4 = all 13 + chunk600-nemolink")
    u = c[f"{PREFIX}__nemorover-union"]
    ok, d1, r1, worst = verdict(u["rows"], base)
    lines += [f"Union family R6-C ∪ P4 (48 configs) LOSO: selections {u['sel']}; **D1 {d1:.2f} / R1 {r1:.2f}**, worst "
              f"delta {worst:+.2f} → **{'ADOPT' if ok else 'NOT ADOPTED'}**.", ""]
    verdicts["R6-C ∪ P4 (48)"] = (ok, d1, r1, worst)
    for r in u["rows"]:
        csv_rows.append(dict(r, family=f"{PREFIX}__nemorover-union"))
    for r in d["rows"]:
        csv_rows.append(dict(r, family="r6d-standalone"))
    # GPU
    g = [json.loads(l) for l in (OUT / "gpu_runs.jsonl").read_text("utf-8").splitlines() if l.strip()]
    gpu_s = sum(x.get("process_wall_s", 0) or 0 for x in g)
    emb = [x for x in g if "embeddings" in str(x.get("model"))]
    emb_s = sum(v for x in emb for kk, v in x.items() if "/" in kk and isinstance(v, (int, float)))
    lines += ["## Compute", "", f"GPU process wall time: candidate ASR {gpu_s / 60:.1f} min (per-run log `gpu_runs.jsonl`), "
              f"ERes2Net-aug embeddings of the chunk600 segments {emb_s / 60:.1f} min of embedding time; peaks: "
              + ", ".join(f"{m} {v:.2f} GB" for m, v in _peaks(g).items()) + " (torch max allocated; all ≤ 7 GB)", ""]
    lines += ["## Verdicts", "", md_table(pd.DataFrame([dict(experiment=k, LOSO_D1=v[1], LOSO_R1=v[2], worst_rec_delta=v[3],
                                                            verdict="ADOPT" if v[0] else "NOT ADOPTED")
                                                       for k, v in verdicts.items()])), ""]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", "utf-8")
    pd.DataFrame(csv_rows).to_csv(OUT / "results.csv", index=False)
    write_json(OUT / "verdicts.json", {k: list(map(lambda x: bool(x) if isinstance(x, (bool, np.bool_)) else float(x), v))
                                       for k, v in verdicts.items()})
    print("\n".join(lines[-12:]))


# =============================================================================== main ====
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gpu-b", "sv-one", "r6b", "r6c", "r6c-nochunk", "r6d-link", "r6d-embed", "r6d",
                                    "selftest", "report"])
    ap.add_argument("--key")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "gpu-b":
        gpu_b()
    elif a.cmd == "sv-one":
        run_sensevoice_one(a.key)
    elif a.cmd == "r6b":
        r6b()
    elif a.cmd == "r6c":
        r6c(True)
    elif a.cmd == "r6c-nochunk":
        r6c(False)
    elif a.cmd == "r6d-link":
        r6d_link()
    elif a.cmd == "r6d-embed":
        r6d_embed()
    elif a.cmd == "r6d":
        r6d()
    elif a.cmd == "selftest":
        selftest()
    elif a.cmd == "report":
        report()


def selftest():
    """vote() with plurality / indel equals seg_fusion.rover on random strings."""
    import random
    from .seg_fusion import rover
    rnd = random.Random(0)
    al = "abcde"
    for _ in range(2000):
        base = [rnd.choice(al) for _ in range(rnd.randint(0, 8))]
        others = [[rnd.choice(al) for _ in range(rnd.randint(0, 8))] for _ in range(rnd.randint(1, 5))]
        wa = rnd.choice([1.0, 1.5, 2.0])
        r1 = rover(base, others, wa, [1.0] * len(others))
        r2 = vote(base, [(*align(base, o), 1.0) for o in others], wa, 1, False)
        assert r1 == r2, (base, others, wa, r1, r2)
    print("selftest ok")


if __name__ == "__main__":
    main()
