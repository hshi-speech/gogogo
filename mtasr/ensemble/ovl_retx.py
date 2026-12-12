"""Phase 2 R10-A: re-transcribe the anchor's own two-speaker overlapped segments (anchor-overlapped, >= 1 s, not in the
R7-B dom80 set) with target-speaker extraction / blind separation + FireRedASR2-AED / Qwen3-ASR agreement.
Pre-registration: results/phase2/ovl_retx/PREREG.md (gates, family and adoption rule fixed before any number).

Library reuse (behaviour unchanged): asr_ens (align / vote / score_many / oracle_changes / WORKER_BATCH), asr_ens2
(dominance / ovl_targets), clean_seg_asr (clean_flags, workers, semiglobal, seg_targets, loso_shared), ovl_tse
(nemo_map, enrol_segments, ref_text_in, oracle_assign), tse.wesep, separation.mossformer2, reattr2.ERes2NetAugEmbedder.
Decision code is reference-free and per recording; references only in functions prefixed `oracle_` / `dev_` and in
the scorer.

    .venv/bin/python -m mtasr.ensemble.ovl_retx sets       # step 1: S per recording
    .venv/bin/python -m mtasr.ensemble.ovl_retx ceiling    # step 2: ORACLE ceiling + gate 1
    .venv/bin/python -m mtasr.ensemble.ovl_retx extract --key K   # steps 3-4 (GPU, one recording / process)
    .venv/bin/python -m mtasr.ensemble.ovl_retx asr --key K       # step 5 ASR (GPU workers)
    .venv/bin/python -m mtasr.ensemble.ovl_retx feas       # step 5 feasibility table + gate 2
    .venv/bin/python -m mtasr.ensemble.ovl_retx family     # step 6 (only if gate 2 passed)
    .venv/bin/python -m mtasr.ensemble.ovl_retx report
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import time
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import WAV16_ROOT
from ..textnorm import tokenize
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, read_jsonl, write_jsonl, recordings, split_recording, \
    load_reference
from . import asr_ens as E
from . import asr_ens2 as E2
from . import clean_seg_asr as CS
from . import ovl_tse as OT
from . import p2score as P

ANCHOR = "moss-asrens2__ovldom__B-dom80"
TEXT_ANCHOR = E.ANCHOR
BASE = {"D1": 31.81, "R1": 31.99}
OUT = RESULTS_ROOT / "phase2" / "ovl_retx"
AUDIO = OUT / "audio"
ASR = OUT / "asr"
PREFIX = "moss-ovlretx"
RECS = recordings()
SR = 16000
CROP = 0.3
MIN_DUR = 1.0
VERSIONS = ["raw", "tse", "sep"]
MODELS = ["fireredasr2", "qwen3asr"]
FAMILY = ["tse-sub", "tse-subins", "sep-sub", "sep-subins", "tse-sub-cos", "tse-subins-cos", "sep-sub-cos",
          "sep-subins-cos"]
COS_MARGIN = 0.1
GATE1_PP, GATE2_PREC = 1.0, 0.55
TSE_WIN, TSE_OVL = 10.0, 1.0


def toks(t):
    return tokenize(t or "")


@functools.lru_cache(maxsize=None)
def load(system, key):
    return tuple(read_jsonl(HYPS_ROOT / system / f"{key}.jsonl"))


# ===================================================================== 1. set S ====
@functools.lru_cache(maxsize=None)
def s_set(key):
    hs = load(ANCHOR, key)
    ta = load(TEXT_ANCHOR, key)
    assert len(hs) == len(ta)
    fl = CS.clean_flags(list(ta))
    dom = E2.dominance(key)
    d80 = set(E2.ovl_targets(key, 0.8))
    S = [i for i, h in enumerate(ta) if not fl[i] and h.dur >= MIN_DUR and i not in d80]
    assert all(dom[i] < 0.8 for i in S)
    # disjoint from the adopted text step: anchor text on S is the round-4 text
    for i in S:
        assert hs[i].text == ta[i].text and hs[i].speaker == ta[i].speaker and abs(hs[i].start - ta[i].start) < 1e-6
    return tuple(S)


@functools.lru_cache(maxsize=None)
def other_speaker(key):
    """Per S segment: anchor speaker (!= own) of the overlapping anchor segment with the largest time overlap."""
    hs = load(ANCHOR, key)
    out = {}
    for i in s_set(key):
        h = hs[i]
        best, bo = None, 0.0
        for j, g in enumerate(hs):
            if j == i or g.speaker == h.speaker:
                continue
            o = min(h.end, g.end) - max(h.start, g.start)
            if o > bo:
                best, bo = g.speaker, o
        out[i] = best
    return out


def cmd_sets():
    rows = []
    for k in RECS:
        hs = load(ANCHOR, k)
        fl = CS.clean_flags(list(hs))
        S = s_set(k)
        n_ovl = sum(1 for f in fl if not f)
        n_ovl1 = sum(1 for i, f in enumerate(fl) if not f and hs[i].dur >= MIN_DUR)
        osp = other_speaker(k)
        rows.append(dict(recording=k, n_segs=len(hs), n_ovl=n_ovl, n_ovl_ge1s=n_ovl1, n_dom80=len(E2.ovl_targets(k, 0.8)),
                         n_S=len(S), S_dur_s=round(sum(hs[i].dur for i in S), 1),
                         S_dur_median=round(float(np.median([hs[i].dur for i in S])), 2) if S else 0,
                         S_dur_max=round(max([hs[i].dur for i in S] or [0]), 1),
                         S_moss_chars=sum(len(toks(hs[i].text)) for i in S),
                         S_no_other=sum(1 for i in S if osp[i] is None)))
    write_json(OUT / "sets.json", rows)
    print(md_table(__import__("pandas").DataFrame(rows)))


# ===================================================================== 2. ceiling ====
@functools.lru_cache(maxsize=None)
def oracle_targets(key, ctx=0.0):
    """ORACLE: own-speaker reference chars in [start-ctx, end+ctx] per S segment (cpCER assignment of the anchor)."""
    asg = P.score("ovlretx-oracle", key, list(load(ANCHOR, key)), fast=True)["speaker_assignment"]
    inv = {h: r for r, h in asg.items() if h is not None}
    R = defaultdict(list)
    for u in load_reference(key):
        R[u.speaker].append(u)
    hs = load(ANCHOR, key)
    out = {}
    for i in s_set(key):
        r = inv.get(hs[i].speaker)
        out[i] = OT.ref_text_in(R[r], max(0.0, hs[i].start - ctx), hs[i].end + ctx) if r else ""
    return out


def with_texts(key, new, system, **prov):
    """Anchor (adopted best) with S texts replaced where the normalised text differs."""
    out = []
    for i, h in enumerate(load(ANCHOR, key)):
        t = new.get(i)
        if t is not None and list(t) != toks(h.text):
            out.append(h.replace(text=t, system=system, provenance={**(h.provenance or {}), **prov,
                                                                      "ovlretx_orig_text": h.text}))
        else:
            out.append(h.replace(system=system))
    return out


def dev_means(rows, col="cpCER"):
    return {d: float(np.mean([r[col] for r in rows if r["recording"].endswith(d)])) for d in ("D1", "R1")}


def cmd_ceiling():
    anc = {k: list(load(ANCHOR, k)) for k in RECS}
    ceil = {k: with_texts(k, oracle_targets(k), f"{PREFIX}__ORACLE-ceiling") for k in RECS}
    sc = E.score_many([("anchor", k, anc[k]) for k in RECS] + [("ceil", k, ceil[k]) for k in RECS])
    rows = [dict(recording=k, anchor=100 * sc[("anchor", k)][0], ceiling=100 * sc[("ceil", k)][0],
                 anchor_CER=100 * sc[("anchor", k)][1], ceiling_CER=100 * sc[("ceil", k)][1]) for k in RECS]
    ma, mc = dev_means(rows, "anchor"), dev_means(rows, "ceiling")
    gain = {d: ma[d] - mc[d] for d in ma}
    gate = any(g >= GATE1_PP for g in gain.values())
    write_json(OUT / "ceiling.json", {"rows": rows, "anchor": ma, "ceiling": mc, "gain": gain, "gate1_pass": gate})
    print(md_table(__import__("pandas").DataFrame(rows)))
    print("anchor", ma, "ceiling", mc, "gain", gain, "GATE1", gate)


# ===================================================================== 3-4. extraction (GPU) ====
def _crop_bounds(h, n):
    return max(0, int(round((h.start - CROP) * SR))), min(n, int(round((h.end + CROP) * SR)))


def _tse_long(tse, y, enr):
    """WeSep on <= TSE_WIN s windows with TSE_OVL s linear cross-fade (memory cap; enrolment-conditioned, no
    permutation problem)."""
    W, O = int(TSE_WIN * SR), int(TSE_OVL * SR)
    if len(y) <= W + O:
        return tse.extract(y, enr)
    out = np.zeros(len(y), np.float32)
    wsum = np.zeros(len(y), np.float32)
    s = 0
    while s < len(y):
        e = min(len(y), s + W + O)
        seg = tse.extract(y[s:e], enr)
        w = np.ones(e - s, np.float32)
        if s > 0:
            w[:O] = np.linspace(0, 1, O, dtype=np.float32)[:e - s]
        if e < len(y):
            w[-O:] = np.minimum(w[-O:], np.linspace(1, 0, O, dtype=np.float32))
        out[s:e] += seg * w
        wsum[s:e] += w
        if e == len(y):
            break
        s += W
    return out / np.maximum(wsum, 1e-6)


def cmd_extract(key):
    import soundfile as sf
    import torch
    waited = OT._gpu_wait(8.0)
    t_start = time.time()
    x = OT._read16(key)
    hs = load(ANCHOR, key)
    S = s_set(key)
    osp = other_speaker(key)
    enr_segs = OT.enrol_segments(key)
    enr = {s: np.concatenate([x[int(a * SR):int(b * SR)] for a, b in v])[:int(OT.ENR_MAX * SR)]
           for s, v in enr_segs.items()}
    enr = {s: w for s, w in enr.items() if len(w) >= SR}
    from .reattr2 import ERes2NetAugEmbedder
    emb = ERes2NetAugEmbedder(device="cuda", max_batch=8)

    def EMB(ws):
        e = np.asarray(emb.embed(list(ws)), dtype=np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    spk = sorted(enr)
    enr_E = dict(zip(spk, EMB([enr[s] for s in spk])))
    ids = [i for i in S if hs[i].speaker in enr]
    crops = {}
    for i in ids:
        a, b = _crop_bounds(hs[i], len(x))
        crops[i] = x[a:b].copy()
    outs = {"raw": crops, "tse": {}, "sep": {}}
    from ..tse.wesep import WeSepTSE
    tse = WeSepTSE(device="cuda", max_enroll_s=OT.ENR_MAX)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    for i in ids:
        outs["tse"][i] = _tse_long(tse, crops[i], enr[hs[i].speaker]).astype(np.float32)
    t_tse = time.time() - t1
    peak_tse = torch.cuda.max_memory_allocated() / 1e9
    del tse
    torch.cuda.empty_cache()
    from ..separation.mossformer2 import MossFormer2SS16K
    sep = MossFormer2SS16K(device="cuda")
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    sel = {}
    for i in ids:
        st = sep.separate_array(crops[i])
        c = EMB([st[0], st[1]]) @ enr_E[hs[i].speaker]
        j = int(np.argmax(c))
        y = st[j]
        g = float(np.dot(y, crops[i]) / (np.dot(y, y) + 1e-9))
        outs["sep"][i] = (y * g if g > 0 else y).astype(np.float32)
        sel[str(i)] = [float(c[0]), float(c[1])]
    t_sep = time.time() - t1
    peak_sep = torch.cuda.max_memory_allocated() / 1e9
    del sep
    torch.cuda.empty_cache()
    for v in ("tse", "sep"):
        d = AUDIO / v / key
        d.mkdir(parents=True, exist_ok=True)
        for i, y in outs[v].items():
            sf.write(str(d / f"{i}.wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
    diag = []
    for v in VERSIONS:
        es = EMB([outs[v][i] for i in ids]) if ids else np.zeros((0, 192))
        for i, e in zip(ids, es):
            o = osp[i]
            diag.append(dict(recording=key, i=i, version=v, dur=hs[i].dur, own=hs[i].speaker, other=o,
                             cos_own=float(e @ enr_E[hs[i].speaker]),
                             cos_other=float(e @ enr_E[o]) if o in enr_E else None))
    meta = dict(recording=key, n_S=len(S), n_extracted=len(ids), gpu_wait_s=round(waited, 1),
                wall_s=round(time.time() - t_start, 1), tse_s=round(t_tse, 1), sep_s=round(t_sep, 1),
                peak_gb_tse=round(peak_tse, 2), peak_gb_sep=round(peak_sep, 2),
                audio_s=round(sum(len(c) for c in crops.values()) / SR, 1),
                enrol_s={s: round(len(w) / SR, 1) for s, w in enr.items()},
                enrol_nseg={s: len(v) for s, v in enr_segs.items()},
                no_enrol_speakers=sorted({hs[i].speaker for i in S} - set(enr)),
                enr_cos={f"{a}|{b}": float(enr_E[a] @ enr_E[b]) for a in spk for b in spk if a < b})
    write_json(OUT / "extract" / f"{key}.json", {"meta": meta, "diag": diag, "sep_select": sel})
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "extract", **meta}, ensure_ascii=False) + "\n")
    print(json.dumps(meta, ensure_ascii=False))


def extracted_ids(key):
    return json.loads((OUT / "extract" / f"{key}.json").read_text("utf-8"))["meta"]["n_extracted"]


@functools.lru_cache(maxsize=None)
def extract_info(key):
    d = json.loads((OUT / "extract" / f"{key}.json").read_text("utf-8"))
    cos = {(r["version"], r["i"]): (r["cos_own"], r["cos_other"]) for r in d["diag"]}
    ids = sorted({r["i"] for r in d["diag"]})
    return ids, cos, d["meta"]


# ===================================================================== 5. ASR (GPU workers) ====
def asr_items(key, v):
    ids, _, _ = extract_info(key)
    hs = load(ANCHOR, key)
    if v == "raw":
        sess, dev = split_recording(key)
        wav = str(WAV16_ROOT / sess / f"{dev}.wav")
        return [{"id": str(i), "wav": wav, "start": max(0.0, hs[i].start - CROP), "end": hs[i].end + CROP}
                for i in ids]
    import soundfile as sf
    out = []
    for i in ids:
        p = AUDIO / v / key / f"{i}.wav"
        out.append({"id": str(i), "wav": str(p), "start": 0.0, "end": sf.info(str(p)).frames / SR})
    return out


def asr_cache(v, model, key):
    return ASR / v / model / f"{key}.json"


def run_asr(v, model, key):
    p = asr_cache(v, model, key)
    items = asr_items(key, v)
    sig = [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in items]
    if p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sig:
        print(f"[ovl_retx] {v} {model} {key}: cached", flush=True)
        return
    cfg = CS.MODELS[model]
    tmp = ASR / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{v}-{model}-{key}-in.json", tmp / f"{v}-{model}-{key}-out.json"
    inp.write_text(json.dumps({"pad": 0.0, "items": items}), "utf-8")
    waited = OT._gpu_wait(8.0)
    mb, ma = E.WORKER_BATCH[model]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma)]
    print("[ovl_retx] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    write_json(p, {"sig": sig, "items": {it["id"]: it["text"] or "" for it in res["items"]}, "meta": meta})
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "asr", "version": v, "model": model, "key": key, "n": len(items), **meta},
                           ensure_ascii=False) + "\n")


@functools.lru_cache(maxsize=None)
def asr_texts(v, model, key):
    return {int(i): t for i, t in json.loads(asr_cache(v, model, key).read_text("utf-8"))["items"].items()}


# ===================================================================== voting ====
def vote_subins(base, voters, w_anchor):
    """Substitutions + agreed insertions; deletions never applied (asr_ens.vote mechanics)."""
    res = []
    for g in range(len(base) + 1):
        tw, tc = defaultdict(float), defaultdict(int)
        tw[""] += w_anchor
        for _, ins, w in voters:
            tw[ins[g]] += w
            tc[ins[g]] += 1
        res.append(E._pick(tw, tc, "", 1))
        if g < len(base):
            a = base[g]
            tw, tc = defaultdict(float), defaultdict(int)
            tw[a] += w_anchor
            for fill, _, w in voters:
                if fill[g] == "":
                    continue
                tw[fill[g]] += w
                tc[fill[g]] += 1
            res.append(E._pick(tw, tc, a, 1))
    return "".join(res)


def fused(key, v, ops, idx=None):
    hs = load(ANCHOR, key)
    ids, _, _ = extract_info(key)
    fr, qw = asr_texts(v, "fireredasr2", key), asr_texts(v, "qwen3asr", key)
    out = {}
    for i in (ids if idx is None else idx):
        base = toks(hs[i].text)
        vs = [(*E.align(base, toks(fr[i])), 1.0), (*E.align(base, toks(qw[i])), 1.0)]
        out[i] = E.vote(base, vs, 1.5, 1, True) if ops == "sub" else vote_subins(base, vs, 1.5)
    return out


def cos_ok(key, v, i):
    _, cos, _ = extract_info(key)
    co, cx = cos[(v, i)]
    return cx is None or co - cx >= COS_MARGIN


def cfg_texts(key, cfg):
    parts = cfg.split("-")
    v, ops, gate = parts[0], parts[1], len(parts) > 2
    ids, _, _ = extract_info(key)
    idx = [i for i in ids if not gate or cos_ok(key, v, i)]
    return fused(key, v, ops, idx)


# ===================================================================== 5. feasibility (dev) ====
def agreed_edits(base, f, q):
    """Agreed substitutions {slot: char} and insertions {gap: str} of two voters vs the MOSS base."""
    ff, fi = E.align(base, f)
    qf, qi = E.align(base, q)
    sub = {g: ff[g] for g in range(len(base)) if ff[g] != "" and ff[g] == qf[g] and ff[g] != base[g]}
    ins = {g: fi[g] for g in range(len(base) + 1) if fi[g] != "" and fi[g] == qi[g]}
    return sub, ins


def apply_edits(base, sub, ins):
    out = []
    for g in range(len(base) + 1):
        out.append(ins.get(g, ""))
        if g < len(base):
            out.append(sub.get(g, base[g]))
    return list("".join(out))


def dev_feas_rows():
    rows = []
    for k in RECS:
        hs = load(ANCHOR, k)
        ids, cos, _ = extract_info(k)
        tg = oracle_targets(k, 0.0)
        tw = oracle_targets(k, 1.0)
        allw = CS.seg_targets(k, [(hs[i].start, hs[i].end) for i in ids], ctx=1.0)
        tx = {(v, m): asr_texts(v, m, k) for v in VERSIONS for m in MODELS}
        for i, aw in zip(ids, allw):
            t, w = list(tg[i]), list(tw[i])
            base = toks(hs[i].text)
            r = dict(recording=k, session=split_recording(k)[0], device=split_recording(k)[1], i=i, dur=hs[i].dur,
                     n_ref=len(t), n_moss=len(base), MOSS=Levenshtein.distance(base, t))
            e0 = CS.semiglobal(base, w)
            e0a = CS.semiglobal(base, aw["window"])
            for v in VERSIONS:
                f, q = toks(tx[(v, "fireredasr2")][i]), toks(tx[(v, "qwen3asr")][i])
                r[f"FR_{v}"] = Levenshtein.distance(f, t)
                r[f"QW_{v}"] = Levenshtein.distance(q, t)
                sub, ins = agreed_edits(base, f, q)
                r[f"nsub_{v}"] = len(sub)
                r[f"nins_{v}"] = sum(len(x) for x in ins.values())
                for kind, (s_, i_) in (("sub", (sub, {})), ("ins", ({}, ins))):
                    if not s_ and not i_:
                        r[f"net_{kind}_{v}"] = r[f"ch_{kind}_{v}"] = r[f"neta_{kind}_{v}"] = 0
                        continue
                    new = apply_edits(base, s_, i_)
                    r[f"ch_{kind}_{v}"] = Levenshtein.distance(base, new)
                    r[f"net_{kind}_{v}"] = CS.semiglobal(new, w) - e0
                    r[f"neta_{kind}_{v}"] = CS.semiglobal(new, aw["window"]) - e0a
                if v != "raw":
                    co, cx = cos[(v, i)]
                    r[f"cosok_{v}"] = cx is None or co - cx >= COS_MARGIN
            rows.append(r)
    return rows


def _prec(g, kind, v, a=""):
    ch = g[f"ch_{kind}_{v}"].sum()
    net = g[f"net{a}_{kind}_{v}"].sum()
    return (ch - net) / (2 * ch) if ch else float("nan")


def cmd_feas():
    import pandas as pd
    df = pd.DataFrame(dev_feas_rows())
    df.to_csv(OUT / "feas_segments.csv", index=False)
    groups = [*((f"{s} {d}", df[(df.session == s) & (df.device == d)]) for s in SESSIONS for d in ("D1", "R1")),
              *((f"{s} pooled", df[df.session == s]) for s in SESSIONS),
              *((f"all {d}", df[df.device == d]) for d in ("D1", "R1")), ("all pooled", df)]
    cer, agr = [], []
    for name, g in groups:
        n = max(1, g.n_ref.sum())
        d = dict(group=name, n_seg=len(g), ref_chars=int(g.n_ref.sum()), MOSS=100 * g.MOSS.sum() / n)
        for v in VERSIONS:
            for m in ("FR", "QW"):
                d[f"{m}_{v}"] = 100 * g[f"{m}_{v}"].sum() / n
        cer.append(d)
        for v in VERSIONS:
            agr.append(dict(group=name, version=v, agree_sub_rate=g[f"nsub_{v}"].sum() / max(1, g.n_moss.sum()),
                            n_agree_sub=int(g[f"nsub_{v}"].sum()), prec_sub_own=_prec(g, "sub", v),
                            prec_sub_allspk=_prec(g, "sub", v, "a"), n_agree_ins_chars=int(g[f"nins_{v}"].sum()),
                            prec_ins_own=_prec(g, "ins", v), prec_ins_allspk=_prec(g, "ins", v, "a")))
    pooled = {v: next(a for a in agr if a["group"] == "all pooled" and a["version"] == v) for v in VERSIONS}
    gate = any(pooled[v]["prec_sub_own"] >= GATE2_PREC for v in ("tse", "sep"))
    # cos-gated subsets (descriptive)
    cg = []
    for v in ("tse", "sep"):
        g = df[df[f"cosok_{v}"]]
        cg.append(dict(version=v, n_seg_cosok=len(g), share=len(g) / len(df), prec_sub_own=_prec(g, "sub", v),
                       prec_ins_own=_prec(g, "ins", v), MOSS=100 * g.MOSS.sum() / max(1, g.n_ref.sum()),
                       FR=100 * g[f"FR_{v}"].sum() / max(1, g.n_ref.sum()),
                       QW=100 * g[f"QW_{v}"].sum() / max(1, g.n_ref.sum())))
    write_json(OUT / "feas.json", {"cer": cer, "agree": agr, "cos_gated": cg, "gate2_pass": bool(gate),
                                   "pooled": pooled})
    print(md_table(pd.DataFrame(cer)))
    print(md_table(pd.DataFrame(agr)))
    print(md_table(pd.DataFrame(cg)))
    print("GATE2", gate, {v: pooled[v]["prec_sub_own"] for v in VERSIONS})


def cmd_leak():
    import pandas as pd
    rows = []
    for k in RECS:
        d = json.loads((OUT / "extract" / f"{k}.json").read_text("utf-8"))
        rows += d["diag"]
    df = pd.DataFrame(rows)
    df["has_other"] = df.cos_other.notna()
    df["margin"] = df.cos_own - df.cos_other
    out = []
    for (rec, v), g in [*(((r, v), g) for (r, v), g in df.groupby(["recording", "version"])),
                        *((("all", v), g) for v, g in df.groupby("version"))]:
        go = g[g.has_other]
        out.append(dict(recording=rec, version=v, n=len(g), n_with_other=len(go), cos_own=g.cos_own.mean(),
                        cos_other=go.cos_other.mean(), margin=go.margin.mean(),
                        share_margin_ge_0_1=(go.margin >= COS_MARGIN).mean() if len(go) else float("nan"),
                        share_own_gt_other=(go.margin > 0).mean() if len(go) else float("nan")))
    write_json(OUT / "leak.json", out)
    print(md_table(pd.DataFrame(out)))


# ===================================================================== 6. family ====
def oracle_own(key, hyps):
    """ORACLE: per changed S segment semi-global error vs own-speaker reference in [start-1, end+1]."""
    anc = load(ANCHOR, key)
    tw = oracle_targets(key, 1.0)
    ch = net = imp = wor = 0
    for i in s_set(key):
        o, n = toks(anc[i].text), toks(hyps[i].text)
        if o == n:
            continue
        w = list(tw[i])
        d = CS.semiglobal(n, w) - CS.semiglobal(o, w)
        ch += Levenshtein.distance(o, n)
        net += d
        imp += d < 0
        wor += d > 0
    return dict(own_changed=ch, own_net=net, own_impr=imp, own_worse=wor,
                own_acc=(ch - net) / (2 * ch) if ch else float("nan"))


def change_counts(key, hyps):
    anc = load(ANCHOR, key)
    nseg = sub = ins = 0
    for a, h in zip(anc, hyps):
        o, n = toks(a.text), toks(h.text)
        if o == n:
            continue
        nseg += 1
        for op in Levenshtein.editops(o, n):
            sub += op.tag == "replace"
            ins += op.tag == "insert"
    return dict(seg_changed=nseg, chars_sub=sub, chars_ins=ins)


def cmd_family():
    feas = json.loads((OUT / "feas.json").read_text("utf-8"))
    assert feas["gate2_pass"], "gate 2 failed: family must not run"
    variants = {c: {k: with_texts(k, cfg_texts(k, c), f"{PREFIX}__{c}", ovlretx=c) for k in RECS} for c in FAMILY}
    sc = E.score_many([(c, k, variants[c][k]) for c in FAMILY for k in RECS])
    grid = {c: {k: sc[(c, k)][0] for k in RECS} for c in FAMILY}
    sel = CS.loso_shared(grid)
    rows = []
    for c in FAMILY:
        name = f"{PREFIX}__{c}"
        for k in RECS:
            write_jsonl(variants[c][k], HYPS_ROOT / name / f"{k}.jsonl")
    lname = f"{PREFIX}__loso"
    loso = {}
    for k in RECS:
        c = sel[split_recording(k)[0]]
        loso[k] = [h.replace(system=lname) for h in variants[c][k]]
        write_jsonl(loso[k], HYPS_ROOT / lname / f"{k}.jsonl")
    for kind, per in [*((("in-sample", c), variants[c]) for c in FAMILY), (("LOSO", None), loso)]:
        for k in RECS:
            c = kind[1] or sel[split_recording(k)[0]]
            name = f"{PREFIX}__{kind[1]}" if kind[1] else lname
            m = P.score(name, k, per[k])
            r = dict(kind=kind[0], cfg=c, system=name, recording=k, device=split_recording(k)[1],
                     session=split_recording(k)[0], **{x: m.get(x) for x in
                                                       ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate",
                                                        "CER", "CER_ovl", "DER")})
            r.update(change_counts(k, per[k]))
            r.update(oracle_own(k, per[k]))
            r.update(E.oracle_changes(k, list(load(ANCHOR, k)), per[k]))
            rows.append(r)
    write_json(OUT / "family.json", {"rows": rows, "grid": grid, "sel": sel})
    print(json.dumps(sel))


def anchor_full():
    rows = []
    for k in RECS:
        m = P.score(ANCHOR, k, list(load(ANCHOR, k)))
        rows.append(dict(recording=k, **{x: m.get(x) for x in ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate",
                                                                 "cpCER_del_rate", "CER", "CER_ovl", "DER")}))
    return rows


# ===================================================================== report ====
def gpu_minutes():
    p = OUT / "gpu_runs.jsonl"
    g = [json.loads(l) for l in p.read_text("utf-8").splitlines() if l.strip()] if p.exists() else []
    agg = defaultdict(lambda: dict(runs=0, wall_s=0.0, peak=0.0))
    for x in g:
        key = "extract (ERes2Net + WeSep + MossFormer2)" if x["step"] == "extract" else f"asr {x['model']} {x['version']}"
        a = agg[key]
        a["runs"] += 1
        a["wall_s"] += x.get("wall_s", 0) if x["step"] == "extract" else x.get("process_wall_s", 0)
        a["peak"] = max(a["peak"], x.get("peak_mem_gb", 0), x.get("peak_gb_tse", 0), x.get("peak_gb_sep", 0))
    return [dict(step=k, runs=a["runs"], process_min=round(a["wall_s"] / 60, 2), peak_gb=a["peak"]) for k, a in agg.items()]


def cmd_report():
    import pandas as pd
    L = ["# R10-A — re-transcription of the anchor's own two-speaker overlapped segments (TSE / separation + "
         "FireRed / Qwen3 agreement)", ""]
    interp = OUT / "interpretation.md"
    if interp.exists():
        L += [interp.read_text("utf-8"), ""]
    csv = []
    sets = json.loads((OUT / "sets.json").read_text("utf-8"))
    L += ["## Step 1 — segment set S (reference-free)", "",
          "S = anchor segments ≥ 1 s, overlapping another anchor segment, not in the R7-B dom80 set "
          "(single-dominant Nemotron share < 0.8). `S_no_other` = no overlapping segment of a different speaker.", "",
          md_table(pd.DataFrame(sets)), ""]
    c = json.loads((OUT / "ceiling.json").read_text("utf-8"))
    L += ["## Step 2 — ORACLE ceiling (reference-aware, dev) and gate 1", "",
          "Each S segment's text := the own (cpCER-assigned) reference speaker's characters inside the segment span.", "",
          md_table(pd.DataFrame(c["rows"])), "",
          f"Mean: anchor D1 {c['anchor']['D1']:.2f} / R1 {c['anchor']['R1']:.2f} → ceiling D1 {c['ceiling']['D1']:.2f} / "
          f"R1 {c['ceiling']['R1']:.2f} (gain {c['gain']['D1']:.2f} / {c['gain']['R1']:.2f} pp). In-sample = LOSO (no "
          f"parameter). **Gate 1 (≥ 1.0 pp): {'PASSED' if c['gate1_pass'] else 'FAILED'}.**", ""]
    for r in c["rows"]:
        csv.append(dict(kind="ORACLE-ceiling", cfg="ceiling", **r))
    ex = [json.loads((OUT / "extract" / f"{k}.json").read_text("utf-8"))["meta"] for k in RECS]
    L += ["## Step 3–4 — enrolment and extraction", "", md_table(pd.DataFrame([dict(
        recording=m["recording"], n_S=m["n_S"], n_extracted=m["n_extracted"], audio_s=m["audio_s"],
        enrol_s=" ".join(f"{a}:{b}" for a, b in m["enrol_s"].items()), tse_s=m["tse_s"], sep_s=m["sep_s"],
        peak_gb=max(m["peak_gb_tse"], m["peak_gb_sep"])) for m in ex])), ""]
    lk = json.loads((OUT / "leak.json").read_text("utf-8"))
    L += ["### Leakage diagnostic (ERes2Net-aug cosine of the output to own vs other speaker's enrolment)", "",
          md_table(pd.DataFrame(lk)), ""]
    f = json.loads((OUT / "feas.json").read_text("utf-8"))
    L += ["## Step 5 — feasibility (ORACLE/dev)", "",
          "Segment CER (%) on S vs the own speaker's reference chars in [start, end]: MOSS = anchor text; FR / QW on "
          "raw crop, WeSep TSE output, MossFormer2 selected stream.", "", md_table(pd.DataFrame(f["cer"])), "",
          "Agreement of FR and QW against MOSS: `agree_sub_rate` = agreed-substitution slots / MOSS chars; precision = "
          "(changed − net) / (2·changed) with semi-global error vs own-speaker reference in [start−1, end+1] "
          "(`_own`) or all speakers' reference (`_allspk`, the R6-B / R7-B O_acc target).", "",
          md_table(pd.DataFrame(f["agree"])), "",
          "Subsets passing the cosine gate (cos_own − cos_other ≥ 0.1), pooled:", "", md_table(pd.DataFrame(f["cos_gated"])), "",
          f"**Gate 2 (pooled own-speaker agreed-substitution precision ≥ 0.55 on tse or sep): "
          f"{'PASSED' if f['gate2_pass'] else 'FAILED'}** (raw {f['pooled']['raw']['prec_sub_own']:.3f}, tse "
          f"{f['pooled']['tse']['prec_sub_own']:.3f}, sep {f['pooled']['sep']['prec_sub_own']:.3f}).", ""]
    for r in f["agree"]:
        csv.append(dict(kind="feasibility-agree", **r))
    for r in f["cer"]:
        csv.append(dict(kind="feasibility-cer", **r))
    if (OUT / "family.json").exists() and f["gate2_pass"]:
        fam = json.loads((OUT / "family.json").read_text("utf-8"))
        rows = fam["rows"]
        base = {r["recording"]: r for r in anchor_full()}
        t = []
        for cfg in FAMILY:
            rr = [r for r in rows if r["kind"] == "in-sample" and r["cfg"] == cfg]
            d = dict(cfg=cfg, **{f"mean_{k}": v for k, v in dev_means(rr).items()})
            for r in rr:
                d[r["recording"].replace("2026", "")] = r["cpCER"]
            d["worst_vs_anchor"] = max(r["cpCER"] - base[r["recording"]]["cpCER"] for r in rr)
            d["chars_sub"] = sum(r["chars_sub"] for r in rr)
            d["chars_ins"] = sum(r["chars_ins"] for r in rr)
            ch, net = sum(r["own_changed"] for r in rr), sum(r["own_net"] for r in rr)
            d["O_own_acc"] = (ch - net) / (2 * ch) if ch else float("nan")
            t.append(d)
        L += ["## Step 6 — family (in-sample, cpCER %)", "", md_table(pd.DataFrame(t)), ""]
        lo = [r for r in rows if r["kind"] == "LOSO"]
        lt = [dict(recording=r["recording"], cfg=r["cfg"], cpCER=r["cpCER"], anchor=base[r["recording"]]["cpCER"],
                   delta=r["cpCER"] - base[r["recording"]]["cpCER"], S=r["cpCER_sub_rate"], I=r["cpCER_ins_rate"],
                   D=r["cpCER_del_rate"], anchor_SID="/".join(f"{base[r['recording']][x]:.2f}" for x in
                                                         ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate")),
                   CER=r["CER"], anchor_CER=base[r["recording"]]["CER"], seg_changed=r["seg_changed"],
                   chars_sub=r["chars_sub"], chars_ins=r["chars_ins"], O_own_acc=r["own_acc"]) for r in lo]
        m = dev_means(lo)
        worst = max(x["delta"] for x in lt)
        ok = m["D1"] <= BASE["D1"] + 1e-9 and m["R1"] <= BASE["R1"] + 1e-9 and worst <= 0.3 + 1e-9
        L += [f"### Family LOSO (`hyps/{PREFIX}__loso`, selections {fam['sel']})", "", md_table(pd.DataFrame(lt)), "",
              f"LOSO mean **D1 {m['D1']:.2f} / R1 {m['R1']:.2f}** vs adopted 31.81 / 31.99; worst recording "
              f"{worst:+.2f} pp → **{'ADOPT' if ok else 'NOT ADOPTED'}**.", ""]
        for r in rows:
            csv.append(dict(r))
    L += ["## GPU", "", md_table(pd.DataFrame(gpu_minutes())), ""]
    L += ["## Pre-registration (verbatim, written before any number)", "",
          (OUT / "PREREG.md").read_text("utf-8").split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")
    pd.DataFrame(csv).to_csv(OUT / "results.csv", index=False)
    print("written", OUT / "results.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sets", "ceiling", "extract", "asr", "feas", "leak", "family", "anchor", "report"])
    ap.add_argument("--key", default=None)
    ap.add_argument("--versions", nargs="*", default=VERSIONS)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "sets":
        cmd_sets()
    elif a.cmd == "ceiling":
        cmd_ceiling()
    elif a.cmd == "extract":
        cmd_extract(a.key)
    elif a.cmd == "asr":
        for k in ([a.key] if a.key else RECS):
            for v in a.versions:
                for m in MODELS:
                    run_asr(v, m, k)
    elif a.cmd == "feas":
        cmd_feas()
    elif a.cmd == "leak":
        cmd_leak()
    elif a.cmd == "family":
        cmd_family()
    elif a.cmd == "report":
        cmd_report()
    elif a.cmd == "anchor":
        print(json.dumps(anchor_full(), indent=1))


if __name__ == "__main__":
    main()
