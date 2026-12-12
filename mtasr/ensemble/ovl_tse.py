"""Phase 2 R8: separation / target-speaker extraction only on Nemotron two-speaker regions, only for the speaker
the anchor does not transcribe there ("masked"), then insertion gated by FireRedASR2-AED / Qwen3-ASR agreement.
Pre-registration: results/phase2/ovl_tse/PREREG.md (rule, family and ceiling gate fixed before any number).

Library reuse (behaviour unchanged): diar_guided (Nemotron frames, cooc/hungarian), local_ops (cut_text, dup_frac,
interval helpers), asr_ens (cache loader, score_many, LOSO), clean_seg_asr (workers registry, GPU wait),
error_budget.align (dev deletion localisation), tse.wesep / separation.mossformer2 / reattr2.ERes2NetAugEmbedder.
Decision code is reference-free and per recording; references only in functions prefixed `oracle_` / `dev_`.

    .venv/bin/python -m mtasr.ensemble.ovl_tse regions            # regions, coverage, dev stats, ORACLE ceiling + gate
    .venv/bin/python -m mtasr.ensemble.ovl_tse extract --key K     # GPU (one recording / process): enrol, TSE, sep
    .venv/bin/python -m mtasr.ensemble.ovl_tse asr                 # FireRed / Qwen3 on tse, sep, raw crops (GPU)
    .venv/bin/python -m mtasr.ensemble.ovl_tse family              # insert family, LOSO, controls, ORACLE gate
    .venv/bin/python -m mtasr.ensemble.ovl_tse diag              # post-hoc ORACLE ceiling variants (dev)
    .venv/bin/python -m mtasr.ensemble.ovl_tse report            # results.csv
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein, Indel

from ..data import PROJECT_ROOT, WAV16_ROOT
from ..textnorm import tokenize
from .common import union, intersect_len, md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, Hyp, read_jsonl, write_jsonl, recordings, \
    split_recording, load_reference
from . import p2score as P

ANCHOR = "moss-asrens2__ovldom__B-dom80"
BASE = {"D1": 31.81, "R1": 31.99}
NEMO = "nemotron3"
OUT = RESULTS_ROOT / "phase2" / "ovl_tse"
AUDIO = OUT / "audio"
ASR = OUT / "asr"
PREFIX = "moss-ovltse"
RECS = recordings()
SR = 16000

THR, MIN_RUN, MERGE_GAP, PAD = 0.5, 0.6, 0.2, 0.3
COVER = 0.30
CROP_CTX = 0.5
ENR_MIN, ENR_SINGLE, ENR_MAX = 1.0, 0.90, 40.0
LEAK, MIN_CHARS = 0.60, 2
TAUS = [0.2, 0.4]
TEXTS = ["lcs", "fr"]
FAMILY = [f"{src}-t{t:g}-{tx}" for src in ("tse", "sep") for t in TAUS for tx in TEXTS]
CONTROLS = [f"raw-t{t:g}-{tx}" for t in TAUS for tx in TEXTS]
SOURCES = ["tse", "sep", "raw"]
MODELS = ["fireredasr2", "qwen3asr"]
GATE_PP = 1.0


def toks(t):
    return tokenize(t or "")


@functools.lru_cache(maxsize=None)
def load(system, key):
    return tuple(read_jsonl(HYPS_ROOT / system / f"{key}.jsonl"))


def _dg():
    from . import diar_guided as dg
    return dg


# ===================================================================== 1. regions ====
def _runs(mask):
    x = np.concatenate([[False], mask, [False]])
    on = np.flatnonzero(x[1:] & ~x[:-1])
    off = np.flatnonzero(~x[1:] & x[:-1])
    return list(zip(on, off))


@functools.lru_cache(maxsize=None)
def nemo_map(key):
    """anchor speaker -> Nemotron column (Hungarian on co-occurrence), and inverse."""
    dg = _dg()
    hs = list(load(ANCHOR, key))
    labels = [h.speaker for h in hs]
    D = dg.diar(NEMO, key)
    A = D.seg_matrix(hs)
    Wc, spk = dg.cooc(A, labels)
    mp = dg.hungarian(Wc, list(range(D.K)), spk)        # nemo col -> anchor speaker
    return mp


def _anchor_cov(key):
    cov = defaultdict(list)
    for h in load(ANCHOR, key):
        cov[h.speaker].append((h.start, h.end))
    return {s: union(v) for s, v in cov.items()}


def regions_from(act, hop, t0, mp, cov, min_run=MIN_RUN, merge_gap=MERGE_GAP, pad=PAD, cover=COVER, exact2=True):
    """Two-speaker regions from a boolean activity matrix [T, K]; mp: column -> anchor speaker."""
    n = act.sum(1)
    two = (n == 2) if exact2 else (n >= 2)
    T = len(act) * hop + t0
    out = []
    K = act.shape[1]
    for k1 in range(K):
        for k2 in range(k1 + 1, K):
            m = two & act[:, k1] & act[:, k2]
            if not m.any():
                continue
            merged = []
            for s, e in _runs(m):
                if merged and (s - merged[-1][1]) * hop <= merge_gap:
                    merged[-1][1] = e
                else:
                    merged.append([s, e])
            for s, e in merged:
                a0, b0 = t0 + s * hop - hop / 2, t0 + e * hop - hop / 2
                if b0 - a0 < min_run:
                    continue
                a, b = max(0.0, a0 - pad), min(T, b0 + pad)
                items = []
                for k in (k1, k2):
                    spk = mp.get(k)
                    c = intersect_len([[a, b]], cov.get(spk, [])) / (b - a) if spk is not None else 0.0
                    items.append(dict(k=int(k), spk=spk, cov=round(c, 4), masked=c < cover))
                out.append(dict(a=round(a, 3), b=round(b, 3), core=[round(a0, 3), round(b0, 3)],
                                pair=[int(k1), int(k2)], items=items))
    out.sort(key=lambda r: (r["a"], r["b"]))
    for i, r in enumerate(out):
        r["rid"] = i
    return tuple(out)


@functools.lru_cache(maxsize=None)
def regions(key):
    """Reference-free (pre-registered). dict(rid, a, b, core, pair=(k1,k2), items=[dict(k, spk, cov, masked)])."""
    D = _dg().diar(NEMO, key)
    return regions_from(D.act, D.hop, D.t0, nemo_map(key), _anchor_cov(key))


def masked_items(key):
    """Flat list of masked (region, speaker) items with an anchor speaker: dict(id, rid, a, b, k, spk, other_spk)."""
    res = []
    for r in regions(key):
        for j, it in enumerate(r["items"]):
            if not it["masked"] or it["spk"] is None:
                continue
            o = r["items"][1 - j]
            res.append(dict(id=f"r{r['rid']}k{it['k']}", rid=r["rid"], a=r["a"], b=r["b"], k=it["k"], spk=it["spk"],
                            other_k=o["k"], other_spk=o["spk"], other_masked=o["masked"]))
    return res


def ivs_inter(A, B):
    from .local_ops import ivs_diff
    return ivs_diff(A, ivs_diff(A, B))


def dev_region_stats(key):
    """dev (reference-aware): region / masked-time statistics and deletion localisation."""
    from . import error_budget as EB
    from .local_ops import ivs_len
    rg = regions(key)
    mi = masked_items(key)
    reg_iv = union([(r["a"], r["b"]) for r in rg])
    m_iv = union([(x["a"], x["b"]) for x in mi])
    n_unmapped = sum(1 for r in rg for it in r["items"] if it["masked"] and it["spk"] is None)
    ref = list(load_reference(key))
    # reference overlapped time (>= 2 ref speakers)
    ev = []
    for u in ref:
        ev += [(u.start, 1), (u.end, -1)]
    ev.sort()
    ovl, c, last = [], 0, None
    for t, d in ev:
        if c >= 2 and last is not None and t > last:
            ovl.append((last, t))
        c += d
        last = t
    ovl = union(ovl)
    ref_ovl = ivs_len(ovl)
    al = EB.align(ref, list(load(ANCHOR, key)))
    asg = al["assign"]
    inv = {h: r for r, h in asg.items() if h is not None}

    def inside(t, ivs):
        return any(a <= t < b for a, b in ivs)
    dels = [o for o in al["ops"] if o["op"] == "D"]
    d_in = sum(1 for o in dels if inside(o["r"]["t"], m_iv))
    d_in_same = 0
    by_spk = defaultdict(list)
    for x in mi:
        if x["spk"] in inv:
            by_spk[inv[x["spk"]]].append((x["a"], x["b"]))
    by_spk = {r: union(v) for r, v in by_spk.items()}
    for o in dels:
        if inside(o["r"]["t"], by_spk.get(o["rspk"], [])):
            d_in_same += 1
    return dict(recording=key, n_regions=len(rg), region_s=round(ivs_len(reg_iv), 1),
                n_items=2 * len(rg), n_masked=len(mi), n_masked_unmapped=n_unmapped,
                n_both_masked=sum(1 for r in rg if all(it["masked"] for it in r["items"])),
                masked_s=round(sum(x["b"] - x["a"] for x in mi), 1), masked_union_s=round(ivs_len(m_iv), 1),
                ref_ovl_s=round(ref_ovl, 1), ref_ovl_in_regions=round(ivs_len(ivs_inter(ovl, reg_iv)) / ref_ovl, 3),
                ref_ovl_in_masked=round(ivs_len(ivs_inter(ovl, m_iv)) / ref_ovl, 3),
                ref_chars=al["ref_chars"], n_del=len(dels), del_in_masked=round(d_in / max(1, len(dels)), 3),
                del_in_masked_same_spk=round(d_in_same / max(1, len(dels)), 3),
                del_in_masked_same_spk_pp=round(100 * d_in_same / al["ref_chars"], 2))


def ref_text_in(us, a, b):
    from .local_ops import cut_text
    parts = []
    for u in sorted(us, key=lambda u: u.start):
        if u.end <= a or u.start >= b or u.end <= u.start:
            continue
        t = "".join(toks(u.text))
        parts.append(cut_text(t, u.start, u.end, max(a, u.start), min(b, u.end)))
    return "".join(parts)


def oracle_assign(key):
    return P.score("ovltse-oracle", key, list(load(ANCHOR, key)), fast=True)["speaker_assignment"]


def insert_items(key, texts, system):
    """texts: {item_id: text}; returns anchor + one new segment per non-empty text (speaker s, time [a, b])."""
    hs = [h.replace(system=system) for h in load(ANCHOR, key)]
    sess, dev = split_recording(key)
    byid = {x["id"]: x for x in masked_items(key)}
    for iid, t in texts.items():
        if not t:
            continue
        x = byid[iid]
        hs.append(Hyp(sess, dev, x["spk"], x["a"], x["b"], t, None, system,
                      {"op": "ovl_tse_insert", "item": iid, "nemo_k": x["k"], "anchor": ANCHOR}))
    hs.sort(key=lambda h: (h.start, h.end))
    return hs


def oracle_ceiling_texts(key):
    """ORACLE: the reference words of the masked speaker (ref speaker assigned to s) inside each masked region."""
    asg = oracle_assign(key)
    inv = {h: r for r, h in asg.items() if h is not None}
    R = defaultdict(list)
    for u in load_reference(key):
        R[u.speaker].append(u)
    out = {}
    for x in masked_items(key):
        r = inv.get(x["spk"])
        out[x["id"]] = ref_text_in(R[r], x["a"], x["b"]) if r else ""
    return out


def _score_task(args):
    name, key, hyps = args
    m = P.score(name, key, hyps, fast=True)
    return name, key, m["cpCER"]


def score_many(items, jobs=12):
    with ProcessPoolExecutor(jobs) as ex:
        return {(n, k): c for n, k, c in ex.map(_score_task, items, chunksize=1)}


def full_scores(name, per_key):
    """Full metric set (S/I/D, DER) via p2score (cached)."""
    rows = []
    for k in RECS:
        m = P.score(name, k, per_key[k])
        rows.append(dict(recording=k, **{c: m.get(c) for c in ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate",
                                                                 "cpCER_del_rate", "DER")}))
    return rows


def cmd_regions():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = [dev_region_stats(k) for k in RECS]
    reg = {k: {"regions": list(regions(k)), "masked": masked_items(k), "map": {str(a): b for a, b in nemo_map(k).items()}}
           for k in RECS}
    write_json(OUT / "regions.json", reg)
    anc = {k: list(load(ANCHOR, k)) for k in RECS}
    ceil = {k: insert_items(k, oracle_ceiling_texts(k), f"{PREFIX}__ORACLE-ceiling") for k in RECS}
    sc = score_many([("anchor", k, anc[k]) for k in RECS] + [("ceil", k, ceil[k]) for k in RECS])
    rows = []
    for s in stats:
        k = s["recording"]
        ins = sum(len(toks(h.text)) for h in ceil[k] if (h.provenance or {}).get("op") == "ovl_tse_insert")
        rows.append(dict(s, anchor_cpCER=round(100 * sc[("anchor", k)], 2), ceiling_cpCER=round(100 * sc[("ceil", k)], 2),
                         ceiling_inserted_chars=ins))
    mean = {}
    for dev in ("D1", "R1"):
        rr = [r for r in rows if r["recording"].endswith(dev)]
        mean[dev] = dict(anchor=np.mean([r["anchor_cpCER"] for r in rr]), ceiling=np.mean([r["ceiling_cpCER"] for r in rr]))
        mean[dev]["gain"] = mean[dev]["anchor"] - mean[dev]["ceiling"]
    gate = any(v["gain"] >= GATE_PP for v in mean.values())
    write_json(OUT / "regions_stats.json", {"rows": rows, "mean": mean, "gate_pass": gate})
    print(json.dumps(rows, indent=1, ensure_ascii=False))
    print(json.dumps(mean), "GATE", gate)


# ===================================================================== 3-4. extraction (GPU) ====
def enrol_segments(key):
    """Per anchor speaker: list of (start, end) enrolment segments (reference-free)."""
    dg = _dg()
    D = dg.diar(NEMO, key)
    mp = nemo_map(key)
    inv = {s: k for k, s in mp.items()}
    single = D.act.sum(1) == 1
    cand = defaultdict(list)
    for h in load(ANCHOR, key):
        k = inv.get(h.speaker)
        if k is None or h.dur < ENR_MIN:
            continue
        i0, i1 = D.frames(h.start, h.end)
        if i1 <= i0:
            continue
        share = float((single[i0:i1] & D.act[i0:i1, k]).mean())
        if share >= ENR_SINGLE:
            cand[h.speaker].append((h.start, h.end))
    out = {}
    for s, v in cand.items():
        v = sorted(v, key=lambda x: -(x[1] - x[0]))
        sel, tot = [], 0.0
        for a, b in v:
            if tot >= ENR_MAX:
                break
            sel.append((a, b))
            tot += b - a
        out[s] = sel
    return out


def _read16(key):
    import soundfile as sf
    sess, dev = split_recording(key)
    x, sr = sf.read(str(WAV16_ROOT / sess / f"{dev}.wav"), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == SR
    return x


def _gpu_wait(need=8.0):
    from .clean_seg_asr import gpu_free_gb
    t0 = time.time()
    while gpu_free_gb() < need:
        print(f"[ovl_tse] GPU free {gpu_free_gb():.1f} GB < {need}; waiting 60 s", flush=True)
        time.sleep(60)
    return time.time() - t0


def cmd_extract(key):
    import soundfile as sf
    import torch
    waited = _gpu_wait(8.0)
    t_start = time.time()
    x = _read16(key)
    enr_segs = enrol_segments(key)
    enr = {}
    for s, v in enr_segs.items():
        w = np.concatenate([x[int(a * SR):int(b * SR)] for a, b in v])[:int(ENR_MAX * SR)]
        enr[s] = w
    mi = masked_items(key)
    from .reattr2 import ERes2NetAugEmbedder
    emb = ERes2NetAugEmbedder(device="cuda", max_batch=8)

    def E(ws):
        e = emb.embed(list(ws))
        e = np.asarray(e, dtype=np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    spk_list = sorted(enr)
    enr_E = dict(zip(spk_list, E([enr[s] for s in spk_list])))
    crops = {}
    for it in mi:
        a0, b0 = max(0.0, it["a"] - CROP_CTX), min(len(x) / SR, it["b"] + CROP_CTX)
        crops[it["id"]] = x[int(round(a0 * SR)):int(round(b0 * SR))].copy()
    # (a) WeSep TSE
    from ..tse.wesep import WeSepTSE
    tse = WeSepTSE(device="cuda", max_enroll_s=ENR_MAX)
    outs = {"tse": {}, "sep": {}, "raw": crops}
    t1 = time.time()
    for it in mi:
        if it["spk"] not in enr:
            continue
        outs["tse"][it["id"]] = tse.extract(crops[it["id"]], enr[it["spk"]])
    t_tse = time.time() - t1
    peak_tse = torch.cuda.max_memory_allocated() / 1e9
    del tse
    torch.cuda.empty_cache()
    # (b) MossFormer2 blind separation + ERes2Net-aug stream selection
    from ..separation.mossformer2 import MossFormer2SS16K
    sep = MossFormer2SS16K(device="cuda")
    t1 = time.time()
    sel_info = {}
    for it in mi:
        if it["spk"] not in enr:
            continue
        st = sep.separate_array(crops[it["id"]])
        es = E([st[0], st[1]])
        c = es @ enr_E[it["spk"]]
        j = int(np.argmax(c))
        y = st[j]
        g = float(np.dot(y, crops[it["id"]]) / (np.dot(y, y) + 1e-9))
        outs["sep"][it["id"]] = (y * g if g > 0 else y).astype(np.float32)
        sel_info[it["id"]] = [float(c[0]), float(c[1])]
    t_sep = time.time() - t1
    peak = torch.cuda.max_memory_allocated() / 1e9
    del sep
    torch.cuda.empty_cache()
    # write audio + leakage diagnostics
    diag = []
    for src in ("tse", "sep"):
        d = AUDIO / src / key
        d.mkdir(parents=True, exist_ok=True)
        for iid, y in outs[src].items():
            sf.write(str(d / f"{iid}.wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
    ids = [it["id"] for it in mi if it["spk"] in enr]
    for src in SOURCES:
        es = E([outs[src][i] for i in ids]) if ids else np.zeros((0, 192))
        for it, e in zip([it for it in mi if it["spk"] in enr], es):
            o = it["other_spk"]
            diag.append(dict(recording=key, id=it["id"], src=src, cos_masked=float(e @ enr_E[it["spk"]]),
                             cos_other=float(e @ enr_E[o]) if o in enr_E else None, dur=it["b"] - it["a"]))
    meta = dict(recording=key, n_items=len(mi), n_extracted=len(ids), gpu_wait_s=round(waited, 1),
                wall_s=round(time.time() - t_start, 1), tse_s=round(t_tse, 1), sep_s=round(t_sep, 1),
                peak_gb_tse=round(peak_tse, 2), peak_gb=round(peak, 2),
                enrol_s={s: round(len(w) / SR, 1) for s, w in enr.items()},
                enrol_nseg={s: len(v) for s, v in enr_segs.items()},
                enr_cos={f"{a}|{b}": float(enr_E[a] @ enr_E[b]) for a in spk_list for b in spk_list if a < b})
    write_json(OUT / "extract" / f"{key}.json", {"meta": meta, "diag": diag, "sep_select": sel_info})
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "extract", **meta}, ensure_ascii=False) + "\n")
    print(json.dumps(meta, ensure_ascii=False))


# ===================================================================== 4. ASR (GPU, workers) ====
def asr_items(key, src):
    mi = [it for it in masked_items(key) if (AUDIO / "tse" / key / f"{it['id']}.wav").exists()]
    if src == "raw":
        sess, dev = split_recording(key)
        wav = str(WAV16_ROOT / sess / f"{dev}.wav")
        return [{"id": it["id"], "wav": wav, "start": max(0.0, it["a"] - CROP_CTX), "end": it["b"] + CROP_CTX} for it in mi]
    res = []
    for it in mi:
        p = AUDIO / src / key / f"{it['id']}.wav"
        import soundfile as sf
        n = sf.info(str(p)).frames
        res.append({"id": it["id"], "wav": str(p), "start": 0.0, "end": n / SR})
    return res


def asr_cache(src, model, key):
    return ASR / src / model / f"{key}.json"


def run_asr(src, model, key):
    from . import clean_seg_asr as CS
    from .asr_ens import WORKER_BATCH
    p = asr_cache(src, model, key)
    items = asr_items(key, src)
    sig = [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in items]
    if p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sig:
        print(f"[ovl_tse] {src} {model} {key}: cached", flush=True)
        return
    cfg = CS.MODELS[model]
    tmp = ASR / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{src}-{model}-{key}-in.json", tmp / f"{src}-{model}-{key}-out.json"
    inp.write_text(json.dumps({"pad": 0.0, "items": items}), "utf-8")
    waited = _gpu_wait(8.0)
    mb, ma = WORKER_BATCH[model]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma)]
    print("[ovl_tse] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    write_json(p, {"sig": sig, "items": {it["id"]: it["text"] or "" for it in res["items"]}, "meta": meta})
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "asr", "src": src, "model": model, "key": key, "n": len(items), **meta},
                           ensure_ascii=False) + "\n")


def asr_texts(src, model, key):
    return json.loads(asr_cache(src, model, key).read_text("utf-8"))["items"]


# ===================================================================== 5. insert family ====
def lcs(a, b):
    out = []
    for tag, i1, i2, j1, j2 in Indel.opcodes(a, b).as_list() if hasattr(Indel.opcodes(a, b), "as_list") else \
            [(o.tag, o.src_start, o.src_end, o.dest_start, o.dest_end) for o in Indel.opcodes(a, b)]:
        if tag == "equal":
            out += a[i1:i2]
    return out


def agree_cer(f, q):
    if not f or not q:
        return None
    return Levenshtein.distance(f, q) / ((len(f) + len(q)) / 2)


def candidates(key, src):
    """Reference-free per masked item: dict(id, fr, qw, cer, lcs, leak_lcs, leak_fr)."""
    from .local_ops import dup_frac
    A = list(load(ANCHOR, key))
    fr, qw = asr_texts(src, "fireredasr2", key), asr_texts(src, "qwen3asr", key)
    res = []
    for it in masked_items(key):
        if it["id"] not in fr:
            continue
        f, q = toks(fr[it["id"]]), toks(qw[it["id"]])
        l = lcs(f, q)
        a0, a1 = it["a"], it["b"]
        res.append(dict(id=it["id"], spk=it["spk"], fr="".join(f), qw="".join(q), cer=agree_cer(f, q), lcs="".join(l),
                        leak_lcs=dup_frac("".join(l), A, it["spk"], a0, a1, pad=CROP_CTX) if l else 0.0,
                        leak_fr=dup_frac("".join(f), A, it["spk"], a0, a1, pad=CROP_CTX) if f else 0.0))
    return res


def rule_texts(cands, tau, tx):
    out = {}
    for c in cands:
        if c["cer"] is None or c["cer"] > tau:
            continue
        t = c[tx]
        if len(t) < MIN_CHARS or c[f"leak_{tx}"] >= LEAK:
            continue
        out[c["id"]] = t
    return out


def parse_cfg(c):
    src, t, tx = c.split("-")
    return src, float(t[1:]), tx


def _err_task(args):
    key, iid, text = args
    hs = insert_items(key, {iid: text} if iid else {}, "ovltse-single")
    m = P.score("ovltse-single", key, hs, fast=True)
    return key, iid, text, m["cpCER"]


def oracle_single(key_texts, jobs=16):
    """ORACLE: cpCER of the anchor with each candidate insert alone -> {(key, iid, text): delta_errors}."""
    tasks = [(k, None, None) for k in RECS] + [(k, i, t) for k, i, t in key_texts]
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(_err_task, tasks, chunksize=2))
    nref = {k: sum(len(toks(u.text)) for u in load_reference(k)) for k in RECS}
    base = {k: c for k, i, t, c in res if i is None}
    return {(k, i, t): round((c - base[k]) * nref[k]) for k, i, t, c in res if i is not None}


def cmd_family():
    from .clean_seg_asr import loso_shared
    cands = {(src, k): candidates(k, src) for src in SOURCES for k in RECS}
    cfgs = FAMILY + CONTROLS
    texts = {c: {k: rule_texts(cands[(parse_cfg(c)[0], k)], parse_cfg(c)[1], parse_cfg(c)[2]) for k in RECS} for c in cfgs}
    # ORACLE single-insert deltas for every distinct candidate text
    kt = sorted({(k, i, t) for c in cfgs for k in RECS for i, t in texts[c][k].items()})
    delta = oracle_single(kt)
    # ORACLE-gated controls
    for c in cfgs:
        texts[f"ORACLE-{c}"] = {k: {i: t for i, t in texts[c][k].items() if delta[(k, i, t)] < 0} for k in RECS}
    allc = list(texts)
    hy = {c: {k: insert_items(k, texts[c][k], f"{PREFIX}__{c}") for k in RECS} for c in allc}
    sc = score_many([(c, k, hy[c][k]) for c in allc for k in RECS] + [("anchor", k, list(load(ANCHOR, k))) for k in RECS])
    grid = {c: {k: 100 * sc[(c, k)] for k in RECS} for c in allc}
    anc = {k: 100 * sc[("anchor", k)] for k in RECS}
    sel = loso_shared({c: grid[c] for c in FAMILY})
    loso = {k: grid[sel[split_recording(k)[0]]][k] for k in RECS}
    rows = []
    for c in allc + ["loso"]:
        for k in RECS:
            cc = sel[split_recording(k)[0]] if c == "loso" else c
            tx = texts[cc][k]
            ds = [delta[(k, i, t)] for i, t in tx.items()]
            rows.append(dict(cfg=c, chosen=cc, kind="LOSO" if c == "loso" else ("ORACLE" if c.startswith("ORACLE") else
                             ("family" if c in FAMILY else "control")), recording=k, cpCER=round(grid[cc][k], 3),
                             d_vs_anchor=round(grid[cc][k] - anc[k], 3), n_ins=len(tx), ins_chars=sum(len(t) for t in tx.values()),
                             oracle_acc=round(np.mean([d < 0 for d in ds]), 3) if ds else None,
                             oracle_net_err=int(sum(ds))))
    # write hyps for family configs and LOSO composite
    for c in FAMILY + CONTROLS + [f"ORACLE-{c}" for c in FAMILY]:
        for k in RECS:
            write_jsonl(hy[c][k], HYPS_ROOT / f"{PREFIX}__{c}" / f"{k}.jsonl")
    for k in RECS:
        cc = sel[split_recording(k)[0]]
        write_jsonl([h.replace(system=f"{PREFIX}__loso") for h in hy[cc][k]], HYPS_ROOT / f"{PREFIX}__loso" / f"{k}.jsonl")
    agree = []
    for (src, k), cs in cands.items():
        n = len(cs)
        agree.append(dict(src=src, recording=k, n=n, fr_nonempty=sum(bool(c["fr"]) for c in cs),
                          qw_nonempty=sum(bool(c["qw"]) for c in cs),
                          agree_0_2=sum(c["cer"] is not None and c["cer"] <= 0.2 for c in cs),
                          agree_0_4=sum(c["cer"] is not None and c["cer"] <= 0.4 for c in cs),
                          mean_fr_chars=round(np.mean([len(c["fr"]) for c in cs]), 2) if cs else 0,
                          median_cer=round(float(np.median([c["cer"] for c in cs if c["cer"] is not None])), 3)
                          if any(c["cer"] is not None for c in cs) else None))
    write_json(OUT / "family.json", {"rows": rows, "grid": grid, "anchor": anc, "sel": sel, "loso": loso, "agree": agree,
                                     "texts": {c: texts[c] for c in allc},
                                     "cands": {f"{s}|{k}": v for (s, k), v in cands.items()},
                                     "delta": [[k, i, t, d] for (k, i, t), d in delta.items()]})
    print(json.dumps(sel), {d: np.mean([loso[k] for k in RECS if k.endswith(d)]) for d in ("D1", "R1")})


# ===================================================================== post-hoc dev diagnostics (ORACLE) ====
def _ref_act(key, hop=0.01):
    ref = list(load_reference(key))
    spk = sorted({u.speaker for u in ref})
    T = int(max(u.end for u in ref) / hop) + 2
    act = np.zeros((T, len(spk)), bool)
    for u in ref:
        act[int(u.start / hop):int(np.ceil(u.end / hop)), spk.index(u.speaker)] = True
    return act, spk


def oracle_ceiling_variant(key, src, **kw):
    """ORACLE diagnostic (post hoc, not part of the gate): ceiling with other region parameters / reference regions."""
    asg = oracle_assign(key)
    inv = {h: r for r, h in asg.items() if h is not None}
    cov = _anchor_cov(key)
    if src == "nemo":
        D = _dg().diar(NEMO, key)
        rg = regions_from(D.act, D.hop, D.t0, nemo_map(key), cov, **kw)
    else:
        act, spk = _ref_act(key)
        mp = {i: asg.get(r) for i, r in enumerate(spk) if asg.get(r) is not None}
        rg = regions_from(act, 0.01, 0.005, mp, cov, **kw)
    R = defaultdict(list)
    for u in load_reference(key):
        R[u.speaker].append(u)
    sess, dev = split_recording(key)
    hs = list(load(ANCHOR, key))
    per = defaultdict(list)
    for r in rg:
        for it in r["items"]:
            if it["masked"] and it["spk"] is not None and inv.get(it["spk"]):
                per[it["spk"]].append((r["a"], r["b"]))
    n_m, t_m = 0, 0.0
    for spk, ivs in per.items():      # union per anchor speaker: each reference character inserted at most once
        for a, b in union(ivs):
            t = ref_text_in(R[inv[spk]], a, b)
            n_m += 1
            t_m += b - a
            if t:
                hs.append(Hyp(sess, dev, spk, a, b, t, None, "x", None))
    hs.sort(key=lambda h: (h.start, h.end))
    return hs, len(rg), n_m, t_m


DIAG_VARIANTS = {
    "N-prereg (exact2, >=0.6 s, cover<0.3)": ("nemo", {}),
    "N-anylen (exact2, any length)": ("nemo", dict(min_run=0.0)),
    "N-ge2-anylen (>=2 active, any length)": ("nemo", dict(min_run=0.0, exact2=False)),
    "N-cover0.6 (exact2, >=0.6 s, cover<0.6)": ("nemo", dict(cover=0.6)),
    "N-ge2-anylen-cover0.6": ("nemo", dict(min_run=0.0, exact2=False, cover=0.6)),
    "REF-regions (exact2, >=0.6 s, cover<0.3)": ("ref", {}),
    "REF-regions-ge2-anylen (cover<0.3)": ("ref", dict(min_run=0.0, exact2=False)),
    "REF-regions-ge2-anylen-cover0.6": ("ref", dict(min_run=0.0, exact2=False, cover=0.6)),
}


def nemo_overlap_quality(key):
    from .local_ops import ivs_len
    D = _dg().diar(NEMO, key)
    act, spk = _ref_act(key)
    T = min(len(act), len(D.act))
    r2 = act[:T].sum(1) >= 2
    n2 = D.act[:T].sum(1) >= 2
    return dict(recording=key, ref_ovl_s=round(r2.sum() * 0.01, 1), nemo_ovl_s=round(n2.sum() * 0.01, 1),
                ovl_recall=round((r2 & n2).sum() / max(1, r2.sum()), 3),
                ovl_precision=round((r2 & n2).sum() / max(1, n2.sum()), 3))


def cmd_diag():
    jobs, meta = [], {}
    for name, (src, kw) in DIAG_VARIANTS.items():
        for k in RECS:
            hs, nr, nm, tm = oracle_ceiling_variant(k, src, **kw)
            jobs.append((name, k, hs))
            meta[(name, k)] = (nr, nm, tm)
    jobs += [("anchor", k, list(load(ANCHOR, k))) for k in RECS]
    sc = score_many(jobs)
    rows = []
    for name in DIAG_VARIANTS:
        r = dict(variant=name)
        for d in ("D1", "R1"):
            ks = [k for k in RECS if k.endswith(d)]
            r[f"{d}_ceiling"] = round(np.mean([100 * sc[(name, k)] for k in ks]), 2)
            r[f"{d}_gain"] = round(np.mean([100 * (sc[("anchor", k)] - sc[(name, k)]) for k in ks]), 2)
            r[f"{d}_masked_s"] = round(sum(meta[(name, k)][2] for k in ks), 1)
        rows.append(r)
    q = [nemo_overlap_quality(k) for k in RECS]
    write_json(OUT / "diag_ceilings.json", {"rows": rows, "overlap_quality": q,
                                            "per_rec": [[n, k, 100 * sc[(n, k)], *meta[(n, k)]] for n, k in meta]})
    print(json.dumps(rows, indent=1))
    print(json.dumps(q, indent=1))


def cmd_report():
    """results.csv: per-recording region stats + pre-registered ORACLE ceiling, and the post-hoc ceiling variants."""
    import csv
    st = json.loads((OUT / "regions_stats.json").read_text("utf-8"))
    dg = json.loads((OUT / "diag_ceilings.json").read_text("utf-8"))
    dl = json.loads((OUT / "diag_deletions.json").read_text("utf-8")) if (OUT / "diag_deletions.json").exists() else {}
    q = {r["recording"]: r for r in dg["overlap_quality"]}
    rows = []
    for r in st["rows"]:
        k = r["recording"]
        rows.append(dict(kind="prereg-ORACLE-ceiling", variant="N-prereg", **r, **{f"nemo_{a}": b for a, b in q[k].items()
                                                                                    if a != "recording"}, **dl.get(k, {})))
    for n, k, c, nr, nm, tm in dg["per_rec"]:
        rows.append(dict(kind="posthoc-ORACLE-ceiling-diag", variant=n, recording=k, ceiling_cpCER=round(c, 2),
                         n_regions=nr, n_masked=nm, masked_s=round(tm, 1)))
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("regions")
    e = sp.add_parser("extract")
    e.add_argument("--key", required=True)
    a = sp.add_parser("asr")
    a.add_argument("--src", nargs="+", default=SOURCES)
    a.add_argument("--model", nargs="+", default=MODELS)
    a.add_argument("--keys", nargs="+", default=RECS)
    sp.add_parser("family")
    sp.add_parser("diag")
    sp.add_parser("report")
    args = ap.parse_args(argv)
    if args.cmd == "regions":
        cmd_regions()
    elif args.cmd == "extract":
        cmd_extract(args.key)
    elif args.cmd == "asr":
        for m in args.model:
            for s in args.src:
                for k in args.keys:
                    run_asr(s, m, k)
    elif args.cmd == "family":
        cmd_family()
    elif args.cmd == "diag":
        cmd_diag()
    elif args.cmd == "report":
        cmd_report()


if __name__ == "__main__":
    main()
