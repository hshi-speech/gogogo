"""Phase 2 R17: (A) nested-greedy search over the fusion space (clean / dom80 / S classes, cached voters);
(B) multi-front-end fusion extended to the dom80 class (new WeSep-TSE / MossFormer2 crops + FireRed / Qwen3 ASR).
Pre-registration: PREREG.md (R17 section) and results/phase2/r17/PREREG.md (written before any number).

Library reuse (nothing modified): ovl_retx (load / extract_info / asr_texts / _crop_bounds / _tse_long / CROP / SR /
ANCHOR), ovl_tse (enrol_segments / _read16 / _gpu_wait), asr_ens (load / toks / align / vote / b_targets / nemo_of /
candidates / WORKER_BATCH / ANCHOR), asr_ens2 (ovl_targets / cand / cdir / sig), fe_fusion (voter_texts / css_texts /
top_edits / apply / prec_table), r14 (vv_info), pipeline_fusion (pipe_cand / classes / oracle_own / build_hyps /
score_many), clean_seg_asr (MODELS / WORKERS / loso_shared), p2score.  References only in `dev_*` functions, in the
fold-internal objective of the R17-A search (training sessions only) and in the scorer.

    .venv/bin/python -m mtasr.ensemble.r17 b-gpu              # R17-B extraction + ASR, one recording per process
    .venv/bin/python -m mtasr.ensemble.r17 verify             # fast scorer vs p2score on >= 3 systems
    .venv/bin/python -m mtasr.ensemble.r17 a                  # R17-A nested-greedy search
    .venv/bin/python -m mtasr.ensemble.r17 b                  # R17-B dev tables + family + LOSO
    .venv/bin/python -m mtasr.ensemble.r17 report
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..data import PROJECT_ROOT, WAV16_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, read_jsonl, write_jsonl, split_recording, recordings
from . import asr_ens as E
from . import asr_ens2 as E2
from . import clean_seg_asr as CS
from . import ovl_retx as RX

OUT = RESULTS_ROOT / "phase2" / "r17"
LOG = PROJECT_ROOT / "logs" / "phase2"
RECS = recordings()
ADOPTED = "moss-r14a__V7-F2-w3"
ADOPTED_LOSO = {"D1": 31.29, "R1": 31.54}
ADOPTED_REC = {"20260909-1_D1": 28.31, "20260909-6_D1": 46.78, "20260915-6_D1": 18.71,
               "20260909-1_R1": 27.23, "20260909-6_R1": 52.29, "20260915-6_R1": 14.95}
toks = E.toks


def log_gpu(rec):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ============================================================================ R17-B GPU ====
B_AUDIO = OUT / "audio_dom80"
B_ASR = OUT / "asr_dom80"
B_EXTRACT = OUT / "extract_dom80"
B_MODELS = ["fireredasr2", "qwen3asr"]
B_VERSIONS = ["raw", "tse", "sep"]


@functools.lru_cache(maxsize=None)
def dom80_ids(key):
    return tuple(E2.ovl_targets(key, 0.8))


def b_extract(key):
    """WeSep TSE (own-speaker enrolment) + MossFormer2 (stream by ERes2Net-aug cosine to the enrolment) on the dom80
    crops (+-0.3 s), exactly as ovl_retx.cmd_extract does for S (same enrolment, windows, stream choice, gain)."""
    import soundfile as sf
    import torch
    from . import ovl_tse as OT
    SR = RX.SR
    waited = OT._gpu_wait(10.0)
    t_start = time.time()
    x = OT._read16(key)
    hs = RX.load(RX.ANCHOR, key)
    D = list(dom80_ids(key))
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
    ids = [i for i in D if hs[i].speaker in enr]
    crops = {}
    for i in ids:
        a, b = RX._crop_bounds(hs[i], len(x))
        crops[i] = x[a:b].copy()
    outs = {"tse": {}, "sep": {}}
    from ..tse.wesep import WeSepTSE
    tse = WeSepTSE(device="cuda", max_enroll_s=OT.ENR_MAX)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    for i in ids:
        outs["tse"][i] = RX._tse_long(tse, crops[i], enr[hs[i].speaker]).astype(np.float32)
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
        d = B_AUDIO / v / key
        d.mkdir(parents=True, exist_ok=True)
        for i, y in outs[v].items():
            sf.write(str(d / f"{i}.wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
    diag = []
    for v in ("raw", "tse", "sep"):
        src = crops if v == "raw" else outs[v]
        es = EMB([src[i] for i in ids]) if ids else np.zeros((0, 192))
        for i, e in zip(ids, es):
            diag.append(dict(recording=key, i=i, version=v, dur=hs[i].dur, own=hs[i].speaker,
                             cos_own=float(e @ enr_E[hs[i].speaker])))
    meta = dict(recording=key, n_dom80=len(D), n_extracted=len(ids), gpu_wait_s=round(waited, 1),
                wall_s=round(time.time() - t_start, 1), tse_s=round(t_tse, 1), sep_s=round(t_sep, 1),
                peak_gb_tse=round(peak_tse, 2), peak_gb_sep=round(peak_sep, 2),
                audio_s=round(sum(len(c) for c in crops.values()) / SR, 1),
                no_enrol_speakers=sorted({hs[i].speaker for i in D} - set(enr)))
    B_EXTRACT.mkdir(parents=True, exist_ok=True)
    write_json(B_EXTRACT / f"{key}.json", {"meta": meta, "ids": ids, "diag": diag, "sep_select": sel})
    log_gpu({"step": "extract_dom80", **meta})
    print(json.dumps(meta, ensure_ascii=False), flush=True)


@functools.lru_cache(maxsize=None)
def b_extracted(key):
    return tuple(json.loads((B_EXTRACT / f"{key}.json").read_text("utf-8"))["ids"])


def b_items(key, v):
    import soundfile as sf
    hs = RX.load(RX.ANCHOR, key)
    if v == "raw":
        sess, dev = split_recording(key)
        wav = str(WAV16_ROOT / sess / f"{dev}.wav")
        return [{"id": str(i), "wav": wav, "start": max(0.0, hs[i].start - RX.CROP), "end": hs[i].end + RX.CROP}
                for i in dom80_ids(key)]
    out = []
    for i in b_extracted(key):
        p = B_AUDIO / v / key / f"{i}.wav"
        out.append({"id": str(i), "wav": str(p), "start": 0.0, "end": sf.info(str(p)).frames / RX.SR})
    return out


def b_cache(v, model, key):
    return B_ASR / v / model / f"{key}.json"


def b_run_asr(v, model, key):
    from . import ovl_tse as OT
    p = b_cache(v, model, key)
    items = b_items(key, v)
    sig = [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in items]
    if p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sig:
        print(f"[r17] {v} {model} {key}: cached", flush=True)
        return
    cfg = CS.MODELS[model]
    tmp = B_ASR / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{v}-{model}-{key}-in.json", tmp / f"{v}-{model}-{key}-out.json"
    inp.write_text(json.dumps({"pad": 0.0, "items": items}), "utf-8")
    waited = OT._gpu_wait(10.0)
    mb, ma = E.WORKER_BATCH[model]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma)]
    print("[r17] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json(p, {"sig": sig, "items": {it["id"]: it["text"] or "" for it in res["items"]}, "meta": meta})
    log_gpu({"step": "asr_dom80", "version": v, "model": model, "key": key, "n": len(items), **meta})


@functools.lru_cache(maxsize=None)
def b_texts(v, model, key):
    return {int(i): t for i, t in json.loads(b_cache(v, model, key).read_text("utf-8"))["items"].items()}


def cmd_b_gpu():
    py = str(PROJECT_ROOT / ".venv" / "bin" / "python")
    for k in RECS:
        if not (B_EXTRACT / f"{k}.json").exists():
            subprocess.run([py, "-m", "mtasr.ensemble.r17", "b-extract", "--key", k], check=True, cwd=str(PROJECT_ROOT))
    for model in B_MODELS:
        for v in B_VERSIONS:
            for k in RECS:
                b_run_asr(v, model, k)


# ============================================================================ R17-A: voters ====
CLASSES = ["C", "D", "S"]
S_POOL = ["FR_raw", "FR_tse", "FR_sep", "QW_raw", "QW_tse", "QW_sep", "VV", "FL_raw", "FL_tse", "FL_sep",
          "MO_tse", "MO_sep", "P2", "CSS_FR", "CSS_QW", "P1_FR", "P1_QW"]
C_POOL = ["FR", "QW", "FL", "SA", "VV", "P1_FR", "P1_QW", "P2"]
D_POOL = ["FR", "QW", "FL", "VV", "P1_FR", "P1_QW", "P2"]
POOL = {"C": C_POOL, "D": D_POOL, "S": S_POOL}
CTL_POOL = {"C": ["FR", "QW"], "D": ["FR", "QW"], "S": ["FR_raw", "FR_tse", "FR_sep", "QW_raw", "QW_tse", "QW_sep", "VV"]}
W_GRID = (0.0, 1.0, 2.0)
A_GRID = (1.5, 2.0, 3.0, 4.0)
OPS = ("full", "sub")                      # full = substitutions + agreed insertions / deletions; sub = substitutions only
MIN_GAIN = 0.02
MAX_MOVES = 40
EXCLUDED = {}                              # voter -> reason (filled by availability())
ASR_OF = {"FR": "fireredasr2", "QW": "qwen3asr", "FL": "fireredasr2llm", "MO": "moss"}


def adopted_cfg(pool):
    """Adopted configuration: C / D rover3w1.5 (FR, QW), S V7-F2-w3 (6 front-end voters + VV, MOSS 3); full ops."""
    on = {"C": {"FR", "QW"}, "D": {"FR", "QW"}, "S": set(CTL_POOL["S"])}
    wa = {"C": 1.5, "D": 1.5, "S": 3.0}
    return {c: (tuple(1.0 if v in on[c] else 0.0 for v in pool[c]), wa[c], "full") for c in CLASSES}


@functools.lru_cache(maxsize=None)
def classes(key):
    from . import pipeline_fusion as PF
    return PF.classes(key)


@functools.lru_cache(maxsize=None)
def _cd_old(key):
    from . import pipeline_fusion as PF
    return PF.old_texts_cd(key)


def voter_chars(key, cls, v):
    """{i: chars (list) or None = abstain} for every segment of the class."""
    from . import fe_fusion as FF
    from . import pipeline_fusion as PF
    from . import r14
    ids = classes(key)[cls]
    if cls in ("C", "D"):
        sset = "clean" if cls == "C" else "ovl80"
        if v in ("FR", "QW"):                                   # adopted rule: missing = empty text
            t = _cd_old(key)[v]
            return {i: toks(t.get(i, "")) for i in ids}
        if v == "FL":
            t = E2.cand("fireredasr2llm", key, sset)
            return {i: (toks(t[i]) if i in t else None) for i in ids}
        if v == "SA":
            assert cls == "C"
            t = E2.cand("stepaudio2", key, "clean")
            return {i: (toks(t[i]) if i in t else None) for i in ids}
        p = {"VV": "P3", "P1_FR": "P1-FR", "P1_QW": "P1-QW", "P2": "P2"}[v]
        c = PF.pipe_cand(p, key)[0]
        return {i: (list(c[i]) if c[i] is not None else None) for i in ids}
    if v == "VV":
        vv = r14.vv_info(key)[0]
        return {i: (list(vv[i]) if vv[i] is not None else None) for i in ids}
    if v in ("P2", "P1_FR", "P1_QW"):
        c = PF.pipe_cand({"P2": "P2", "P1_FR": "P1-FR", "P1_QW": "P1-QW"}[v], key)[0]
        return {i: (list(c[i]) if c[i] is not None else None) for i in ids}
    if v.startswith("CSS_"):
        t = FF.css_texts(ASR_OF[v[4:]], key)
        return {i: (toks(t[i]) if i in t else None) for i in ids}
    a, fe = v.split("_")
    t = RX.asr_texts(fe, ASR_OF[a], key)
    return {i: (toks(t[i]) if i in t else None) for i in ids}


def availability():
    """Reference-free coverage per (class, voter): share of the class's segments on which the voter does not abstain;
    a voter whose cache is missing / incomplete for any recording is excluded (reason recorded)."""
    rows = []
    for cls in CLASSES:
        for v in POOL[cls]:
            n = cov = 0
            err = None
            for k in RECS:
                try:
                    vc = voter_chars(k, cls, v)
                except Exception as e:                           # noqa: BLE001 - cache missing / signature mismatch
                    err = f"{k}: {type(e).__name__} {str(e)[:80]}"
                    break
                n += len(vc)
                cov += sum(x is not None for x in vc.values())
            if err:
                EXCLUDED[(cls, v)] = err
            rows.append(dict(cls=cls, voter=v, n_segs=n, covered=cov, coverage=round(cov / max(1, n), 3),
                             excluded=err or ""))
    return rows


# ============================================================================ R17-A: precompute ====
PRE = {}          # key -> cls -> list of (i, base, {voter: (fill, ins)})


def precompute(keys=RECS):
    for k in keys:
        if k in PRE:
            continue
        anc = E.load(E.ANCHOR, k)
        PRE[k] = {}
        for cls in CLASSES:
            vcs = {v: voter_chars(k, cls, v) for v in POOL[cls] if (cls, v) not in EXCLUDED}
            segs = []
            for i in classes(k)[cls]:
                base = toks(anc[i].text)
                al = {v: E.align(base, vc[i]) for v, vc in vcs.items() if vc[i] is not None}
                segs.append((i, base, al))
            PRE[k][cls] = segs


_TXT = {}


def class_texts(k, cls, ccfg, pool):
    """{i: fused string} for one class under one class config (weights aligned with `pool`, anchor w, ops)."""
    key = (k, cls, ccfg, tuple(pool))
    r = _TXT.get(key)
    if r is not None:
        return r
    ws, wa, ops = ccfg
    wd = {v: w for v, w in zip(pool, ws) if w > 0}
    out = {}
    for i, base, al in PRE[k][cls]:
        vs = [(al[v][0], al[v][1], wd[v]) for v in wd if v in al]
        out[i] = E.vote(base, vs, wa, 1, ops == "sub") if vs else "".join(base)
    if len(_TXT) > 20000:
        _TXT.clear()
    _TXT[key] = out
    return out


def seg_texts(k, cfg, pools):
    anc = E.load(E.ANCHOR, k)
    t = ["".join(toks(h.text)) for h in anc]
    for cls in CLASSES:
        for i, s in class_texts(k, cls, cfg[cls], pools[cls]).items():
            t[i] = s
    return t


# ============================================================================ fast scorer ====
@functools.lru_cache(maxsize=None)
def _ref(k):
    from .. import evaluate as EV
    from .schema import load_reference
    ref = [h.to_utterance() for h in load_reference(k)]
    R = EV._per_speaker([(u.start, u.speaker, u.text) for u in ref])
    rs = []
    for s in sorted(R):
        w = R[s].split()
        assert all(len(c) == 1 for c in w)
        rs.append("".join(w))
    return tuple(rs)


@functools.lru_cache(maxsize=None)
def _layout(k):
    """Per hyp speaker (sorted), segment indices in meeteval order (stable sort by start)."""
    anc = E.load(E.ANCHOR, k)
    d = {}
    for i in sorted(range(len(anc)), key=lambda j: anc[j].start):
        d.setdefault(anc[i].speaker, []).append(i)
    return tuple(tuple(d[s]) for s in sorted(d))


def fast_errors(k, texts):
    """Exact cpCER errors (Hungarian on Levenshtein with unassigned options, as fusion.cpcer_hungarian)."""
    from rapidfuzz.distance import Levenshtein
    from scipy.optimize import linear_sum_assignment
    rs = _ref(k)
    hs = ["".join(texts[i] for i in idx) for idx in _layout(k)]
    nr, nh = len(rs), len(hs)
    C = np.zeros((nr + nh, nr + nh))
    for a in range(nr):
        for b in range(nh):
            C[a, b] = Levenshtein.distance(rs[a], hs[b])
        C[a, nh:] = len(rs[a])
    for b in range(nh):
        C[nr:, b] = len(hs[b])
    r, c = linear_sum_assignment(C)
    return int(C[r, c].sum()), sum(len(x) for x in rs)


def fast_cp(k, texts):
    e, n = fast_errors(k, texts)
    return 100.0 * e / n


def hyps_from_texts(k, texts, name, **prov):
    """Anchor (round-4) hyps with texts replaced where the normalised text differs (labels / times unchanged)."""
    out = []
    for h, t in zip(E.load(E.ANCHOR, k), texts):
        if t != "".join(toks(h.text)):
            out.append(h.replace(text=t, system=name, provenance={**(h.provenance or {}), **prov,
                                                                   "r17_orig_text": h.text}))
        else:
            out.append(h.replace(system=name))
    return out


# ============================================================================ R17-A: search ====
def _eval_cfg(args):
    cfg, pools, keys = args
    return {k: fast_cp(k, seg_texts(k, cfg, pools)) for k in keys}


def objective(sc, keys):
    d1 = float(np.mean([sc[k] for k in keys if k.endswith("D1")]))
    r1 = float(np.mean([sc[k] for k in keys if k.endswith("R1")]))
    return (d1 + r1) / 2, d1, r1


def moves(cfg, pools):
    """All single moves, deterministic order: per class C, D, S: voter weights (pool order, grid order), anchor
    weight (grid order), op set."""
    out = []
    for cls in CLASSES:
        ws, wa, ops = cfg[cls]
        for j, v in enumerate(pools[cls]):
            if (cls, v) in EXCLUDED:
                continue
            for w in W_GRID:
                if w != ws[j]:
                    nw = list(ws)
                    nw[j] = w
                    out.append((f"{cls}:{v}={w:g}", {**cfg, cls: (tuple(nw), wa, ops)}))
        for a in A_GRID:
            if a != wa:
                out.append((f"{cls}:anchor={a:g}", {**cfg, cls: (ws, a, ops)}))
        o = "sub" if ops == "full" else "full"
        out.append((f"{cls}:ops={o}", {**cfg, cls: (ws, wa, o)}))
    return out


def greedy(keys, pools, pool_exec, tag):
    """Steepest-descent greedy search from the adopted configuration on `keys` (training recordings)."""
    cfg = adopted_cfg(pools)
    sc = _eval_cfg((cfg, pools, keys))
    J, d1, r1 = objective(sc, keys)
    traj = [dict(step=0, move="start (adopted)", J=J, D1=d1, R1=r1, dJ=0.0, n_cand=0, n_ok=0)]
    print(f"[r17a {tag}] start J={J:.3f} D1={d1:.3f} R1={r1:.3f}", flush=True)
    for step in range(1, MAX_MOVES + 1):
        mv = moves(cfg, pools)
        res = list(pool_exec.map(_eval_cfg, [(c, pools, keys) for _, c in mv], chunksize=1))
        best = None
        n_ok = 0
        for (name, c), s in zip(mv, res):
            j, a, b = objective(s, keys)
            if j <= J - MIN_GAIN + 1e-9 and a <= d1 + 1e-9 and b <= r1 + 1e-9:
                n_ok += 1
                if best is None or j < best[0] - 1e-12:
                    best = (j, a, b, name, c)
        if best is None:
            print(f"[r17a {tag}] step {step}: no acceptable move among {len(mv)}; stop", flush=True)
            break
        j, a, b, name, c = best
        traj.append(dict(step=step, move=name, J=j, D1=a, R1=b, dJ=j - J, n_cand=len(mv), n_ok=n_ok))
        print(f"[r17a {tag}] step {step}: {name} J {J:.3f} -> {j:.3f} (D1 {a:.3f}, R1 {b:.3f}; {n_ok} ok)", flush=True)
        cfg, J, d1, r1 = c, j, a, b
    return cfg, traj


def cfg_str(cfg, pools):
    out = {}
    for cls in CLASSES:
        ws, wa, ops = cfg[cls]
        out[cls] = dict(anchor=wa, ops=ops, voters={v: w for v, w in zip(pools[cls], ws) if w > 0})
    return out


def cfg_from_json(d, pools):
    return {c: (tuple(float(d[c]["voters"].get(v, 0.0)) for v in pools[c]), float(d[c]["anchor"]), d[c]["ops"])
            for c in CLASSES}


# ============================================================================ fast-scorer verification ====
VERIFY_SYSTEMS = [ADOPTED, "moss-fefuse__v6-F2-w3", "moss-asrens2__ovldom__B-dom80",
                  "moss-diarg__nemotron3__beam2__M3-diar+c0.05", "moss-pf2__S-V7+P1-w3", "moss-r16a__N-k4"]


def cmd_verify():
    """Fast scorer vs p2score (meeteval cpWER) on >= 3 systems that share the anchor's segmentation."""
    from . import p2score as P
    rows = []
    for s in VERIFY_SYSTEMS:
        for k in RECS:
            p = HYPS_ROOT / s / f"{k}.jsonl"
            if not p.exists():
                continue
            hs = read_jsonl(p)
            anc = E.load(E.ANCHOR, k)
            if len(hs) != len(anc) or any(a.speaker != b.speaker or abs(a.start - b.start) > 1e-6
                                          for a, b in zip(hs, anc)):
                continue
            f = fast_cp(k, ["".join(toks(h.text)) for h in hs])
            m = 100 * P.score(s, k, hs)["cpCER"]
            rows.append(dict(system=s, recording=k, fast=round(f, 6), p2score=round(m, 6), diff=f - m))
    write_json(OUT / "verify_fast_scorer.json", rows)
    n_sys = len({r["system"] for r in rows})
    md = max(abs(r["diff"]) for r in rows)
    print(md_table(__import__("pandas").DataFrame(rows)))
    print(f"systems {n_sys}, rows {len(rows)}, max |diff| {md:.2e}")
    assert n_sys >= 3 and md < 1e-6


# ============================================================================ R17-A: driver ====
A_PREFIX = "moss-r17a"
RUNS = {"full": POOL, "ctl": CTL_POOL}


def sess_keys(sessions):
    return [k for k in RECS if split_recording(k)[0] in sessions]


def cmd_a():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import pandas as pd
    od = OUT / "a"
    od.mkdir(parents=True, exist_ok=True)
    av = availability()
    pd.DataFrame(av).to_csv(od / "coverage.csv", index=False)
    precompute()
    res = {"excluded": {f"{c}:{v}": r for (c, v), r in EXCLUDED.items()}, "runs": {}}
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(24, mp_context=ctx) as ex:
        for run, pools in RUNS.items():
            R = {"folds": {}, "pools": pools}
            for s in SESSIONS:
                tr = [x for x in SESSIONS if x != s]
                cfg, traj = greedy(sess_keys(tr), pools, ex, f"{run} fold-{s}")
                R["folds"][s] = {"cfg": cfg_str(cfg, pools), "traj": traj}
            cfg, traj = greedy(RECS, pools, ex, f"{run} insample")
            R["insample"] = {"cfg": cfg_str(cfg, pools), "traj": traj}
            res["runs"][run] = R
            write_json(od / "search.json", res)
    # hyps: nested composite, in-sample, per-fold configs on all recordings (information)
    for run, pools in RUNS.items():
        R = res["runs"][run]
        tag = "" if run == "full" else "ctl-"
        name = f"{A_PREFIX}__{tag}nested"
        for k in RECS:
            cfg = cfg_from_json(R["folds"][split_recording(k)[0]]["cfg"], pools)
            write_jsonl(hyps_from_texts(k, seg_texts(k, cfg, pools), name, r17a=f"{tag}fold-{split_recording(k)[0]}"),
                        HYPS_ROOT / name / f"{k}.jsonl")
        name = f"{A_PREFIX}__{tag}insample"
        cfg = cfg_from_json(R["insample"]["cfg"], pools)
        for k in RECS:
            write_jsonl(hyps_from_texts(k, seg_texts(k, cfg, pools), name, r17a=f"{tag}insample"),
                        HYPS_ROOT / name / f"{k}.jsonl")
        for s in SESSIONS:
            name = f"{A_PREFIX}__{tag}fold-{s}"
            cfg = cfg_from_json(R["folds"][s]["cfg"], pools)
            for k in RECS:
                write_jsonl(hyps_from_texts(k, seg_texts(k, cfg, pools), name, r17a=f"{tag}fold-{s}"),
                            HYPS_ROOT / name / f"{k}.jsonl")
    # local-optimum check of the adopted configuration on all 6 recordings: every single move, in-sample J
    with ProcessPoolExecutor(24, mp_context=ctx) as ex:
        for run, pools in RUNS.items():
            cfg = adopted_cfg(pools)
            base = objective(_eval_cfg((cfg, pools, RECS)), RECS)
            mv = moves(cfg, pools)
            sc = list(ex.map(_eval_cfg, [(c, pools, RECS) for _, c in mv], chunksize=1))
            rows = []
            for (n, _), s in zip(mv, sc):
                j, a, b = objective(s, RECS)
                rows.append(dict(move=n, J=j, D1=a, R1=b, dJ=j - base[0], dD1=a - base[1], dR1=b - base[2],
                                 **{f"d_{k}": s[k] - ADOPTED_REC[k] for k in RECS}))
            res["runs"][run]["first_moves_all6"] = rows
    write_json(od / "search.json", res)
    print("R17-A done", flush=True)


# ============================================================================ R17-B: fusion on dom80 ====
B_PREFIX = "moss-r17b"
B6 = [f"{a}_{v}" for a in ("FR", "QW") for v in B_VERSIONS]
B_CONFIGS = {"D6-w2": (False, 2.0), "D6-w3": (False, 3.0), "D7-w2": (True, 2.0), "D7-w3": (True, 3.0)}


def b_voters(k, i):
    """[(name, chars)] of the non-abstaining dom80 voters: FR / QW x raw / tse / sep crops (+-0.3 s), then VV."""
    from . import pipeline_fusion as PF
    out = []
    for n in B6:
        a, v = n.split("_")
        t = b_texts(v, ASR_OF[a], k)
        if i in t:
            out.append((n, toks(t[i])))
    vv = PF.pipe_cand("P3", k)[0][i]
    if vv is not None:
        out.append(("VV", list(vv)))
    return out


def b_seg(k, i):
    base = toks(E.load(E.ANCHOR, k)[i].text)
    vs = b_voters(k, i)
    al = [(n, *E.align(base, c)) for n, c in vs]
    out = {}
    for c, (with_vv, wa) in B_CONFIGS.items():
        out[c] = E.vote(base, [(f, ins, 1.0) for n, f, ins in al if with_vv or n != "VV"], wa, 1, False)
    return base, vs, al, out


def dev_b():
    """ORACLE/dev on D: per-voter segment CER; precision by support and per config (plain Levenshtein, [start, end])."""
    from rapidfuzz.distance import Levenshtein
    from . import fe_fusion as FF
    from . import pipeline_fusion as PF
    cer, prec = [], []
    ad_cfg = adopted_cfg(POOL)
    for k in RECS:
        tg = PF.oracle_own(k, 0.0)
        old = _cd_old(k)
        adD = class_texts(k, "D", ad_cfg["D"], tuple(POOL["D"]))
        for i in classes(k)["D"]:
            r = tg[i]
            base, vs, al, outs = b_seg(k, i)
            hyp = {"MOSS": base, "FR_pad0.2 (adopted)": toks(old["FR"].get(i, "")),
                   "QW_pad0.2 (adopted)": toks(old["QW"].get(i, "")), "adopted D text": list(adD[i]),
                   **dict(vs), **{f"cfg:{c}": list(t) for c, t in outs.items()}}
            row = dict(recording=k, i=i, n_ref=len(r), vv=any(n == "VV" for n, _ in vs))
            for n, h in hyp.items():
                row[n] = Levenshtein.distance(h, r)
            cer.append(row)
            e0 = Levenshtein.distance(base, r)

            def rec(var, new):
                new = list(new)
                if new == base:
                    return
                prec.append(dict(recording=k, i=i, var=var, changed=Levenshtein.distance(base, new),
                                 net=Levenshtein.distance(new, r) - e0))
            ed = FF.top_edits(base, al)
            for kk in range(1, 8):
                eq = [e for e in ed if len(e[3]) == kk]
                ge = [e for e in ed if len(e[3]) >= kk]
                if eq:
                    rec(f"sup=={kk}", FF.apply(base, eq))
                    for typ in ("sub", "del", "ins"):
                        et = [e for e in eq if e[0] == typ]
                        if et:
                            rec(f"sup=={kk}|{typ}", FF.apply(base, et))
                if ge:
                    rec(f"sup>={kk}", FF.apply(base, ge))
            cells = {}
            for e in ed:
                cells.setdefault((sum(1 for n in e[3] if n != "VV"), "VV" in e[3]), []).append(e)
            for (k6, v), es in cells.items():
                rec(f"k6={k6}|vv={int(v)}", FF.apply(base, es))
            rec("adopted D (rover3w1.5)", adD[i])
            for c, t in outs.items():
                rec(f"cfg:{c}", t)
    return cer, prec


def cmd_b():
    import pandas as pd
    od = OUT / "b"
    od.mkdir(parents=True, exist_ok=True)
    precompute()
    cer, prec = dev_b()
    pd.DataFrame(cer).to_csv(od / "dev_cer.csv", index=False)
    df = pd.DataFrame(prec)
    df.to_csv(od / "dev_segments.csv", index=False)
    from . import fe_fusion as FF
    FF.prec_table(df).to_csv(od / "prec.csv", index=False)
    ad_cfg = adopted_cfg(POOL)
    var = {}
    for c in B_CONFIGS:
        var[c] = {}
        for k in RECS:
            t = seg_texts(k, ad_cfg, POOL)
            for i in classes(k)["D"]:
                t[i] = b_seg(k, i)[3][c]
            var[c][k] = t
            write_jsonl(hyps_from_texts(k, t, f"{B_PREFIX}__{c}", r17b=c), HYPS_ROOT / f"{B_PREFIX}__{c}" / f"{k}.jsonl")
    grid = {c: {k: fast_cp(k, var[c][k]) for k in RECS} for c in B_CONFIGS}
    sel = CS.loso_shared(grid)
    name = f"{B_PREFIX}__loso"
    for k in RECS:
        c = sel[split_recording(k)[0]]
        write_jsonl(hyps_from_texts(k, var[c][k], name, r17b=f"loso:{c}"), HYPS_ROOT / name / f"{k}.jsonl")
    write_json(od / "family.json", {"grid_fast": grid, "loso_sel": sel})
    print(json.dumps({"loso_sel": sel}), flush=True)


# ============================================================================ report ====
MET = ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate")


def sys_scores(name):
    from . import p2score as P
    out = {}
    for k in RECS:
        m = P.score(name, k, read_jsonl(HYPS_ROOT / name / f"{k}.jsonl"))
        out[k] = {x: 100 * m[x] for x in MET}
    return out


def dev_mean(sc, d, x="cpCER"):
    return float(np.mean([sc[k][x] for k in RECS if k.endswith(d)]))


def sys_row(label, name, sc, ad):
    d = dict(system=label, hyps=name)
    for dv in ("D1", "R1"):
        d[dv] = round(dev_mean(sc, dv), 2)
    for k in RECS:
        d[k.replace("2026", "")] = f"{sc[k]['cpCER']:.2f} ({sc[k]['cpCER'] - ad[k]['cpCER']:+.2f})"
    d["worst Δ"] = round(max(sc[k]["cpCER"] - ad[k]["cpCER"] for k in RECS), 2)
    for dv in ("D1", "R1"):
        d[f"S/I/D {dv}"] = "/".join(f"{dev_mean(sc, dv, x):.2f}" for x in MET[1:])
    return d


def verdict(sc, ad):
    m = {d: dev_mean(sc, d) for d in ("D1", "R1")}
    worst = max(sc[k]["cpCER"] - ad[k]["cpCER"] for k in RECS)
    ok = m["D1"] <= ADOPTED_LOSO["D1"] + 1e-9 and m["R1"] <= ADOPTED_LOSO["R1"] + 1e-9 and worst <= 0.3 + 1e-9
    return ok, m, worst


def cfg_table(R, pools):
    cols = [("fold " + s.replace("2026", "") + " held out", R["folds"][s]["cfg"]) for s in SESSIONS]
    cols.append(("in-sample (all 3)", R["insample"]["cfg"]))
    ad = cfg_str(adopted_cfg(pools), pools)
    t = []
    for cls in CLASSES:
        for item in ["anchor", "ops", *pools[cls]]:
            def val(c):
                if item in ("anchor", "ops"):
                    return c[cls][item]
                return c[cls]["voters"].get(item, 0.0)
            row = {"class": cls, "item": item, "adopted": val(ad)}
            for lab, c in cols:
                row[lab] = val(c)
            if any(row[lab] != row["adopted"] for lab, _ in cols):
                row["item"] = f"**{item}**"
            t.append(row)
    return t


def _fmt3(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda x: f"{x:.3f}")
    return df


def cmd_report():
    import pandas as pd
    L = ["# R17 — nested-greedy fusion search (A) and multi-front-end fusion on dom80 (B)", ""]
    interp = OUT / "interpretation.md"
    if interp.exists():
        L += [interp.read_text("utf-8"), ""]
    csv = []
    ad = sys_scores(ADOPTED)
    for k in RECS:
        csv.append(dict(part="ref", system=ADOPTED, kind="adopted", recording=k, **ad[k]))
    # ---------------- R17-A
    sr = json.loads((OUT / "a" / "search.json").read_text("utf-8"))
    L += ["## R17-A — nested-greedy search over the fusion space", ""]
    vf = json.loads((OUT / "verify_fast_scorer.json").read_text("utf-8"))
    L += [f"Fast scorer (drives the search only): exact Hungarian cpCER; vs `p2score` on {len({r['system'] for r in vf})} "
          f"systems × 6 recordings, max |diff| {max(abs(r['diff']) for r in vf):.1e} pp "
          "(`verify_fast_scorer.json`). Adopted configuration rebuilt by `r17` = `moss-r14a__V7-F2-w3` on every "
          "segment (0 mismatches). All numbers below are `p2score` (meeteval) scores of the written hyps.", ""]
    cov = pd.read_csv(OUT / "a" / "coverage.csv")
    L += ["### Voter pools and coverage (reference-free)", "", md_table(cov), ""]
    systems = []
    for run in ("full", "ctl"):
        tag = "" if run == "full" else "ctl-"
        R = sr["runs"][run]
        pools = R["pools"]
        title = "full pool (17 / 8 / 7 voters on S / C / D)" if run == "full" else \
            "control: adopted 7 voters on S, FR + QW on C / D (weights, anchor, ops only)"
        L += [f"### Search — {title}", ""]
        for s in SESSIONS:
            tr = [x for x in SESSIONS if x != s]
            L += [f"Fold: held out **{s}**, trained on {' + '.join(tr)}", ""]
            L += [md_table(_fmt3(pd.DataFrame(R["folds"][s]["traj"]))), ""]
        L += ["In-sample search (all 6 recordings):", "", md_table(_fmt3(pd.DataFrame(R["insample"]["traj"]))), ""]
        L += ["Final configurations (weights; bold = differs from adopted somewhere):", "",
              md_table(pd.DataFrame(cfg_table(R, pools))), ""]
        rows = []
        for lab, name in [("nested LOSO (honest)", f"{A_PREFIX}__{tag}nested"), ("in-sample optimum",
                                                                                f"{A_PREFIX}__{tag}insample"),
                          *((f"fold-{s} config on all", f"{A_PREFIX}__{tag}fold-{s}") for s in SESSIONS)]:
            sc = sys_scores(name)
            rows.append(sys_row(lab, name, sc, ad))
            for k in RECS:
                csv.append(dict(part="A", run=run, system=name, kind=lab, recording=k, **sc[k]))
            systems.append(name)
        rows.insert(0, sys_row("adopted", ADOPTED, ad, ad))
        L += ["Scores (cpCER %, Δ vs adopted per recording; S/I/D = mean sub / ins / del rates):", "",
              md_table(pd.DataFrame(rows)), ""]
        nest = sys_scores(f"{A_PREFIX}__{tag}nested")
        ins = sys_scores(f"{A_PREFIX}__{tag}insample")
        ok, m, worst = verdict(nest, ad)
        bias = {d: dev_mean(nest, d) - dev_mean(ins, d) for d in ("D1", "R1")}
        L += [f"- **Nested LOSO {run}: D1 {m['D1']:.2f} / R1 {m['R1']:.2f}** vs rule 31.29 / 31.54; worst recording "
              f"{worst:+.2f} → **{'ADOPT-eligible' if ok else 'NOT ADOPTED'}**",
              f"- In-sample optimum: D1 {dev_mean(ins, 'D1'):.2f} / R1 {dev_mean(ins, 'R1'):.2f}; selection bias of "
              f"the search (nested − in-sample): D1 {bias['D1']:+.2f} / R1 {bias['R1']:+.2f} pp", ""]
        fm = pd.DataFrame(R["first_moves_all6"])
        nok = int(((fm.dJ <= -MIN_GAIN + 1e-9) & (fm.dD1 <= 1e-9) & (fm.dR1 <= 1e-9)).sum())
        L += [f"Local-optimum check of the adopted configuration on all 6 recordings: {nok} of {len(fm)} single moves "
              "are acceptable under the search rule. Ten best single moves (in-sample, Δ vs adopted):", "",
              md_table(_fmt3(fm.sort_values("dJ").head(10)[["move", "dJ", "dD1", "dR1"]])), ""]
    # ---------------- R17-B
    fam = OUT / "b" / "family.json"
    if fam.exists():
        L += b_section(csv, ad)
    gm = gpu_minutes()
    L += [f"GPU: {gm['n']} processes, {gm['minutes']:.1f} GPU-minutes (process wall), peak {gm['peak']:.1f} GB "
          "(`gpu_runs.jsonl`). R17-A is CPU only.", ""]
    L += ["## Pre-registration (verbatim, written before any number)", "",
          (OUT / "PREREG.md").read_text("utf-8").split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")
    pd.DataFrame(csv).to_csv(OUT / "results.csv", index=False)
    print("written", OUT / "results.md")


def gpu_minutes():
    p = OUT / "gpu_runs.jsonl"
    rs = [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()] if p.exists() else []
    mins = sum(r.get("process_wall_s", r.get("wall_s", 0.0)) for r in rs) / 60
    peak = max([r.get("peak_mem_gb", 0.0) or 0.0 for r in rs] + [r.get("peak_gb_sep", 0.0) for r in rs] +
               [r.get("peak_gb_tse", 0.0) for r in rs] + [0.0])
    return dict(n=len(rs), minutes=mins, peak=peak)


def b_section(csv, ad):
    import pandas as pd
    L = ["## R17-B — multi-front-end fusion extended to dom80", ""]
    ex = [json.loads((B_EXTRACT / f"{k}.json").read_text("utf-8"))["meta"] for k in RECS]
    L += ["Extraction (WeSep TSE + MossFormer2 on the dom80 crops):", "",
          md_table(pd.DataFrame(ex)[["recording", "n_dom80", "n_extracted", "wall_s", "tse_s", "sep_s", "peak_gb_tse",
                                     "peak_gb_sep", "audio_s"]]), ""]
    cer = pd.read_csv(OUT / "b" / "dev_cer.csv")
    names = [c for c in cer.columns if c not in ("recording", "i", "n_ref", "vv")]
    t = []
    for lab, g in [("all D", cer), ("VV-covered", cer[cer.vv]), *((k.replace("2026", ""), cer[cer.recording == k])
                                                                  for k in RECS)]:
        d = {"subset": lab, "n_seg": len(g), "ref chars": int(g.n_ref.sum())}
        for n in names:
            gg = g[g[n].notna()]
            d[n] = round(100 * gg[n].sum() / max(1, gg.n_ref.sum()), 1)
        t.append(d)
    L += ["### Dev (ORACLE): segment CER on dom80 vs the own-speaker reference in [start, end] (%; voters on the "
          "segments where they do not abstain; VV only where covered)", "", md_table(pd.DataFrame(t)), ""]
    pt = pd.read_csv(OUT / "b" / "prec.csv")
    pooled = pt[pt.group == "pooled"].set_index("var")
    t = []
    for kk in range(1, 8):
        d = {"support k (of ≤ 7)": kk}
        for op in ("==", ">="):
            v = f"sup{op}{kk}"
            if v in pooled.index:
                d[f"{op}k prec"] = round(float(pooled.loc[v, "prec"]), 3)
                d[f"{op}k changed"] = int(pooled.loc[v, "changed"])
                d[f"{op}k net"] = int(pooled.loc[v, "net"])
        for typ in ("sub", "del", "ins"):
            v = f"sup=={kk}|{typ}"
            if v in pooled.index:
                d[f"{typ} prec"] = round(float(pooled.loc[v, "prec"]), 3)
        t.append(d)
    L += ["### Dev (ORACLE): precision of the top non-MOSS option by voter support (plain Levenshtein on "
          "[start, end], F34; prec = (changed − net) / (2·changed), net < 0 = fewer errors)", "",
          md_table(pd.DataFrame(t)), ""]
    t = []
    for k6 in range(0, 7):
        d = {"k6 (crop voters)": k6}
        for v in (0, 1):
            var = f"k6={k6}|vv={v}"
            if var in pooled.index:
                d[f"VV {'agrees' if v else 'not in support'}"] = \
                    f"{float(pooled.loc[var, 'prec']):.3f} ({int(pooled.loc[var, 'changed'])})"
        t.append(d)
    L += ["Precision by crop-voter support × VibeVoice agreement (pooled; changed chars in brackets):", "",
          md_table(pd.DataFrame(t)), ""]
    t = []
    for var in ["adopted D (rover3w1.5)", *(f"cfg:{c}" for c in B_CONFIGS)]:
        d = {"config": var}
        for g in [*RECS, "pooled"]:
            r = pt[(pt.group == g) & (pt["var"] == var)]
            d[g.replace("2026", "")] = round(float(r.prec.iloc[0]), 3) if len(r) else None
        r = pt[(pt.group == "pooled") & (pt["var"] == var)]
        d["changed"] = int(r.changed.iloc[0]) if len(r) else 0
        d["net"] = int(r.net.iloc[0]) if len(r) else 0
        t.append(d)
    L += ["Per-config change precision vs MOSS on dom80 (plain Levenshtein; the adopted rover3 text for comparison):",
          "", md_table(pd.DataFrame(t)), ""]
    fam = json.loads((OUT / "b" / "family.json").read_text("utf-8"))
    rows = [sys_row("adopted", ADOPTED, ad, ad)]
    for c in B_CONFIGS:
        sc = sys_scores(f"{B_PREFIX}__{c}")
        rows.append(sys_row(f"in-sample {c}", f"{B_PREFIX}__{c}", sc, ad))
        for k in RECS:
            csv.append(dict(part="B", system=f"{B_PREFIX}__{c}", kind="in-sample", recording=k, **sc[k]))
    lo = sys_scores(f"{B_PREFIX}__loso")
    rows.append(sys_row("family LOSO", f"{B_PREFIX}__loso", lo, ad))
    for k in RECS:
        csv.append(dict(part="B", system=f"{B_PREFIX}__loso", kind="LOSO", recording=k,
                        cfg=fam["loso_sel"][split_recording(k)[0]], **lo[k]))
    ok, m, worst = verdict(lo, ad)
    L += ["### Systems (cpCER %, Δ vs adopted per recording)", "", md_table(pd.DataFrame(rows)), "",
          f"- **Family LOSO: D1 {m['D1']:.2f} / R1 {m['R1']:.2f}** vs rule 31.29 / 31.54; worst recording {worst:+.2f}; "
          f"fold picks {fam['loso_sel']} → **{'ADOPT-eligible' if ok else 'NOT ADOPTED'}**", ""]
    return L


# ============================================================================ main ====
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--key")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "b-extract":
        b_extract(a.key)
    elif a.cmd == "b-gpu":
        cmd_b_gpu()
    elif a.cmd == "a":
        cmd_a()
    elif a.cmd == "b":
        cmd_b()
    elif a.cmd == "report":
        cmd_report()
    elif a.cmd == "verify":
        cmd_verify()
    else:
        raise SystemExit(f"unknown cmd {a.cmd}")


if __name__ == "__main__":
    main()
