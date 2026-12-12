"""Phase 2 R20-A: additional independent extraction views on the overlapped set S for the adopted CN fusion.
Pre-registration: results/phase2/r20a/PREREG.md (family fixed before any fusion score).

Views (each in its own venv, worker `r20a_workers/extract_worker.py`): `spkbeam` (TD-SpeakerBeam, Libri2Mix 16 k),
`usef` (USEF-TSE TF-GridNet, WHAMR! 8 k), `sfwhamr` (SepFormer WHAMR! 16 k blind separation, stream chosen by
ERes2Net-aug cosine as ovl_retx does).  Crops = ovl_retx crops (same ids, bounds, enrolments).
ASR: the R18 n-best workers (FireRed beam 5 / 5-best, Qwen3 beam 5 / 5-best, R18 batching).
Fusion: r18 CN machinery (nbest_list / votes_of / vote_detail), CD class fixed at the adopted CN-n5.

Library reuse (nothing modified): ovl_retx (load / ANCHOR / CROP / SR / extract_info / other_speaker / oracle_targets /
apply_edits), ovl_tse (enrol_segments / ENR_MAX / _read16), r18 (nbest_list / votes_of / vote_detail / class_out /
cls_ids / nb / vv / NB_WORKER / W_ANCHOR / S_VOTERS / texts_for), r17 (hyps_from_texts), clean_seg_asr (MODELS /
WORKERS / wait_gpu / loso_shared), asr_ens (load / ANCHOR / toks / WORKER_BATCH), fe_fusion2 (err_sets),
pipeline_fusion (score_many / oracle_own), reattr2 (ERes2NetAugEmbedder).  References only in `dev_*` and the scorer.

    .venv/bin/python -m mtasr.ensemble.r20a prep
    .venv/bin/python -m mtasr.ensemble.r20a extract --view V [--keys ...] [--limit N]
    .venv/bin/python -m mtasr.ensemble.r20a post --view V [--keys ...]       # stream choice (sep) + leakage diag
    .venv/bin/python -m mtasr.ensemble.r20a asr --view V --model M [--keys ...]
    .venv/bin/python -m mtasr.ensemble.r20a run
    .venv/bin/python -m mtasr.ensemble.r20a report
"""
from __future__ import annotations

import argparse
import functools
import json
import shutil
import subprocess
import time
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT, WAV16_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, read_jsonl, write_jsonl, split_recording, recordings
from . import asr_ens as E
from . import clean_seg_asr as CS
from . import ovl_retx as RX
from . import ovl_tse as OT
from . import r18

OUT = RESULTS_ROOT / "phase2" / "r20a"
AUDIO = OUT / "audio"
ASR = OUT / "asr"
IO = OUT / "_io"
LOG = PROJECT_ROOT / "logs" / "phase2"
RECS = recordings()
SR = 16000
toks = E.toks
NEED_FREE_GB = 10.0
WORKER = PROJECT_ROOT / "mtasr" / "ensemble" / "r20a_workers" / "extract_worker.py"
VIEWS = {   # name -> (venv python, kind)
    "spkbeam": (PROJECT_ROOT / "envs/spkbeam/venv/bin/python", "tse"),
    "usef": (PROJECT_ROOT / "envs/usef_tse/venv/bin/python", "tse"),
    "sfwhamr": (PROJECT_ROOT / "envs/sepformer_whamr/venv/bin/python", "sep"),
}
DECODES = {"fireredasr2": "5:5", "qwen3asr": "b5n5"}
SHORT = {"fireredasr2": "FR", "qwen3asr": "QW"}


def log_gpu(rec):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ============================================================================ step 1: extraction ====
def enrol_audio(key, x=None):
    """Enrolment waveforms exactly as ovl_retx.cmd_extract (concat of OT.enrol_segments, <= ENR_MAX, >= 1 s)."""
    x = OT._read16(key) if x is None else x
    segs = OT.enrol_segments(key)
    enr = {s: np.concatenate([x[int(a * SR):int(b * SR)] for a, b in v])[:int(OT.ENR_MAX * SR)] for s, v in segs.items()}
    return {s: w for s, w in enr.items() if len(w) >= SR}, segs


def cmd_prep():
    IO.mkdir(parents=True, exist_ok=True)
    for k in RECS:
        x = OT._read16(k)
        hs = RX.load(RX.ANCHOR, k)
        ids, _, meta = RX.extract_info(k)
        enr, segs = enrol_audio(k, x)
        assert {s: round(len(w) / SR, 1) for s, w in enr.items()} == meta["enrol_s"], (k, meta["enrol_s"])
        items = []
        for i in ids:
            a, b = RX._crop_bounds(hs[i], len(x))
            assert hs[i].speaker in enr
            items.append({"id": str(i), "a": a, "b": b, "spk": hs[i].speaker})
        sess, dev = split_recording(k)
        spec = {"wav": str(WAV16_ROOT / sess / f"{dev}.wav"), "items": items, "enr_max_s": OT.ENR_MAX,
                "enrol": {s: [[int(a * SR), int(b * SR)] for a, b in v] for s, v in segs.items() if s in enr}}
        (IO / f"extract-{k}.json").write_text(json.dumps(spec), "utf-8")
        print(k, len(items), {s: round(len(w) / SR, 1) for s, w in enr.items()}, flush=True)


def raw_dir(view, key):
    return (AUDIO / "_streams" / view / key) if VIEWS[view][1] == "sep" else (AUDIO / view / key)


def cmd_extract(view, keys, limit=0):
    py, kind = VIEWS[view]
    for k in keys:
        od = raw_dir(view, k)
        done = OUT / "extract" / view / f"{k}.worker.json"
        if done.exists() and not limit:
            print(f"[r20a] extract {view} {k}: cached", flush=True)
            continue
        waited = CS.wait_gpu(NEED_FREE_GB)
        od.mkdir(parents=True, exist_ok=True)
        done.parent.mkdir(parents=True, exist_ok=True)
        meta_p = IO / f"extract-{view}-{k}-meta.json"
        cmd = [str(py), "-I", str(WORKER), "--view", view, "--in", str(IO / f"extract-{k}.json"), "--out_dir", str(od),
               "--meta", str(meta_p)] + (["--limit", str(limit)] if limit else [])
        print("[r20a] " + " ".join(cmd), flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True)
        wall = time.time() - t0
        meta = dict(json.loads(meta_p.read_text()), process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), key=k)
        if limit:
            print("[r20a] smoke", meta, flush=True)
            continue
        write_json(done, meta)
        log_gpu({"step": "extract", **meta})


@functools.lru_cache(maxsize=1)
def _emb():
    from .reattr2 import ERes2NetAugEmbedder
    emb = ERes2NetAugEmbedder(device="cuda", max_batch=8)

    def EMB(ws):
        e = np.asarray(emb.embed(list(ws)), dtype=np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    return EMB


def cmd_post(view, keys):
    """Stream choice for blind separation (ovl_retx rule) and leakage diagnostic (ERes2Net-aug cosine to own / other
    speaker's enrolment) for every view."""
    import soundfile as sf
    import torch
    for k in keys:
        p = OUT / "extract" / view / f"{k}.json"
        if p.exists():
            print(f"[r20a] post {view} {k}: cached", flush=True)
            continue
        waited = CS.wait_gpu(NEED_FREE_GB)
        t0 = time.time()
        x = OT._read16(k)
        hs = RX.load(RX.ANCHOR, k)
        ids, _, _ = RX.extract_info(k)
        osp = RX.other_speaker(k)
        enr, _ = enrol_audio(k, x)
        EMB = _emb()
        spk = sorted(enr)
        enr_E = dict(zip(spk, EMB([enr[s] for s in spk])))
        outs, sel = {}, {}
        if VIEWS[view][1] == "sep":
            od = AUDIO / view / k
            od.mkdir(parents=True, exist_ok=True)
            sd = raw_dir(view, k)
            for i in ids:
                a, b = RX._crop_bounds(hs[i], len(x))
                crop = x[a:b]
                st = [sf.read(str(sd / f"{i}_s{j}.wav"), dtype="float32")[0] for j in (0, 1)]
                c = EMB(st) @ enr_E[hs[i].speaker]
                j = int(np.argmax(c))
                y = st[j]
                g = float(np.dot(y, crop) / (np.dot(y, y) + 1e-9))
                y = (y * g if g > 0 else y).astype(np.float32)
                sf.write(str(od / f"{i}.wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
                outs[i] = sf.read(str(od / f"{i}.wav"), dtype="float32")[0]
                sel[str(i)] = [float(c[0]), float(c[1])]
        else:
            for i in ids:
                outs[i] = sf.read(str(AUDIO / view / k / f"{i}.wav"), dtype="float32")[0]
        es = EMB([outs[i] for i in ids])
        diag = []
        for i, e in zip(ids, es):
            o = osp[i]
            diag.append(dict(recording=k, i=i, version=view, dur=hs[i].dur, own=hs[i].speaker, other=o,
                             cos_own=float(e @ enr_E[hs[i].speaker]),
                             cos_other=float(e @ enr_E[o]) if o in enr_E else None))
        meta = dict(view=view, key=k, n=len(ids), wall_s=round(time.time() - t0, 1), gpu_wait_s=round(waited, 1),
                    peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        write_json(p, {"meta": meta, "diag": diag, "sep_select": sel})
        log_gpu({"step": "post", **meta})
        print(json.dumps(meta), flush=True)


# ============================================================================ step 2: ASR ====
def asr_items(view, key):
    import soundfile as sf
    ids, _, _ = RX.extract_info(key)
    return [{"id": str(i), "wav": str(AUDIO / view / key / f"{i}.wav"), "start": 0.0,
             "end": sf.info(str(AUDIO / view / key / f"{i}.wav")).frames / SR} for i in ids]


def asr_cache(view, model, key):
    return ASR / view / model / f"{key}.json"


def run_asr(view, model, key):
    p = asr_cache(view, model, key)
    it = asr_items(view, key)
    sg = [0.0] + [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in it]
    if p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sg:
        print(f"[r20a] asr {view} {model} {key}: cached", flush=True)
        return
    cfg = CS.MODELS[model]
    IO.mkdir(parents=True, exist_ok=True)
    inp, out = IO / f"asr-{view}-{model}-{key}-in.json", IO / f"asr-{view}-{model}-{key}-out.json"
    inp.write_text(json.dumps({"pad": 0.0, "items": it}), "utf-8")
    waited = CS.wait_gpu(NEED_FREE_GB)
    mb, ma = E.WORKER_BATCH[model]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / r18.NB_WORKER[model]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma),
           "--decodes", DECODES[model]]
    print("[r20a] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json(p, {"sig": sg, "items": {x["id"]: x["decodes"] for x in res["items"]}, "meta": meta})
    log_gpu({"step": "asr", "view": view, "model": model, "key": key, "n": len(it), **meta})
    out.unlink()


@functools.lru_cache(maxsize=None)
def nb(view, model, key):
    c = json.loads(asr_cache(view, model, key).read_text("utf-8"))
    return {int(i): v for i, v in c["items"].items()}



# ============================================================================ step 3: fusion ====
PREFIX = "moss-r20a"
ADOPTED = "moss-r18__compose-insample"
ADOPTED_LOSO = {"D1": 31.21, "R1": 31.44}
MODELS = ["fireredasr2", "qwen3asr"]
NEW = ["usef", "sfwhamr"]                  # views that ran and passed the reference-free enrolment-sensitivity probe (PREREG)
CONFIGS = {"ADO": ([], 3.0), **{f"+{v}": ([v], 3.0) for v in NEW}, "+ALL-w3": (NEW, 3.0), "+ALL-w4": (NEW, 4.0)}


@functools.lru_cache(maxsize=None)
def s_ids(key):
    return tuple(r18.cls_ids(key)[0]["S"])


def s_hyps(key, i, views):
    """[(slot votes, gap votes, is_new)] in r18 order (6 existing CN voters, VV), new-view CN voters appended."""
    base = toks(E.load(E.ANCHOR, key)[i].text)
    hy = []
    for _, model, sname in r18.S_VOTERS:
        for c, cf, cb, p in r18.nbest_list(model, r18.nb(sname, model, key).get(i), 5):
            hy.append((*r18.votes_of(base, c, cf, cb, p, 0), False))
    v = r18.vv(key).get(i)
    if v is not None:
        v = list(v)
        hy.append((*r18.votes_of(base, v, [1.0] * len(v), 1.0, 1.0, 0), False))
    for view in views:
        for model in MODELS:
            for c, cf, cb, p in r18.nbest_list(model, nb(view, model, key).get(i), 5):
                hy.append((*r18.votes_of(base, c, cf, cb, p, 0), True))
    return base, hy


@functools.lru_cache(maxsize=None)
def s_out(key, cfg):
    """{i: (base, text, edits [(kind, pos, option, weight, new_support)])}."""
    views, w = CONFIGS[cfg]
    out = {}
    for i in s_ids(key):
        base, hy = s_hyps(key, i, views)
        t, ed = r18.vote_detail(base, [(a, b) for a, b, _ in hy], w)
        ed2 = []
        for kind, g, o, wt in ed:
            if kind == "ins":
                ns = sum(gp[g][1] for _, gp, nw in hy if nw and gp[g][0] == o)
            else:
                ns = sum(sl[g][1] for sl, _, nw in hy if nw and sl[g][0] == o)
            ed2.append((kind, g, o, wt, ns))
        out[i] = (base, t, ed2)
    return out


def build(key, cfg, name):
    from . import r17
    t = r18.texts_for(key, "CN-n5", "CN-n5")
    for i, (_, x, _) in s_out(key, cfg).items():
        t[i] = x
    return r17.hyps_from_texts(key, t, name, r20a=f"CD:CN-n5|S:{cfg}")


def sysname(cfg):
    return f"{PREFIX}__{cfg.replace('+', 'plus-')}"


def check_adopted():
    mism = {}
    for k in RECS:
        ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")
        new = build(k, "ADO", "x")
        assert len(ad) == len(new)
        mism[k] = sum(toks(a.text) != toks(b.text) or a.speaker != b.speaker for a, b in zip(ad, new))
        r18s = r18.class_out(k, "S", "CN-n5")
        mism[k] += 1000 * sum(r18s[i][1] != s_out(k, "ADO")[i][1] for i in s_ids(k))
    return mism


def score_systems(systems):
    from . import pipeline_fusion as PF
    items = []
    for name, spec in systems.items():
        for k in RECS:
            c = spec[k] if isinstance(spec, dict) else spec
            hs = build(k, c, name)
            write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
            items.append((name, k, hs))
    sc = PF.score_many(items, jobs=12)
    out = defaultdict(dict)
    for (n, k), m in sc.items():
        out[n][k] = m
    return dict(out)


# ============================================================================ dev / ORACLE ====
def _wbin(w_anchor, w):
    a = int(w_anchor)
    for b in range(a + 1, a + 9):
        if w <= b + 1e-9:
            return f"w({b - 1},{b}]"
    return f"w>{a + 8}"


def dev_prec_rows(cfgs):
    """ORACLE/dev: changed chars and net change of plain Levenshtein vs the own-speaker reference in [start, end] (F34),
    per segment and subset of the S edits (type, support bin, new-view support)."""
    from . import pipeline_fusion as PF
    rows = []
    for k in RECS:
        ref = PF.oracle_own(k, 0.0)
        for cfg in cfgs:
            views, w_a = CONFIGS[cfg]
            half = len(views)                # each view contributes 2 CN voters of total weight 1 each
            for i, (base, t, ed) in s_out(k, cfg).items():
                if not ed:
                    continue
                r = ref[i]
                e0 = Levenshtein.distance(base, r)
                subsets = {"all": ed}
                for typ in ("sub", "ins", "del"):
                    subsets[typ] = [e for e in ed if e[0] == typ]
                for e in ed:
                    subsets.setdefault(_wbin(w_a, e[3]), []).append(e)
                    if views:
                        old = e[3] - e[4]
                        nb_ = "new=0" if e[4] < 1e-9 else ("new<half" if e[4] < half - 1e-9 else "new>=half")
                        subsets.setdefault(f"{nb_}", []).append(e)
                        subsets.setdefault(f"old{_wbin(w_a, old + w_a)[1:]}|{nb_}", []).append(e)
                for name, es in subsets.items():
                    if not es:
                        continue
                    sub = {g: o for kd, g, o, _, _ in es if kd != "ins"}
                    ins = {g: o for kd, g, o, _, _ in es if kd == "ins"}
                    new = RX.apply_edits(base, sub, ins)
                    rows.append(dict(recording=k, cfg=cfg, i=i, subset=name, changed=Levenshtein.distance(base, new),
                                     net=Levenshtein.distance(new, r) - e0))
    return rows


def prec_table(df, by=("cfg", "subset")):
    g = df.groupby(list(by)).agg(changed=("changed", "sum"), net=("net", "sum"), n_seg=("i", "size")).reset_index()
    g["prec"] = (g.changed - g.net) / (2 * g.changed)
    return g


def voter_top1(key):
    """{voter: {i: chars}}: b5n5 top-1 (first hypothesis of the 5-best list) of every FR / QW voter, MOSS text."""
    out = defaultdict(dict)
    for i in s_ids(key):
        out["MOSS"][i] = toks(E.load(E.ANCHOR, key)[i].text)
        for vname, model, sname in r18.S_VOTERS:
            recs = r18.nb(sname, model, key).get(i)
            out[vname][i] = toks(recs["b5n5"][0]["text"]) if recs else []
        for view in NEW:
            for model in MODELS:
                recs = nb(view, model, key).get(i)
                out[f"{SHORT[model]}_{view}"][i] = toks(recs["b5n5"][0]["text"]) if recs else []
    return out


def dev_voters():
    """Segment CER (b5n5 top-1 and 5-best oracle; adopted 1-best for existing voters), identical-to-raw share, error-set
    Jaccard (R13-A definition, fe_fusion2.err_sets, J_same) over all S segments."""
    from . import pipeline_fusion as PF
    from . import fe_fusion2 as FF2
    rows, errs = [], defaultdict(set)
    for k in RECS:
        ref = PF.oracle_own(k, 0.0)
        top = voter_top1(k)
        for i in s_ids(k):
            r = ref[i]
            d = dict(recording=k, i=i, n_ref=len(r))
            for vname, hyp in top.items():
                d[f"e_{vname}"] = Levenshtein.distance(hyp[i], r)
                s, _ = FF2.err_sets(hyp[i], r)
                errs[vname] |= {(k, i, *x) for x in s}
                if vname != "MOSS":
                    model = "fireredasr2" if vname.startswith("FR") else "qwen3asr"
                    view = vname.split("_", 1)[1]
                    src = (r18.nb(f"S-{view}", model, k).get(i) if view in ("raw", "tse", "sep")
                           else nb(view, model, k).get(i))
                    d[f"o5_{vname}"] = min(Levenshtein.distance(x[0], r) for x in r18.nbest_list(model, src, 5))
                    d[f"same_raw_{vname}"] = int(hyp[i] == top[f"{vname[:2]}_raw"][i])
                    if view in ("raw", "tse", "sep"):
                        d[f"e1_{vname}"] = Levenshtein.distance(r18.onebest(model, src)[0], r)
            rows.append(d)
    names = list(errs)
    jac = [dict(a=a, b=b, J=len(errs[a] & errs[b]) / max(1, len(errs[a] | errs[b]))) for a in names for b in names]
    return rows, jac


def dev_leak():
    import pandas as pd
    rows = []
    for k in RECS:
        rows += json.loads((RX.OUT / "extract" / f"{k}.json").read_text("utf-8"))["diag"]
        for v in NEW:
            rows += json.loads((OUT / "extract" / v / f"{k}.json").read_text("utf-8"))["diag"]
    df = pd.DataFrame(rows)
    df = df[df.cos_other.notna()].copy()
    df["margin"] = df.cos_own - df.cos_other
    out = []
    for (rec, v), g in [*(((r, v), g) for (r, v), g in df.groupby(["recording", "version"])),
                        *((("all", v), g) for v, g in df.groupby("version"))]:
        out.append(dict(recording=rec, view=v, n=len(g), cos_own=g.cos_own.mean(), cos_other=g.cos_other.mean(),
                        margin=g.margin.mean(), share_margin_ge_0_1=(g.margin >= 0.1).mean()))
    return out


# ============================================================================ run ====
def cmd_run():
    import pandas as pd
    t0 = time.time()
    mism = check_adopted()
    print("adopted reproduction (segments differing; +1000 per S text != r18 CN-n5):", mism, flush=True)
    assert all(v == 0 for v in mism.values()), mism
    systems = {sysname(c): c for c in CONFIGS}
    sc = score_systems(systems)
    grid = {c: {k: sc[sysname(c)][k]["cpCER"] for k in RECS} for c in CONFIGS}
    sel = CS.loso_shared(grid)
    lname = f"{PREFIX}__family-loso"
    sc.update(score_systems({lname: {k: sel[split_recording(k)[0]] for k in RECS}}))
    ado = sc[sysname("ADO")]
    rows = []
    for name in list(systems) + [lname]:
        for k in RECS:
            m = sc[name][k]
            hs = read_jsonl(HYPS_ROOT / name / f"{k}.jsonl")
            ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")
            ch = sum(Levenshtein.distance(toks(a.text), toks(h.text)) for a, h in zip(ad, hs))
            rows.append(dict(system=name, recording=k, device=split_recording(k)[1],
                             cfg=systems.get(name, sel[split_recording(k)[0]]),
                             kind="LOSO" if name == lname else "in-sample", **m,
                             d_vs_adopted=m["cpCER"] - ado[k]["cpCER"], chars_changed_vs_adopted=ch))
    pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
    print(f"[r20a] scored in {time.time() - t0:.0f} s; LOSO picks {sel}", flush=True)
    dv = pd.DataFrame(dev_prec_rows(list(CONFIGS)))
    prec_table(dv).to_csv(OUT / "dev_prec.csv", index=False)
    pr = prec_table(dv[dv.subset == "all"], ("cfg", "recording"))
    pr.to_csv(OUT / "dev_prec_rec.csv", index=False)
    vr, jac = dev_voters()
    pd.DataFrame(vr).to_csv(OUT / "dev_voters.csv", index=False)
    pd.DataFrame(jac).to_csv(OUT / "dev_jaccard.csv", index=False)
    pd.DataFrame(dev_leak()).to_csv(OUT / "dev_leak.csv", index=False)
    write_json(OUT / "run.json", {"repro_mismatch": mism, "loso_sel": sel, "grid": grid})



# ============================================================================ report ====
def gpu_cost():
    rows = [json.loads(l) for l in open(OUT / "gpu_runs.jsonl", encoding="utf-8")]
    agg = defaultdict(lambda: dict(processes=0, process_s=0.0, audio_s=0.0, peak_gb=0.0, wait_s=0.0))
    for r in rows:
        key = f"{r['step']} {r.get('view', '')} {r.get('model', '')}".strip()
        a = agg[key]
        a["processes"] += 1
        a["process_s"] += r.get("process_wall_s", r.get("wall_s", 0))
        a["audio_s"] += r.get("audio_s", 0) if isinstance(r.get("audio_s", 0), (int, float)) else 0
        a["peak_gb"] = max(a["peak_gb"], r.get("peak_gb", 0), r.get("peak_mem_gb", 0))
        a["wait_s"] += r.get("gpu_wait_s", 0)
    out = [dict(step=k, processes=a["processes"], process_min=round(a["process_s"] / 60, 1),
                audio_min=round(a["audio_s"] / 60, 1), peak_gb=a["peak_gb"], gpu_wait_min=round(a["wait_s"] / 60, 1))
           for k, a in agg.items()]
    out.append(dict(step="TOTAL", processes=sum(o["processes"] for o in out),
                    process_min=round(sum(o["process_min"] for o in out), 1), audio_min=None,
                    peak_gb=max(o["peak_gb"] for o in out), gpu_wait_min=round(sum(o["gpu_wait_min"] for o in out), 1)))
    return out


def cmd_report():
    import pandas as pd
    R = json.loads((OUT / "run.json").read_text("utf-8"))
    df = pd.read_csv(OUT / "results.csv")
    ado = df[df.system == sysname("ADO")].set_index("recording")
    short = {k: k.replace("2026", "") for k in RECS}
    lname = f"{PREFIX}__family-loso"

    def sysrow(label, name):
        g = df[df.system == name].set_index("recording")
        d = dict(system=label)
        for dv in ("D1", "R1"):
            d[dv] = f"{g.loc[[k for k in RECS if k.endswith(dv)], 'cpCER'].mean():.2f}"
        for k in RECS:
            d[short[k]] = f"{g.loc[k, 'cpCER']:.2f} ({g.loc[k, 'cpCER'] - ado.loc[k, 'cpCER']:+.2f})"
        d["worst Δ"] = f"{max(g.loc[k, 'cpCER'] - ado.loc[k, 'cpCER'] for k in RECS):+.2f}"
        for dv in ("D1", "R1"):
            kk = [k for k in RECS if k.endswith(dv)]
            d[f"S/I/D {dv}"] = "/".join(f"{g.loc[kk, x].mean():.2f}" for x in
                                        ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate"))
        d["chars Δ vs adopted"] = int(g.chars_changed_vs_adopted.sum())
        return d

    g = df[df.system == lname].set_index("recording")
    m = {dv: g.loc[[k for k in RECS if k.endswith(dv)], "cpCER"].mean() for dv in ("D1", "R1")}
    worst = max(g.loc[k, "cpCER"] - ado.loc[k, "cpCER"] for k in RECS)
    ok = m["D1"] <= ADOPTED_LOSO["D1"] + 1e-9 and m["R1"] <= ADOPTED_LOSO["R1"] + 1e-9 and worst <= 0.3 + 1e-9
    L = ["# R20-A — additional independent extraction views on S for the CN fusion", "",
         "Code `mtasr/ensemble/r20a.py`, extraction worker `mtasr/ensemble/r20a_workers/extract_worker.py`; logs "
         "`logs/phase2/r20a*.log`; caches `results/phase2/r20a/{audio,asr,extract}/`; pre-registration copied below. "
         f"Adopted best `hyps/{ADOPTED}`: D1 31.18 / R1 31.41 in-sample, LOSO 31.21 / 31.44.", "",
         "<!-- INTERPRETATION -->", ""]
    L += ["## Views, installation, licences", "", "<!-- INSTALL -->", ""]
    # ---- dev: leakage
    lk = pd.read_csv(OUT / "dev_leak.csv")
    t = lk[lk.recording == "all"][["view", "n", "cos_own", "cos_other", "margin", "share_margin_ge_0_1"]].round(3)
    L += ["## Dev 1 — leakage: ERes2Net-aug cosine of the extracted audio to the own vs the other speaker's enrolment",
          "", "Pooled over the 6 recordings (segments whose other speaker has an enrolment); raw / tse / sep from "
          "`ovl_retx/extract`:", "", md_table(t), ""]
    piv = lk[lk.recording != "all"].pivot(index="recording", columns="view", values="margin").round(3)
    piv.index = [short[i] for i in piv.index]
    L += ["Margin (cos_own − cos_other) per recording:", "", md_table(piv.reset_index().rename(columns={"index": "recording"})), ""]
    # ---- dev: voters
    vr = pd.read_csv(OUT / "dev_voters.csv")
    names = [c[2:] for c in vr.columns if c.startswith("e_")]
    n = vr.n_ref.sum()
    t = []
    for v in names:
        d = dict(voter=v, CER_top1=round(100 * vr[f"e_{v}"].sum() / n, 2))
        if f"e1_{v}" in vr:
            d["CER_adopted_1best"] = round(100 * vr[f"e1_{v}"].sum() / n, 2)
        if f"o5_{v}" in vr:
            d["CER_5best_oracle"] = round(100 * vr[f"o5_{v}"].sum() / n, 2)
            d["same_text_as_raw"] = round(vr[f"same_raw_{v}"].mean(), 3)
        for sess in SESSIONS:
            gg = vr[vr.recording.str.startswith(sess)]
            d[sess.replace("2026", "")] = round(100 * gg[f"e_{v}"].sum() / gg.n_ref.sum(), 1)
        t.append(d)
    L += ["## Dev 2 — voter quality on S (1,238 segments, own-speaker reference in [start, end], ORACLE/dev)", "",
          "`CER_top1` = first hypothesis of the beam-5 / 5-best list (the decode the CN uses; existing voters from the R18 "
          "caches), `CER_adopted_1best` = the adopted 1-best (FireRed beam 3, Qwen3 greedy), `same_text_as_raw` = share "
          "of segments whose top-1 equals the same model's top-1 on the raw crop; per-session columns = CER_top1.", "",
          md_table(pd.DataFrame(t)), ""]
    jac = pd.read_csv(OUT / "dev_jaccard.csv")
    jp = jac.pivot(index="a", columns="b", values="J").loc[names, names].round(2)
    L += ["## Dev 3 — independence: Jaccard of error sets (R13-A definition: same reference position and same "
          "hypothesis output), all S", "", md_table(jp.reset_index().rename(columns={"a": "voter"})), ""]
    old = [v for v in names if v.split("_", 1)[-1] in ("raw", "tse", "sep")]
    newv = [v for v in names if v not in old and v != "MOSS"]
    t = []
    for v in newv + old:
        others = [o for o in old if o != v]
        same_m = [o for o in others if o[:2] == v[:2]]
        t.append(dict(voter=v, mean_J_vs_existing_6=round(jac[(jac.a == v) & jac.b.isin(others)].J.mean(), 3),
                      mean_J_same_model=round(jac[(jac.a == v) & jac.b.isin(same_m)].J.mean(), 3),
                      J_vs_MOSS=round(jac[(jac.a == v) & (jac.b == "MOSS")].J.iloc[0], 3)))
    L += ["Summary (new voters first; existing voters for comparison, their mean is over the other 5):", "",
          md_table(pd.DataFrame(t)), ""]
    # ---- fusion
    L += ["## Fusion family (S class; CD fixed at the adopted CN-n5)", "",
          f"Reproduction check: `ADO` rebuilt here vs `{ADOPTED}` → segments differing {R['repro_mismatch']}.", "",
          "In-sample; Δ vs the adopted system per recording:", "",
          md_table(pd.DataFrame([sysrow(c, sysname(c)) for c in CONFIGS])), ""]
    d = sysrow("family LOSO", lname)
    d["folds pick"] = " / ".join(R["loso_sel"][s] for s in SESSIONS)
    L += ["Family LOSO (folds = held-out 20260909-1 / 20260909-6 / 20260915-6; selection on the other two sessions by "
          "the mean of D1 and R1, ties → family order):", "", md_table(pd.DataFrame([d])), "",
          f"**Verdict**: family LOSO {m['D1']:.2f} / {m['R1']:.2f} vs 31.21 / 31.44, worst recording {worst:+.2f} pp → "
          f"**{'PASS — adopt' if ok else 'FAIL — not adopted'}**", ""]
    # ---- precision
    pt = pd.read_csv(OUT / "dev_prec.csv")

    def cell(r):
        return f"{r.prec:.3f} ({int(r.changed)}, {int(r.net):+d})" if len(r) else "—"
    cols = ["all", "sub", "ins", "del"] + sorted(s for s in pt.subset.unique() if s.startswith("w"))
    t = []
    for c in CONFIGS:
        dd = dict(cfg=c)
        for s_ in cols:
            r = pt[(pt.cfg == c) & (pt.subset == s_)]
            dd[s_] = cell(r.iloc[0]) if len(r) else "—"
        t.append(dd)
    L += ["## Dev 4 — precision of the changes vs MOSS on S (ORACLE/dev, plain Levenshtein vs the own-speaker reference "
          "in [start, end], F34)", "",
          "prec = (changed − net) / (2·changed); cells `prec (changed chars, net error change)`, net < 0 = fewer errors; "
          "`w(a,b]` = total voter weight of the winning option (support; anchor 3, or 4 for +ALL-w4).", "",
          md_table(pd.DataFrame(t)), ""]
    t = []
    for c in [c for c in CONFIGS if c != "ADO"]:
        dd = dict(cfg=c)
        for s_ in ("new=0", "new<half", "new>=half"):
            r = pt[(pt.cfg == c) & (pt.subset == s_)]
            dd[s_] = cell(r.iloc[0]) if len(r) else "—"
        t.append(dd)
    L += ["By the support the new views give to the winning option (new = summed CN weight of the new voters; half = "
          "number of new views, i.e. half of their total weight):", "", md_table(pd.DataFrame(t)), ""]
    sub = pt[(pt.cfg == "+ALL-w3") & pt.subset.str.startswith("old")].copy()
    if len(sub):
        sub["old"] = sub.subset.str.split("|").str[0].str[3:]
        sub["new"] = sub.subset.str.split("|").str[1]
        sub["cell"] = sub.apply(cell, axis=1)
        tab = sub.pivot(index="old", columns="new", values="cell").fillna("—")
        L += ["+ALL-w3: precision by the existing 7 voters' support (rows, `(a,b]` = old weight + anchor) × the new "
              "views' support (columns):", "", md_table(tab.reset_index()), ""]
    pr = pd.read_csv(OUT / "dev_prec_rec.csv")
    t = []
    for c, gg in pr.groupby("cfg", sort=False):
        dd = dict(cfg=c)
        for _, r in gg.iterrows():
            dd[short[r.recording]] = f"{r.prec:.2f} ({int(r.changed)}, {int(r.net):+d})"
        t.append(dd)
    L += ["Per recording (all S edits):", "", md_table(pd.DataFrame(t)), ""]
    L += ["## GPU", "", md_table(pd.DataFrame(gpu_cost())), ""]
    L += ["## Pre-registration (verbatim)", "", (OUT / "PREREG.md").read_text("utf-8")]
    (OUT / "results.md").write_text("\n".join(L), "utf-8")
    print("\n".join(L))


# ============================================================================ main ====
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--view")
    ap.add_argument("--model")
    ap.add_argument("--keys", nargs="*", default=RECS)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        cmd_prep()
    elif a.cmd == "extract":
        cmd_extract(a.view, a.keys, a.limit)
    elif a.cmd == "post":
        cmd_post(a.view, a.keys)
    elif a.cmd == "asr":
        for k in a.keys:
            run_asr(a.view, a.model, k)
    elif a.cmd == "run":
        cmd_run()
    elif a.cmd == "report":
        cmd_report()


if __name__ == "__main__":
    main()
