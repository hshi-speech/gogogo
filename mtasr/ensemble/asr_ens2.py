"""Phase 2 R7: more / stronger independent voters for the clean-segment char-ROVER (R7-A) and one pre-registered
extension to Nemotron-dominated overlapped segments (R7-B).  Pre-registration: results/phase2/asr_ens2/PREREG.md.

Library reuse (behaviour unchanged): asr_ens (anchor, clean-segment set, caches, vote/align, evaluate_family, ORACLE),
clean_seg_asr (workers registry, GPU wait, LOSO selection, reference windows), clean_seg_workers/* (one venv each).
All decision code is reference-free and per recording; references are read only by the scorer, by the ORACLE /
dev tables, and by the F3 voter-rank rule (pooled clean-segment CER on the *training* sessions of each LOSO fold;
on all sessions for the in-sample row) -- stated in PREREG.md.

    .venv/bin/python -m mtasr.ensemble.asr_ens2 gpu --model stepaudio2 [--keys ...] [--set clean|ovl80]
    .venv/bin/python -m mtasr.ensemble.asr_ens2 segcer
    .venv/bin/python -m mtasr.ensemble.asr_ens2 r7a
    .venv/bin/python -m mtasr.ensemble.asr_ens2 r7b
    .venv/bin/python -m mtasr.ensemble.asr_ens2 report
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT, WAV16_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, split_recording, write_jsonl
from . import asr_ens as E
from . import clean_seg_asr as CS

ANCHOR = E.ANCHOR
ADOPTED = "moss-asrens__cleanrover__rover3w1.5-L1"
OUT = RESULTS_ROOT / "phase2" / "asr_ens2"
BCACHE = E.BCACHE
PAD = E.PAD
PREFIX = "moss-asrens2"
RECS = E.RECS
NEMO_FR = RESULTS_ROOT / "phase2" / "diar_guided" / "frames" / "nemotron3"
NEED_FREE_GB = 22.0

NEW_MODELS = {
    "stepaudio2": dict(py=PROJECT_ROOT / "envs/stepaudio2/venv/bin/python", worker="stepaudio2_worker.py",
                       model_dir=PROJECT_ROOT / "envs/models/Step-Audio-2-mini",
                       hf="stepfun-ai/Step-Audio-2-mini", rev="e36fdd5d71e0ea22f09dd94bbab9bfc544ca1e36",
                       batch=(1, 25), need=22.0),
    "kimiaudio": dict(py=PROJECT_ROOT / "envs/kimiaudio/venv/bin/python", worker="kimiaudio_worker.py",
                      model_dir=PROJECT_ROOT / "envs/models/Kimi-Audio-7B-Instruct",
                      hf="moonshotai/Kimi-Audio-7B-Instruct", rev="9a82a84c37ad9eb1307fb6ed8d7b397862ef9e6b",
                      batch=(1, 30), need=24.0),
}
OLD_MODELS = {m: dict(CS.MODELS[m], batch=E.WORKER_BATCH[m], need=8.0) for m in ("fireredasr2", "qwen3asr")}
ALL_MODELS = {**OLD_MODELS, **NEW_MODELS}


# ===================================================================== segment sets ====
@functools.lru_cache(maxsize=None)
def dominance(key):
    """Per anchor segment: max over Nemotron speakers of the share of the segment's 10 ms frames on which exactly
    that speaker is active (posterior > 0.5) and no other speaker is."""
    z = np.load(NEMO_FR / f"{key}.npz")
    P, t0, hop = z["probs"] > 0.5, float(z["t0"]), float(z["hop"])
    single = P.sum(1) == 1
    out = []
    for h in E.load(ANCHOR, key):
        a, b = int(round((h.start - t0) / hop)), int(round((h.end - t0) / hop))
        a, b = max(0, a), min(len(P), b)
        if b <= a:
            out.append(0.0)
            continue
        s = (single[a:b, None] & P[a:b]).mean(0)
        out.append(float(s.max()))
    return tuple(out)


def ovl_targets(key, thr=0.8, L=1.0):
    hs = E.load(ANCHOR, key)
    fl = CS.clean_flags(list(hs))
    dom = dominance(key)
    return [i for i, h in enumerate(hs) if not fl[i] and h.dur >= L and dom[i] >= thr]


def targets(key, sset):
    return E.b_targets(key) if sset == "clean" else ovl_targets(key, 0.8)


def cdir(model, sset):
    return BCACHE / (f"{model}-pad{PAD:g}" + ("" if sset == "clean" else f"-{sset}"))


def sig(key, sset):
    hs = E.load(ANCHOR, key)
    return [[i, hs[i].start, hs[i].end] for i in targets(key, sset)]


def cached(model, key, sset):
    p = cdir(model, sset) / f"{key}.json"
    return p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sig(key, sset)


def cand(model, key, sset="clean"):
    if model == "sensevoice":
        assert sset == "clean"
        return E.cand("sensevoice", key)
    c = json.loads((cdir(model, sset) / f"{key}.json").read_text("utf-8"))
    assert c["sig"] == sig(key, sset), (model, key, sset)
    return {int(i): v["text"] or "" for i, v in c["items"].items()}


# ===================================================================== GPU ====
def log_gpu(rec):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_worker(model, key, sset="clean", limit=0):
    """One recording per process, worker in its own venv; cache format identical to asr_ens.run_worker."""
    if not limit and cached(model, key, sset):
        print(f"[asr_ens2] {model} {key} {sset}: cached", flush=True)
        return
    cfg = ALL_MODELS[model]
    hs = E.load(ANCHOR, key)
    sess, dev = split_recording(key)
    wav = str(WAV16_ROOT / sess / f"{dev}.wav")
    idx = targets(key, sset)
    tmp = BCACHE / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    tag = f"{model}-{sset}-{key}" + (f"-lim{limit}" if limit else "")
    inp, out = tmp / f"{tag}-in.json", tmp / f"{tag}-out.json"
    inp.write_text(json.dumps({"pad": PAD, "items": [{"id": str(i), "wav": wav, "start": hs[i].start,
                                                      "end": hs[i].end} for i in idx]}), "utf-8")
    waited = CS.wait_gpu(cfg["need"])
    mb, ma = cfg["batch"]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma)]
    if limit:
        cmd += ["--limit", str(limit)]
    print("[asr_ens2] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    log_gpu({"model": model, "key": key, "set": sset, "n_segs": len(res["items"]), "limit": limit, **meta})
    if limit:
        print(json.dumps(res["items"][:limit], ensure_ascii=False)[:3000])
        return
    items = {it["id"]: {"text": it["text"], "confidence": it["confidence"]} for it in res["items"]}
    write_json(cdir(model, sset) / f"{key}.json", {"sig": sig(key, sset), "items": items, "meta": meta, "pad": PAD})


# ===================================================================== dev: per-model CER ====
SEG_MODELS = ["fireredasr2", "qwen3asr", "sensevoice", "stepaudio2"]
VOTER_MODEL = {"FR": "fireredasr2", "QW": "qwen3asr", "SV": "sensevoice", "SA": "stepaudio2"}


def avail(models):
    return [m for m in models if all((cdir(m, "clean") / f"{k}.json").exists() or m == "sensevoice" for k in RECS)]


@functools.lru_cache(maxsize=None)
def seg_errors():
    """ORACLE/dev: per clean segment (>= 1 s) the edit distance of each system to the reference chars in the segment's
    time span (R3-D / R6-B definition, asr_ens.b_segment_cer); MOSS = anchor text."""
    out = []
    for k in RECS:
        anc = E.load(ANCHOR, k)
        idx = E.b_targets(k)
        tg = CS.seg_targets(k, [(anc[i].start, anc[i].end) for i in idx])
        sysx = {"MOSS": {i: anc[i].text or "" for i in idx}}
        for v, m in VOTER_MODEL.items():
            if m in avail([m]):
                sysx[v] = cand(m, k)
        for i, t in zip(idx, tg):
            row = dict(recording=k, session=split_recording(k)[0], device=split_recording(k)[1], i=i, dur=anc[i].dur,
                       n_ref=len(t["target"]))
            for v, tx in sysx.items():
                row[v] = Levenshtein.distance(E.toks(tx[i]), t["target"])
            out.append(row)
    return tuple(out)


def pooled_cer(voters, sessions):
    rows = [r for r in seg_errors() if r["session"] in sessions]
    n = sum(r["n_ref"] for r in rows)
    return {v: 100 * sum(r[v] for r in rows) / max(1, n) for v in voters}


def ranks(voters, sessions):
    c = pooled_cer(voters, sessions)
    order = sorted(voters, key=lambda v: (c[v], voters.index(v)))
    return {v: order.index(v) + 1 for v in voters}


def segcer():
    import pandas as pd
    df = pd.DataFrame(list(seg_errors()))
    vs = [v for v in ["MOSS", "FR", "QW", "SV", "SA"] if v in df]
    t = []
    for grp, g in [*((f"{s} {d}", df[(df.session == s) & (df.device == d)]) for s in SESSIONS for d in ("D1", "R1")),
                   *((f"{s} pooled", df[df.session == s]) for s in SESSIONS),
                   *((f"all {d}", df[df.device == d]) for d in ("D1", "R1")), ("all pooled", df)]:
        d = dict(group=grp, n_seg=len(g), ref_chars=int(g.n_ref.sum()))
        for v in vs:
            d[v] = 100 * g[v].sum() / max(1, g.n_ref.sum())
        t.append(d)
    rk = {"all": ranks(vs, list(SESSIONS)), **{f"train(-{s})": ranks(vs, [x for x in SESSIONS if x != s]) for s in SESSIONS}}
    write_json(OUT / "segcer.json", {"table": t, "ranks": rk})
    print(md_table(pd.DataFrame(t)))
    print(json.dumps(rk))


# ===================================================================== voting ====
def fuse(k, idx, texts, w_anchor, weights, kmin):
    """texts: {voter: {i: text}}; weights: {voter: w}. Returns {i: new normalised text}."""
    anc = E.load(ANCHOR, k)
    new = {}
    for i in idx:
        base = E.toks(anc[i].text)
        vs = [(*E.align(base, E.toks(texts[v].get(i, ""))), weights[v]) for v in weights]
        new[i] = E.vote(base, vs, w_anchor, kmin, False)
    return new


def voter_texts(k, voters, sset="clean"):
    return {v: cand(VOTER_MODEL[v], k, sset) for v in voters}


def r7a_specs():
    """Fixed families (PREREG.md). F3 specs are functions of the rank dict."""
    F1 = {"F1-fr+sa": (1.5, {"FR": 1.0, "SA": 1.0}, 1), "F1-qw+sa": (1.5, {"QW": 1.0, "SA": 1.0}, 1)}
    F2 = {"F2-2of3": (1.5, dict.fromkeys(["FR", "QW", "SA"], 1.0), 2),
          "F2-3of3": (2.5, dict.fromkeys(["FR", "QW", "SA"], 1.0), 3),
          "F2-2of4": (1.5, dict.fromkeys(["FR", "QW", "SA", "SV"], 1.0), 2),
          "F2-3of4": (2.5, dict.fromkeys(["FR", "QW", "SA", "SV"], 1.0), 3)}
    return {"f1": F1, "f2": F2}


V4, V5 = ["MOSS", "FR", "QW", "SA"], ["MOSS", "FR", "QW", "SA", "SV"]


def f3_specs(sessions):
    out = {}
    for vn, vs in (("V4", V4), ("V5", V5)):
        rk = ranks(vs, sessions)
        n = len(vs)
        for sch, f in (("lin", lambda r: float(n + 1 - r)), ("inv", lambda r: 1.0 / r)):
            w = {v: f(rk[v]) for v in vs}
            out[f"F3-{vn}-{sch}"] = (w["MOSS"], {v: w[v] for v in vs if v != "MOSS"}, 1)
    return out


def build_variants(fam, specs, keys=RECS):
    variants = defaultdict(dict)
    for k in keys:
        anc = list(E.load(ANCHOR, k))
        idx = E.b_targets(k)
        need = sorted({v for (_, w, _) in specs.values() for v in w})
        tx = voter_texts(k, need)
        for c, (wa, w, km) in specs.items():
            variants[c][k] = E.with_texts(anc, fuse(k, idx, tx, wa, w, km), f"{fam}__{c}", r7a=c, w_anchor=wa,
                                          weights=w, k_min=km)
    return dict(variants)


def adopted_scores():
    sc = E.score_many([(ADOPTED, k, list(E.load(ADOPTED, k))) for k in RECS])
    return {k: (100 * sc[(ADOPTED, k)][0], 100 * sc[(ADOPTED, k)][1]) for k in RECS}


def in_sample_oracle(variants):
    return [dict(cfg=c, recording=k, **E.oracle_changes(k, list(E.load(ANCHOR, k)), per[k]))
            for c, per in variants.items() for k in RECS]


def run_family(fam, variants):
    rows, grid, sel = E.evaluate_family(fam, variants)
    return {"rows": rows, "grid": grid, "sel": sel, "oracle_in_sample": in_sample_oracle(variants)}


def r7a():
    res = {}
    for f, specs in r7a_specs().items():
        fam = f"{PREFIX}__{f}"
        res[fam] = run_family(fam, build_variants(fam, specs))
        res[fam]["specs"] = {c: [wa, w, km] for c, (wa, w, km) in specs.items()}
        print(fam, res[fam]["sel"], flush=True)
    # F3: in-sample with all-session ranks; LOSO with per-fold training-session ranks
    fam = f"{PREFIX}__f3"
    specs_all = f3_specs(list(SESSIONS))
    var_all = build_variants(fam, specs_all)
    rows, grid, _ = E.evaluate_family(fam, var_all, write=True, oracle=False)
    rows = [r for r in rows if r["kind"] == "in-sample"]
    sel, fold_specs, loso_rows = {}, {}, []
    lname = f"{fam}__loso"
    for s in SESSIONS:
        tr = [x for x in SESSIONS if x != s]
        sp = f3_specs(tr)
        fold_specs[s] = {c: [wa, w, km] for c, (wa, w, km) in sp.items()}
        if sp == specs_all:
            g = grid
            vfold = var_all
        else:
            vfold = build_variants(f"{fam}-fold{s}", sp)
            sc = E.score_many([(f"{fam}-fold{s}__{c}", k, list(per[k])) for c, per in vfold.items() for k in RECS])
            g = {c: {k: sc[(f"{fam}-fold{s}__{c}", k)][0] for k in RECS} for c in vfold}
        trk = [k for k in RECS if split_recording(k)[0] != s]
        params = list(sp)
        c = min(params, key=lambda p: (np.mean([g[p][k] for k in trk]), params.index(p)))
        sel[s] = c
        for k in RECS:
            if split_recording(k)[0] != s:
                continue
            hs = [h.replace(system=lname) for h in vfold[c][k]]
            write_jsonl(hs, HYPS_ROOT / lname / f"{k}.jsonl")
            sc1 = E.score_many([(lname, k, hs)], jobs=1)[(lname, k)]
            ns, nc = E.change_stats(E.load(ANCHOR, k), hs)
            r = dict(family=fam, system=lname, cfg=c, kind="LOSO", recording=k, device=split_recording(k)[1],
                     session=s, cpCER=100 * sc1[0], CER=100 * sc1[1], n_seg_changed=ns, chars_changed=nc)
            r.update(E.oracle_changes(k, list(E.load(ANCHOR, k)), hs))
            loso_rows.append(r)
    res[fam] = {"rows": rows + loso_rows, "grid": grid, "sel": sel, "oracle_in_sample": in_sample_oracle(var_all),
                "specs": {c: [wa, w, km] for c, (wa, w, km) in specs_all.items()}, "fold_specs": fold_specs}
    print(fam, sel, flush=True)
    write_json(OUT / "r7a.json", res)


# ===================================================================== R7-B ====
def r7b():
    fam = f"{PREFIX}__ovldom"
    variants = defaultdict(dict)
    check = {}
    for k in RECS:
        anc = list(E.load(ANCHOR, k))
        clean = E.b_targets(k)
        tx = {v: {**cand(VOTER_MODEL[v], k, "clean"), **cand(VOTER_MODEL[v], k, "ovl80")} for v in ("FR", "QW")}
        base_new = fuse(k, clean, tx, 1.5, {"FR": 1.0, "QW": 1.0}, 1)
        # reproduces the adopted system exactly on the clean set
        adopted = E.load(ADOPTED, k)
        rebuilt = E.with_texts(anc, base_new, "x")
        check[k] = sum(a.text != b.text for a, b in zip(adopted, rebuilt))
        for thr, c in ((0.8, "B-dom80"), (0.9, "B-dom90")):
            ov = ovl_targets(k, thr)
            new = {**base_new, **fuse(k, ov, tx, 1.5, {"FR": 1.0, "QW": 1.0}, 1)}
            variants[c][k] = E.with_texts(anc, new, f"{fam}__{c}", r7b=c, dom_thr=thr)
    print("adopted reproduction mismatches per recording:", check, flush=True)
    assert all(v == 0 for v in check.values()), check
    res = run_family(fam, dict(variants))
    # ORACLE split: changes on the added overlapped segments only (vs the adopted system)
    split = []
    for c, per in variants.items():
        for k in RECS:
            adopted = list(E.load(ADOPTED, k))
            split.append(dict(cfg=c, recording=k, n_added_segs=len(ovl_targets(k, 0.8 if c == "B-dom80" else 0.9)),
                              **E.oracle_changes(k, adopted, per[k])))
    res["oracle_vs_adopted"] = split
    res["adopted_check"] = check
    write_json(OUT / "r7b.json", {fam: res})
    print(res["sel"])


# ===================================================================== report ====
THR = (32.22, 32.22)


def verdict(loso_rows, base):
    d1, r1 = E._mean(loso_rows, "D1"), E._mean(loso_rows, "R1")
    worst = max(r["cpCER"] - base[r["recording"]][0] for r in loso_rows)
    ok = d1 <= THR[0] + 1e-9 and r1 <= THR[1] + 1e-9 and worst <= 0.3 + 1e-9
    return ok, d1, r1, worst


def family_tables(fam, data, base, lines, csv_rows, title):
    import pandas as pd
    rows = data["rows"]
    ins = [r for r in rows if r["kind"] == "in-sample"]
    loso = [r for r in rows if r["kind"] == "LOSO"]
    orc = pd.DataFrame(data.get("oracle_in_sample", []))
    t = []
    for c in dict.fromkeys(r["cfg"] for r in ins):
        rr = [r for r in ins if r["cfg"] == c]
        d = dict(cfg=c, D1=E._mean(rr, "D1"), R1=E._mean(rr, "R1"), CER_D1=E._mean(rr, "D1", "CER"),
                 CER_R1=E._mean(rr, "R1", "CER"))
        for r in rr:
            d[r["recording"].replace("2026", "")] = r["cpCER"]
        d["worst_vs_adopted"] = max(r["cpCER"] - base[r["recording"]][0] for r in rr)
        d["seg_changed"] = sum(r["n_seg_changed"] for r in rr)
        d["chars_changed"] = sum(r["chars_changed"] for r in rr)
        if len(orc):
            o = orc[orc.cfg == c]
            d["O_impr/worse"] = f"{int(o.o_improved.sum())}/{int(o.o_worse.sum())}"
            d["O_net_err"] = int(o.o_net.sum())
            ch = int(o.o_changed.sum())
            d["O_acc"] = (ch - int(o.o_net.sum())) / (2 * ch) if ch else float("nan")
        t.append(d)
    lines += [f"#### {title}: in-sample, all configs (cpCER %, per recording; changes vs the round-4 text anchor; "
              "O_* = ORACLE dev)", "", md_table(pd.DataFrame(t)), ""]
    if "specs" in data:
        lines += ["Config specs (MOSS weight, voter weights, k_min): " + "; ".join(
            f"`{c}` = {v[0]:g}, {{{', '.join(f'{a}: {b:g}' for a, b in v[1].items())}}}, {v[2]}"
            for c, v in data["specs"].items()), ""]
    ok, d1, r1, worst = verdict(loso, base)
    lt = []
    for r in loso:
        lt.append(dict(recording=r["recording"], selected=r["cfg"], cpCER=r["cpCER"], adopted=base[r["recording"]][0],
                       delta=r["cpCER"] - base[r["recording"]][0], CER=r["CER"], adopted_CER=base[r["recording"]][1],
                       seg_changed=r["n_seg_changed"], chars_changed=r["chars_changed"],
                       O_impr=r.get("o_improved"), O_worse=r.get("o_worse"), O_net_err=r.get("o_net")))
    lines += [f"#### {title}: LOSO composite (`hyps/{fam}__loso`)", "", md_table(pd.DataFrame(lt)), "",
              f"LOSO mean: **D1 {d1:.2f} / R1 {r1:.2f}** (adopted 32.22 / 32.22); worst recording vs adopted "
              f"{worst:+.2f} pp → **{'ADOPT' if ok else 'NOT ADOPTED'}**.", ""]
    for r in rows:
        csv_rows.append(dict(r, family=fam))
    return ok, d1, r1, worst


def gpu_summary():
    g = [json.loads(l) for l in (OUT / "gpu_runs.jsonl").read_text("utf-8").splitlines() if l.strip()]
    agg = defaultdict(lambda: dict(runs=0, segs=0, audio_s=0.0, wall_s=0.0, proc_s=0.0, peak=0.0))
    for x in g:
        a = agg[(x["model"], x["set"], "smoke" if x.get("limit") else "full")]
        a["runs"] += 1; a["segs"] += x["n_segs"]; a["audio_s"] += x.get("audio_s", 0); a["wall_s"] += x.get("wall_s", 0)
        a["proc_s"] += x.get("process_wall_s", 0); a["peak"] = max(a["peak"], x.get("peak_mem_gb", 0))
    return [dict(model=m, set=s, kind=kd, runs=a["runs"], segs=a["segs"], audio_min=a["audio_s"] / 60,
                 decode_min=a["wall_s"] / 60, process_min=a["proc_s"] / 60,
                 RTF=a["wall_s"] / max(1, a["audio_s"]), peak_alloc_gb=a["peak"]) for (m, s, kd), a in agg.items()]


def report():
    import pandas as pd
    base = adopted_scores()
    lines = ["# R7 — more / stronger voters for the clean-segment char-ROVER (R7-A) and the overlapped extension (R7-B)", ""]
    interp = (OUT / "interpretation.md").read_text("utf-8") if (OUT / "interpretation.md").exists() else ""
    lines += [interp, ""]
    lines += ["## Adopted best (comparison point)", "", md_table(pd.DataFrame(
        [dict(recording=k, cpCER=base[k][0], CER=base[k][1]) for k in RECS])), ""]
    lines += ["## Install facts and GPU", "", (OUT / "install.md").read_text("utf-8") if (OUT / "install.md").exists() else "",
              "", md_table(pd.DataFrame(gpu_summary())), ""]
    sc = json.loads((OUT / "segcer.json").read_text("utf-8"))
    lines += ["## Speaker-agnostic CER on the clean-segment set (ORACLE/dev; anchor segments overlapping no other segment, "
              "≥ 1 s; reference chars in the segment's time span; MOSS = anchor beam2 text)", "",
              md_table(pd.DataFrame(sc["table"])), "",
              "Voter ranks used by F3 (1 = best): " + "; ".join(f"{k}: {v}" for k, v in sc["ranks"].items()), ""]
    csv_rows, verdicts = [], {}
    a = json.loads((OUT / "r7a.json").read_text("utf-8"))
    lines += ["## R7-A families", ""]
    for fam, title in ((f"{PREFIX}__f1", "F1 rover3 with the new model"), (f"{PREFIX}__f2", "F2 k-of-n against MOSS"),
                       (f"{PREFIX}__f3", "F3 CER-rank weights")):
        verdicts[title] = family_tables(fam, a[fam], base, lines, csv_rows, title)
        if "fold_specs" in a[fam]:
            same = all(v == a[fam]["specs"] for v in a[fam]["fold_specs"].values())
            lines += [f"F3 fold weights {'identical to the all-session weights in every fold' if same else 'differ by fold: ' + json.dumps(a[fam]['fold_specs'])}; "
                      f"selections {a[fam]['sel']}.", ""]
    b = json.loads((OUT / "r7b.json").read_text("utf-8"))[f"{PREFIX}__ovldom"]
    lines += ["## R7-B overlapped segments with a dominant Nemotron speaker", "",
              f"Adopted system reproduced exactly on the clean set before extension (mismatching segments per recording: "
              f"{b['adopted_check']}).", ""]
    verdicts["R7-B dominated-overlap extension"] = family_tables(f"{PREFIX}__ovldom", b, base, lines, csv_rows, "R7-B")
    ov = pd.DataFrame(b["oracle_vs_adopted"])
    ov["O_acc"] = (ov.o_changed - ov.o_net) / (2 * ov.o_changed.clip(lower=1))
    lines += ["#### R7-B: ORACLE accuracy of the changes on the added overlapped segments only (vs the adopted system)", "",
              md_table(ov), ""]
    lines += ["## Verdicts (rule: family LOSO ≤ 32.22 / 32.22 and no recording worse than the adopted best by > 0.3 pp)", "",
              md_table(pd.DataFrame([dict(experiment=k, LOSO_D1=v[1], LOSO_R1=v[2], worst_rec_delta=v[3],
                                          verdict="ADOPT" if v[0] else "NOT ADOPTED") for k, v in verdicts.items()])), ""]
    pre = (OUT / "PREREG.md").read_text("utf-8")
    lines += ["## Pre-registration (verbatim, written before scoring)", "", pre.split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", "utf-8")
    pd.DataFrame(csv_rows).to_csv(OUT / "results.csv", index=False)
    write_json(OUT / "verdicts.json", {k: [bool(v[0]), float(v[1]), float(v[2]), float(v[3])] for k, v in verdicts.items()})
    print("\n".join(lines[-40:-25]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gpu", "segcer", "r7a", "r7b", "report", "sets"])
    ap.add_argument("--model", nargs="+", default=[])
    ap.add_argument("--keys", nargs="*", default=None)
    ap.add_argument("--set", default="clean", choices=["clean", "ovl80"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "gpu":
        for m in a.model:
            for k in a.keys or RECS:
                run_worker(m, k, a.set, a.limit)
    elif a.cmd == "sets":
        for k in RECS:
            hs = E.load(ANCHOR, k)
            c = E.b_targets(k)
            o8, o9 = ovl_targets(k, 0.8), ovl_targets(k, 0.9)
            n_ovl = sum(1 for i, f in enumerate(CS.clean_flags(list(hs))) if not f and hs[i].dur >= 1.0)
            print(k, "clean", len(c), "ovl>=1s", n_ovl, "dom80", len(o8), "dom90", len(o9),
                  "audio_s clean %.0f ovl80 %.0f" % (sum(hs[i].dur for i in c), sum(hs[i].dur for i in o8)))
    else:
        globals()[a.cmd.replace("-", "_")]()


if __name__ == "__main__":
    main()
