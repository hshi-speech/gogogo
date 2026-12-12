"""Phase 2 round 15: fusion of complete pipelines (P0 adopted, P1 Nemotron-segmented cascade, P2 chunk600 re-linked
MOSS, P3 VibeVoice v2, P4 Phase-1 best cascade). Pre-registration: results/phase2/pipeline_fusion/PREREG.md.

Library reuse (nothing modified): asr_ens (nemo_of / candidates / align / vote / b_targets / oracle_changes /
WORKER_BATCH), asr_ens2 (ovl_targets / cand), ovl_retx (extract_info / load), fe_fusion (top_edits / apply / prec_table /
medoid_rover / full_rows), fe_fusion2.err_sets, r14 (a_seg inputs), diar_guided (diar / read_rttm), clean_seg_asr
(MODELS / WORKERS / wait_gpu / semiglobal / loso_shared), ovl_tse.ref_text_in, p2score. References only in `dev_*` /
`oracle_*` functions and the scorer.

    .venv/bin/python -m mtasr.ensemble.pipeline_fusion gpu --key K --model M   # P1 ASR, one recording / process
    .venv/bin/python -m mtasr.ensemble.pipeline_fusion gpu-all
    .venv/bin/python -m mtasr.ensemble.pipeline_fusion p1        # standalone P1 hyps + scores
    .venv/bin/python -m mtasr.ensemble.pipeline_fusion a         # dev + families (i) / (ii)
    .venv/bin/python -m mtasr.ensemble.pipeline_fusion b
    .venv/bin/python -m mtasr.ensemble.pipeline_fusion c
    .venv/bin/python -m mtasr.ensemble.pipeline_fusion report
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT, WAV16_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, Hyp, read_jsonl, write_jsonl, split_recording, \
    recordings, load_reference
from . import asr_ens as E
from . import clean_seg_asr as CS

OUT = RESULTS_ROOT / "phase2" / "pipeline_fusion"
ASR_DIR = OUT / "asr" / "nemo_seg"
NEMO = "nemotron3"
RTTM = RESULTS_ROOT / "phase2" / "diar_guided" / "rttm" / NEMO
MIN_SEG = 0.6
PAD = 0.2
NEED_GB = 10.0
RECS = recordings()
P1_MODELS = ["fireredasr2", "qwen3asr"]


# ============================================================================ P1: segments + ASR ====
@functools.lru_cache(maxsize=None)
def p1_segments(key):
    """[(start, end, spk)] of the Nemotron RTTM, duration >= MIN_SEG, time order."""
    from .diar_guided import read_rttm
    segs = [(a, b, s) for a, b, s in read_rttm(RTTM / f"{key}.rttm") if b - a >= MIN_SEG]
    return tuple(sorted(segs))


def p1_sig(key):
    return [[i, round(a, 3), round(b, 3), s] for i, (a, b, s) in enumerate(p1_segments(key))]


def p1_cache(model, key):
    return ASR_DIR / model / f"{key}.json"


def p1_cached(model, key):
    p = p1_cache(model, key)
    return p.exists() and json.loads(p.read_text("utf-8")).get("sig") == p1_sig(key)


def log_gpu(rec):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_p1(model, key):
    if p1_cached(model, key):
        print(f"[pf] {model} {key}: cached", flush=True)
        return
    cfg = CS.MODELS[model]
    sess, dev = split_recording(key)
    wav = str(WAV16_ROOT / sess / f"{dev}.wav")
    segs = p1_segments(key)
    tmp = ASR_DIR / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{model}-{key}-in.json", tmp / f"{model}-{key}-out.json"
    inp.write_text(json.dumps({"pad": PAD, "items": [{"id": str(i), "wav": wav, "start": a, "end": b}
                                                     for i, (a, b, _) in enumerate(segs)]}), "utf-8")
    waited = CS.wait_gpu(NEED_GB)
    mb, ma = E.WORKER_BATCH[model]
    cmd = [str(cfg["py"]), "-I", str(CS.WORKERS / cfg["worker"]), "--in", str(inp), "--out", str(out),
           "--model_dir", str(cfg["model_dir"]), "--max_batch", str(mb), "--max_audio_s", str(ma)]
    print("[pf] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(CS.WORKERS))
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    items = {it["id"]: {"text": it["text"], "confidence": it["confidence"]} for it in res["items"]}
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=cfg["hf"], rev=cfg["rev"])
    write_json(p1_cache(model, key), {"sig": p1_sig(key), "items": items, "meta": meta, "pad": PAD})
    log_gpu({"model": model, "key": key, "n_segs": len(segs), **meta})


def cmd_gpu_all():
    for model in P1_MODELS:
        for key in RECS:
            if p1_cached(model, key):
                continue
            subprocess.run([sys.executable, "-m", "mtasr.ensemble.pipeline_fusion", "gpu", "--key", key, "--model",
                            model], check=True, cwd=str(PROJECT_ROOT))


@functools.lru_cache(maxsize=None)
def p1_texts(model, key):
    c = json.loads(p1_cache(model, key).read_text("utf-8"))
    assert c["sig"] == p1_sig(key), (model, key)
    return tuple(c["items"][str(i)]["text"] or "" for i in range(len(p1_segments(key))))


# ============================================================================ common ====
ADOPTED = "moss-r14a__V7-F2-w3"
ADOPTED_LOSO = {"D1": 31.29, "R1": 31.54}
PREFIX = "moss-pf2"
GATE_PREC = 0.55
P2_SYS = "moss-chunk600-nemolink__hung+c0.05"
P3_SYS = "vibevoice_asr-v2"
P4_SYS = "doverlap-S1-exclusive__sensevoice__none"
PIPES = ["P1-FR", "P1-QW", "P2", "P3", "P4"]
PIPE_SYS = {"P2": P2_SYS, "P3": P3_SYS, "P4": P4_SYS}
CLASSES = ["C", "D", "S"]
toks = E.toks


@functools.lru_cache(maxsize=None)
def adopted(key):
    hs = tuple(read_jsonl(HYPS_ROOT / ADOPTED / f"{key}.jsonl"))
    r4 = E.load(E.ANCHOR, key)
    assert len(hs) == len(r4) and all(a.speaker == b.speaker and abs(a.start - b.start) < 1e-6
                                      for a, b in zip(hs, r4)), key
    return hs


@functools.lru_cache(maxsize=None)
def anchor_nemo(key):
    return tuple(E.nemo_of(E.ANCHOR, key))


@functools.lru_cache(maxsize=None)
def classes(key):
    from . import asr_ens2 as E2
    from . import ovl_retx as RX
    c = {"C": list(E.b_targets(key)), "D": list(E2.ovl_targets(key, 0.8)), "S": list(RX.extract_info(key)[0])}
    assert not (set(c["C"]) & set(c["D"])) and not (set(c["S"]) & (set(c["C"]) | set(c["D"])))
    return c


def base_chars(key, i):
    return toks(E.load(E.ANCHOR, key)[i].text)


@functools.lru_cache(maxsize=None)
def pipe_segs(p, key):
    """Time-ordered (segs, nemotron column per seg) of a pipeline."""
    from .diar_guided import diar
    if p in ("P1-FR", "P1-QW"):
        model = "fireredasr2" if p == "P1-FR" else "qwen3asr"
        sess, dev = split_recording(key)
        spk = diar(NEMO, key).speakers
        tx = p1_texts(model, key)
        segs = [Hyp(sess, dev, s, a, b, t, None, p) for (a, b, s), t in zip(p1_segments(key), tx)]
        nm = [spk.index(h.speaker) for h in segs]
    else:
        hs = list(E.load(PIPE_SYS[p], key))
        n = E.nemo_of(PIPE_SYS[p], key)
        o = sorted(range(len(hs)), key=lambda i: hs[i].start)
        segs, nm = [hs[i] for i in o], [n[i] for i in o]
    return tuple(segs), tuple(nm)


def cands_for(p, key, spans):
    """spans: [(a, b, n)] -> list of chars or None (abstain)."""
    segs, nm = pipe_segs(p, key)
    starts = [h.start for h in segs]
    maxdur = max((h.end - h.start for h in segs), default=0.0)
    return [E.candidates(a, b, n, list(segs), list(nm), starts, maxdur) for a, b, n in spans]


@functools.lru_cache(maxsize=None)
def pipe_cand(p, key):
    """{i: chars or None} for every anchor segment in C | D | S; reason dict."""
    anc = E.load(E.ANCHOR, key)
    an = anchor_nemo(key)
    ids = sorted(i for c in CLASSES for i in classes(key)[c])
    cs = cands_for(p, key, [(anc[i].start, anc[i].end, an[i]) for i in ids])
    out = dict(zip(ids, cs))
    why = {i: ("anchor_unmapped" if an[i] is None else ("covered" if out[i] is not None else "no_segment"))
           for i in ids}
    return out, why


def mapping_diag(p, key):
    segs, nm = pipe_segs(p, key)
    nch = [len(toks(h.text)) for h in segs]
    return dict(pipeline=p, recording=key, n_segs=len(segs), n_speakers=len({h.speaker for h in segs}),
                chars_on_mapped=sum(c for c, n in zip(nch, nm) if n is not None) / max(1, sum(nch)))


@functools.lru_cache(maxsize=None)
def old_texts_cd(key):
    from . import asr_ens2 as E2
    return {v: {**E2.cand(E2.VOTER_MODEL[v], key, "clean"), **E2.cand(E2.VOTER_MODEL[v], key, "ovl80")}
            for v in ("FR", "QW")}


def old_voters(key, i, cls):
    """[(name, chars)] of the existing (adopted) voters; C/D: FR, QW (missing = empty, adopted rule);
    S: 6 front-end voters + VV (non-abstaining)."""
    if cls in ("C", "D"):
        t = old_texts_cd(key)
        return [(v, toks(t[v].get(i, ""))) for v in ("FR", "QW")]
    from . import fe_fusion as FF
    from . import r14
    vs = FF.seg_voters("v6", key, i)
    vv = r14.vv_info(key)[0][i]
    return vs + ([("VV", vv)] if vv is not None else [])


# ============================================================================ P1 standalone ====
P1_HYPS = {"fireredasr2": "nemo-cascade__fireredasr2", "qwen3asr": "nemo-cascade__qwen3asr"}


def cmd_p1():
    sess_dev = {k: split_recording(k) for k in RECS}
    for model, name in P1_HYPS.items():
        for k in RECS:
            s, d = sess_dev[k]
            hs = [Hyp(s, d, spk, a, b, t, None, name, {"rttm": f"nemotron3/{k}.rttm", "asr": model, "pad": PAD})
                  for (a, b, spk), t in zip(p1_segments(k), p1_texts(model, k)) if toks(t)]
            write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
    sc = score_many([(name, k, list(read_jsonl(HYPS_ROOT / name / f"{k}.jsonl"))) for name in P1_HYPS.values()
                     for k in RECS])
    write_json(OUT / "p1_scores.json", {n: {k: sc[(n, k)] for k in RECS} for n in P1_HYPS.values()})
    subprocess.run([sys.executable, "scripts/score_systems.py", "--out", str(OUT / "scored" / "p1"), "--title",
                    "P1 Nemotron-segmented cascade (standalone)", *P1_HYPS.values()], check=True,
                   cwd=str(PROJECT_ROOT))


# ============================================================================ dev (ORACLE) ====
@functools.lru_cache(maxsize=None)
def oracle_own(key, ctx):
    """ORACLE: own-speaker reference chars in [start-ctx, end+ctx] for C | D | S segments (speaker = cpCER assignment
    of the B-dom80 anchor, as ovl_retx.oracle_targets; identical to it on S)."""
    from . import ovl_retx as RX
    from . import ovl_tse as OT
    from . import p2score as P
    hs = RX.load(RX.ANCHOR, key)
    asg = P.score("ovlretx-oracle", key, list(hs), fast=True)["speaker_assignment"]
    inv = {h: r for r, h in asg.items() if h is not None}
    R = defaultdict(list)
    for u in load_reference(key):
        R[u.speaker].append(u)
    out = {}
    for c in CLASSES:
        for i in classes(key)[c]:
            r = inv.get(hs[i].speaker)
            out[i] = list(OT.ref_text_in(R[r], max(0.0, hs[i].start - ctx), hs[i].end + ctx)) if r else []
    return out


def dev_cer_rows():
    from . import fe_fusion2 as FF2
    rows, errs = [], defaultdict(set)      # errs[(cls, voter)] = set of (key, i, err)
    for k in RECS:
        tg = oracle_own(k, 0.0)
        pc = {p: pipe_cand(p, k) for p in PIPES}
        for cls in CLASSES:
            for i in classes(k)[cls]:
                r = tg[i]
                hyp = {"MOSS": base_chars(k, i), **dict(old_voters(k, i, cls))}
                for p in PIPES:
                    c = pc[p][0][i]
                    if c is not None and not (cls == "S" and p == "P3"):
                        hyp[p] = c
                row = dict(recording=k, cls=cls, i=i, n_ref=len(r))
                for p in PIPES:
                    row[f"why_{p}"] = pc[p][1][i]
                for n, h in hyp.items():
                    row[n] = Levenshtein.distance(h, r)
                    errs[(cls, n)] |= {(k, i, *x) for x in FF2.err_sets(h, r)[0]}
                rows.append(row)
    return rows, errs


def dev_jaccard(rows, errs):
    """J_same between each new pipeline and each old voter (and MOSS), restricted to the new pipeline's covered
    segments of the class."""
    out = []
    for cls in CLASSES:
        olds = ["MOSS", "FR", "QW"] if cls != "S" else ["MOSS", "FR_raw", "FR_tse", "FR_sep", "QW_raw", "QW_tse",
                                                        "QW_sep", "VV"]
        news = [p for p in PIPES if not (cls == "S" and p == "P3")]
        allv = olds + news
        for p in news:
            cov = {(r["recording"], r["i"]) for r in rows if r["cls"] == cls and r.get(p) is not None
                   and not (isinstance(r.get(p), float) and np.isnan(r[p]))}
            sets = {v: {e for e in errs[(cls, v)] if (e[0], e[1]) in cov} for v in allv}
            for v in allv:
                if v == p:
                    continue
                a, b = sets[p], sets[v]
                out.append(dict(cls=cls, pipeline=p, other=v, n_cov=len(cov),
                                J_same=len(a & b) / max(1, len(a | b))))
    return out


def seg_align(base, named):
    return [(n, *E.align(base, c)) for n, c in named]


NEW_GROUPS = {"P1-FR": ["P1-FR"], "P1-QW": ["P1-QW"], "P1": ["P1-FR", "P1-QW"], "P2": ["P2"], "P3": ["P3"],
              "P4": ["P4"]}

# configs: name -> (class set, extra pipelines, MOSS weight)
CONFIGS = {
    "CD-P3-w1.5": ("CD", ["P3"], 1.5), "CD-P3-w2": ("CD", ["P3"], 2.0),
    "CD-P1-w1.5": ("CD", ["P1-FR", "P1-QW"], 1.5), "CD-P1-w2": ("CD", ["P1-FR", "P1-QW"], 2.0),
    "CD-P1P3-w1.5": ("CD", ["P1-FR", "P1-QW", "P3"], 1.5), "CD-P1P3-w2": ("CD", ["P1-FR", "P1-QW", "P3"], 2.0),
    "S-V7+P1-w3": ("S", ["P1-FR", "P1-QW"], 3.0), "S-V7+P2-w3": ("S", ["P2"], 3.0),
}
FAMILIES = {"CD": [c for c in CONFIGS if c.startswith("CD-")], "S": [c for c in CONFIGS if c.startswith("S-")]}
CHECKS = {"CHK-CD-w1.5": ("CD", [], 1.5), "CHK-S-V7-w3": ("S", [], 3.0)}


def seg_config_out(key, i, cls, extra, w, pc):
    base = base_chars(key, i)
    vs = old_voters(key, i, cls)
    vs = vs + [(p, pc[p][0][i]) for p in extra if pc[p][0][i] is not None]
    return E.vote(base, [(f, ins, 1.0) for _, f, ins in seg_align(base, vs)], w, 1, False)


def config_texts(key, cfg):
    cs, extra, w = {**CONFIGS, **CHECKS}[cfg]
    pc = {p: pipe_cand(p, key) for p in PIPES}
    cl = ["C", "D"] if cs == "CD" else ["S"]
    return {i: seg_config_out(key, i, c, extra, w, pc) for c in cl for i in classes(key)[c]}


def dev_prec_rows():
    """ORACLE/dev: precision-by-support (k_old x new supports) per class and new group; config precision."""
    rows = []
    for k in RECS:
        tw = oracle_own(k, 1.0)
        pc = {p: pipe_cand(p, k) for p in PIPES}
        cfg_out = {c: config_texts(k, c) for c in [*CONFIGS, *CHECKS]}
        for cls in CLASSES:
            for i in classes(k)[cls]:
                base = base_chars(k, i)
                w = tw[i]
                e0 = CS.semiglobal(base, w)

                def rec(var, new):
                    new = list(new)
                    if new == base:
                        return
                    rows.append(dict(recording=k, cls=cls, i=i, var=var, changed=Levenshtein.distance(base, new),
                                     net=CS.semiglobal(new, w) - e0))
                from . import fe_fusion as FF
                old = seg_align(base, old_voters(k, i, cls))
                rec("old-only|plurality-any", FF.apply(base, FF.top_edits(base, old)))
                for g, members in NEW_GROUPS.items():
                    if cls == "S" and g == "P3":
                        continue
                    new = seg_align(base, [(p, pc[p][0][i]) for p in members if pc[p][0][i] is not None])
                    if not new:
                        continue
                    cells = defaultdict(list)
                    for e in FF.top_edits(base, old + new):
                        ko = sum(1 for n in e[3] if n not in members)
                        cells[(ko, any(n in members for n in e[3]))].append(e)
                    for (ko, v), es in cells.items():
                        rec(f"{g}|k_old={ko}|new={int(v)}", FF.apply(base, es))
                for c, (cs, _, _) in {**CONFIGS, **CHECKS}.items():
                    if cls in (["C", "D"] if cs == "CD" else ["S"]):
                        rec(f"cfg:{c}", cfg_out[c][i])
    return rows


def prec_table(df):
    import pandas as pd
    out = []
    groups = [(f"{c}|{k}", df[(df.cls == c) & (df.recording == k)]) for c in CLASSES for k in RECS]
    groups += [(f"{c}|pooled", df[df.cls == c]) for c in CLASSES]
    groups += [("CD|pooled", df[df.cls.isin(["C", "D"])])]
    groups += [(f"CD|{k}", df[df.cls.isin(["C", "D"]) & (df.recording == k)]) for k in RECS]
    groups += [(f"{c}|{d}", df[(df.cls == c) & df.recording.str.endswith(d)]) for c in CLASSES for d in DEVICES]
    for name, g in groups:
        a = g.groupby("var").agg(changed=("changed", "sum"), net=("net", "sum"), n_seg=("i", "size"))
        for var, r in a.iterrows():
            out.append(dict(group=name, var=var, n_seg=int(r.n_seg), changed=int(r.changed), net=int(r.net),
                            prec=(r.changed - r.net) / (2 * r.changed) if r.changed else float("nan")))
    return pd.DataFrame(out)


# ============================================================================ scoring ====
def build_hyps(key, new, name, **prov):
    out = []
    for i, h in enumerate(adopted(key)):
        t = new.get(i)
        if t is not None and list(t) != toks(h.text):
            out.append(h.replace(text="".join(t), system=name, provenance={**(h.provenance or {}), **prov,
                                                                            "pf2_orig_text": h.text}))
        else:
            out.append(h.replace(system=name))
    return out


def _score_task(args):
    from . import p2score as P
    name, key, hyps = args
    m = P.score(name, key, hyps)
    return name, key, {x: (100 * m[x] if m.get(x) is not None else None) for x in
                       ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "CER", "DER")}


def score_many(items, jobs=12):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(jobs) as ex:
        return {(n, k): m for n, k, m in ex.map(_score_task, items, chunksize=1)}


def change_vs_adopted(key, hyps):
    ad = adopted(key)
    if len(hyps) != len(ad):          # union (C): changes = inserted segments
        ins = [h for h in hyps if (h.provenance or {}).get("pf2_union")]
        return dict(seg_changed=len(ins), chars_changed=sum(len(toks(h.text)) for h in ins))
    seg = ch = 0
    for a, h in zip(ad, hyps):
        if toks(a.text) != toks(h.text):
            seg += 1
            ch += Levenshtein.distance(toks(a.text), toks(h.text))
    return dict(seg_changed=seg, chars_changed=ch)


def family_eval(fam, variants, kinds=None):
    """variants {cfg: {key: hyps}} -> rows for in-sample configs + LOSO composite (written to hyps/)."""
    items = [(f"{PREFIX}__{c}", k, per[k]) for c, per in variants.items() for k in RECS]
    sc = score_many(items)
    rows = []
    for c, per in variants.items():
        for k in RECS:
            write_jsonl(per[k], HYPS_ROOT / f"{PREFIX}__{c}" / f"{k}.jsonl")
            rows.append(dict(family=fam, kind="in-sample", system=f"{PREFIX}__{c}", cfg=c, recording=k,
                             **sc[(f"{PREFIX}__{c}", k)], **change_vs_adopted(k, per[k])))
    grid = {c: {k: sc[(f"{PREFIX}__{c}", k)]["cpCER"] for k in RECS} for c in variants}
    sel = CS.loso_shared(grid)
    name = f"{PREFIX}__loso-{fam}"
    per = {}
    for k in RECS:
        c = sel[split_recording(k)[0]]
        per[k] = [h.replace(system=name) for h in variants[c][k]]
        write_jsonl(per[k], HYPS_ROOT / name / f"{k}.jsonl")
        r = dict(family=fam, kind="LOSO", system=name, cfg=c, recording=k, **sc[(f"{PREFIX}__{c}", k)],
                 **change_vs_adopted(k, per[k]))
        if len(per[k]) == len(adopted(k)):
            r.update(E.oracle_changes(k, list(adopted(k)), per[k]))
        rows.append(r)
    return rows, sel, per


@functools.lru_cache(maxsize=None)
def adopted_scores():
    sc = score_many([(ADOPTED, k, list(adopted(k))) for k in RECS])
    return {k: sc[(ADOPTED, k)] for k in RECS}


def rule(rows):
    lo = [r for r in rows if r["kind"] == "LOSO"]
    ad = adopted_scores()
    m = {d: float(np.mean([r["cpCER"] for r in lo if r["recording"].endswith(d)])) for d in DEVICES}
    worst = max(r["cpCER"] - ad[r["recording"]]["cpCER"] for r in lo)
    ok = m["D1"] <= ADOPTED_LOSO["D1"] + 1e-9 and m["R1"] <= ADOPTED_LOSO["R1"] + 1e-9 and worst <= 0.3 + 1e-9
    return dict(D1=m["D1"], R1=m["R1"], worst=worst, passed=ok)


def cmd_a():
    import pandas as pd
    od = OUT / "a"
    od.mkdir(parents=True, exist_ok=True)
    # mapping / abstention diagnostics
    diag = [mapping_diag(p, k) for p in PIPES for k in RECS]
    ab = []
    for p in PIPES:
        for k in RECS:
            pc, why = pipe_cand(p, k)
            for cls in CLASSES:
                ids = classes(k)[cls]
                ab.append(dict(pipeline=p, recording=k, cls=cls, n=len(ids),
                               anchor_unmapped=sum(why[i] == "anchor_unmapped" for i in ids),
                               no_segment=sum(why[i] == "no_segment" for i in ids),
                               abstain_rate=sum(why[i] != "covered" for i in ids) / max(1, len(ids))))
    # P3 on S must equal the R14 VV voter
    from . import r14
    vvchk = sum(pipe_cand("P3", k)[0][i] != r14.vv_info(k)[0][i] for k in RECS for i in classes(k)["S"])
    print("P3-on-S vs R14 VV mismatches:", vvchk, flush=True)
    pd.DataFrame(diag).to_csv(od / "mapping.csv", index=False)
    pd.DataFrame(ab).to_csv(od / "abstention.csv", index=False)
    rows, errs = dev_cer_rows()
    cer = pd.DataFrame(rows)
    cer.to_csv(od / "dev_cer.csv", index=False)
    pd.DataFrame(dev_jaccard(cer.to_dict("records"), errs)).to_csv(od / "dev_jaccard.csv", index=False)
    print("dev CER / Jaccard done", flush=True)
    df = pd.DataFrame(dev_prec_rows())
    df.to_csv(od / "dev_segments.csv", index=False)
    pt = prec_table(df)
    pt.to_csv(od / "prec.csv", index=False)

    def pooled(c):
        g = "CD|pooled" if CONFIGS.get(c, CHECKS.get(c))[0] == "CD" else "S|pooled"
        r = pt[(pt.group == g) & (pt["var"] == f"cfg:{c}")]
        return float(r.prec.iloc[0]) if len(r) else float("nan")
    pp = {c: pooled(c) for c in [*CONFIGS, *CHECKS]}
    gated = [c for c in CONFIGS if pp[c] >= GATE_PREC]
    print("pooled precision", json.dumps(pp), "gated", gated, flush=True)
    # reproduction checks
    mism = {}
    for c in CHECKS:
        n = 0
        for k in RECS:
            hs = build_hyps(k, config_texts(k, c), "chk")
            n += sum(toks(a.text) != toks(b.text) for a, b in zip(adopted(k), hs))
        mism[c] = n
    print("reproduction mismatches", mism, flush=True)
    # P4 rule: covered-subset CER within 10 pp of MOSS on a class?
    p4 = {}
    for cls in CLASSES:
        g = cer[(cer.cls == cls) & cer["P4"].notna()]
        p4[cls] = (100 * g["P4"].sum() / max(1, g.n_ref.sum()), 100 * g["MOSS"].sum() / max(1, g.n_ref.sum()))
    rows_all, sels, pers = [], {}, {}
    for fam, members in FAMILIES.items():
        g = [c for c in members if c in gated]
        if not g:
            continue
        var = {c: {k: build_hyps(k, config_texts(k, c), f"{PREFIX}__{c}", pf2=c) for k in RECS} for c in g}
        rows, sel, per = family_eval(fam, var)
        rows_all += rows
        sels[fam], pers[fam] = sel, per
        print(fam, sel, json.dumps(rule(rows)), flush=True)
    if "CD" in sels and "S" in sels:
        name = f"{PREFIX}__loso-CDxS"
        per = {}
        for k in RECS:
            s = split_recording(k)[0]
            cd, sx = sels["CD"][s], sels["S"][s]
            t = {**config_texts(k, cd), **config_texts(k, sx)}
            per[k] = build_hyps(k, t, name, pf2=f"{cd}+{sx}")
            write_jsonl(per[k], HYPS_ROOT / name / f"{k}.jsonl")
        sc = score_many([(name, k, per[k]) for k in RECS])
        for k in RECS:
            s = split_recording(k)[0]
            r = dict(family="CDxS", kind="LOSO", system=name, cfg=f"{sels['CD'][s]}+{sels['S'][s]}", recording=k,
                     **sc[(name, k)], **change_vs_adopted(k, per[k]))
            r.update(E.oracle_changes(k, list(adopted(k)), per[k]))
            rows_all.append(r)
    write_json(od / "scores.json", {"pooled_prec": pp, "gated": gated, "sel": sels, "rows": rows_all,
                                    "adopted": adopted_scores(), "repro_mismatch": mism, "p4_cer": p4,
                                    "vv_check": vvchk})


# ============================================================================ B ====
B_PIPES = ["P0", "P1-FR", "P2", "P3"]


@functools.lru_cache(maxsize=None)
def p0_segs(key):
    hs = list(adopted(key))
    an = anchor_nemo(key)
    o = sorted(range(len(hs)), key=lambda i: hs[i].start)
    return tuple(hs[i] for i in o), tuple(an[i] for i in o)


def b_rover(key):
    from . import fe_fusion as FF
    from .diar_guided import diar
    spk = diar(NEMO, key).speakers
    segs = p1_segments(key)
    spans = [(a, b, spk.index(s)) for a, b, s in segs]
    cand = {}
    for p in B_PIPES:
        if p == "P0":
            ss, nm = p0_segs(key)
            starts = [h.start for h in ss]
            md = max(h.end - h.start for h in ss)
            cand[p] = [E.candidates(a, b, n, list(ss), list(nm), starts, md) for a, b, n in spans]
        elif p == "P1-FR":
            cand[p] = [toks(t) for t in p1_texts("fireredasr2", key)]
        else:
            cand[p] = cands_for(p, key, spans)
    sess, dev = split_recording(key)
    out, stat = [], defaultdict(int)
    for j, (a, b, n) in enumerate(spans):
        cs = [cand[p][j] for p in B_PIPES if cand[p][j] is not None]
        stat["n_voters_%d" % len(cs)] += 1
        t = FF.medoid_rover([list(c) for c in cs])
        if t:
            out.append(Hyp(sess, dev, f"N{n}", a, b, "".join(t), None, f"{PREFIX}__B-rover", {"n_voters": len(cs)}))
    return out, dict(stat)


def mbr_dist(a_hyps, b_hyps):
    from .. import evaluate as EV
    ra = [h.to_utterance() for h in a_hyps]
    sb = [h.to_segment() for h in b_hyps]
    return EV.compute_cpcer(ra, sb)["cpCER"]


def b_systems(key):
    return {"P0": list(adopted(key)), "P1-FR": list(read_jsonl(HYPS_ROOT / P1_HYPS["fireredasr2"] / f"{key}.jsonl")),
            "P2": list(E.load(P2_SYS, key)), "P3": list(E.load(P3_SYS, key))}


def _mbr_task(key):
    sy = b_systems(key)
    D = {}
    for a in B_PIPES:
        for b in B_PIPES:
            if a != b:
                D[f"{a}>{b}"] = mbr_dist(sy[a], sy[b])
    tot = {a: sum(0.5 * (D[f"{a}>{b}"] + D[f"{b}>{a}"]) for b in B_PIPES if b != a) for a in B_PIPES}
    pick = min(B_PIPES, key=lambda a: (tot[a], B_PIPES.index(a)))
    return key, D, tot, pick


def cmd_b():
    from concurrent.futures import ProcessPoolExecutor
    od = OUT / "b"
    od.mkdir(parents=True, exist_ok=True)
    rov, stats = {}, {}
    for k in RECS:
        rov[k], stats[k] = b_rover(k)
        write_jsonl(rov[k], HYPS_ROOT / f"{PREFIX}__B-rover" / f"{k}.jsonl")
    with ProcessPoolExecutor(6) as ex:
        mbr = {k: (D, tot, pick) for k, D, tot, pick in ex.map(_mbr_task, RECS)}
    mb = {}
    for k in RECS:
        pick = mbr[k][2]
        mb[k] = [h.replace(system=f"{PREFIX}__B-mbr") for h in b_systems(k)[pick]]
        write_jsonl(mb[k], HYPS_ROOT / f"{PREFIX}__B-mbr" / f"{k}.jsonl")
    items = [(f"{PREFIX}__B-rover", k, rov[k]) for k in RECS] + [(f"{PREFIX}__B-mbr", k, mb[k]) for k in RECS]
    items += [(f"pipe-{p}", k, b_systems(k)[p]) for p in B_PIPES for k in RECS]
    sc = score_many(items)
    rows = [dict(system=n, recording=k, **m) for (n, k), m in sc.items()]
    write_json(od / "scores.json", {"rows": rows, "rover_stats": stats,
                                    "mbr": {k: {"dist": v[0], "total": v[1], "pick": v[2]} for k, v in mbr.items()}})
    print(json.dumps({k: v[2] for k, v in mbr.items()}), flush=True)


# ============================================================================ C ====
U_CONFIGS = {"U-t0.3": 0.3, "U-t0.5": 0.5}


def union(key, t):
    from .diar_guided import diar
    spk = diar(NEMO, key).speakers
    ad = list(adopted(key))
    an = anchor_nemo(key)
    col2lab = {}
    for h, n in zip(ad, an):
        if n is not None:
            col2lab[n] = h.speaker
    by_lab = defaultdict(list)
    for h in ad:
        by_lab[h.speaker].append((h.start, h.end))
    tx = p1_texts("fireredasr2", key)
    name = f"{PREFIX}__U-t{t:g}"
    ins, st = [], defaultdict(int)
    for (a, b, s), txt in zip(p1_segments(key), tx):
        if b - a < 1.0 or not toks(txt):
            continue
        lab = col2lab.get(spk.index(s))
        if lab is None:
            st["skip_unmapped"] += 1
            continue
        ov = sum(max(0.0, min(b, y) - max(a, x)) for x, y in by_lab[lab])
        if ov < t * (b - a):
            ins.append(Hyp(ad[0].session, ad[0].device, lab, a, b, "".join(toks(txt)), None, name,
                           {"pf2_union": f"t{t:g}", "nemo_spk": s}))
            st["inserted"] += 1
            st["inserted_chars"] += len(toks(txt))
    out = sorted([h.replace(system=name) for h in ad] + ins, key=lambda h: (h.start, h.end))
    return out, dict(st)


def cmd_c():
    od = OUT / "c"
    od.mkdir(parents=True, exist_ok=True)
    var, stats = {}, {}
    for c, t in U_CONFIGS.items():
        var[c] = {}
        for k in RECS:
            var[c][k], stats[f"{c}|{k}"] = union(k, t)
    rows, sel, _ = family_eval("U", var)
    print("U", sel, json.dumps(rule(rows)), flush=True)
    write_json(od / "scores.json", {"rows": rows, "sel": sel, "stats": stats, "adopted": adopted_scores()})


# ============================================================================ report ====
def _sys_table(rows, csv, part):
    import pandas as pd
    ad = {k: v["cpCER"] for k, v in adopted_scores().items()}
    t = []
    for name in dict.fromkeys(r["system"] for r in rows):
        rr = [r for r in rows if r["system"] == name]
        d = dict(system=name, kind=rr[0]["kind"],
                 D1=round(float(np.mean([r["cpCER"] for r in rr if r["recording"].endswith("D1")])), 2),
                 R1=round(float(np.mean([r["cpCER"] for r in rr if r["recording"].endswith("R1")])), 2))
        for r in rr:
            d[r["recording"].replace("2026", "")] = f"{r['cpCER']:.2f} ({r['cpCER'] - ad[r['recording']]:+.2f})"
        d["worst Δ"] = round(max(r["cpCER"] - ad[r["recording"]] for r in rr), 2)
        d["S/I/D (D1 mean)"] = "/".join(f"{np.mean([r[x] for r in rr if r['recording'].endswith('D1')]):.2f}"
                                        for x in ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate"))
        d["S/I/D (R1 mean)"] = "/".join(f"{np.mean([r[x] for r in rr if r['recording'].endswith('R1')]):.2f}"
                                        for x in ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate"))
        d["chars changed"] = sum(r.get("chars_changed", 0) for r in rr)
        if rr[0]["kind"] == "LOSO":
            d["picks"] = " ".join(f"{split_recording(r['recording'])[0]}:{r['cfg']}" for r in rr
                                  if r["recording"].endswith("D1"))
            if "o_improved" in rr[0]:
                d["ORACLE better/worse segs"] = f"{sum(r['o_improved'] for r in rr)}/{sum(r['o_worse'] for r in rr)}"
        t.append(d)
        for r in rr:
            csv.append(dict(part=part, **r))
    return md_table(pd.DataFrame(t))


def cmd_report():
    import pandas as pd
    L = ["# Round 15 — fusion of complete pipelines (P0 adopted, P1 Nemotron-segmented cascade, P2 chunk600, "
         "P3 VibeVoice, P4 Phase-1 cascade)", ""]
    it = OUT / "interpretation.md"
    if it.exists():
        L += [it.read_text("utf-8"), ""]
    csv = []
    ad = adopted_scores()
    L += [f"Adopted best `{ADOPTED}`: D1 {np.mean([ad[k]['cpCER'] for k in RECS if k.endswith('D1')]):.2f} / R1 "
          f"{np.mean([ad[k]['cpCER'] for k in RECS if k.endswith('R1')]):.2f} in-sample, LOSO 31.29 / 31.54.", ""]
    # ---- P1 standalone
    p1 = json.loads((OUT / "p1_scores.json").read_text("utf-8"))
    t = []
    for name, per in p1.items():
        d = dict(system=name, D1=round(np.mean([per[k]["cpCER"] for k in RECS if k.endswith("D1")]), 2),
                 R1=round(np.mean([per[k]["cpCER"] for k in RECS if k.endswith("R1")]), 2))
        for k in RECS:
            d[k.replace("2026", "")] = round(per[k]["cpCER"], 2)
        d["CER D1/R1"] = "/".join(f"{np.mean([per[k]['CER'] for k in RECS if k.endswith(x)]):.2f}" for x in DEVICES)
        d["DER D1/R1"] = "/".join(f"{np.mean([per[k]['DER'] for k in RECS if k.endswith(x)]):.2f}" for x in DEVICES)
        t.append(d)
        for k in RECS:
            csv.append(dict(part="P1", kind="standalone", system=name, recording=k, **per[k]))
    L += ["## P1 standalone (Nemotron RTTM segments ≥ 0.6 s → single ASR; complete systems, no parameters)", "",
          md_table(pd.DataFrame(t)), "", "Scored also with `scripts/score_systems.py` → `scored/p1/`.", ""]
    # ---- mapping / abstention
    od = OUT / "a"
    mp = pd.read_csv(od / "mapping.csv")
    ab = pd.read_csv(od / "abstention.csv")
    L += ["## A. Cross-pipeline text fusion", "", "### Mapping (reference-free)", "",
          md_table(mp.assign(chars_on_mapped=mp.chars_on_mapped.round(3))), "",
          "### Abstention rate per pipeline × class (reference-free; reason: anchor unmapped / no same-speaker segment "
          "≥ 50 % overlap)", ""]
    piv = ab.assign(rec=ab.recording.str.replace("2026", "")).pivot_table(index=["pipeline", "cls"], columns="rec",
                                                                         values="abstain_rate").round(3)
    pooled = ab.groupby(["pipeline", "cls"]).apply(
        lambda g: pd.Series(dict(pooled=round((g.anchor_unmapped.sum() + g.no_segment.sum()) / g.n.sum(), 3),
                                 anchor_unmapped=int(g.anchor_unmapped.sum()), no_segment=int(g.no_segment.sum()),
                                 n=int(g.n.sum()))))
    L += [md_table(piv.join(pooled).reset_index()), ""]
    # ---- dev CER
    cer = pd.read_csv(od / "dev_cer.csv")
    L += ["### Dev (ORACLE): segment CER vs own-speaker reference in [start, end] (%)", "",
          "Per class and new pipeline, on the segments the pipeline covers (all texts on the same segments); "
          "`p (all)` = the pipeline's CER on the whole class with abstentions as empty text.", ""]
    for cls in CLASSES:
        olds = ["MOSS", "FR", "QW"] if cls != "S" else ["MOSS", "FR_raw", "FR_tse", "FR_sep", "QW_raw", "QW_tse",
                                                        "QW_sep", "VV"]
        t = []
        g0 = cer[cer.cls == cls]
        for p in PIPES:
            if cls == "S" and p == "P3":
                continue
            for grp, gg in [("pooled", g0), *((d, g0[g0.recording.str.endswith(d)]) for d in DEVICES),
                            *((k.replace("2026", ""), g0[g0.recording == k]) for k in RECS)]:
                g = gg[gg[p].notna()]
                d = dict(pipeline=p, group=grp, n_cov=len(g), n_all=len(gg),
                         **{o: round(100 * g[o].fillna(g.n_ref).sum() / max(1, g.n_ref.sum()), 1) for o in olds},
                         **{p: round(100 * g[p].sum() / max(1, g.n_ref.sum()), 1)},
                         **{f"{p} (all)": round(100 * gg[p].fillna(gg.n_ref).sum() / max(1, gg.n_ref.sum()), 1)})
                d = {**{x: d[x] for x in ("pipeline", "group", "n_cov", "n_all")}, **{o: d[o] for o in olds},
                     "new": d[p], "new (all)": d[f"{p} (all)"]}
                t.append(d)
                csv.append(dict(part="A", kind=f"dev-segCER-{cls}", **d))
        L += [f"**Class {cls}**", "", md_table(pd.DataFrame(t)), ""]
    j = pd.read_csv(od / "dev_jaccard.csv")
    L += ["### Error overlap J_same (Jaccard of identical errors vs own-speaker reference) on each new pipeline's "
          "covered subset", ""]
    for cls in CLASSES:
        piv = j[j.cls == cls].pivot(index="pipeline", columns="other", values="J_same").round(3)
        cols = [c for c in ["MOSS", "FR", "QW", "FR_raw", "FR_tse", "FR_sep", "QW_raw", "QW_tse", "QW_sep", "VV",
                            *PIPES] if c in piv.columns]
        L += [f"**Class {cls}**", "", md_table(piv[cols].reset_index()), ""]
    for r in j.to_dict("records"):
        csv.append(dict(part="A", kind="dev-jaccard", **r))
    # ---- precision by support
    pt = pd.read_csv(od / "prec.csv")
    for r in pt.to_dict("records"):
        csv.append(dict(part="A", kind="dev-precision", **r))
    L += ["### Precision-by-support (ORACLE/dev), pooled per class", "",
          "Top non-MOSS option per slot / gap among old voters + the new group; split by its support among the old "
          "voters (k_old; C/D: FR, QW; S: 6 front-end voters + VV) and whether the new group supports it. Cell = "
          "precision (changed chars); precision = (changed − net)/(2·changed) vs own-speaker reference in "
          "[start−1, end+1].", ""]
    for cg in ["CD", "S"]:
        grp = f"{cg}|pooled"
        kmax = 2 if cg == "CD" else 7
        t = []
        for g in NEW_GROUPS:
            if cg == "S" and g == "P3":
                continue
            for ko in range(0, kmax + 1):
                d = dict(new_group=g, k_old=ko)
                for v in (0, 1):
                    r = pt[(pt.group == grp) & (pt["var"] == f"{g}|k_old={ko}|new={v}")]
                    d["new does not support" if v == 0 else "new supports"] = \
                        f"{float(r.prec.iloc[0]):.3f} ({int(r.changed.iloc[0])})" if len(r) else ""
                t.append(d)
        L += [f"**{'C + D' if cg == 'CD' else 'S'}**", "", md_table(pd.DataFrame(t)), ""]
    # ---- configs
    sc = json.loads((od / "scores.json").read_text("utf-8"))
    t = []
    for c in [*CHECKS, *CONFIGS]:
        cg = {**CONFIGS, **CHECKS}[c][0]
        d = dict(cfg=c)
        for k in RECS:
            r = pt[(pt.group == f"{cg}|{k}") & (pt["var"] == f"cfg:{c}")]
            d[k.replace("2026", "")] = round(float(r.prec.iloc[0]), 3) if len(r) else None
        r = pt[(pt.group == f"{cg}|pooled") & (pt["var"] == f"cfg:{c}")]
        d.update(pooled=round(float(r.prec.iloc[0]), 3), changed=int(r.changed.iloc[0]), net=int(r.net.iloc[0]))
        d["gate"] = "check (adopted)" if c in CHECKS else ("PASS" if c in sc["gated"] else "fail")
        t.append(d)
    L += ["### Per-config precision vs MOSS base on its class (ORACLE/dev) and gate (pooled ≥ 0.55)", "",
          md_table(pd.DataFrame(t)), "",
          f"Reproduction checks (segments differing from the adopted text): {sc['repro_mismatch']}; P3-on-S vs the "
          f"R14 VV voter: {sc['vv_check']} mismatching segments.", "",
          "P4 rule (covered-subset CER within 10 pp of MOSS?): " + "; ".join(
              f"{c}: P4 {v[0]:.1f} vs MOSS {v[1]:.1f} → {'within' if v[0] - v[1] <= 10 else 'not within'}"
              for c, v in sc["p4_cer"].items()), ""]
    if sc["rows"]:
        L += ["### System scores (cpCER %, Δ vs adopted per recording; in-sample configs and LOSO composites)", "",
              _sys_table(sc["rows"], csv, "A"), ""]
        for fam in dict.fromkeys(r["family"] for r in sc["rows"]):
            rr = rule([r for r in sc["rows"] if r["family"] == fam])
            L += [f"- family {fam}: LOSO D1 {rr['D1']:.2f} / R1 {rr['R1']:.2f} vs 31.29 / 31.54, worst recording "
                  f"{rr['worst']:+.2f} → **{'PASS' if rr['passed'] else 'FAIL'}**"]
        L += [""]
    else:
        L += ["No config passed the gate → no system scoring for A.", ""]
    # ---- B
    b = json.loads((OUT / "b" / "scores.json").read_text("utf-8"))
    t = []
    names = [f"pipe-{p}" for p in B_PIPES] + [f"{PREFIX}__B-rover", f"{PREFIX}__B-mbr"]
    for n in names:
        rr = {r["recording"]: r for r in b["rows"] if r["system"] == n}
        d = dict(system=n, D1=round(np.mean([rr[k]["cpCER"] for k in RECS if k.endswith("D1")]), 2),
                 R1=round(np.mean([rr[k]["cpCER"] for k in RECS if k.endswith("R1")]), 2),
                 **{k.replace("2026", ""): round(rr[k]["cpCER"], 2) for k in RECS},
                 **{"S/I/D D1": "/".join(f"{np.mean([rr[k][x] for k in RECS if k.endswith('D1')]):.1f}"
                                         for x in ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate"))},
                 **{"S/I/D R1": "/".join(f"{np.mean([rr[k][x] for k in RECS if k.endswith('R1')]):.1f}"
                                         for x in ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate"))})
        t.append(d)
        for k in RECS:
            csv.append(dict(part="B", kind="in-sample", **rr[k]))
    L += ["## B. Plain pipeline-level fusion of {P0, P1-FR, P2, P3} (no anchor privilege; in-sample)", "",
          md_table(pd.DataFrame(t)), "",
          "B-mbr picks (reference-free, per recording): " + ", ".join(f"{k}: {v['pick']}" for k, v in b["mbr"].items()),
          "", "B-rover voters per Nemotron segment (count of non-abstaining pipelines): " + "; ".join(
              f"{k.replace('2026', '')}: " + ", ".join(f"{x[-1]}→{n}" for x, n in sorted(v.items()))
              for k, v in b["rover_stats"].items()), ""]
    mb = pd.DataFrame([dict(recording=k, **{p: round(v["total"][p], 1) for p in B_PIPES}) for k, v in b["mbr"].items()])
    L += ["Summed symmetric cp distance (cpCER as a fraction, one pipeline as pseudo-reference, averaged both directions) to the other three pipelines; lower = more central:", "", md_table(mb), ""]
    # ---- C
    c = json.loads((OUT / "c" / "scores.json").read_text("utf-8"))
    st = pd.DataFrame([dict(cfg=x.split("|")[0], recording=x.split("|")[1], **v) for x, v in c["stats"].items()]).fillna(0)
    L += ["## C. Segment-level union (P1-FR segments ≥ 1 s where the anchor's same speaker is absent)", "",
          md_table(st), "", _sys_table(c["rows"], csv, "C"), ""]
    rr = rule(c["rows"])
    L += [f"Family U: LOSO D1 {rr['D1']:.2f} / R1 {rr['R1']:.2f} vs 31.29 / 31.54, worst {rr['worst']:+.2f} → "
          f"**{'PASS' if rr['passed'] else 'FAIL'}**", ""]
    # ---- GPU
    g = [json.loads(x) for x in (OUT / "gpu_runs.jsonl").read_text().splitlines() if x.strip()]
    gm = sum(x.get("process_wall_s", 0) for x in g) / 60
    L += ["## GPU", "", f"P1 ASR: {len(g)} worker runs, {gm:.1f} GPU-process minutes (wall incl. model load; decode "
          f"{sum(x.get('wall_s', 0) for x in g) / 60:.1f} min), peak {max(x.get('peak_mem_gb', 0) for x in g):.1f} GB. "
          "Everything else CPU.", "",
          "## Pre-registration (verbatim, written before any number)", "",
          (OUT / "PREREG.md").read_text("utf-8").split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")
    pd.DataFrame(csv).to_csv(OUT / "results.csv", index=False)
    print("written", OUT / "results.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--key")
    ap.add_argument("--model")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "gpu":
        run_p1(a.model, a.key)
    elif a.cmd == "gpu-all":
        cmd_gpu_all()
    else:
        globals()[f"cmd_{a.cmd.replace('-', '_')}"]()


if __name__ == "__main__":
    main()
