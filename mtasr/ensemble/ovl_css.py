"""Phase 2 R11-B: re-transcribe the anchor's overlapped segments (R10-A set S_all and its strong-overlap subset
S_strong) from NOTSOFAR-1 single-channel CSS streams + FireRedASR2-AED / Qwen3-ASR agreement.
Pre-registration: results/phase2/css_sc/PREREG.md.

Reuses ovl_retx read-only (s_set, other_speaker, oracle_targets, with_texts, agreed_edits, apply_edits, vote_subins,
_prec, oracle_own, change_counts, anchor_full, dev_means) — ovl_retx.py itself is not modified.
Stream cosines come from the R11-A diagnostics cache (mtasr/frontend/css_sc_diag.py -> results/phase2/css_sc/
_rows_cache.json). Decision code is reference-free; references only in `oracle_` / `dev_` functions and the scorer.

    .venv/bin/python -m mtasr.ensemble.ovl_css choice     # stream_choice.jsonl
    .venv/bin/python -m mtasr.ensemble.ovl_css sets       # S_all / S_strong
    .venv/bin/python -m mtasr.ensemble.ovl_css extract    # chosen-stream crops (CPU)
    .venv/bin/python -m mtasr.ensemble.ovl_css asr --key K   # GPU workers, one recording per call
    .venv/bin/python -m mtasr.ensemble.ovl_css feas       # feasibility + gate
    .venv/bin/python -m mtasr.ensemble.ovl_css family     # only if gate passed
    .venv/bin/python -m mtasr.ensemble.ovl_css report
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

from ..data import PROJECT_ROOT, WAV16_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, write_jsonl, split_recording
from . import asr_ens as E
from . import clean_seg_asr as CS
from . import ovl_tse as OT
from . import ovl_retx as RX
from . import p2score as P

ANCHOR = RX.ANCHOR
BASE = RX.BASE
OUT = RESULTS_ROOT / "phase2" / "css_sc"
AUDIO = OUT / "audio"
ASR = OUT / "asr"
CSS = PROJECT_ROOT / "data" / "frontend" / "css_sc"
PREFIX = "moss-ovlcss"
RECS = RX.RECS
SR = 16000
MARGIN, MARGIN_U = 0.1, 0.2
SILENT_DB = -20.0
STRONG = 0.5
VERSIONS = ["css", "raw"]
MODELS = RX.MODELS
SETS = ["all", "strong"]
FAMILY = ["all-sub", "all-subins", "all-unan20", "strong-sub", "strong-subins", "strong-unan20"]
GATE_PREC = 0.55
toks = RX.toks
load = RX.load


# ===================================================================== stream choice ====
@functools.lru_cache(maxsize=None)
def choice(key):
    """{i: dict(stream, cos_own, cos_other, margin, fallback, has_other)} for S segments with own enrolment."""
    C = json.loads((OUT / "_rows_cache.json").read_text())
    out = {}
    for r in C["B"]:
        if r["recording"] != key:
            continue
        sts = sorted({c.split("_")[0] for c in r if c.startswith("s") and c.endswith("_cos_own")})
        act = [s for s in sts if r[f"{s}_rel_db"] >= SILENT_DB]
        s = max(act or sts, key=lambda s: r[f"{s}_cos_own"])
        co, cx = r[f"{s}_cos_own"], r[f"{s}_cos_other"]
        m = co - cx if r["has_other"] else None
        out[r["i"]] = dict(stream=int(s[1:]), cos_own=co, cos_other=cx if r["has_other"] else None, margin=m,
                           fallback=(not act) or (m is not None and m < MARGIN), all_silent=not act,
                           has_other=r["has_other"],
                           raw_margin=(r["raw_cos_own"] - r["raw_cos_other"]) if r["has_other"] else None)
    return out


def cmd_choice():
    with open(OUT / "stream_choice.jsonl", "w", encoding="utf-8") as f:
        for k in RECS:
            for i, c in sorted(choice(k).items()):
                f.write(json.dumps(dict(rec=k, i=int(i), **{a: (round(b, 4) if isinstance(b, float) else b)
                                                             for a, b in c.items()})) + "\n")
    print("written", OUT / "stream_choice.jsonl")


# ===================================================================== sets ====
@functools.lru_cache(maxsize=None)
def strong_set(key):
    D = OT._dg().diar(OT.NEMO, key)
    hs = load(ANCHOR, key)
    out = []
    for i in RX.s_set(key):
        i0, i1 = D.frames(hs[i].start, hs[i].end)
        if i1 > i0 and (D.act[i0:i1].sum(1) >= 2).mean() >= STRONG:
            out.append(i)
    return tuple(out)


def set_ids(key, s):
    return RX.s_set(key) if s == "all" else strong_set(key)


def cmd_sets():
    import pandas as pd
    rows = []
    for k in RECS:
        hs = load(ANCHOR, k)
        ch = choice(k)
        for s in SETS:
            ids = set_ids(k, s)
            e = [i for i in ids if i in ch]
            rows.append(dict(recording=k, set=s, n=len(ids), dur_s=round(sum(hs[i].dur for i in ids), 1),
                             dur_median=round(float(np.median([hs[i].dur for i in ids])), 2) if ids else 0,
                             moss_chars=sum(len(toks(hs[i].text)) for i in ids), n_enrolled=len(e),
                             n_fallback_raw=sum(ch[i]["fallback"] for i in e),
                             fallback_share=round(sum(ch[i]["fallback"] for i in e) / max(1, len(e)), 3),
                             n_no_other=sum(not ch[i]["has_other"] for i in e),
                             n_margin_ge_0_2=sum(1 for i in e if not ch[i]["fallback"] and ch[i]["margin"] is not None
                                                 and ch[i]["margin"] >= MARGIN_U)))
    write_json(OUT / "sets.json", rows)
    print(md_table(pd.DataFrame(rows)))


# ===================================================================== extraction (CPU) ====
def css_ids(key):
    """All enrolled S segments (fusion cache covers every segment; fallback applied later)."""
    return sorted(choice(key))


def cmd_extract():
    import soundfile as sf
    for k in RECS:
        st = [sf.read(str(p), dtype="float32")[0] for p in sorted((CSS / k).glob("stream*.wav"))]
        hs = load(ANCHOR, k)
        ch = choice(k)
        d = AUDIO / "css" / k
        d.mkdir(parents=True, exist_ok=True)
        for i in css_ids(k):
            a, b = RX._crop_bounds(hs[i], len(st[0]))
            sf.write(str(d / f"{i}.wav"), np.clip(st[ch[i]["stream"]][a:b], -1, 1), SR, subtype="PCM_16")
        print(k, len(css_ids(k)), "crops")


# ===================================================================== ASR ====
def asr_items(key, v):
    hs = load(ANCHOR, key)
    if v == "raw":
        sess, dev = split_recording(key)
        wav = str(WAV16_ROOT / sess / f"{dev}.wav")
        return [{"id": str(i), "wav": wav, "start": max(0.0, hs[i].start - RX.CROP), "end": hs[i].end + RX.CROP}
                for i in sorted(choice(key))]
    import soundfile as sf
    out = []
    for i in css_ids(key):
        p = AUDIO / "css" / key / f"{i}.wav"
        out.append({"id": str(i), "wav": str(p), "start": 0.0, "end": sf.info(str(p)).frames / SR})
    return out


def asr_cache(v, model, key):
    p = ASR / v / model / f"{key}.json"
    if v == "raw" and not p.exists():
        return RX.asr_cache("raw", model, key)
    return p


def run_asr(v, model, key):
    p = asr_cache(v, model, key)
    items = asr_items(key, v)
    sig = [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in items]
    if p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sig:
        print(f"[ovl_css] {v} {model} {key}: cached", flush=True)
        return
    if v == "raw":   # identical segment set / signature as R10-A -> read its cache in place (not duplicated)
        rp = RX.asr_cache("raw", model, key)
        if rp.exists() and json.loads(rp.read_text("utf-8")).get("sig") == sig:
            print(f"[ovl_css] raw {model} {key}: using R10-A cache {rp}", flush=True)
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
    print("[ovl_css] " + " ".join(cmd), flush=True)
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
    """css: chosen-stream text, raw text for fallback segments."""
    raw = {int(i): t for i, t in json.loads(asr_cache("raw", model, key).read_text("utf-8"))["items"].items()}
    if v == "raw":
        return raw
    css = {int(i): t for i, t in json.loads(asr_cache("css", model, key).read_text("utf-8"))["items"].items()}
    ch = choice(key)
    return {i: (raw[i] if ch[i]["fallback"] else css[i]) for i in raw}


@functools.lru_cache(maxsize=None)
def css_direct(model, key):
    """Chosen-stream text for every enrolled segment, no fallback (direct arm)."""
    return {int(i): t for i, t in json.loads(asr_cache("css", model, key).read_text("utf-8"))["items"].items()}


# ===================================================================== feasibility (dev) ====
def dev_feas_rows():
    rows = []
    for k in RECS:
        hs = load(ANCHOR, k)
        ch = choice(k)
        tg, tw = RX.oracle_targets(k, 0.0), RX.oracle_targets(k, 1.0)
        tx = {(v, m): asr_texts(v, m, k) for v in VERSIONS for m in MODELS}
        strong = set(strong_set(k))
        for i in sorted(ch):
            t, w = list(tg[i]), list(tw[i])
            base = toks(hs[i].text)
            r = dict(recording=k, session=split_recording(k)[0], device=split_recording(k)[1], i=i, dur=hs[i].dur,
                     strong=i in strong, fallback=ch[i]["fallback"], n_ref=len(t), n_moss=len(base),
                     MOSS=Levenshtein.distance(base, t))
            e0 = CS.semiglobal(base, w)
            for v in VERSIONS:
                f, q = toks(tx[(v, "fireredasr2")][i]), toks(tx[(v, "qwen3asr")][i])
                r[f"FR_{v}"] = Levenshtein.distance(f, t)
                r[f"QW_{v}"] = Levenshtein.distance(q, t)
                sub, ins = RX.agreed_edits(base, f, q)
                r[f"nsub_{v}"] = len(sub)
                r[f"nins_{v}"] = sum(len(x) for x in ins.values())
                for kind, (s_, i_) in (("sub", (sub, {})), ("ins", ({}, ins))):
                    if not s_ and not i_:
                        r[f"net_{kind}_{v}"] = r[f"ch_{kind}_{v}"] = 0
                        continue
                    new = RX.apply_edits(base, s_, i_)
                    r[f"ch_{kind}_{v}"] = Levenshtein.distance(base, new)
                    r[f"net_{kind}_{v}"] = CS.semiglobal(new, w) - e0
            rows.append(r)
    return rows


def _prec(g, kind, v):
    ch = g[f"ch_{kind}_{v}"].sum()
    return (ch - g[f"net_{kind}_{v}"].sum()) / (2 * ch) if ch else float("nan")


def cmd_feas():
    import pandas as pd
    df = pd.DataFrame(dev_feas_rows())
    df.to_csv(OUT / "feas_segments.csv", index=False)
    cer, agr = [], []
    for sname, sd in (("S_all", df), ("S_strong", df[df.strong]), ("S_all non-fallback", df[~df.fallback]),
                      ("S_strong non-fallback", df[df.strong & ~df.fallback])):
        for gname, g in (("D1", sd[sd.device == "D1"]), ("R1", sd[sd.device == "R1"]), ("pooled", sd)):
            n = max(1, g.n_ref.sum())
            d = dict(set=sname, group=gname, n_seg=len(g), ref_chars=int(g.n_ref.sum()), MOSS=100 * g.MOSS.sum() / n)
            for v in VERSIONS:
                for m in ("FR", "QW"):
                    d[f"{m}_{v}"] = 100 * g[f"{m}_{v}"].sum() / n
            cer.append(d)
            for v in VERSIONS:
                agr.append(dict(set=sname, group=gname, version=v,
                                agree_sub_rate=g[f"nsub_{v}"].sum() / max(1, g.n_moss.sum()),
                                n_agree_sub=int(g[f"nsub_{v}"].sum()), prec_sub_own=_prec(g, "sub", v),
                                n_agree_ins_chars=int(g[f"nins_{v}"].sum()), prec_ins_own=_prec(g, "ins", v)))
    pooled = {(a["set"], a["version"]): a for a in agr if a["group"] == "pooled"}
    gate = any(pooled[(s, "css")]["prec_sub_own"] >= GATE_PREC for s in ("S_all", "S_strong"))
    write_json(OUT / "feas.json", {"cer": cer, "agree": agr, "gate_pass": bool(gate),
                                   "gate_values": {f"{s}|{v}": pooled[(s, v)]["prec_sub_own"]
                                                   for s in ("S_all", "S_strong") for v in VERSIONS}})
    print(md_table(pd.DataFrame(cer)))
    print(md_table(pd.DataFrame(agr)))
    print("GATE", gate)


# ===================================================================== family ====
def cfg_texts(key, cfg):
    s, rule = cfg.split("-")
    hs = load(ANCHOR, key)
    ch = choice(key)
    fr, qw = asr_texts("css", "fireredasr2", key), asr_texts("css", "qwen3asr", key)
    out = {}
    for i in set_ids(key, s):
        if i not in ch:
            continue
        base = toks(hs[i].text)
        f, q = toks(fr[i]), toks(qw[i])
        if rule == "sub":
            out[i] = E.vote(base, [(*E.align(base, f), 1.0), (*E.align(base, q), 1.0)], 1.5, 1, True)
        elif rule == "subins":
            out[i] = RX.vote_subins(base, [(*E.align(base, f), 1.0), (*E.align(base, q), 1.0)], 1.5)
        else:
            c = ch[i]
            if c["fallback"] or c["margin"] is None or c["margin"] < MARGIN_U:
                continue
            sub, ins = RX.agreed_edits(base, f, q)
            out[i] = "".join(RX.apply_edits(base, sub, ins))
    return out


def oracle_own(key, hyps, ids):
    anc = load(ANCHOR, key)
    tw = RX.oracle_targets(key, 1.0)
    ch = net = 0
    for i in ids:
        o, n = toks(anc[i].text), toks(hyps[i].text)
        if o == n:
            continue
        w = list(tw[i])
        net += CS.semiglobal(n, w) - CS.semiglobal(o, w)
        ch += Levenshtein.distance(o, n)
    return dict(own_changed=ch, own_net=net, own_acc=(ch - net) / (2 * ch) if ch else float("nan"))


def cmd_family():
    feas = json.loads((OUT / "feas.json").read_text("utf-8"))
    assert feas["gate_pass"], "gate failed: family must not run"
    variants = {c: {k: RX.with_texts(k, cfg_texts(k, c), f"{PREFIX}__{c}", ovlcss=c) for k in RECS} for c in FAMILY}
    sc = E.score_many([(c, k, variants[c][k]) for c in FAMILY for k in RECS])
    grid = {c: {k: sc[(c, k)][0] for k in RECS} for c in FAMILY}
    sel = CS.loso_shared(grid)
    for c in FAMILY:
        for k in RECS:
            write_jsonl(variants[c][k], HYPS_ROOT / f"{PREFIX}__{c}" / f"{k}.jsonl")
    lname = f"{PREFIX}__loso"
    loso = {}
    for k in RECS:
        c = sel[split_recording(k)[0]]
        loso[k] = [h.replace(system=lname) for h in variants[c][k]]
        write_jsonl(loso[k], HYPS_ROOT / lname / f"{k}.jsonl")
    rows = []
    for kind, per in [*((("in-sample", c), variants[c]) for c in FAMILY), (("LOSO", None), loso)]:
        for k in RECS:
            c = kind[1] or sel[split_recording(k)[0]]
            name = f"{PREFIX}__{kind[1]}" if kind[1] else lname
            m = P.score(name, k, per[k])
            r = dict(kind=kind[0], cfg=c, system=name, recording=k, device=split_recording(k)[1],
                     session=split_recording(k)[0], **{x: m.get(x) for x in
                                                       ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate",
                                                        "CER", "CER_ovl", "DER")})
            r.update(RX.change_counts(k, per[k]))
            r.update(oracle_own(k, per[k], RX.s_set(k)))
            r.update(E.oracle_changes(k, list(load(ANCHOR, k)), per[k]))
            rows.append(r)
    write_json(OUT / "family.json", {"rows": rows, "grid": grid, "sel": sel})
    print(json.dumps(sel))


# ===================================================================== report ====
def gpu_minutes():
    p = OUT / "gpu_runs.jsonl"
    g = [json.loads(l) for l in p.read_text("utf-8").splitlines() if l.strip()] if p.exists() else []
    agg = defaultdict(lambda: dict(runs=0, wall_s=0.0, peak=0.0))
    for x in g:
        if x.get("superseded"):
            continue
        a = agg[f"asr {x['model']} {x['version']}"]
        a["runs"] += 1
        a["wall_s"] += x.get("process_wall_s", 0)
        a["peak"] = max(a["peak"], x.get("peak_mem_gb", 0))
    return [dict(step=k, runs=a["runs"], process_min=round(a["wall_s"] / 60, 2), peak_gb=a["peak"])
            for k, a in agg.items()]


def report_md():
    """Markdown section for results.md (R11-B part) + csv rows."""
    import pandas as pd
    L, csv = [], []
    sets = json.loads((OUT / "sets.json").read_text("utf-8"))
    L += ["### R11-B step 1 — segment sets", "", md_table(pd.DataFrame(sets)), ""]
    for r in sets:
        csv.append(dict(kind="R11B-sets", **r))
    f = json.loads((OUT / "feas.json").read_text("utf-8"))
    L += ["### R11-B step 3 — feasibility (ORACLE/dev)", "",
          "Segment CER (%) vs the own speaker's reference chars in [start, end] (speaker-agnostic inside the segment). "
          "`css` = chosen CSS stream crop (raw crop on fallback segments); `raw` = mixture crop.", "",
          md_table(pd.DataFrame(f["cer"])), "",
          "Agreement of FR and QW vs MOSS (agreed substitutions / insertions; precision = (changed − net)/(2·changed), "
          "own-speaker reference in [start − 1, end + 1]):", "", md_table(pd.DataFrame(f["agree"])), "",
          f"**GATE (pooled css agreed-substitution precision ≥ {GATE_PREC} on S_all or S_strong): "
          f"{'PASSED' if f['gate_pass'] else 'FAILED'}** — " +
          ", ".join(f"{k} {v:.3f}" for k, v in f["gate_values"].items()), ""]
    for r in f["cer"]:
        csv.append(dict(kind="R11B-feas-cer", dev=True, **r))
    for r in f["agree"]:
        csv.append(dict(kind="R11B-feas-agree", dev=True, **r))
    if f["gate_pass"] and (OUT / "family.json").exists():
        fam = json.loads((OUT / "family.json").read_text("utf-8"))
        rows = fam["rows"]
        base = {r["recording"]: r for r in RX.anchor_full()}
        t = []
        for cfg in FAMILY:
            rr = [r for r in rows if r["kind"] == "in-sample" and r["cfg"] == cfg]
            d = dict(cfg=cfg, **{f"mean_{k}": v for k, v in RX.dev_means(rr).items()})
            for r in rr:
                d[r["recording"].replace("2026", "")] = r["cpCER"]
            d["worst_vs_anchor"] = max(r["cpCER"] - base[r["recording"]]["cpCER"] for r in rr)
            d["chars_sub"] = sum(r["chars_sub"] for r in rr)
            d["chars_ins"] = sum(r["chars_ins"] for r in rr)
            chg, net = sum(r["own_changed"] for r in rr), sum(r["own_net"] for r in rr)
            d["O_own_acc"] = (chg - net) / (2 * chg) if chg else float("nan")
            t.append(d)
        L += ["### R11-B step 4 — family, in-sample cpCER (%)", "", md_table(pd.DataFrame(t)), ""]
        lo = [r for r in rows if r["kind"] == "LOSO"]
        lt = [dict(recording=r["recording"], cfg=r["cfg"], cpCER=r["cpCER"], anchor=base[r["recording"]]["cpCER"],
                   delta=r["cpCER"] - base[r["recording"]]["cpCER"], S=r["cpCER_sub_rate"], I=r["cpCER_ins_rate"],
                   D=r["cpCER_del_rate"], anchor_SID="/".join(f"{base[r['recording']][x]:.2f}" for x in
                                                         ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate")),
                   CER=r["CER"], anchor_CER=base[r["recording"]]["CER"], seg_changed=r["seg_changed"],
                   chars_sub=r["chars_sub"], chars_ins=r["chars_ins"], O_own_acc=r["own_acc"]) for r in lo]
        m = RX.dev_means(lo)
        worst = max(x["delta"] for x in lt)
        ok = m["D1"] <= BASE["D1"] + 1e-9 and m["R1"] <= BASE["R1"] + 1e-9 and worst <= 0.3 + 1e-9
        L += [f"### R11-B family LOSO (`hyps/{PREFIX}__loso`, selections {fam['sel']})", "", md_table(pd.DataFrame(lt)),
              "", f"LOSO mean **D1 {m['D1']:.2f} / R1 {m['R1']:.2f}** vs adopted 31.81 / 31.99; worst recording "
                  f"{worst:+.2f} pp → **{'ADOPT' if ok else 'NOT ADOPTED'}**.", ""]
        for r in rows:
            csv.append(dict(r, kind=f"R11B-{r['kind']}"))
    L += ["### R11-B GPU", "", md_table(pd.DataFrame(gpu_minutes())) if gpu_minutes() else "(none)", ""]
    return "\n".join(L), csv


# ===================================================================== direct replacement arm (Addendum A.2) ====
DIRECT = [f"{s}-{a}" for s in ("strong", "all") for a in ("fr", "qw", "rover2")]


def rover2(a, b):
    """Two equal-weight voters, no MOSS: backbone = longer output; ties -> non-empty / backbone."""
    base, oth = (a, b) if len(a) >= len(b) else (b, a)
    if not base:
        return ""
    _, ins = E.align(base, oth)
    return "".join(ins[g] + (base[g] if g < len(base) else "") for g in range(len(base) + 1))


def direct_texts(key, cfg):
    s, a = cfg.split("-")
    ch = choice(key)
    fr, qw = css_direct("fireredasr2", key), css_direct("qwen3asr", key)
    out = {}
    for i in set_ids(key, s):
        if i not in ch:
            continue
        f, q = "".join(toks(fr[i])), "".join(toks(qw[i]))
        out[i] = f if a == "fr" else q if a == "qw" else rover2(list(f), list(q))
    return out


def cmd_direct():
    import pandas as pd
    names = []
    rows, seg = [], []
    for c in DIRECT:
        name = f"{PREFIX}__direct-{c}"
        names.append(name)
        for k in RECS:
            new = direct_texts(k, c)
            hy = RX.with_texts(k, new, name, ovlcss=f"direct-{c}")
            write_jsonl(hy, HYPS_ROOT / name / f"{k}.jsonl")
            m = P.score(name, k, hy)
            r = dict(kind="direct", cfg=c, system=name, recording=k, device=split_recording(k)[1],
                     **{x: m.get(x) for x in ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "CER")})
            r.update(RX.change_counts(k, hy))
            r.update(oracle_own(k, hy, RX.s_set(k)))
            rows.append(r)
            # dev: segment CER vs own-speaker reference on the replaced segments, MOSS vs replacement
            tg = RX.oracle_targets(k, 0.0)
            anc = load(ANCHOR, k)
            nref = sum(len(tg[i]) for i in new)
            seg.append(dict(cfg=c, recording=k, n_seg=len(new), ref_chars=nref,
                            MOSS=sum(Levenshtein.distance(toks(anc[i].text), list(tg[i])) for i in new),
                            NEW=sum(Levenshtein.distance(list(t), list(tg[i])) for i, t in new.items())))
    write_json(OUT / "direct.json", {"rows": rows, "seg": seg})
    cmd = [str(PROJECT_ROOT / ".venv/bin/python"), str(PROJECT_ROOT / "scripts/score_systems.py"), "--out",
           str(OUT / "score_direct"), "--title", "R11-B direct replacement arm", ANCHOR, *names]
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
    print(md_table(pd.DataFrame(rows)))


def direct_md():
    import pandas as pd
    d = json.loads((OUT / "direct.json").read_text("utf-8"))
    pct = ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "CER")
    sc = lambda r: {**r, **{x: 100 * r[x] for x in pct if r.get(x) is not None}}   # p2score returns fractions
    d["rows"] = [sc(r) for r in d["rows"]]
    base = {r["recording"]: sc(r) for r in RX.anchor_full()}
    t, csv = [], []
    for c in DIRECT:
        rr = [r for r in d["rows"] if r["cfg"] == c]
        m = RX.dev_means(rr)
        worst = max(r["cpCER"] - base[r["recording"]]["cpCER"] for r in rr)
        row = dict(cfg=c, mean_D1=m["D1"], mean_R1=m["R1"],
                   **{r["recording"].replace("2026", ""): r["cpCER"] for r in rr},
                   worst_vs_anchor=worst, S_I_D_mean="/".join(f"{np.mean([r[x] for r in rr]):.2f}" for x in
                                                             ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate")),
                   seg_changed=sum(r["seg_changed"] for r in rr), O_own_acc=(lambda ch, n: (ch - n) / (2 * ch) if ch else
                   float("nan"))(sum(r["own_changed"] for r in rr), sum(r["own_net"] for r in rr)),
                   adopt=m["D1"] <= BASE["D1"] + 1e-9 and m["R1"] <= BASE["R1"] + 1e-9 and worst <= 0.3 + 1e-9)
        t.append(row)
    anc = dict(cfg="ANCHOR", mean_D1=BASE["D1"], mean_R1=BASE["R1"],
               **{k.replace("2026", ""): base[k]["cpCER"] for k in RECS},
               S_I_D_mean="/".join(f"{np.mean([base[k][x] for k in RECS]):.2f}" for x in
                                   ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate")))
    sg = []
    for c in DIRECT:
        for dv in ("D1", "R1", "pooled"):
            g = [r for r in d["seg"] if r["cfg"] == c and (dv == "pooled" or r["recording"].endswith(dv))]
            n = max(1, sum(r["ref_chars"] for r in g))
            sg.append(dict(cfg=c, group=dv, n_seg=sum(r["n_seg"] for r in g), ref_chars=n,
                           MOSS=100 * sum(r["MOSS"] for r in g) / n, replacement=100 * sum(r["NEW"] for r in g) / n))
    for r in d["rows"]:
        csv.append(dict(r))
    for r in sg:
        csv.append(dict(kind="direct-segCER", dev=True, **r))
    L = ["### R11-B direct replacement arm (Addendum A.2; in-sample = held-out, parameter-free)", "",
         "cpCER (%) per recording, MOSS text of the set's enrolled segments replaced by the single-speaker ASR output "
         "on the chosen CSS stream (no fallback, no MOSS vote). Scored with `scripts/score_systems.py` "
         "(`results/phase2/css_sc/score_direct/`). S/I/D = mean of per-recording rates.", "",
         md_table(pd.DataFrame([anc] + t)), "",
         "Segment-level CER (%, ORACLE/dev) on the replaced segments vs the own speaker's reference in [start, end]:", "",
         md_table(pd.DataFrame(sg)), ""]
    return "\n".join(L), csv


# ===================================================================== full results.md ====
def cmd_report():
    import pandas as pd
    dg = json.loads((OUT / "diag.json").read_text("utf-8"))
    L = ["# R11 — NOTSOFAR-1 single-channel CSS as an extraction source for overlapped anchor segments", ""]
    interp = OUT / "interpretation.md"
    if interp.exists():
        L += [interp.read_text("utf-8"), ""]
    L += ["## R11-A diagnostics (dev, reference-free; `mtasr/frontend/css_sc_diag.py`)", "",
          "### Streams (activity = CSS segmentation mask after dilate/erode, share of STFT frames) and run cost", "",
          md_table(pd.DataFrame(dg["desc"])), "",
          "### (a) Pass-through on single-speaker speech", "",
          "Anchor segments ≥ 1 s where one Nemotron speaker is the only active speaker on ≥ 90 % of frames. "
          "`best` = max-energy stream; rel_db = best-stream energy vs input crop; corr / SI-SDR of the best stream "
          "(and of the stream sum) vs the input crop; leak_db = energy of the other streams vs input (−100 dB ≈ "
          "gated to zero); `leak_gt_m10db` = share with leakage > −10 dB; `best_share_lt_0_8` = share where the best "
          "stream holds < 80 % of the output energy (speech split across streams).", "",
          md_table(pd.DataFrame(dg["a"])), "",
          "Speaker → stream stability over these segments (`purity` = share of a speaker's segments on its majority "
          "stream; `swap_rate` = consecutive segments of the same anchor speaker on different streams):", "",
          md_table(pd.DataFrame(dg["swaps"])), "",
          "### (b)/(c) Stream–speaker match on the R10-A overlapped set (S_all) vs the raw crop", "",
          "ERes2Net-aug cosine of each non-silent stream crop (≥ −20 dB vs mixture crop; crop ± 0.3 s) to the own vs "
          "the other speaker's enrolment. `raw_match` = raw crop margin ≥ 0.1; `css_one_match` = exactly one stream "
          "with margin ≥ 0.1; `css_chosen_match` = the stream with the highest cos_own has margin ≥ 0.1; "
          "`css_separated` = own and other each matched by a different stream; `r10a_*` = R10-A WeSep TSE / "
          "MossFormer2 on identical crops/enrolments (read-only; raw cosines agree exactly: `raw_cos_agree_r10a` = max "
          "abs diff).", "", md_table(pd.DataFrame(dg["b"])), "", md_table(pd.DataFrame(dg["b_dev"])), "",
          f"Margin distribution (p10 / median / p90): {dg['dist']}. Raw-match × CSS-chosen-match crosstab: "
          f"{dg['crosstab']}. Chosen streams: {dg['chosen_counts']}. Segments without an enrolled other speaker "
          f"(excluded above): {dg['n_no_other']}.", ""]
    md, csv = report_md()
    L += ["## R11-B — re-transcription from CSS streams (`mtasr/ensemble/ovl_css.py`)", "", md, ""]
    if (OUT / "direct.json").exists():
        dm, dcsv = direct_md()
        L += [dm, ""]
        csv += dcsv
    L += ["## Pre-registration (verbatim)", "", (OUT / "PREREG.md").read_text("utf-8").split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")
    old = pd.read_csv(OUT / "results.csv") if (OUT / "results_r11a.csv").exists() is False and \
        (OUT / "results.csv").exists() else None
    if old is not None:
        old.to_csv(OUT / "results_r11a.csv", index=False)
    a = pd.read_csv(OUT / "results_r11a.csv")
    a.insert(0, "kind", "R11A-diag")
    pd.concat([a, pd.DataFrame(csv)], ignore_index=True).to_csv(OUT / "results.csv", index=False)
    print("written", OUT / "results.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["choice", "sets", "extract", "asr", "feas", "family", "direct", "report"])
    ap.add_argument("--key", default=None)
    ap.add_argument("--versions", nargs="*", default=VERSIONS)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "choice":
        cmd_choice()
    elif a.cmd == "sets":
        cmd_sets()
    elif a.cmd == "extract":
        cmd_extract()
    elif a.cmd == "asr":
        for k in ([a.key] if a.key else RECS):
            for v in a.versions:
                for m in MODELS:
                    run_asr(v, m, k)
    elif a.cmd == "feas":
        cmd_feas()
    elif a.cmd == "family":
        cmd_family()
    elif a.cmd == "direct":
        cmd_direct()
    elif a.cmd == "report":
        cmd_report()


if __name__ == "__main__":
    main()
