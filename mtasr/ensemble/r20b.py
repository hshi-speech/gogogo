"""Phase 2 R20-B: audio-LLM speaker-conditioned transcription of the S crops (Qwen2.5-Omni-7B, text output) as a new kind
of 1-best voter in the adopted MOSS-anchored CN fusion. Pre-registration: results/phase2/r20b/PREREG.md.

Step 1 (GPU): feasibility on 60 S segments of 20260909-6_D1, conditioned (enrolment + mixture) vs unconditioned.
Step 2 (GPU): full S set (1,238 extracted segments), conditioned; one recording per process; worker
`clean_seg_workers/omni_tsasr_worker.py` in `envs/omni/venv`.
Step 3-4 (CPU): dev diagnostics, family {A-w1, A-w2, C-2ofN} on top of the adopted `moss-r18__compose-insample`.

Library reuse (nothing modified): ovl_retx (S set / crops / oracle_targets / asr_texts / apply_edits), ovl_tse
(enrol_segments), r18 (CN fusion: seg_voters / nbest_list / votes_of / vote_detail / vv / texts_for / cls_ids),
r17.hyps_from_texts, fe_fusion (top_edits / apply / voter_texts), fe_fusion2.err_sets, pipeline_fusion.score_many,
clean_seg_asr (loso_shared / semiglobal / gpu_free_gb). References only in `dev_*` functions and the scorer.

    .venv/bin/python -m mtasr.ensemble.r20b gpu --key K --mode cond|uncond [--feas]
    .venv/bin/python -m mtasr.ensemble.r20b feas
    .venv/bin/python -m mtasr.ensemble.r20b run
    .venv/bin/python -m mtasr.ensemble.r20b report
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import subprocess
import time
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, read_jsonl, write_jsonl, split_recording, recordings
from . import asr_ens as E
from . import clean_seg_asr as CS
from . import ovl_retx as RX
from . import ovl_tse as OT
from . import r18

OUT = RESULTS_ROOT / "phase2" / "r20b"
ASR = OUT / "asr"
LOG = PROJECT_ROOT / "logs" / "phase2"
RECS = recordings()
toks = RX.toks
PY = PROJECT_ROOT / "envs" / "omni" / "venv" / "bin" / "python"
WORKER = CS.WORKERS / "omni_tsasr_worker.py"
HF = "Qwen/Qwen2.5-Omni-7B"
MODEL = "qwen25omni"
NEED_FREE_GB, MAX_GB, MAX_WAIT_S = 20.0, 20.0, 7200
ENROL_MAX_S = 10.0
FEAS_KEY, FEAS_N = "20260909-6_D1", 60
ADOPTED = "moss-r18__compose-insample"
ADOPTED_LOSO = {"D1": 31.21, "R1": 31.44}
PREFIX = "moss-r20b"
CONFIGS = {"A-w1": ("w", 1.0), "A-w2": ("w", 2.0), "C-2ofN": ("2ofN", 2)}
W_MOSS = 3.0


def model_dir():
    from huggingface_hub import snapshot_download
    return snapshot_download(HF, local_files_only=True)


# ============================================================================ step 1-2: GPU ====
def feas_ids():
    ids, _, _ = RX.extract_info(FEAS_KEY)
    return [ids[int(j * len(ids) / FEAS_N)] for j in range(FEAS_N)]


def cache_path(tag, key):
    return ASR / tag / f"{key}.json"


def tag_of(mode, feas):
    return f"{MODEL}{'' if mode == 'cond' else '-uncond'}{'-feas60' if feas else ''}"


def items(key, ids=None):
    hs = RX.load(RX.ANCHOR, key)
    en = OT.enrol_segments(key)
    out = []
    for x in RX.asr_items(key, "raw"):
        i = int(x["id"])
        if ids is not None and i not in ids:
            continue
        out.append(dict(id=x["id"], start=x["start"], end=x["end"], enrol=[list(s) for s in en[hs[i].speaker]]))
    return out, RX.asr_items(key, "raw")[0]["wav"]


def _wait():
    t0 = time.time()
    while CS.gpu_free_gb() < NEED_FREE_GB:
        if time.time() - t0 > MAX_WAIT_S:
            raise SystemExit(f"[r20b] GPU never had >= {NEED_FREE_GB} GB free within {MAX_WAIT_S} s")
        print(f"[r20b] GPU free {CS.gpu_free_gb():.1f} GB < {NEED_FREE_GB}; waiting 60 s", flush=True)
        time.sleep(60)
    return time.time() - t0


# --- output cleaning (PREREG) ---
_PREFIX_KW = ("说话人", "转写", "音频", "内容", "第二段", "他说", "她说", "目标")
_EXPLAIN = ("无法", "抱歉", "没有说话", "没有目标", "未包含", "不包含", "没有听到", "听不清", "听不到", "没有声音",
            "没有找到", "不确定", "并没有", "没有出现", "第一段", "第二段", "音频中", "说话人")
_QUOTES = "「」『』“”\"'‘’《》"
_LOOP = re.compile(r"(.{2,12}?)\1{3,}")


def clean(raw, ntok, max_new):
    """-> (text | None for abstain, flags)."""
    flags = []
    t = (raw or "").strip()
    if ntok >= max_new:
        flags.append("max_tokens")
    m = re.match(r"^(.{0,24}?)[:：]\s*", t)
    if m and any(k in m.group(1) for k in _PREFIX_KW):
        t = t[m.end():]
        flags.append("prefix")
    q = re.findall(r"[「“\"]([^」”\"]+)[」”\"]", t)
    if any(k in t for k in _EXPLAIN):
        if q:                                   # explanation with a quoted transcript: keep the quotes
            t = "".join(q)
            flags.append("explain_quoted")
        else:
            flags.append("explain")
            return None, flags
    t = t.strip(_QUOTES + " \n")
    if _LOOP.search(t):
        t = _LOOP.sub(r"\1", t)
        flags.append("loop")
    cjk = sum(1 for c in t if "一" <= c <= "鿿")
    lat = sum(1 for c in t if c.isascii() and c.isalpha())
    if lat > 0 and lat >= cjk:
        flags.append("latin")
        return None, flags
    if not toks(t):
        flags.append("empty")
        return None, flags
    return t, flags


def run_gpu(key, mode, feas=False):
    tag = tag_of(mode, feas)
    p = cache_path(tag, key)
    its, wav = items(key, set(feas_ids()) if feas else None)
    sig = [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in its]
    if p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sig:
        print(f"[r20b] {tag} {key}: cached", flush=True)
        return
    io = ASR / "_io"
    io.mkdir(parents=True, exist_ok=True)
    inp, out = io / f"{tag}-{key}-in.json", io / f"{tag}-{key}-out.json"
    inp.write_text(json.dumps({"wav": wav, "enrol_max_s": ENROL_MAX_S, "items": its}), "utf-8")
    waited = 0.0
    for attempt in range(4):
        waited += _wait()
        cmd = [str(PY), "-I", str(WORKER), "--in", str(inp), "--out", str(out), "--model_dir", model_dir(),
               "--mode", mode, "--max_gb", str(MAX_GB)]
        print("[r20b] " + " ".join(cmd), flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(CS.WORKERS))
        wall = time.time() - t0
        if r.returncode == 0:
            break
        print(f"[r20b] worker failed (rc {r.returncode}, attempt {attempt}); retrying after GPU wait", flush=True)
        time.sleep(60)
    else:
        raise SystemExit("[r20b] worker failed 4 times")
    res = json.loads(out.read_text("utf-8"))
    mx = res["meta"]["max_new_tokens"]
    texts, raws, flags, abst = {}, {}, {}, []
    for it in res["items"]:
        t, f = clean(it["raw"], it["ntok"], mx)
        raws[it["id"]] = it["raw"]
        flags[it["id"]] = f
        if t is None:
            abst.append(it["id"])
            texts[it["id"]] = ""
        else:
            texts[it["id"]] = t
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1), hf=HF,
                enrol_max_s=ENROL_MAX_S, n=len(its), n_abstain=len(abst), attempts=attempt + 1)
    write_json(p, {"sig": sig, "items": texts, "abstain": abst, "raw": raws, "flags": flags, "meta": meta})
    with open(OUT / "gpu_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"tag": tag, "key": key, **meta}, ensure_ascii=False) + "\n")
    print(json.dumps({"tag": tag, "key": key, **meta}, ensure_ascii=False), flush=True)


@functools.lru_cache(maxsize=None)
def llm(tag, key):
    """{i: chars | None (abstain)}"""
    d = json.loads(cache_path(tag, key).read_text("utf-8"))
    ab = set(d["abstain"])
    return {int(i): (None if i in ab else toks(t)) for i, t in d["items"].items()}


@functools.lru_cache(maxsize=None)
def llm_meta(tag, key):
    d = json.loads(cache_path(tag, key).read_text("utf-8"))
    return d


# ============================================================================ step 1: feasibility (dev) ====
def dev_feas():
    import pandas as pd
    k = FEAS_KEY
    ids = feas_ids()
    tg = RX.oracle_targets(k, 0.0)
    anc = RX.load(RX.ANCHOR, k)
    ado = {i: list(t) for i, t in enumerate(r18.texts_for(k, "CN-n5", "CN-n5"))}
    cond, unc = llm(tag_of("cond", True), k), llm(tag_of("uncond", True), k)
    hy = {"LLM_cond": lambda i: cond[i] or [], "LLM_uncond": lambda i: unc[i] or [],
          "MOSS": lambda i: toks(anc[i].text), "adopted_fusion": lambda i: ado[i],
          "FR_raw": lambda i: toks(RX.asr_texts("raw", "fireredasr2", k)[i]),
          "QW_raw": lambda i: toks(RX.asr_texts("raw", "qwen3asr", k)[i])}
    rows = []
    for i in ids:
        r = list(tg[i])
        row = dict(i=i, n_ref=len(r), cond_abstain=cond[i] is None, uncond_abstain=unc[i] is None)
        for n, f in hy.items():
            row[n] = Levenshtein.distance(f(i), r)
        rows.append(row)
    df = pd.DataFrame(rows)
    nref = df.n_ref.sum()
    cer = {n: round(100 * df[n].sum() / nref, 2) for n in hy}
    cov = df[~df.cond_abstain]
    cer_cov = {n: round(100 * cov[n].sum() / max(1, cov.n_ref.sum()), 2) for n in hy}
    gate = cer["LLM_cond"] <= cer["MOSS"] + 15 or cer["LLM_cond"] <= cer["LLM_uncond"] - 5
    dc, du = llm_meta(tag_of("cond", True), k), llm_meta(tag_of("uncond", True), k)
    fl = {m: dict(pd.Series([f for v in d["flags"].values() for f in v]).value_counts()) for m, d in
          (("cond", dc), ("uncond", du))}
    qual = []
    for i in ids[:10]:
        qual.append(dict(i=i, speaker=anc[i].speaker, dur=round(anc[i].end - anc[i].start, 2),
                         ref="".join(tg[i]), MOSS="".join(toks(anc[i].text)),
                         cond_raw=dc["raw"][str(i)], uncond_raw=du["raw"][str(i)],
                         FR_raw=RX.asr_texts("raw", "fireredasr2", k)[i], QW_raw=RX.asr_texts("raw", "qwen3asr", k)[i]))
    res = dict(key=k, n=len(ids), ref_chars=int(nref), cer=cer, cer_cond_covered=cer_cov, n_cond_covered=len(cov),
               n_abstain={"cond": int(df.cond_abstain.sum()), "uncond": int(df.uncond_abstain.sum())},
               flags={m: {a: int(b) for a, b in v.items()} for m, v in fl.items()}, gate=bool(gate),
               meta={"cond": dc["meta"], "uncond": du["meta"]})
    df.to_csv(OUT / "feas_segments.csv", index=False)
    write_json(OUT / "feas.json", {**res, "qual": qual})
    return res, qual


def cmd_feas():
    res, qual = dev_feas()
    print(json.dumps(res, ensure_ascii=False, indent=1))
    for q in qual:
        print(json.dumps(q, ensure_ascii=False))


# ============================================================================ step 4: fusion ====
def s_ids(key):
    return r18.cls_ids(key)[0]["S"]


def old_1best(key, i):
    """[(name, chars)] of the 7 old 1-best voters (6 FE, VV if not abstaining)."""
    out = [(n, toks(old)) for n, _, _, old in r18.seg_voters(key, "S", i)]
    v = r18.vv(key).get(i)
    if v is not None:
        out.append(("VV", list(v)))
    return out


def seg_fuse(key, i, cfg):
    """cfg None = adopted S rule (CN-n5) rebuilt here; else a CONFIGS key. -> (base, text, edits | None)."""
    if cfg == "C-2ofN":
        base, t, ed = r18.seg_fuse(key, "S", i, "CN-n5")
        c = llm(MODEL, key).get(i)
        if c is None:
            return base, t, ed
        sub = {g: o for kd, g, o, _ in ed if kd != "ins"}
        ins = {g: o for kd, g, o, _ in ed if kd == "ins"}
        lf, li = E.align(base, c)
        al = [E.align(base, x) for _, x in old_1best(key, i)]
        for g in range(len(base)):
            if lf[g] != base[g] and sum(1 for f, _ in al if f[g] == lf[g]) >= CONFIGS[cfg][1]:
                sub[g] = lf[g]
        for g in range(len(base) + 1):
            if li[g] and sum(1 for _, n in al if n[g] == li[g]) >= CONFIGS[cfg][1]:
                ins[g] = li[g]
        return base, "".join(RX.apply_edits(base, sub, ins)), None
    base = toks(E.load(E.ANCHOR, key)[i].text)
    hyps = []
    for name, model, recs, old in r18.seg_voters(key, "S", i):
        for c, cf, cb, p in r18.nbest_list(model, recs, 5):
            hyps.append(r18.votes_of(base, c, cf, cb, p, 0))
    v = r18.vv(key).get(i)
    if v is not None:
        v = list(v)
        hyps.append(r18.votes_of(base, v, [1.0] * len(v), 1.0, 1.0, 0))
    if cfg is not None:
        c = llm(MODEL, key).get(i)
        if c is not None:
            hyps.append(r18.votes_of(base, c, [1.0] * len(c), 1.0, CONFIGS[cfg][1], 0))
    t, ed = r18.vote_detail(base, hyps, W_MOSS)
    return base, t, ed


@functools.lru_cache(maxsize=None)
def s_out(key, cfg):
    return {i: seg_fuse(key, i, cfg) for i in s_ids(key)}


def texts_for(key, cfg):
    t = list(r18.texts_for(key, "CN-n5", "CN-n5"))
    if cfg is not None:
        for i, (_, x, _) in s_out(key, cfg).items():
            t[i] = x
    return t


def build(key, cfg, name):
    from . import r17
    return r17.hyps_from_texts(key, texts_for(key, cfg), name, r20b=f"CD:CN-n5|S:{cfg or 'adopted'}")


def check_adopted():
    mism = {}
    for k in RECS:
        ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")
        new = build(k, None, "x")
        mism[k] = sum(toks(a.text) != toks(b.text) or a.speaker != b.speaker for a, b in zip(ad, new))
        mism[k] += 1000 * sum(t != r18.class_out(k, "S", "CN-n5")[i][1] for i, (_, t, _) in s_out(k, None).items())
        ext = set(RX.extract_info(k)[0])
        mism[k] += 100000 * len(set(s_ids(k)) ^ ext)
    return mism


def score_systems(systems):
    from . import pipeline_fusion as PF
    its = []
    for name, spec in systems.items():
        for k in RECS:
            c = spec[k] if isinstance(spec, dict) else spec
            hs = build(k, c, name)
            write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
            its.append((name, k, hs))
    sc = PF.score_many(its, jobs=12)
    out = defaultdict(dict)
    for (n, k), m in sc.items():
        out[n][k] = m
    return dict(out)


def vs_adopted_chars(key, hyps):
    ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{key}.jsonl")
    seg = ch = 0
    for a, h in zip(ad, hyps):
        if toks(a.text) != toks(h.text):
            seg += 1
            ch += Levenshtein.distance(toks(a.text), toks(h.text))
    return seg, ch


# ============================================================================ step 3: dev (ORACLE) ====
OLD = ["FR_raw", "FR_tse", "FR_sep", "QW_raw", "QW_tse", "QW_sep"]


def dev_cer_rows():
    from . import fe_fusion2 as FF2
    rows, errs = [], []
    for k in RECS:
        tg = RX.oracle_targets(k, 0.0)
        anc = RX.load(RX.ANCHOR, k)
        L = llm(MODEL, k)
        ado = texts_for(k, None)
        vvk = r18.vv(k)
        for i in s_ids(k):
            r = list(tg[i])
            hy = {"MOSS": toks(anc[i].text), **dict(old_1best(k, i)), "LLM": L.get(i), "adopted": list(ado[i])}
            hy.setdefault("VV", None)
            row = dict(recording=k, i=i, n_ref=len(r), llm_cov=L.get(i) is not None, vv_cov=vvk.get(i) is not None)
            for n, h in hy.items():
                row[n] = Levenshtein.distance(h or [], r)
                if h is not None:
                    sm, ps = FF2.err_sets(h, r)
                    errs.append((k, i, n, frozenset(sm), frozenset(ps)))
            rows.append(row)
    return rows, errs


def dev_jaccard(errs):
    names = ["MOSS", *OLD, "VV", "LLM"]
    by = defaultdict(dict)
    for k, i, n, sm, ps in errs:
        by[(k, i)][n] = (sm, ps)
    out = []
    for a in names:
        for b in names:
            A = defaultdict(set)
            for (k, i), d in by.items():
                if a in d and b in d:
                    for j, key in enumerate(("same", "pos")):
                        A[key + "a"] |= {(k, i, *x) for x in d[a][j]}
                        A[key + "b"] |= {(k, i, *x) for x in d[b][j]}
            out.append(dict(a=a, b=b, J_same=len(A["samea"] & A["sameb"]) / max(1, len(A["samea"] | A["sameb"])),
                            J_pos=len(A["posa"] & A["posb"]) / max(1, len(A["posa"] | A["posb"]))))
    return out


def dev_prec_rows():
    from . import fe_fusion as FF
    rows = []
    for k in RECS:
        tw = RX.oracle_targets(k, 1.0)
        L = llm(MODEL, k)
        outs = {c: s_out(k, c) for c in [None, *CONFIGS]}
        for i in s_ids(k):
            base = toks(E.load(E.ANCHOR, k)[i].text)
            w = list(tw[i])
            e0 = CS.semiglobal(base, w)

            def rec(var, new):
                new = list(new)
                if new == base:
                    return
                rows.append(dict(recording=k, i=i, var=var, changed=Levenshtein.distance(base, new),
                                 net=CS.semiglobal(new, w) - e0))
            al = [(n, *E.align(base, c)) for n, c in old_1best(k, i)]
            if L.get(i) is not None:
                al.append(("LLM", *E.align(base, L[i])))
            ed = FF.top_edits(base, al)
            cells = defaultdict(list)
            for e in ed:
                cells[(sum(1 for n in e[3] if n != "LLM"), "LLM" in e[3])].append(e)
            for (k7, v), es in cells.items():
                rec(f"k7={k7}|llm={int(v)}", FF.apply(base, es))
                for typ in ("sub", "del", "ins"):
                    et = [e for e in es if e[0] == typ]
                    if et:
                        rec(f"k7={k7}|llm={int(v)}|{typ}", FF.apply(base, et))
            for c, o in outs.items():
                rec(f"cfg:{c or 'adopted'}", o[i][1])
    return rows


def prec_table(df, by=("var",)):
    g = df.groupby(list(by)).agg(changed=("changed", "sum"), net=("net", "sum"), n_seg=("i", "size")).reset_index()
    g["prec"] = (g.changed - g.net) / (2 * g.changed)
    return g


def cmd_run():
    import pandas as pd
    t0 = time.time()
    mism = check_adopted()
    print("adopted reproduction mismatches:", mism, flush=True)
    assert all(v == 0 for v in mism.values()), mism
    # dev
    rows, errs = dev_cer_rows()
    pd.DataFrame(rows).to_csv(OUT / "dev_cer.csv", index=False)
    pd.DataFrame(dev_jaccard(errs)).to_csv(OUT / "dev_jaccard.csv", index=False)
    dv = pd.DataFrame(dev_prec_rows())
    dv.to_csv(OUT / "dev_prec_seg.csv", index=False)
    pt = pd.concat([prec_table(dv).assign(group="pooled"),
                    prec_table(dv, ("recording", "var")).rename(columns={"recording": "group"})])
    pt.to_csv(OUT / "dev_prec.csv", index=False)
    print(f"[r20b] dev done {time.time() - t0:.0f} s", flush=True)
    # family
    systems = {f"{PREFIX}__adopted-rebuilt": None, **{f"{PREFIX}__S-{c}": c for c in CONFIGS}}
    sc = score_systems(systems)
    grid = {c: {k: sc[f"{PREFIX}__S-{c}"][k]["cpCER"] for k in RECS} for c in CONFIGS}
    sel = CS.loso_shared(grid)
    loso = {f"{PREFIX}__loso": {k: sel[split_recording(k)[0]] for k in RECS}}
    sc.update(score_systems(loso))
    ado = sc[f"{PREFIX}__adopted-rebuilt"]
    res = []
    for name, spec in {**systems, **loso}.items():
        for k in RECS:
            m = sc[name][k]
            hs = read_jsonl(HYPS_ROOT / name / f"{k}.jsonl")
            seg, ch = vs_adopted_chars(k, hs)
            res.append(dict(system=name, recording=k, device=split_recording(k)[1],
                            s_cfg=(spec[k] if isinstance(spec, dict) else spec) or "adopted",
                            kind="LOSO" if name.endswith("loso") else "in-sample", **m,
                            d_vs_adopted=m["cpCER"] - ado[k]["cpCER"], seg_changed_vs_adopted=seg,
                            chars_changed_vs_adopted=ch))
    pd.DataFrame(res).to_csv(OUT / "results.csv", index=False)
    write_json(OUT / "run.json", {"repro_mismatch": mism, "loso_sel": sel, "grid": grid})
    print(json.dumps({"sel": sel, "grid": grid}), flush=True)
    print(f"[r20b] run done {time.time() - t0:.0f} s", flush=True)


# ============================================================================ report ====
def _cer_groups(df, names):
    rows = []
    groups = [*((k, df[df.recording == k]) for k in RECS),
              *((f"session {s}", df[df.recording.str.startswith(s)]) for s in sorted({k.split("_")[0] for k in RECS})),
              *((f"all {d}", df[df.recording.str.endswith(d)]) for d in ("D1", "R1")), ("pooled", df)]
    for lab, g in groups:
        r = dict(group=lab, n_seg=len(g), ref_chars=int(g.n_ref.sum()))
        for n in names:
            r[n] = round(100 * g[n].sum() / max(1, g.n_ref.sum()), 1)
        rows.append(r)
    return rows


def gpu_cost():
    import pandas as pd
    p = OUT / "gpu_runs.jsonl"
    if not p.exists():
        return None
    g = pd.DataFrame([json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()])
    return g


def cmd_report():
    import pandas as pd
    L = ["# R20-B — audio-LLM speaker-conditioned transcription of the overlapped crops (Qwen2.5-Omni-7B)", ""]
    csv = []
    fe = json.loads((OUT / "feas.json").read_text("utf-8"))
    L += ["## Step 1 — feasibility (60 S segments of 20260909-6_D1; ORACLE/dev)", "",
          f"Segment CER (%) vs own-speaker reference in [start, end], pooled over {fe['n']} segments "
          f"({fe['ref_chars']} ref chars); abstentions = empty text:", "",
          md_table(pd.DataFrame([fe["cer"]])), "",
          f"On the {fe['n_cond_covered']} segments where the conditioned run does not abstain:", "",
          md_table(pd.DataFrame([fe["cer_cond_covered"]])), "",
          f"Abstentions: {fe['n_abstain']}; output flags: {fe['flags']}.", "",
          f"**Gate** (cond ≤ MOSS + 15 pp, or cond ≤ uncond − 5 pp): **{'PASS' if fe['gate'] else 'FAIL'}**.", "",
          "### Qualitative dump (first 10 of the 60; raw model output)", ""]
    for q in fe["qual"]:
        L += [f"- **i={q['i']}** ({q['speaker']}, {q['dur']} s)", f"  - REF  : {q['ref']}", f"  - MOSS : {q['MOSS']}",
              f"  - cond : {q['cond_raw']}", f"  - uncond: {q['uncond_raw']}", f"  - FR raw: {q['FR_raw']}",
              f"  - QW raw: {q['QW_raw']}"]
    L += [""]
    for m, v in fe["cer"].items():
        csv.append(dict(part="feas", kind="segCER", name=m, value=v))
    if (OUT / "dev_cer.csv").exists():
        c = pd.read_csv(OUT / "dev_cer.csv")
        names = ["MOSS", *OLD, "VV", "LLM", "adopted"]
        a = _cer_groups(c, names)
        b = _cer_groups(c[c.llm_cov], names)
        L += ["## Step 3 — dev on the full S set (ORACLE)", "",
              "Segment CER (%) on all S (VV / LLM abstention = empty text):", "", md_table(pd.DataFrame(a)), "",
              "On the LLM-covered subset (LLM does not abstain):", "", md_table(pd.DataFrame(b)), ""]
        ab = c.groupby("recording").llm_cov.mean()
        L += ["LLM abstention rate per recording: " + ", ".join(f"{k} {1 - v:.3f}" for k, v in ab.items()) +
              f"; pooled {1 - c.llm_cov.mean():.3f}.", ""]
        for r in a:
            csv.append(dict(part="dev", kind="segCER-allS", **r))
        for r in b:
            csv.append(dict(part="dev", kind="segCER-llmcov", **r))
        flags = defaultdict(int)
        for k in RECS:
            for v in llm_meta(MODEL, k)["flags"].values():
                for f in v:
                    flags[f] += 1
        L += [f"Output flags over the full run: {dict(flags)}.", ""]
        j = pd.read_csv(OUT / "dev_jaccard.csv")
        jn = ["MOSS", *OLD, "VV", "LLM"]
        for col in ("J_same", "J_pos"):
            piv = j.pivot(index="a", columns="b", values=col).loc[jn, jn].round(2).reset_index()
            L += [f"Error overlap **{col}** (pairs on segments where both voters give text):", "", md_table(piv), ""]
        pt = pd.read_csv(OUT / "dev_prec.csv")
        P = pt[pt.group == "pooled"].set_index("var")
        t = []
        for k7 in range(0, 8):
            d = {"k7 (old 1-best voters)": k7}
            for v in (0, 1):
                key = f"k7={k7}|llm={v}"
                d["LLM does not support" if v == 0 else "LLM supports"] = \
                    f"{P.loc[key, 'prec']:.3f} ({int(P.loc[key, 'changed'])})" if key in P.index else ""
            t.append(d)
        L += ["### Precision-by-support (pooled; top non-MOSS option among 6 FE 1-best + VV + LLM; precision = "
              "(changed − net)/(2·changed), semi-global vs own-speaker ref in [start−1, end+1]; changed chars in "
              "brackets)", "", md_table(pd.DataFrame(t)), ""]
        t = []
        for k7 in range(0, 8):
            for typ in ("sub", "del", "ins"):
                key = f"k7={k7}|llm=1|{typ}"
                if key in P.index:
                    t.append(dict(k7=k7, type=typ, prec=round(P.loc[key, "prec"], 3), changed=int(P.loc[key, "changed"])))
        L += ["LLM-supported options by edit type:", "", md_table(pd.DataFrame(t)), ""]
        t = []
        for cfg in ["adopted", *CONFIGS]:
            d = dict(cfg=cfg)
            for g in [*RECS, "pooled"]:
                r = pt[(pt.group == g) & (pt["var"] == f"cfg:{cfg}")]
                d[g.replace("2026", "")] = round(float(r.prec.iloc[0]), 3) if len(r) else None
            r = pt[(pt.group == "pooled") & (pt["var"] == f"cfg:{cfg}")]
            d["pooled changed"], d["pooled net"] = int(r.changed.iloc[0]), int(r.net.iloc[0])
            t.append(d)
        L += ["Precision of each configuration's S changes vs MOSS:", "", md_table(pd.DataFrame(t)), ""]
        for r in pt.to_dict("records"):
            csv.append(dict(part="dev", kind="prec", **r))
    if (OUT / "results.csv").exists():
        r = pd.read_csv(OUT / "results.csv")
        run = json.loads((OUT / "run.json").read_text("utf-8"))
        t = []
        for name in r.system.unique():
            g = r[r.system == name].set_index("recording")
            d = dict(system=name.replace(PREFIX + "__", ""))
            for dv in ("D1", "R1"):
                d[dv] = round(g[g.device == dv].cpCER.mean(), 2)
            for k in RECS:
                d[k.replace("2026", "")] = f"{g.loc[k, 'cpCER']:.2f} ({g.loc[k, 'd_vs_adopted']:+.2f})"
            d["worst Δ"] = round(g.d_vs_adopted.max(), 2)
            for dv in ("D1", "R1"):
                gg = g[g.device == dv]
                d[f"S/I/D {dv}"] = "/".join(f"{gg[x].mean():.2f}" for x in ("cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate")) \
                    if "cpCER_sub_rate" in gg else ""
            d["chars Δ vs adopted"] = int(g.chars_changed_vs_adopted.sum())
            t.append(d)
        L += ["## Step 4 — family (CD = CN-n5 fixed; S class varies); Δ vs adopted per recording", "",
              md_table(pd.DataFrame(t)), "", f"LOSO picks (held-out session → config): {run['loso_sel']}.", ""]
        lo = r[r.system == f"{PREFIX}__loso"]
        ld = {dv: lo[lo.device == dv].cpCER.mean() for dv in ("D1", "R1")}
        ok = ld["D1"] <= ADOPTED_LOSO["D1"] + 1e-9 and ld["R1"] <= ADOPTED_LOSO["R1"] + 1e-9 and \
            lo.d_vs_adopted.max() <= 0.3
        L += [f"**Family LOSO {ld['D1']:.2f} / {ld['R1']:.2f} vs {ADOPTED_LOSO['D1']} / {ADOPTED_LOSO['R1']}; worst "
              f"recording {lo.d_vs_adopted.max():+.2f} → {'PASS' if ok else 'FAIL'}**", ""]
        for x in r.to_dict("records"):
            csv.append(dict(part="family", kind=x["kind"], **{a: x[a] for a in ("system", "recording", "cpCER",
                                                                                 "d_vs_adopted")}))
    g = gpu_cost()
    if g is not None:
        L += ["## GPU", "", md_table(g[["tag", "key", "n", "n_abstain", "audio_s", "enrol_s", "load_s", "wall_s",
                                        "process_wall_s", "gpu_wait_s", "peak_mem_gb", "attempts"]]), "",
              f"Total process minutes {g.process_wall_s.sum() / 60:.1f}; decode minutes {g.wall_s.sum() / 60:.1f}; "
              f"waiting for memory {g.gpu_wait_s.sum() / 60:.1f} min.", ""]
    L += ["## Pre-registration (verbatim)", "", (OUT / "PREREG.md").read_text("utf-8")]
    (OUT / "results_auto.md").write_text("\n".join(L), "utf-8")
    pd.DataFrame(csv).to_csv(OUT / "results.csv.dev", index=False)
    print("\n".join(L[:60]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--key", nargs="*")
    ap.add_argument("--mode", default="cond")
    ap.add_argument("--feas", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "gpu":
        for k in a.key or RECS:
            for m in a.mode.split(","):
                run_gpu(k, m, a.feas)
    else:
        globals()["cmd_" + a.cmd]()


if __name__ == "__main__":
    main()
