"""Phase 2 R13-A (resumed on the V7 base): more independent voters for the cross-front-end fusion on S.
Pre-registration: results/phase2/fe_fusion2/PREREG.md (voter sets, 8 configs, gate, families, adoption rule), with the
amendment at its top: V7 (= adopted R14-A system: V6 + VibeVoice) replaces V6 as the base.

New voters: FireRedASR2-LLM (FL) on {raw, tse, sep} crops and MOSS (MO) re-decoding the {tse, sep} crops; caches in the
R10-A schema `results/phase2/ovl_retx/asr/<version>/<model>/<rec>.json`.  Library reuse (unchanged): fe_fusion
(options / top_edits / apply / n_asr / prec_table / full_rows), r14 (vv_info: VibeVoice voter, abstentions), ovl_retx
(crop items, caches, targets, with_texts), asr_ens (align / vote), clean_seg_asr (semiglobal / loso_shared), p2score.
References only in `dev_*` functions.

    .venv/bin/python -m mtasr.ensemble.fe_fusion2 gpu --model fireredasr2llm --versions raw tse sep
    .venv/bin/python -m mtasr.ensemble.fe_fusion2 gpu --model moss --versions tse sep
    .venv/bin/python -m mtasr.ensemble.fe_fusion2 run      # descriptive tables + configs + gate + LOSO
    .venv/bin/python -m mtasr.ensemble.fe_fusion2 report
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import time
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..data import PROJECT_ROOT
from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, read_jsonl, write_jsonl, split_recording
from . import asr_ens as E
from . import asr_ens3 as A3
from . import clean_seg_asr as CS
from . import fe_fusion as FF
from . import ovl_retx as RX
from . import ovl_tse as OT

OUT = RESULTS_ROOT / "phase2" / "fe_fusion2"
PREFIX = "moss-fefuse2"
RECS = RX.RECS
ANCHOR = RX.ANCHOR                      # MOSS base text on S (B-dom80); all segments outside S come from here
ADOPTED = "moss-r14a__V7-F2-w3"         # amendment: adopted best is now the R14-A V7 fusion
ADOPTED_LOSO = {"D1": 31.29, "R1": 31.54}
GATE_PREC = 0.55
GROUPS = {"FR": "fireredasr2", "QW": "qwen3asr", "FL": "fireredasr2llm", "MO": "moss"}
GFES = {"FR": ["raw", "tse", "sep"], "QW": ["raw", "tse", "sep"], "VV": ["raw"], "FL": ["raw", "tse", "sep"],
        "MO": ["tse", "sep"]}
# voter order = V6, VibeVoice (as in r14.a_seg), then the new groups
VSETS = {"V7": ["FR", "QW", "VV"], "V7L": ["FR", "QW", "VV", "FL"], "V7M": ["FR", "QW", "VV", "MO"],
         "V7A": ["FR", "QW", "VV", "FL", "MO"]}
VSET_LABEL = {"V7": "V7 (adopted)", "V7L": "V7+LLM", "V7M": "V7+MOSSc", "V7A": "V7+all"}
F1_GROUPS = ["FR", "QW", "VV", "FL", "MO"]
CONFIGS = ["V7L-F2-w3", "V7L-F2-w4", "V7M-F2-w3", "V7M-F2-w4", "V7A-F2-w3", "V7A-F2-w4", "V7A-F1-n2", "V7A-F1-n3"]
FAMILY_OF = {"V7L-F2-w3": "F2-V7L", "V7L-F2-w4": "F2-V7L", "V7M-F2-w3": "F2-V7M", "V7M-F2-w4": "F2-V7M",
             "V7A-F2-w3": "F2-V7A", "V7A-F2-w4": "F2-V7A", "V7A-F1-n2": "F1-V7A", "V7A-F1-n3": "F1-V7A"}
FAMILIES = ["F2-V7M", "F2-V7A", "F2-V7L", "F1-V7A"]        # pre-registered tie order (V8m, V11, V9, F1-V11)
CHECK = "V7-F2-w3"                                        # reproduction of the adopted best (not a config)
toks = RX.toks
LLM = A3.MODELS["fireredasr2llm"]
MOSS_PY = PROJECT_ROOT / "envs/moss/venv/bin/python"
GPU_LOG = OUT / "gpu_runs.jsonl"


# ===================================================================== GPU ====
def run_new(v, model, key, limit=0):
    p = RX.asr_cache(v, model, key)
    items = RX.asr_items(key, v)
    if limit:
        items = items[:limit]
    sig = [[x["id"], round(x["start"], 3), round(x["end"], 3)] for x in items]
    if not limit and p.exists() and json.loads(p.read_text("utf-8")).get("sig") == sig:
        print(f"[fe_fusion2] {v} {model} {key}: cached", flush=True)
        return
    tmp = RX.ASR / "_io"
    tmp.mkdir(parents=True, exist_ok=True)
    inp, out = tmp / f"{v}-{model}-{key}-in.json", tmp / f"{v}-{model}-{key}-out.json"
    inp.write_text(json.dumps({"pad": 0.0, "items": items}), "utf-8")
    if model == "fireredasr2llm":
        waited = OT._gpu_wait(LLM["need"])
        cmd = [str(LLM["py"]), "-I", str(CS.WORKERS / LLM["worker"]), "--in", str(inp), "--out", str(out),
               "--model_dir", str(LLM["model_dir"]), "--max_batch", "1", "--max_audio_s", "60"]
        cwd, env = str(CS.WORKERS), None
    else:
        waited = OT._gpu_wait(14.0)            # brief: ≥ 14 GB free for the MOSS crop decodes (≈ 12 GB peak)
        cmd = [str(MOSS_PY), "-m", "mtasr.e2e.moss_crops", "--in", str(inp), "--out", str(out)]
        cwd, env = str(PROJECT_ROOT), {**os.environ, "HF_HUB_OFFLINE": "1"}
    print("[fe_fusion2] " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=cwd, env=env)
    wall = time.time() - t0
    res = json.loads(out.read_text("utf-8"))
    meta = dict(res["meta"], process_wall_s=round(wall, 1), gpu_wait_s=round(waited, 1))
    if model == "fireredasr2llm":
        meta.update(hf=LLM["hf"], rev=LLM["rev"])
    rec = {"version": v, "model": model, "key": key, "n": len(items), "limit": limit, **meta}
    with open(GPU_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if limit:
        for it in res["items"][:5]:
            print(it["id"], it["text"], json.dumps(it.get("confidence"), ensure_ascii=False)[:200])
        return
    c = {"sig": sig, "items": {it["id"]: it["text"] or "" for it in res["items"]}, "meta": meta}
    c["conf"] = {it["id"]: it.get("confidence") for it in res["items"]}
    write_json(p, c)




# ===================================================================== voters ====
def voter_names(vs):
    return [f"{g}_{f}" for g in VSETS[vs] for f in GFES[g]]


ALL = voter_names("V7A")
NEW = [n for n in ALL if n.split("_")[0] in ("FL", "MO")]


def _vv(key):
    from . import r14                                   # lazy: r14 imports this module
    return r14.vv_info(key)[0]


@functools.lru_cache(maxsize=None)
def texts(key):
    """{voter: {i: chars or None}}; None = abstain (VibeVoice without a same-speaker segment)."""
    out = {f"{g}_{f}": {i: toks(t) for i, t in RX.asr_texts(f, GROUPS[g], key).items()}
           for g in VSETS["V7A"] if g != "VV" for f in GFES[g]}
    out["VV_raw"] = _vv(key)
    return out


def seg_voters(vs, key, i):
    t = texts(key)
    return [(n, t[n][i]) for n in voter_names(vs) if t[n].get(i) is not None]


def base_text(key, i):
    return toks(RX.load(ANCHOR, key)[i].text)


def groups_of(sup):
    return sorted({n.split("_")[0] for n in sup})


def f1_groups(base, al, n_min):
    """Group FR / QW / FL supports iff ≥ 2 of its 3 versions give the option, MO iff 2 of 2, VV iff it gives it."""
    slot, gap = FF.options(base, al)
    ed = []
    for kp, d in [*((("s", g), d) for g, d in enumerate(slot)), *((("i", g), d) for g, d in enumerate(gap))]:
        ok = []
        for o, v in d.items():
            ng = sum(1 for g in F1_GROUPS if FF.n_asr(v, g) >= (1 if g == "VV" else 2))
            if ng >= n_min:
                ok.append((len(v), o, v))
        if ok:
            ok.sort(key=lambda x: (-x[0], x[1]))
            _, o, v = ok[0]
            k = "ins" if kp[0] == "i" else ("del" if o == "" else "sub")
            ed.append((k, kp[1], o, v))
    return "".join(FF.apply(base, ed))


def seg_outputs(key, i):
    base = base_text(key, i)
    out, als = {}, {}
    for vs in VSETS:
        al = [(n, *E.align(base, c)) for n, c in seg_voters(vs, key, i)]
        als[vs] = al
        for w in (3, 4):
            out[f"{vs}-F2-w{w}"] = E.vote(base, [(f, ins, 1.0) for _, f, ins in al], float(w), 1, False)
    for n in (2, 3):
        out[f"V7A-F1-n{n}"] = f1_groups(base, als["V7A"], n)
    return base, als, out


# ===================================================================== dev (ORACLE) ====
def err_sets(h, r):
    """Error sets of hyp h vs reference r: same (pos, hyp output) and pos-only."""
    same, pos = set(), set()
    for op in Levenshtein.editops(h, r):
        if op.tag == "replace":
            same.add(("s", op.dest_pos, h[op.src_pos]))
            pos.add(("s", op.dest_pos))
        elif op.tag == "insert":          # ref char missing in hyp = deletion error
            same.add(("s", op.dest_pos, ""))
            pos.add(("s", op.dest_pos))
        else:                              # hyp char not in ref = insertion error at ref gap dest_pos
            same.add(("i", op.dest_pos, h[op.src_pos]))
            pos.add(("i", op.dest_pos))
    return same, pos


def dev_voters():
    """Segment CER on all S (VV abstention = empty text) and on the VV-covered subset; Jaccard of error sets
    (pairs with VV on the VV-covered subset only, all other pairs on all of S)."""
    names = ["MOSS"] + ALL
    cer = []
    E_same, E_pos, C_same, C_pos = (defaultdict(set) for _ in range(4))
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        tg = RX.oracle_targets(k, 0.0)
        t = texts(k)
        for i in ids:
            r = list(tg[i])
            cov = t["VV_raw"].get(i) is not None
            hyp = {"MOSS": base_text(k, i), **{n: (t[n].get(i) or []) for n in ALL}}
            row = dict(recording=k, i=i, n_ref=len(r), vv_covered=cov)
            for n in names:
                row[n] = Levenshtein.distance(hyp[n], r)
                s, p = err_sets(hyp[n], r)
                s, p = {(k, i, *x) for x in s}, {(k, i, *x) for x in p}
                E_same[n] |= s
                E_pos[n] |= p
                if cov:
                    C_same[n] |= s
                    C_pos[n] |= p
            cer.append(row)
    jac = []
    for a in names:
        for b in names:
            S_, P_ = (C_same, C_pos) if "VV_raw" in (a, b) else (E_same, E_pos)
            js = len(S_[a] & S_[b]) / max(1, len(S_[a] | S_[b]))
            jp = len(P_[a] & P_[b]) / max(1, len(P_[a] | P_[b]))
            jac.append(dict(a=a, b=b, J_same=js, J_pos=jp))
    return cer, jac


def dev_rows():
    rows = []
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        tw = RX.oracle_targets(k, 1.0)
        for i in ids:
            base, als, outs = seg_outputs(k, i)
            w = list(tw[i])
            e0 = CS.semiglobal(base, w)

            def rec(var, new):
                new = list(new)
                if new == base:
                    return
                rows.append(dict(recording=k, i=i, var=var, changed=Levenshtein.distance(base, new),
                                 net=CS.semiglobal(new, w) - e0))
            for vs, al in als.items():
                ed = FF.top_edits(base, al)
                for kk in range(1, len(voter_names(vs)) + 1):
                    eq = [e for e in ed if len(e[3]) == kk]
                    ge = [e for e in ed if len(e[3]) >= kk]
                    if eq:
                        rec(f"{vs}|sup=={kk}", FF.apply(base, eq))
                        for typ in ("sub", "del", "ins"):
                            et = [e for e in eq if e[0] == typ]
                            if et:
                                rec(f"{vs}|sup=={kk}|{typ}", FF.apply(base, et))
                    if ge:
                        rec(f"{vs}|sup>={kk}", FF.apply(base, ge))
                if vs == "V7A":
                    by_ng, by_pat = defaultdict(list), defaultdict(list)
                    cells = defaultdict(list)
                    for e in ed:
                        gs = groups_of(e[3])
                        by_ng[len(gs)].append(e)
                        by_pat["+".join(gs)].append(e)
                        k7 = sum(1 for n in e[3] if n.split("_")[0] in ("FR", "QW", "VV"))
                        cells[f"k7={k7}|FL={int('FL' in gs)}"].append(e)
                        cells[f"k7={k7}|MO={int('MO' in gs)}"].append(e)
                        cells[f"k7={k7}|new={int('FL' in gs or 'MO' in gs)}"].append(e)
                    for ng, es in by_ng.items():
                        rec(f"V7A|grp=={ng}", FF.apply(base, es))
                    for ng in range(1, 6):
                        es = [e for e in ed if len(groups_of(e[3])) >= ng]
                        if es:
                            rec(f"V7A|grp>={ng}", FF.apply(base, es))
                    for pat, es in by_pat.items():
                        rec(f"V7A|pat:{pat}", FF.apply(base, es))
                    for c, es in cells.items():
                        rec(f"V7A|{c}", FF.apply(base, es))
            for c, t in outs.items():
                rec(f"cfg:{c}", t)
                ops = Levenshtein.editops(base, list(t))
                for typ, tag in (("sub", "replace"), ("del", "delete"), ("ins", "insert")):
                    o = [op for op in ops if op.tag == tag]
                    if o and len(o) < len(ops):
                        rec(f"cfg:{c}|{typ}", FF._apply_ops(base, list(t), o))
    return rows


# ===================================================================== scoring ====
def build(cfgs):
    var = {c: {} for c in cfgs}
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        new = {c: {} for c in cfgs}
        for i in ids:
            _, _, outs = seg_outputs(k, i)
            for c in cfgs:
                new[c][i] = outs[c]
        for c in cfgs:
            var[c][k] = RX.with_texts(k, new[c], f"{PREFIX}__{c}", fefuse2=c)
    return var


def cmd_run():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cer, jac = dev_voters()
    pd.DataFrame(cer).to_csv(OUT / "dev_voter_cer.csv", index=False)
    pd.DataFrame(jac).to_csv(OUT / "dev_jaccard.csv", index=False)
    df = pd.DataFrame(dev_rows())
    df.to_csv(OUT / "dev_segments.csv", index=False)
    pt = FF.prec_table(df)
    pt.to_csv(OUT / "prec.csv", index=False)

    def pooled(c):
        r = pt[(pt.group == "pooled") & (pt["var"] == f"cfg:{c}")]
        return float(r.prec.iloc[0]) if len(r) else float("nan")
    pp = {c: pooled(c) for c in CONFIGS + [CHECK]}
    gated = [c for c in CONFIGS if pp[c] >= GATE_PREC]
    print("pooled precision", pp, "gated", gated, flush=True)
    to_score = gated + [CHECK]
    var = build(to_score)
    mism = 0
    for k in RECS:
        ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")
        assert len(ad) == len(var[CHECK][k])
        mism += sum(toks(a.text) != toks(b.text) or a.speaker != b.speaker for a, b in zip(ad, var[CHECK][k]))
    print("reproduction check: segments differing from", ADOPTED, "=", mism, flush=True)
    for c in gated:
        for k in RECS:
            write_jsonl(var[c][k], HYPS_ROOT / f"{PREFIX}__{c}" / f"{k}.jsonl")
    rows = []
    for c in gated:
        rows += FF.full_rows(f"{PREFIX}__{c}", var[c], "in-sample", lambda k, c=c: c)
    fams = defaultdict(list)
    for c in gated:
        fams[FAMILY_OF[c]].append(c)
    if gated:
        fams["ALL"] = list(gated)
    loso = {}
    for f, cs in fams.items():
        grid = {c: {r["recording"]: r["cpCER"] for r in rows if r["cfg"] == c and r["kind"] == "in-sample"} for c in cs}
        sel = CS.loso_shared(grid)
        name = f"{PREFIX}__loso-{f}"
        per = {}
        for k in RECS:
            per[k] = [h.replace(system=name) for h in var[sel[split_recording(k)[0]]][k]]
            write_jsonl(per[k], HYPS_ROOT / name / f"{k}.jsonl")
        rows += FF.full_rows(name, per, f"LOSO-{f}", lambda k, sel=sel: sel[split_recording(k)[0]])
        loso[f] = sel
    adopted = FF.full_rows(ADOPTED, {k: list(read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")) for k in RECS},
                           "adopted", lambda k: "adopted")
    write_json(OUT / "scores.json", {"pooled_prec": pp, "gated": gated, "loso_sel": loso, "rows": rows,
                                     "adopted": adopted, "repro_mismatch": mism, "cpu_s": round(time.time() - t0, 1)})
    print(json.dumps({"gated": gated, "loso": loso}), flush=True)


# ===================================================================== report ====
def _mean(rows, d, col="cpCER"):
    v = [r[col] for r in rows if r["recording"].endswith(d) and r.get(col) is not None]
    return float(np.mean(v)) if v else float("nan")


def short(k):
    return k.replace("2026", "")


def gpu_minutes():
    if not GPU_LOG.exists():
        return []
    agg = defaultdict(lambda: dict(runs=0, n=0, audio_s=0.0, wall_s=0.0, proc_s=0.0, peak=0.0, cap=0))
    for l in GPU_LOG.read_text("utf-8").splitlines():
        x = json.loads(l)
        a = agg[(x["model"].split("/")[-1], x["version"], "smoke" if x.get("limit") else "full")]
        a["runs"] += 1
        a["n"] += x["n"]
        a["audio_s"] += x.get("audio_s", 0)
        a["wall_s"] += x.get("wall_s", 0)
        a["proc_s"] += x.get("process_wall_s", 0)
        a["peak"] = max(a["peak"], x.get("peak_mem_gb", 0))
        a["cap"] += x.get("n_hit_cap", 0)
    return [dict(model=m, version=v, run=r, processes=a["runs"], crops=a["n"], audio_min=round(a["audio_s"] / 60, 1),
                 decode_min=round(a["wall_s"] / 60, 1), process_min=round(a["proc_s"] / 60, 1),
                 peak_GB_reported=a["peak"], length_cap_hits=a["cap"]) for (m, v, r), a in sorted(agg.items())]


def cmd_report():
    import pandas as pd
    sc = json.loads((OUT / "scores.json").read_text("utf-8"))
    pt = pd.read_csv(OUT / "prec.csv")
    cer = pd.read_csv(OUT / "dev_voter_cer.csv")
    jac = pd.read_csv(OUT / "dev_jaccard.csv")
    names = ["MOSS"] + ALL
    L = ["# R13-A (resumed on the V7 base) — more independent voters for the fusion on S", ""]
    interp = OUT / "interpretation.md"
    if interp.exists():
        L += [interp.read_text("utf-8"), ""]
    csv = []

    def pr(g, var):
        r = pt[(pt.group == g) & (pt["var"] == var)]
        return (round(float(r.prec.iloc[0]), 3), int(r.changed.iloc[0]), int(r.net.iloc[0])) if len(r) else (None, 0, 0)

    # ---- system scores first
    adp = {r["recording"]: r for r in sc["adopted"]}
    rows = sc["rows"]
    t = []
    allrows = sc["adopted"] + rows
    for name in dict.fromkeys(r["system"] for r in allrows):
        rr = [r for r in allrows if r["system"] == name]
        d = dict(system=name.replace(PREFIX + "__", ""), kind=rr[0]["kind"], D1=round(_mean(rr, "D1"), 2),
                 R1=round(_mean(rr, "R1"), 2))
        for r in rr:
            d[short(r["recording"])] = f"{r['cpCER']:.2f} ({r['cpCER'] - adp[r['recording']]['cpCER']:+.2f})"
        d["worst Δ"] = round(max(r["cpCER"] - adp[r["recording"]]["cpCER"] for r in rr), 2)
        for x in ("D1", "R1"):
            d[f"S/I/D {x}"] = "/".join(f"{_mean(rr, x, c):.2f}" for c in ("cpCER_sub_rate", "cpCER_ins_rate",
                                                                            "cpCER_del_rate"))
        d["chars sub/ins vs MOSS base"] = f"{sum(r['chars_sub'] for r in rr)}/{sum(r['chars_ins'] for r in rr)}"
        if rr[0]["kind"].startswith("LOSO"):
            d["picks (0909-1 / 0909-6 / 0915-6)"] = " / ".join(r["cfg"] for r in rr if r["recording"].endswith("D1"))
        t.append(d)
    verdict = []
    for f in FAMILIES:
        if f not in sc["loso_sel"]:
            verdict.append(f"| {f} | no gated config | – | – | – | not scored (pre-registered gate) |")
            continue
        lo = [r for r in rows if r["kind"] == f"LOSO-{f}"]
        m = {x: _mean(lo, x) for x in ("D1", "R1")}
        worst = max(r["cpCER"] - adp[r["recording"]]["cpCER"] for r in lo)
        ok = m["D1"] <= ADOPTED_LOSO["D1"] + 1e-9 and m["R1"] <= ADOPTED_LOSO["R1"] + 1e-9 and worst <= 0.3 + 1e-9
        verdict.append(f"| {f} | {', '.join(sorted(set(sc['loso_sel'][f].values())))} | {m['D1']:.2f} | {m['R1']:.2f} "
                       f"| {worst:+.2f} | **{'PASS' if ok else 'FAIL'}** |")
    L += ["## Verdict (adoption rule: family LOSO ≤ 31.29 / 31.54 and no recording > +0.3 pp vs `moss-r14a__V7-F2-w3`)",
          "", "| family | configs picked | LOSO D1 | LOSO R1 | worst recording | rule |", "|---|---|---|---|---|---|",
          *verdict, ""]
    if "ALL" in sc["loso_sel"]:
        lo = [r for r in rows if r["kind"] == "LOSO-ALL"]
        L += [f"LOSO over all gated configs (reported only, not a candidate): D1 {_mean(lo, 'D1'):.2f} / R1 "
              f"{_mean(lo, 'R1'):.2f}.", ""]
    L += [f"Reproduction check: `{CHECK}` recomputed by this code differs from `{ADOPTED}` on "
          f"{sc['repro_mismatch']} segments.", ""]
    L += ["## System scores (cpCER %, Δ vs adopted best `moss-r14a__V7-F2-w3` per recording)", "",
          f"Gated configs: {sc['gated'] or 'none'}. in-sample rows choose nothing; LOSO rows choose the config per "
          "held-out session on the other two sessions (both devices, mean cpCER), shared across devices. D1 / R1 = "
          "macro over the 3 sessions per device, never combined. S/I/D = cpCER sub / ins / del rates. chars = characters "
          "changed vs the MOSS base text over the 6 recordings (all of S, incl. the adopted V7 edits).", "",
          md_table(pd.DataFrame(t)), ""]
    # ---- per-config precision
    t = []
    for c in CONFIGS + [CHECK]:
        d = dict(cfg=c)
        for g in [*RECS, "all D1", "all R1", "pooled"]:
            d[short(g)] = pr(g, f"cfg:{c}")[0]
        p, ch, n = pr("pooled", f"cfg:{c}")
        d.update(changed=ch, net=n)
        for typ in ("sub", "del", "ins"):
            d[f"{typ} prec"] = pr("pooled", f"cfg:{c}|{typ}")[0]
        d["gate"] = ("PASS" if c in sc["gated"] else "fail") if c in CONFIGS else "adopted (check)"
        t.append(d)
    L += ["## Per-config ORACLE precision (accuracy of the changes) and gate (pooled ≥ 0.55)", "",
          "prec = (changed − net) / (2·changed) vs the own-speaker reference in [start−1, end+1]; changed = Levenshtein "
          "chars vs the MOSS base text on S; net < 0 = fewer errors. ORACLE/dev only.", "",
          md_table(pd.DataFrame(t)), ""]
    # ---- voter CER
    t = []
    for n in names:
        d = dict(voter=n)
        for g, gg in [*((short(k), cer[cer.recording == k]) for k in RECS),
                      *((f"all {x}", cer[cer.recording.str.endswith(x)]) for x in ("D1", "R1")), ("pooled", cer),
                      ("pooled VV-covered", cer[cer.vv_covered])]:
            d[g] = round(100 * gg[n].sum() / gg.n_ref.sum(), 2)
        t.append(d)
        csv.append(dict(kind="dev-voter-CER", system=n, **{k: v for k, v in d.items() if k != "voter"}))
    L += ["## Per-voter segment CER on S (ORACLE/dev)", "",
          "Σ Levenshtein(text, own-speaker reference in [start, end]) / Σ |ref| over the 1,238 extracted S segments "
          "(R10-A definition; VV abstentions count as empty text except in the last column, which is the VV-covered "
          "subset). MOSS = anchor text. %.", "", md_table(pd.DataFrame(t)), ""]
    # ---- jaccard
    for col, title in (("J_same", "same wrong output at the same reference place (primary)"),
                       ("J_pos", "wrong at the same reference position / gap, any output (secondary)")):
        m = jac.pivot(index="a", columns="b", values=col).loc[names, names]
        tt = [{"": a, **{b: ("" if a == b else f"{m.loc[a, b]:.2f}") for b in names}} for a in names]
        L += [f"### Pairwise error overlap {col}: {title}", "",
              "All of S; pairs involving VV on the VV-covered segments only.", "", md_table(pd.DataFrame(tt)), ""]
    for r in jac.to_dict("records"):
        csv.append(dict(kind="dev-jaccard", **r))

    def grp(n):
        return n.split("_")[0] if n != "MOSS" else "MOSS"
    gs = ["MOSS", "FR", "QW", "VV", "FL", "MO"]
    for col in ("J_same", "J_pos"):
        tt = []
        for a in gs:
            d = {"group": a}
            for b in gs:
                v = jac[(jac.a != jac.b) & (jac.a.map(grp) == a) & (jac.b.map(grp) == b)][col]
                d[b] = round(float(v.mean()), 3) if len(v) else None
            tt.append(d)
        L += [f"Mean {col} within / between groups (diagonal = between front-end versions of the same ASR):", "",
              md_table(pd.DataFrame(tt)), ""]
    # ---- precision-by-support
    L += ["## Precision by voter support (ORACLE/dev)", "",
          "Support k = number of voters giving the top non-MOSS option at a MOSS slot / gap (VV abstaining = not "
          "supporting); applying exactly those edits; R12-A definition. Per-recording columns are precision.", ""]
    for vs in VSETS:
        nv = len(voter_names(vs))
        t = []
        for kk in range(1, nv + 1):
            for op in ("==", ">="):
                d = dict(support=f"{op} {kk}")
                for g in RECS:
                    d[short(g)] = pr(g, f"{vs}|sup{op}{kk}")[0]
                p, c, n = pr("pooled", f"{vs}|sup{op}{kk}")
                d.update(pooled=p, changed=c, net=n)
                if op == "==":
                    for typ in ("sub", "del", "ins"):
                        q = pr("pooled", f"{vs}|sup=={kk}|{typ}")
                        d[f"{typ} prec (chars)"] = f"{q[0]} ({q[1]})" if q[0] is not None else ""
                t.append(d)
        L += [f"### {VSET_LABEL[vs]} = {vs} ({nv} voters: {', '.join(voter_names(vs))})", "",
              md_table(pd.DataFrame(t)), ""]
    # with / without each new group agreeing (as R14-A): k7 = support among the 7 V7 voters
    for g, lab in (("FL", "FireRed-LLM (any of its 3 versions)"), ("MO", "MOSS-crops (either version)"),
                   ("new", "either new group")):
        t = []
        for k7 in range(0, 8):
            d = dict(k7=k7)
            for v in (0, 1):
                p, c, n = pr("pooled", f"V7A|k7={k7}|{g}={v}")
                d[f"{'with' if v else 'without'} {g}: prec (chars, net)"] = f"{p} ({c}, {n})" if p is not None else ""
            t.append(d)
        L += [f"### Top option at V7+all by k7 (support among the 7 V7 voters) × whether {lab} also gives it (pooled)",
              "", md_table(pd.DataFrame(t)), ""]
    t = []
    for op in ("==", ">="):
        for ng in range(1, 6):
            p, c, n = pr("pooled", f"V7A|grp{op}{ng}")
            t.append({"groups behind top option": f"{op} {ng}", **{short(g): pr(g, f"V7A|grp{op}{ng}")[0] for g in RECS},
                      "pooled": p, "changed": c, "net": n})
    L += ["### V7+all by number of distinct groups (FR, QW, VV, FL, MO) supporting the top option", "",
          md_table(pd.DataFrame(t)), ""]
    pats = sorted({v.split("pat:")[1] for v in pt["var"] if "pat:" in v}, key=lambda s: (len(s.split("+")), s))
    t = []
    for pat in pats:
        p, c, n = pr("pooled", f"V7A|pat:{pat}")
        t.append(dict(groups=pat, pooled_prec=p, changed=c, net=n))
    L += ["Top option by the exact set of supporting groups (V7+all, pooled):", "", md_table(pd.DataFrame(t)), ""]
    for r in pt.to_dict("records"):
        csv.append(dict(kind="dev-precision", **r))
    for r in allrows:
        csv.append(dict(kind=r["kind"], **{k: v for k, v in r.items() if k != "kind"}))
    g = gpu_minutes()
    if g:
        L += ["## GPU", "", "From `gpu_runs.jsonl` (all R13-A decodes, first session and resume). peak_GB_reported is the "
              "worker's own torch counter (it under-reports for MOSS; the brief estimates ≈ 12 GB, not measured here).", "",
              md_table(pd.DataFrame(g)), ""]
    L += ["## Pre-registration (verbatim, incl. the amendment)", "",
          (OUT / "PREREG.md").read_text("utf-8").split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")
    pd.DataFrame(csv).to_csv(OUT / "results.csv", index=False)
    print("written", OUT / "results.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gpu", "run", "report"])
    ap.add_argument("--model", choices=["fireredasr2llm", "moss"])
    ap.add_argument("--versions", nargs="+", default=["raw", "tse", "sep"])
    ap.add_argument("--keys", nargs="+", default=list(RECS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "gpu":
        for k in a.keys:
            for v in a.versions:
                run_new(v, a.model, k, a.limit)
    elif a.cmd == "run":
        cmd_run()
    else:
        cmd_report()


if __name__ == "__main__":
    main()
