"""Pipeline-stage factorial over cached inputs (Phase 2; pre-registration: results/phase2/pipeline_factorial/PREREGISTRATION.md).

Stages (in order): decode -> count -> centroid -> relabel -> hygiene (hygiene = constraint on the centroid moves).
All stage functions are imported from the library modules (reattr2, reattr3, diar_guided, reattr2_anchor); nothing
there is modified. reattr3 binds `anchor` at import time (greedy), so it is re-pointed here at runtime.

    .venv/bin/python -m mtasr.ensemble.pipeline_factorial cells greedy     # one process per decode (module state)
    .venv/bin/python -m mtasr.ensemble.pipeline_factorial cells beam2
    .venv/bin/python -m mtasr.ensemble.pipeline_factorial analyze
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, write_jsonl
from . import p2score as P

OUT = P.P2 / "pipeline_factorial"
DECODES = {"greedy": "moss_transcribe_diarize", "beam2": "moss__beam2"}
COUNTS = ["none", "vsplit", "M3", "M3t0.4", "M3stream"]
COUNT_MODEL = {"M3": "nemotron3", "M3t0.4": "nemotron3@t0.4", "M3stream": "nemotron3_stream"}
MARGINS = [0.0, 0.025, 0.05, 0.075, 0.10]
CENTROIDS = ["none"] + [f"A-m{m:g}" for m in MARGINS] + ["V2-m0.05", "A-m0.05-all"]
RELABELS = ["none", "M1"]
HYGIENES = ["none", "nso0.2"]
M1_MODEL = "nemotron3"
M1_PRM = dict(s_min=0.5, delta=0.1, scope="nonovl", new_x=30.0)
TOL = 0.2
ADOPTED = "moss-diarg__nemotron3__beam2__M3-diar+c0.05"
ADOPTED_CELL = "beam2__M3__A-m0.05__none__none"


def cells():
    """All meaningful cells in grid order + list of skipped combinations with the reason."""
    out, skipped = [], []
    for d in DECODES:
        for c in COUNTS:
            for ce in CENTROIDS:
                for r in RELABELS:
                    for h in HYGIENES:
                        name = f"{d}__{c}__{ce}__{r}__{h}"
                        if h != "none" and ce == "none":
                            skipped.append((name, "hygiene without a centroid step (no moves to constrain)"))
                        elif h != "none" and ce.endswith("-all"):
                            skipped.append((name, "hygiene on the all-segment control (constraint defined for non-overlapped moves; control is one cell)"))
                        else:
                            out.append(name)
    return out, skipped


def hyps_name(cell):
    return f"moss-pf__{cell}"


# ======================================================================= stage composition ====
def setup(decode):
    from . import diar_guided as DG, reattr3 as R3
    seg = DECODES[decode]
    DG.set_segments(seg, {"raw": seg})          # beam2: reattr2_anchor.configure re-points reattr2 caches
    R3.anchor = DG.anchor                        # reattr3 imported the greedy anchor at import time
    R3._C.clear()
    return DG


def labels_cell(DG, key, count, cent, relabel, hyg, cache):
    from . import reattr2 as R2, reattr3 as R3
    hyps = DG.anchor(key)
    raw = [h.speaker for h in hyps]
    info = {}
    ck = (key, count)
    if ck not in cache:
        if count == "none":
            lab = list(raw)
        elif count == "vsplit":
            lab, _ = R2.split_labels(key, hyps, "E")
            lab = list(lab)
        else:
            inf = {}
            lab = DG.m3(key, COUNT_MODEL[count], raw, "diar", post=None, info=inf)
            info["m3"] = inf.get("action")
        cache[ck] = (lab, info.get("m3"))
    lab, m3a = cache[ck]
    lab = list(lab)
    before = list(lab)
    nb = 0
    if cent != "none":
        emb, rest = cent.split("-m")
        model = {"A": "eres2net_aug_zh", "V2": "eres2netv2_zh"}[emb]
        if rest.endswith("-all"):
            lab = R3.centroid_step(key, model, lab, float(rest[:-4]), allseg=True)
        elif hyg == "nso0.2":
            lab, nb = R3.centroid_step_noselfovl(key, model, lab, float(rest), TOL)
        else:
            Es = [R2.transform(R2.seg_E(model, key)[0], "raw")]
            lab = R2.step_centroid_fused(Es, DG.nonovl_s(key), lab, "mean", float(rest))
    n_cent = sum(a != b for a, b in zip(before, lab))
    after_c = list(lab)
    if relabel == "M1":
        lab = DG.m1(key, M1_MODEL, lab, **M1_PRM)
    n_rel = sum(a != b for a, b in zip(after_c, lab))
    return lab, {"m3_action": m3a, "centroid_moves": n_cent, "blocked": nb, "relabel_moves": n_rel,
                 "moves_vs_decode": sum(a != b for a, b in zip(raw, lab))}


# =============================================================================== dedupe ====
def _canon(labels):
    m = {}
    return tuple(m.setdefault(l, len(m)) for l in labels)


def existing_index(seg, keys):
    """{key: {exact_labels_tuple: [systems]}} and partition-canonical index, over existing hyps dirs sharing the
    decode's segments (same start/end/text). ORACLE and pipeline_factorial dirs are excluded."""
    segsig = {k: [(round(h.start, 3), round(h.end, 3), h.text) for h in read_jsonl(HYPS_ROOT / seg / f"{k}.jsonl")] for k in keys}
    exact, canon = defaultdict(list), defaultdict(list)
    for d in sorted(HYPS_ROOT.iterdir()):
        n = d.name
        if not n.startswith("moss") or "ORACLE" in n or n.startswith("moss-pf__") or not d.is_dir():
            continue
        if not (n.startswith("moss-reattr") or n.startswith("moss-diarg") or n in DECODES.values()):
            continue
        labs = []
        ok = True
        for k in keys:
            p = d / f"{k}.jsonl"
            if not p.exists():
                ok = False
                break
            hy = read_jsonl(p)
            if len(hy) != len(segsig[k]) or any((round(h.start, 3), round(h.end, 3), h.text) != s for h, s in zip(hy, segsig[k])):
                ok = False
                break
            labs.append(tuple(h.speaker for h in hy))
        if not ok:
            continue
        exact[tuple(labs)].append(n)
        canon[tuple(_canon(l) for l in labs)].append(n)
    return exact, canon


def _pick(names):
    fixed = [n for n in names if "loso" not in n]
    return (fixed or names)[0]


# ================================================================================ cells ====
def run_cells(decode):
    import pandas as pd
    t0 = time.time()
    DG = setup(decode)
    seg = DECODES[decode]
    keys = recordings()
    allc, _ = cells()
    mine = [c for c in allc if c.startswith(decode + "__")]
    exact, canon = existing_index(seg, keys)
    print(f"[{decode}] existing systems on these segments: {sum(len(v) for v in exact.values())}", flush=True)
    cache, rows = {}, []
    from . import reattr3 as R3
    for ci, cell in enumerate(mine):
        _, count, cent, relabel, hyg = cell.split("__")
        labs, infos = {}, {}
        for k in keys:
            labs[k], infos[k] = labels_cell(DG, k, count, cent, relabel, hyg, cache)
        lt = tuple(tuple(labs[k]) for k in keys)
        ex = exact.get(lt, [])
        cn = canon.get(tuple(_canon(l) for l in lt), [])
        r = {"cell": cell, "decode": decode, "count": count, "centroid": cent, "relabel": relabel, "hygiene": hyg}
        hit = 0
        for k in keys:
            hyps = [h.replace(speaker=l) for h, l in zip(DG.anchor(k), labs[k])]
            p = P.CACHE / "fast" / f"{k}__{P._sig(hyps)}.json"
            hit += p.exists()
            r[k] = 100 * P.score("pf", k, hyps, fast=True)["cpCER"]
            r[f"nspk_{k}"] = len(set(labs[k]))
            r[f"selfovl_{k}"] = R3.self_overlap_s(DG.anchor(k), labs[k])
        for d in DEVICES:
            r[f"{d}"] = float(np.mean([r[f"{s}_{d}"] for s in SESSIONS]))
        r["mean"] = (r["D1"] + r["R1"]) / 2
        r["centroid_moves"] = sum(infos[k]["centroid_moves"] for k in keys)
        r["blocked"] = sum(infos[k]["blocked"] for k in keys)
        r["relabel_moves"] = sum(infos[k]["relabel_moves"] for k in keys)
        r["moves_vs_decode"] = sum(infos[k]["moves_vs_decode"] for k in keys)
        r["m3_actions"] = "; ".join(f"{k}:{infos[k]['m3_action']}" for k in keys) if count.startswith("M3") else ""
        r["score_cache_hits"] = hit
        r["existing_exact"] = _pick(ex) if ex else ""
        r["existing_partition"] = _pick(cn) if (cn and not ex) else ""
        if ex:
            r["hyps"] = _pick(ex)
        else:
            name = hyps_name(cell)
            for k in keys:
                out = [h.replace(speaker=l, system=name, provenance={
                    "method": "pipeline_factorial", "cell": cell, "decode": seg, "count": count,
                    "count_model": COUNT_MODEL.get(count), "centroid": cent, "relabel": relabel,
                    "relabel_cfg": json.dumps({"model": M1_MODEL, **M1_PRM}) if relabel == "M1" else None,
                    "hygiene": hyg, "orig_moss_speaker": h.speaker}) for h, l in zip(DG.anchor(k), labs[k])]
                write_jsonl(out, HYPS_ROOT / name / f"{k}.jsonl")
            r["hyps"] = name
        rows.append(r)
        print(f"[{decode}] {ci + 1}/{len(mine)} {cell}: D1 {r['D1']:.2f} R1 {r['R1']:.2f} "
              f"(cache {hit}/6{', = ' + r['existing_exact'] if ex else ''}) {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"cells_{decode}.csv", index=False)
    print(f"[{decode}] done {time.time() - t0:.0f}s", flush=True)


# ============================================================================= analysis ====
GATE = [("greedy__vsplit__A-m0.05__none__none", 34.19, 36.46), ("beam2__vsplit__A-m0.05__none__none", 34.09, 35.84),
        (ADOPTED_CELL, 32.44, 32.33)]
CHECKS = [("beam2__M3__A-m0.05__M1__none", 32.90, 30.95, "R4-F M3>M1"),
          ("greedy__vsplit__A-m0.05__none__nso0.2", 34.31, 36.44, "R3-C noselfovl0.2"),
          ("greedy__vsplit__A-m0.05-all__none__none", 34.99, 37.83, "R3-A retest_grid split+A-m0.05-allseg(ovl m0.05)"),
          ("greedy__M3__A-m0.05__none__none", 32.81, 32.95, "R4-B greedy M3+c0.05"),
          ("beam2__M3stream__A-m0.05__none__none", 32.13, 32.36, "R4-F streaming M3"),
          ("beam2__none__none__none__none", 38.44, 37.56, "moss__beam2"),
          ("greedy__none__none__none__none", 38.72, 37.83, "MOSS greedy")]

FAMILIES = {
    "F-margin (beam2+M3+A-m*)": lambda r: r.decode == "beam2" and r["count"] == "M3" and r.centroid.startswith("A-m") and not r.centroid.endswith("all") and r.relabel == "none" and r.hygiene == "none",
    "F-count (beam2+*+A-m0.05)": lambda r: r.decode == "beam2" and r.centroid == "A-m0.05" and r.relabel == "none" and r.hygiene == "none",
    "F-decode×count (+A-m0.05)": lambda r: r.centroid == "A-m0.05" and r.relabel == "none" and r.hygiene == "none",
    "F-embedder (beam2+M3+{none,A,V2,A-all} m0.05)": lambda r: r.decode == "beam2" and r["count"] == "M3" and r.centroid in ("none", "A-m0.05", "V2-m0.05", "A-m0.05-all") and r.relabel == "none" and r.hygiene == "none",
    "F-relabel (beam2+M3+A-m0.05+{none,M1})": lambda r: r.decode == "beam2" and r["count"] == "M3" and r.centroid == "A-m0.05" and r.hygiene == "none",
    "F-hygiene (beam2+M3+A-m0.05+{none,nso0.2})": lambda r: r.decode == "beam2" and r["count"] == "M3" and r.centroid == "A-m0.05" and r.relabel == "none",
    "F-beam2-all (140)": lambda r: r.decode == "beam2",
    "F-greedy-all (140)": lambda r: r.decode == "greedy",
    "FACTORIAL (all 280)": lambda r: True,
}


def _loso(df, members):
    from .reattr_sens import loso_shared
    sc = {c: {k: df.loc[c, k] / 100 for k in recordings()} for c in members}
    sel, cv = loso_shared(sc, members)
    per = {f"{s}_{d}": df.loc[sel[s], f"{s}_{d}"] for s in SESSIONS for d in DEVICES}
    return sel, 100 * cv["D1"], 100 * cv["R1"], per


def _effects(df, stage, levels, track):
    return {l: float(df[df[stage] == l][track].mean()) for l in levels}


def _interaction(df, a, b, track):
    """Two-way interaction strength on a balanced table: RMS of the cell means of (a, b) after removing the
    grand mean and both main effects (pp)."""
    g = df.groupby([a, b])[track].mean().unstack()
    res = g.values - g.values.mean(1, keepdims=True) - g.values.mean(0, keepdims=True) + g.values.mean()
    return float(np.sqrt(np.mean(res ** 2))), g


def md(df, fmt="{:.2f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


def analyze():
    import pandas as pd
    df = pd.concat([pd.read_csv(OUT / f"cells_{d}.csv") for d in DECODES], ignore_index=True)
    order, skipped = cells()
    df = df.set_index("cell").loc[order]
    df["cell"] = df.index
    keys = recordings()
    # ---------------------------------------------------------------- gate
    gate_rows, ok = [], True
    for c, d1, r1 in GATE:
        g1, g2 = df.loc[c, "D1"], df.loc[c, "R1"]
        good = abs(round(g1, 2) - d1) < 0.006 and abs(round(g2, 2) - r1) < 0.006
        ok &= good
        gate_rows.append({"cell": c, "ledger D1": d1, "ledger R1": r1, "factorial D1": g1, "factorial R1": g2, "ok": good})
    gate = pd.DataFrame(gate_rows)
    print(gate.to_string())
    if not ok:
        raise SystemExit("REPRODUCTION GATE FAILED: known cells do not reproduce the ledger; stopping (no analysis written).")
    chk = pd.DataFrame([{"cell": c, "ref": n, "ledger D1": d1, "ledger R1": r1, "factorial D1": df.loc[c, "D1"],
                         "factorial R1": df.loc[c, "R1"]} for c, d1, r1, n in CHECKS])
    # ---------------------------------------------------------------- table
    cols = ["cell"] + keys + ["D1", "R1", "mean", "centroid_moves", "blocked", "relabel_moves", "hyps", "existing_exact",
                              "existing_partition", "score_cache_hits"]
    full = df[cols + [f"nspk_{k}" for k in keys] + [f"selfovl_{k}" for k in keys] + ["m3_actions", "decode", "count", "centroid", "relabel", "hygiene"]]
    full.to_csv(OUT / "cells.csv", index=False)
    # ---------------------------------------------------------------- main effects
    core1 = df[~df.centroid.isin(["none", "A-m0.05-all"])]                     # 240 fully crossed
    core2 = df[df.hygiene == "none"]                                          # 160 fully crossed
    eff_rows = []
    for stage, levels, base in [("decode", list(DECODES), core1), ("count", COUNTS, core1), ("relabel", RELABELS, core1),
                                ("hygiene", HYGIENES, core1), ("centroid", CENTROIDS, core2)]:
        e1, e2 = _effects(base, stage, levels, "D1"), _effects(base, stage, levels, "R1")
        for l in levels:
            eff_rows.append({"stage": stage, "option": l, "n_cells": int((base[stage] == l).sum()),
                             "mean D1": e1[l], "mean R1": e2[l],
                             "Δ D1 vs first": e1[l] - e1[levels[0]], "Δ R1 vs first": e2[l] - e2[levels[0]],
                             "design": "core1 (240: centroid∈{A×5,V2}, all hygiene)" if base is core1 else "core2 (160: hygiene none, all 8 centroids)"})
    eff = pd.DataFrame(eff_rows)
    # paired effects (difference of matched cells)
    def paired(stage, a, b, base):
        oth = [s for s in ("decode", "count", "centroid", "relabel", "hygiene") if s != stage]
        A = base[base[stage] == a].set_index(oth)
        B = base[base[stage] == b].set_index(oth)
        j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
        out = {"stage": stage, "a→b": f"{a}→{b}", "n_pairs": len(j)}
        for t in ("D1", "R1"):
            dlt = j[f"{t}_b"] - j[f"{t}_a"]
            out[f"mean Δ{t}"] = float(dlt.mean())
            out[f"#better {t}"] = int((dlt < -1e-9).sum())
            out[f"#worse {t}"] = int((dlt > 1e-9).sum())
        for k in keys:
            out[f"Δ{k}"] = float((j[f"{k}_b"] - j[f"{k}_a"]).mean())
        return out
    pr = [paired("decode", "greedy", "beam2", df), paired("relabel", "none", "M1", df),
          paired("hygiene", "none", "nso0.2", df[df.centroid.isin([c for c in CENTROIDS if c not in ("none", "A-m0.05-all")])])]
    for c in COUNTS[1:]:
        pr.append(paired("count", "none", c, df))
    pr.append(paired("count", "vsplit", "M3", df))
    pr.append(paired("count", "M3", "M3t0.4", df))
    pr.append(paired("count", "M3", "M3stream", df))
    for c in CENTROIDS[1:]:
        pr.append(paired("centroid", "none", c, df[df.hygiene == "none"]))
    pr.append(paired("centroid", "A-m0.05", "V2-m0.05", df))
    pr.append(paired("centroid", "A-m0.05", "A-m0.05-all", df[df.hygiene == "none"]))
    pdf = pd.DataFrame(pr)
    # interactions
    stages = ["decode", "count", "centroid", "relabel", "hygiene"]
    inter_rows, tabs = [], {}
    for i in range(len(stages)):
        for j in range(i + 1, len(stages)):
            a, b = stages[i], stages[j]
            base = core1 if "hygiene" in (a, b) else core2
            r = {"interaction": f"{a} × {b}", "design": "core1" if base is core1 else "core2"}
            for t in ("D1", "R1"):
                r[f"RMS {t}"], tabs[(a, b, t)] = _interaction(base, a, b, t)
            inter_rows.append(r)
    idf = pd.DataFrame(inter_rows)
    idf["RMS mean"] = (idf["RMS D1"] + idf["RMS R1"]) / 2
    idf = idf.sort_values("RMS mean", ascending=False)
    # margin optimum per (decode, count, relabel, hygiene)
    mo = []
    for d in DECODES:
        for c in COUNTS:
            for rl in RELABELS:
                for h in HYGIENES:
                    sub = df[(df.decode == d) & (df["count"] == c) & (df.relabel == rl) & (df.hygiene == h) &
                             df.centroid.str.match(r"^A-m[0-9.]+$")]
                    row = {"decode": d, "count": c, "relabel": rl, "hygiene": h}
                    for t in ("D1", "R1", "mean"):
                        b = sub.loc[sub[t].idxmin()]
                        row[f"best m ({t})"] = b.centroid.replace("A-m", "")
                    for m in MARGINS:
                        row[f"m{m:g} mean"] = float(sub[sub.centroid == f"A-m{m:g}"]["mean"].iloc[0])
                    mo.append(row)
    mdf = pd.DataFrame(mo)
    # ---------------------------------------------------------------- LOSO
    lrows, loso_per = [], {}
    for fname, f in FAMILIES.items():
        mem = [c for c in order if f(df.loc[c])]
        sel, l1, l2, per = _loso(df, mem)
        ins = min(mem, key=lambda c: (df.loc[c, "mean"], mem.index(c)))
        loso_per[fname] = per
        lrows.append({"family": fname, "n": len(mem), "IS best": ins, "IS D1": df.loc[ins, "D1"], "IS R1": df.loc[ins, "R1"],
                      "LOSO D1": l1, "LOSO R1": l2, "sel 20260909-1": sel["20260909-1"], "sel 20260909-6": sel["20260909-6"],
                      "sel 20260915-6": sel["20260915-6"],
                      "optimism D1 (LOSO-IS)": l1 - df.loc[ins, "D1"], "optimism R1 (LOSO-IS)": l2 - df.loc[ins, "R1"],
                      "optimism joint": (l1 + l2 - df.loc[ins, "D1"] - df.loc[ins, "R1"]) / 2})
    ldf = pd.DataFrame(lrows)
    # per-fold training ranking for the factorial (top 5 per fold)
    fold_rows = []
    for s in SESSIONS:
        train = [f"{t}_{d}" for t in SESSIONS if t != s for d in DEVICES]
        tm = df[train].mean(1).sort_values(kind="stable")
        for rank, (c, v) in enumerate(tm.head(5).items(), 1):
            fold_rows.append({"held-out": s, "rank": rank, "cell": c, "train mean": v,
                              "held-out D1": df.loc[c, f"{s}_D1"], "held-out R1": df.loc[c, f"{s}_R1"]})
    fdf = pd.DataFrame(fold_rows)
    # ---------------------------------------------------------------- adoption
    fac = ldf[ldf.family == "FACTORIAL (all 280)"].iloc[0]
    cstar = fac["IS best"]
    adopted = df.loc[ADOPTED_CELL]
    per = loso_per["FACTORIAL (all 280)"]
    worse_loso = {k: per[k] - adopted[k] for k in keys}
    worse_is = {k: df.loc[cstar, k] - adopted[k] for k in keys}
    same = cstar == ADOPTED_CELL or (df.loc[cstar, "hyps"] == adopted["hyps"])
    a_ok = fac["LOSO D1"] <= 32.44 + 1e-9 and fac["LOSO R1"] <= 32.33 + 1e-9
    b_ok = max(worse_loso.values()) <= 0.3 and max(worse_is.values()) <= 0.3
    verdict = ("no change (C* is the adopted best)" if same else
               ("ADOPT C*" if (a_ok and b_ok) else "NOT ADOPTED"))
    adop = {"C*": cstar, "C* in-sample D1/R1": (df.loc[cstar, "D1"], df.loc[cstar, "R1"]),
            "factorial LOSO D1/R1": (fac["LOSO D1"], fac["LOSO R1"]), "(a) LOSO <= 32.44/32.33": bool(a_ok),
            "max per-recording worsening, LOSO composite": max(worse_loso.values()),
            "max per-recording worsening, C* in-sample": max(worse_is.values()), "(b) <= 0.3 pp": bool(b_ok),
            "verdict": verdict}
    # top-3 cells by in-sample mean (distinct labels, excluding the adopted best)
    rk = df.sort_values(["mean"], kind="stable")
    top, seen = [], {adopted["hyps"]}
    for c, r in rk.iterrows():
        if r["hyps"] in seen:
            continue
        seen.add(r["hyps"])
        top.append(c)
        if len(top) == 3:
            break
    out = {"gate": gate, "checks": chk, "eff": eff, "paired": pdf, "inter": idf, "tabs": tabs, "margin_opt": mdf,
           "loso": ldf, "folds": fdf, "adopt": adop, "top": top, "df": df, "skipped": skipped, "loso_per": loso_per}
    import pickle
    with open(OUT / "analysis.pkl", "wb") as fh:
        pickle.dump({k: v for k, v in out.items()}, fh)
    eff.to_csv(OUT / "main_effects.csv", index=False)
    pdf.to_csv(OUT / "paired_effects.csv", index=False)
    idf.to_csv(OUT / "interactions.csv", index=False)
    mdf.to_csv(OUT / "margin_optimum.csv", index=False)
    ldf.to_csv(OUT / "loso.csv", index=False)
    fdf.to_csv(OUT / "loso_fold_top5.csv", index=False)
    write_json(OUT / "adoption.json", {k: (list(v) if isinstance(v, tuple) else v) for k, v in adop.items()} | {"top3": top})
    print(ldf.round(2).to_string())
    print(adop)
    print("top3", top)
    return out


def tables():
    """Markdown tables for results.md (written to tables.md; results.md embeds them)."""
    import pickle
    import pandas as pd
    a = pickle.load(open(OUT / "analysis.pkl", "rb"))
    df = a["df"]
    keys = recordings()
    L = []
    L.append("## T1. Reproduction gate\n\n" + md(a["gate"]) + "\n\nConsistency checks (not gating):\n\n" + md(a["checks"]))
    e = a["eff"].drop(columns=["design"])
    L.append("## T2. Main effects (mean over the other stages)\n\ncore1 = 240 fully crossed cells (centroid in {A-m0..0.1, V2-m0.05}, both hygiene levels) for decode / count / relabel / hygiene; "
             "core2 = 160 fully crossed cells (hygiene none, all 8 centroid levels) for centroid.\n\n" + md(e))
    L.append("## T3. Paired effects (matched cells differing only in one stage; Δ = b − a, pp; per-recording mean Δ)\n\n" + md(a["paired"]))
    L.append("## T4. Two-way interaction strength (RMS of the two-way cell means after removing both main effects, pp)\n\n" + md(a["inter"]))
    for (x, y) in [("count", "relabel"), ("centroid", "relabel"), ("count", "centroid")]:
        for t in ("D1", "R1"):
            g = a["tabs"][(x, y, t)].reset_index()
            L.append(f"### {x} × {y}, {t} (mean cpCER)\n\n" + md(g))
    mo = a["margin_opt"].copy()
    L.append("## T5. ERes2Net-aug margin optimum per (decode, count, relabel, hygiene) — mean D1+R1 per margin\n\n" + md(mo))
    lo = a["loso"].copy()
    L.append("## T6. LOSO (params shared across D1/R1, held-out session = both devices, ties -> grid order)\n\n" + md(lo))
    rows = []
    for f, per in a["loso_per"].items():
        r = {"family": f}
        r.update({k: per[k] for k in keys})
        rows.append(r)
    r = {"family": "ADOPTED (fixed)"}
    r.update({k: df.loc[ADOPTED_CELL, k] for k in keys})
    rows.append(r)
    L.append("### LOSO composites per recording (out-of-fold cpCER)\n\n" + md(pd.DataFrame(rows)))
    L.append("### Whole-factorial LOSO: top-5 cells per fold on the training sessions\n\n" + md(a["folds"]))
    full = df[["cell"] + keys + ["D1", "R1", "mean", "centroid_moves", "blocked", "relabel_moves", "hyps"]].copy()
    full["hyps"] = [h if not str(h).startswith("moss-pf__") else "(new)" for h in full["hyps"]]
    L.append("## T7. All 280 cells, in-sample (grid order; `hyps` = existing system with identical labels, "
             "(new) = written to hyps/moss-pf__<cell>)\n\n" + md(full))
    L.append("Skipped combinations (40):\n\n" + "\n".join(sorted({f"- `{n.split('__', 1)[1].rsplit('__', 3)[0]}...`" for n, _ in a["skipped"]})[:0])
             + "\n".join(sorted({f"- {why}: {sum(1 for _, w in a['skipped'] if w == why)} cells" for _, why in a["skipped"]})))
    (OUT / "tables.md").write_text("\n\n".join(L) + "\n", "utf-8")


def write_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, default=float), "utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cells":
        run_cells(sys.argv[2])
    elif cmd == "analyze":
        analyze()
    elif cmd == "tables":
        tables()
    elif cmd == "list":
        c, s = cells()
        print(len(c), "cells;", len(s), "skipped")
