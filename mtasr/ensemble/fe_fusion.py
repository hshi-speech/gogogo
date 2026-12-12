"""Phase 2 R12-A: cross-front-end fusion on the R10-A overlapped segment set S.
Pre-registration: results/phase2/fe_fusion/PREREG.md (families, gate, adoption rule fixed before any number).

Voters per S segment: FireRedASR2-AED / Qwen3-ASR on raw / WeSep-TSE / MossFormer2-sep crops (R10-A caches), plus
NOTSOFAR CSS crops (R11-B caches; css voters abstain on R11-B raw-fallback segments). CPU only, cached ASR only.

Library reuse (unchanged): ovl_retx (s_set, extract_info, asr_texts, oracle_targets, with_texts, apply_edits, ANCHOR),
asr_ens (align, vote, score_many), clean_seg_asr (semiglobal, loso_shared), p2score (full metrics).
References only in `dev_*` functions (ORACLE/dev feasibility) and the scorer.

    .venv/bin/python -m mtasr.ensemble.fe_fusion run --voters v6     # feasibility + gated scoring + direct rows
    .venv/bin/python -m mtasr.ensemble.fe_fusion run --voters v8     # same with the css voters
    .venv/bin/python -m mtasr.ensemble.fe_fusion report
"""
from __future__ import annotations

import argparse
import functools
import json
from collections import Counter, defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, write_jsonl, split_recording
from . import asr_ens as E
from . import clean_seg_asr as CS
from . import ovl_retx as RX
from . import p2score as P

OUT = RESULTS_ROOT / "phase2" / "fe_fusion"
CSS_ASR = RESULTS_ROOT / "phase2" / "css_sc" / "asr"
PREFIX = "moss-fefuse"
RECS = RX.RECS
ANCHOR = RX.ANCHOR
BASE = RX.BASE
GATE_PREC = 0.55
ASRS = {"FR": "fireredasr2", "QW": "qwen3asr"}
FES = {"v6": ["raw", "tse", "sep"], "v8": ["raw", "tse", "sep", "css"]}
CONFIGS = ["F1-t2", "F1-t3", "F2-w2", "F2-w3", "F3"]
FAMILY_OF = {"F1-t2": "F1", "F1-t3": "F1", "F2-w2": "F2", "F2-w3": "F2", "F3": "F3"}
DIRECT = ["D-all", "D-FRc", "D-QWc"]
toks = RX.toks


# ===================================================================== voters ====
def voter_names(run):
    return [f"{a}_{f}" for a in ASRS for f in FES[run]]


@functools.lru_cache(maxsize=None)
def css_texts(model, key):
    p = CSS_ASR / "css" / model / f"{key}.json"
    return {int(i): t for i, t in json.loads(p.read_text("utf-8"))["items"].items()}


@functools.lru_cache(maxsize=None)
def voter_texts(run, key):
    """{voter: {i: text}}; a missing i = abstain (css on R11-B raw-fallback segments)."""
    out = {}
    for a, m in ASRS.items():
        for f in FES[run]:
            out[f"{a}_{f}"] = css_texts(m, key) if f == "css" else RX.asr_texts(f, m, key)
    return out


def seg_voters(run, key, i):
    """Ordered [(name, chars)] of the non-abstaining voters of segment i."""
    vt = voter_texts(run, key)
    return [(n, toks(vt[n][i])) for n in voter_names(run) if i in vt[n]]


# ===================================================================== edits ====
def options(base, al):
    """al: [(name, fill, ins)] -> per slot / gap Counter of non-MOSS options and the supporting voter names."""
    slot = [defaultdict(list) for _ in base]
    gap = [defaultdict(list) for _ in range(len(base) + 1)]
    for n, fill, ins in al:
        for g in range(len(base)):
            if fill[g] != base[g]:
                slot[g][fill[g]].append(n)
        for g in range(len(base) + 1):
            if ins[g]:
                gap[g][ins[g]].append(n)
    return slot, gap


def _top(d):
    if not d:
        return None
    best = max(len(v) for v in d.values())
    o = sorted(o for o, v in d.items() if len(v) == best)[0]
    return o, d[o]


def top_edits(base, al):
    """[(kind, pos, option, supporters)] for the top non-MOSS option at every slot / gap that has one."""
    slot, gap = options(base, al)
    ed = []
    for g, d in enumerate(slot):
        t = _top(d)
        if t:
            ed.append(("del" if t[0] == "" else "sub", g, t[0], t[1]))
    for g, d in enumerate(gap):
        t = _top(d)
        if t:
            ed.append(("ins", g, t[0], t[1]))
    return ed


def apply(base, edits):
    sub = {g: o for k, g, o, _ in edits if k != "ins"}
    ins = {g: o for k, g, o, _ in edits if k == "ins"}
    return RX.apply_edits(base, sub, ins)


def n_asr(sup, a):
    return sum(1 for n in sup if n.startswith(a + "_"))


# ===================================================================== configs ====
def f1(base, al, t):
    slot, gap = options(base, al)
    ed = []
    for kind_pos, d in [*((("s", g), d) for g, d in enumerate(slot)), *((("i", g), d) for g, d in enumerate(gap))]:
        ok = [(len(v), o, v) for o, v in d.items() if n_asr(v, "FR") >= t and n_asr(v, "QW") >= t]
        if ok:
            ok.sort(key=lambda x: (-x[0], x[1]))
            _, o, v = ok[0]
            k = "ins" if kind_pos[0] == "i" else ("del" if o == "" else "sub")
            ed.append((k, kind_pos[1], o, v))
    return "".join(apply(base, ed))


def rover(backbone, others, w_anchor):
    return E.vote(backbone, [(*E.align(backbone, c), 1.0) for c in others], w_anchor, 1, False)


def asr_consensus(vs, a):
    """F3 step 1: uniform plurality over one ASR's front-end outputs, raw (else first non-empty) = backbone."""
    cs = [c for n, c in vs if n.startswith(a + "_")]
    if not cs:
        return None
    b = next((j for j, c in enumerate(cs) if c), 0)
    return list(rover(cs[b], cs[:b] + cs[b + 1:], 1.0))


def medoid_rover(cs):
    if not cs:
        return ""
    d = [sum(Levenshtein.distance(c, o) for o in cs) for c in cs]
    b = int(np.argmin(d))
    return rover(cs[b], cs[:b] + cs[b + 1:], 1.0)


def seg_outputs(run, key, i):
    """All config / direct outputs (normalised strings) for one segment, plus alignment data."""
    base = toks(RX.load(ANCHOR, key)[i].text)
    vs = seg_voters(run, key, i)
    al = [(n, *E.align(base, c)) for n, c in vs]
    out = {"F1-t2": f1(base, al, 2), "F1-t3": f1(base, al, 3)}
    for w in (2, 3):
        out[f"F2-w{w}"] = E.vote(base, [(f, ins, 1.0) for _, f, ins in al], float(w), 1, False)
    frc, qwc = asr_consensus(vs, "FR"), asr_consensus(vs, "QW")
    vv = [(*E.align(base, c), 1.0) for c in (frc, qwc) if c is not None]
    out["F3"] = E.vote(base, vv, 1.5, 1, False) if len(vv) == 2 else "".join(base)
    out["D-all"] = medoid_rover([c for _, c in vs])
    out["D-FRc"] = "".join(frc) if frc is not None else "".join(base)
    out["D-QWc"] = "".join(qwc) if qwc is not None else "".join(base)
    return base, al, out


# ===================================================================== dev feasibility ====
def dev_rows(run):
    """ORACLE/dev: per (segment, variant) changed / net vs own-speaker reference in [start-1, end+1]."""
    nv = len(voter_names(run))
    rows = []
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        tw = RX.oracle_targets(k, 1.0)
        for i in ids:
            base, al, outs = seg_outputs(run, k, i)
            w = list(tw[i])
            e0 = CS.semiglobal(base, w)

            def rec(var, new):
                new = list(new)
                if new == base:
                    return
                rows.append(dict(recording=k, i=i, var=var, changed=Levenshtein.distance(base, new),
                                 net=CS.semiglobal(new, w) - e0))
            ed = top_edits(base, al)
            for kk in range(1, nv + 1):
                eq = [e for e in ed if len(e[3]) == kk]
                ge = [e for e in ed if len(e[3]) >= kk]
                if eq:
                    rec(f"sup=={kk}", apply(base, eq))
                    for typ in ("sub", "del", "ins"):
                        et = [e for e in eq if e[0] == typ]
                        if et:
                            rec(f"sup=={kk}|{typ}", apply(base, et))
                if ge:
                    rec(f"sup>={kk}", apply(base, ge))
            cells = defaultdict(list)
            for e in ed:
                cells[(n_asr(e[3], "FR"), n_asr(e[3], "QW"))].append(e)
            for (a, b), es in cells.items():
                rec(f"grid{a}{b}", apply(base, es))
            for c, t in outs.items():
                rec(f"cfg:{c}", t)
                # per-type split of the config's change (Levenshtein editops of MOSS -> new)
                ops = Levenshtein.editops(base, list(t))
                for typ, tag in (("sub", "replace"), ("del", "delete"), ("ins", "insert")):
                    o = [op for op in ops if op.tag == tag]
                    if o and len(o) < len(ops):
                        rec(f"cfg:{c}|{typ}", _apply_ops(base, list(t), o))
    return rows


def _apply_ops(src, dst, ops):
    """Apply a subset of Levenshtein editops (src -> dst) to src."""
    out = list(src)
    for op in sorted(ops, key=lambda o: (o.src_pos, o.tag != "insert", o.dest_pos), reverse=True):
        if op.tag == "replace":
            out[op.src_pos] = dst[op.dest_pos]
        elif op.tag == "delete":
            del out[op.src_pos]
        else:
            out.insert(op.src_pos, dst[op.dest_pos])
    return out


def prec_table(df):
    import pandas as pd
    groups = [*((k, df[df.recording == k]) for k in RECS), *((f"all {d}", df[df.recording.str.endswith(d)])
                                                              for d in ("D1", "R1")), ("pooled", df)]
    out = []
    for name, g in groups:
        a = g.groupby("var").agg(changed=("changed", "sum"), net=("net", "sum"), n_seg=("i", "size"))
        for var, r in a.iterrows():
            out.append(dict(group=name, var=var, n_seg=int(r.n_seg), changed=int(r.changed), net=int(r.net),
                            prec=(r.changed - r.net) / (2 * r.changed) if r.changed else float("nan")))
    return pd.DataFrame(out)


# ===================================================================== scoring ====
def build(run, cfgs):
    var = {c: {} for c in cfgs}
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        new = {c: {} for c in cfgs}
        for i in ids:
            _, _, outs = seg_outputs(run, k, i)
            for c in cfgs:
                new[c][i] = outs[c]
        for c in cfgs:
            var[c][k] = RX.with_texts(k, new[c], f"{PREFIX}__{run}-{c}", fefuse=f"{run}-{c}")
    return var


def full_rows(name, per, kind, cfg_of):
    rows = []
    for k in RECS:
        m = P.score(name, k, per[k])
        rows.append(dict(kind=kind, system=name, cfg=cfg_of(k), recording=k,
                         **{x: (100 * m[x] if m.get(x) is not None else None)      # p2score returns fractions -> %
                            for x in ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "CER", "CER_ovl",
                                      "DER")}, **RX.change_counts(k, per[k])))
    return rows


def cmd_run(run):
    import pandas as pd
    od = OUT / run
    od.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(dev_rows(run))
    df.to_csv(od / "dev_segments.csv", index=False)
    pt = prec_table(df)
    pt.to_csv(od / "prec.csv", index=False)
    pooled = {c: float(pt[(pt.group == "pooled") & (pt["var"] == f"cfg:{c}")].prec.iloc[0])
              if ((pt.group == "pooled") & (pt["var"] == f"cfg:{c}")).any() else float("nan") for c in CONFIGS}
    gated = [c for c in CONFIGS if pooled[c] >= GATE_PREC]
    print(run, "pooled config precision", pooled, "gated", gated, flush=True)
    to_score = gated + DIRECT
    var = build(run, to_score)
    for c in to_score:
        for k in RECS:
            write_jsonl(var[c][k], HYPS_ROOT / f"{PREFIX}__{run}-{c}" / f"{k}.jsonl")
    rows = []
    for c in to_score:
        rows += full_rows(f"{PREFIX}__{run}-{c}", var[c], "in-sample" if c in gated else "direct", lambda k, c=c: c)
    loso = {}
    fams = defaultdict(list)
    for c in gated:
        fams[FAMILY_OF[c]].append(c)
    if gated:
        fams["ALL"] = list(gated)
    for f, cs in fams.items():
        grid = {c: {r["recording"]: r["cpCER"] for r in rows if r["cfg"] == c and r["kind"] == "in-sample"} for c in cs}
        sel = CS.loso_shared(grid)
        name = f"{PREFIX}__{run}-loso-{f}"
        per = {}
        for k in RECS:
            per[k] = [h.replace(system=name) for h in var[sel[split_recording(k)[0]]][k]]
            write_jsonl(per[k], HYPS_ROOT / name / f"{k}.jsonl")
        rows += full_rows(name, per, f"LOSO-{f}", lambda k, sel=sel: sel[split_recording(k)[0]])
        loso[f] = sel
    anc = full_rows(ANCHOR, {k: list(RX.load(ANCHOR, k)) for k in RECS}, "anchor", lambda k: "anchor")
    write_json(od / "scores.json", {"pooled_prec": pooled, "gated": gated, "loso_sel": loso, "rows": rows,
                                    "anchor": anc, "voters": voter_names(run)})
    print(json.dumps({"gated": gated, "loso": loso}), flush=True)


# ===================================================================== report ====
def _mean(rows, d):
    v = [r["cpCER"] for r in rows if r["recording"].endswith(d)]
    return float(np.mean(v)) if v else float("nan")


def run_section(run):
    import pandas as pd
    od = OUT / run
    if not (od / "scores.json").exists():
        return [], []
    sc = json.loads((od / "scores.json").read_text("utf-8"))
    pt = pd.read_csv(od / "prec.csv")
    nv = len(sc["voters"])
    L = [f"## Run {run} — voters: {', '.join(sc['voters'])}", ""]
    csv = []
    # support table
    t = []
    for kk in range(1, nv + 1):
        for op in ("==", ">="):
            var = f"sup{op}{kk}"
            d = dict(support=f"{op} {kk}")
            for g in [*RECS, "pooled"]:
                r = pt[(pt.group == g) & (pt["var"] == var)]
                d[g.replace("2026", "") + " prec"] = round(float(r.prec.iloc[0]), 3) if len(r) else None
                if g == "pooled":
                    d["pooled changed"] = int(r.changed.iloc[0]) if len(r) else 0
                    d["pooled net"] = int(r.net.iloc[0]) if len(r) else 0
            t.append(d)
    L += ["### Feasibility (ORACLE/dev): precision of the top non-MOSS option by voter support k",
          "", f"Support k = number of the {nv} voters giving the top non-MOSS option at a MOSS slot / gap. `prec` = "
          "(changed − net) / (2·changed) vs own-speaker reference in [start−1, end+1]; `net` < 0 = fewer errors. "
          "Per-recording columns are precision.", "", md_table(pd.DataFrame(t)), ""]
    t = []
    for kk in range(1, nv + 1):
        d = dict(support=f"== {kk}")
        for typ in ("sub", "del", "ins"):
            r = pt[(pt.group == "pooled") & (pt["var"] == f"sup=={kk}|{typ}")]
            d[f"{typ} prec"] = round(float(r.prec.iloc[0]), 3) if len(r) else None
            d[f"{typ} changed"] = int(r.changed.iloc[0]) if len(r) else 0
        t.append(d)
    L += ["Pooled, split by edit type:", "", md_table(pd.DataFrame(t)), ""]
    na = nv // 2
    t = []
    for a in range(0, na + 1):
        d = {"k_FR \\ k_QW": a}
        for b in range(0, na + 1):
            r = pt[(pt.group == "pooled") & (pt["var"] == f"grid{a}{b}")]
            d[str(b)] = f"{float(r.prec.iloc[0]):.3f} ({int(r.changed.iloc[0])})" if len(r) else ""
        t.append(d)
    L += ["Per-ASR support grid of the top option (pooled precision, changed chars in brackets):", "",
          md_table(pd.DataFrame(t)), ""]
    t = []
    for c in CONFIGS + DIRECT:
        d = dict(cfg=c)
        for g in [*RECS, "all D1", "all R1", "pooled"]:
            r = pt[(pt.group == g) & (pt["var"] == f"cfg:{c}")]
            d[g.replace("2026", "")] = round(float(r.prec.iloc[0]), 3) if len(r) else None
        r = pt[(pt.group == "pooled") & (pt["var"] == f"cfg:{c}")]
        d["pooled changed"] = int(r.changed.iloc[0]) if len(r) else 0
        d["pooled net"] = int(r.net.iloc[0]) if len(r) else 0
        for typ in ("sub", "del", "ins"):
            r = pt[(pt.group == "pooled") & (pt["var"] == f"cfg:{c}|{typ}")]
            d[f"{typ} prec"] = round(float(r.prec.iloc[0]), 3) if len(r) else None
        d["gate"] = ("PASS" if c in sc["gated"] else "fail") if c in CONFIGS else "n/a (direct)"
        t.append(d)
    L += ["### Per-config precision (ORACLE/dev) and gate (pooled ≥ 0.55)", "",
          "Type columns: precision of the config's substitutions / deletions / insertions alone (only where the "
          "segment also has another type, else they equal the total).", "", md_table(pd.DataFrame(t)), ""]
    for r in pt.to_dict("records"):
        csv.append(dict(run=run, kind="dev-precision", **r))
    anc = {r["recording"]: r for r in sc["anchor"]}
    rows = sc["rows"]

    def sys_table(kinds):
        t = []
        for name in dict.fromkeys(r["system"] for r in rows if r["kind"] in kinds):
            rr = [r for r in rows if r["system"] == name]
            d = dict(system=name.replace(PREFIX + "__", ""), kind=rr[0]["kind"], D1=_mean(rr, "D1"), R1=_mean(rr, "R1"))
            for r in rr:
                d[r["recording"].replace("2026", "")] = f"{r['cpCER']:.2f} ({r['cpCER'] - anc[r['recording']]['cpCER']:+.2f})"
            d["worst Δ"] = max(r["cpCER"] - anc[r["recording"]]["cpCER"] for r in rr)
            d["chars sub/ins"] = f"{sum(r['chars_sub'] for r in rr)}/{sum(r['chars_ins'] for r in rr)}"
            if rr[0]["kind"].startswith("LOSO"):
                d["picks"] = " ".join(f"{r['recording'][:10]}:{r['cfg']}" for r in rr if r["recording"].endswith("D1"))
            t.append(d)
        return t
    L += ["### System scores (cpCER %, Δ vs anchor per recording)", "",
          f"Anchor: D1 {_mean(sc['anchor'], 'D1'):.2f} / R1 {_mean(sc['anchor'], 'R1'):.2f}. Gated configs: "
          f"{sc['gated'] or 'none'}.", ""]
    t = sys_table({"in-sample"} | {r["kind"] for r in rows if r["kind"].startswith("LOSO")})
    if t:
        L += [md_table(pd.DataFrame(t)), ""]
        for f in sc["loso_sel"]:
            lo = [r for r in rows if r["kind"] == f"LOSO-{f}"]
            m = {d: _mean(lo, d) for d in ("D1", "R1")}
            worst = max(r["cpCER"] - anc[r["recording"]]["cpCER"] for r in lo)
            ok = m["D1"] <= BASE["D1"] + 1e-9 and m["R1"] <= BASE["R1"] + 1e-9 and worst <= 0.3 + 1e-9
            L += [f"- LOSO {f}: **D1 {m['D1']:.2f} / R1 {m['R1']:.2f}**, worst recording {worst:+.2f} → "
                  f"**{'ADOPT-eligible' if ok else 'NOT ADOPTED'}** (selections {sc['loso_sel'][f]})"]
        L += [""]
    else:
        L += ["No config passed the gate: no system-level scoring or LOSO (pre-registered).", ""]
    L += ["Direct replacement of MOSS's S text by the cross-front-end consensus (no MOSS vote; in-sample, no parameter "
          "selected, never an adoption candidate):", "", md_table(pd.DataFrame(sys_table({"direct"}))), ""]
    for r in rows + sc["anchor"]:
        csv.append(dict(run=run, **r))
    return L, csv


def cmd_report():
    import pandas as pd
    L = ["# R12-A — cross-front-end fusion on the overlapped segment set S", ""]
    interp = OUT / "interpretation.md"
    if interp.exists():
        L += [interp.read_text("utf-8"), ""]
    csv = []
    for run in ("v6", "v8"):
        l, c = run_section(run)
        L += l
        csv += c
    note = OUT / "css_note.md"
    if note.exists():
        L += [note.read_text("utf-8"), ""]
    L += ["## Pre-registration (verbatim, written before any number)", "",
          (OUT / "PREREG.md").read_text("utf-8").split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")
    pd.DataFrame(csv).to_csv(OUT / "results.csv", index=False)
    print("written", OUT / "results.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--voters", default="v6", choices=list(FES))
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        cmd_run(a.voters)
    else:
        cmd_report()


if __name__ == "__main__":
    main()
