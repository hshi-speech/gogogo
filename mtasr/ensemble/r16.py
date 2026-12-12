"""Phase 2 R16: (A) deletion-focused rule on S after the adopted V7-F2-w3 fusion; (B) soft attribution posterior
(centroid margin + b * Nemotron share difference + c * own-label prior) replacing the round-4 centroid step.
Pre-registration: results/phase2/r16/PREREG.md (written before any number).

Library reuse (nothing modified): r14 (a_seg / L3 / b_emb / b_nemo / oracle_moves / enrol_under / _dg), fe_fusion
(full_rows), asr_ens (_pick / nemo_of), ovl_retx (extract_info / oracle_targets / with_texts / load), clean_seg_asr
(semiglobal / loso_shared), reattr_sens (loso_shared), diar_guided (diar / write_hyps / anchor), p2score.
References only in `dev_*` / `oracle_*` and the scorer. CPU only.

    .venv/bin/python -m mtasr.ensemble.r16 a
    .venv/bin/python -m mtasr.ensemble.r16 b
    .venv/bin/python -m mtasr.ensemble.r16 report
"""
from __future__ import annotations

import argparse
import functools
import json
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, read_jsonl, write_jsonl, split_recording
from . import asr_ens as E
from . import clean_seg_asr as CS
from . import fe_fusion as FF
from . import ovl_retx as RX
from . import p2score as P
from . import r14

OUT = RESULTS_ROOT / "phase2" / "r16"
RECS = RX.RECS
ADOPTED = "moss-r14a__V7-F2-w3"
ADOPTED_LOSO = {"D1": 31.29, "R1": 31.54}
GATE_PREC = 0.55
NEMO = "nemotron3"
toks = RX.toks

# ============================================================================ R16-A ====
A_PREFIX = "moss-r16a"
A_CONFIGS = {"D-k3-r1": ("D", 3, 1), "D-k3-r2": ("D", 3, 2), "D-k4-r1": ("D", 4, 1), "D-k4-r2": ("D", 4, 2),
             "N-k3": ("N", 3, 1), "N-k4": ("N", 4, 1)}
W_MOSS = 3.0
MIN_PRESENT = 4


def vote_slots(base, voters, w_anchor):
    """asr_ens.vote (k_min = 1, sub_only = False) slot by slot: [gap0, slot0, gap1, slot1, ..., gapN]."""
    res = []
    for g in range(len(base) + 1):
        tw, tc = defaultdict(float), defaultdict(int)
        tw[""] += w_anchor
        for _, ins, w in voters:
            tw[ins[g]] += w
            tc[ins[g]] += 1
        res.append(E._pick(tw, tc, "", 1))
        if g < len(base):
            a = base[g]
            tw, tc = defaultdict(float), defaultdict(int)
            tw[a] += w_anchor
            for fill, _, w in voters:
                tw[fill[g]] += w
                tc[fill[g]] += 1
            res.append(E._pick(tw, tc, a, 1))
    return res


@functools.lru_cache(maxsize=None)
def nemo_inactive(key):
    """Per S segment: bool array over its MOSS characters (time-proportional span; own Nemotron speaker mean activity
    < 0.5), or None if the segment's label has no Nemotron partner."""
    dg = r14._dg()
    D = dg.diar(NEMO, key)
    an = E.nemo_of(RX.ANCHOR, key)
    anc = RX.load(RX.ANCHOR, key)
    ids, _, _ = RX.extract_info(key)
    out = {}
    for i in ids:
        h = anc[i]
        n = an[i]
        base = toks(h.text)
        if n is None or not base:
            out[i] = None
            continue
        d = (h.end - h.start) / len(base)
        v = np.zeros(len(base), bool)
        for g in range(len(base)):
            a, b = h.start + g * d, h.start + (g + 1) * d
            i0, i1 = D.frames(a, b)
            if i1 <= i0:                                   # span shorter than one frame: nearest frame
                i0 = min(max(0, i0), len(D.act) - 1)
                i1 = i0 + 1
            v[g] = D.act[i0:i1, n].mean() < 0.5
        out[i] = v
    return out


@functools.lru_cache(maxsize=None)
def a_seg(key, i):
    """base chars, per-position unsupported count u, n present, fused slots (adopted V7-F2-w3)."""
    base, al7, _, outs = r14.a_seg(key, i)
    slots = vote_slots(base, [(f, ins, 1.0) for _, f, ins in al7], W_MOSS)
    assert "".join(slots) == outs["V7-F2-w3"]
    u = np.array([sum(1 for _, f, _ in al7 if f[g] != base[g]) for g in range(len(base))], int)
    return tuple(base), u, len(al7), tuple(slots)


def runs_ge(mask, r):
    out = np.zeros(len(mask), bool)
    g = 0
    while g < len(mask):
        if mask[g]:
            h = g
            while h < len(mask) and mask[h]:
                h += 1
            if h - g >= r:
                out[g:h] = True
            g = h
        else:
            g += 1
    return out


def a_deletions(key, i, cfg):
    """Positions g of the extra deletions of config cfg."""
    kind, k, r = A_CONFIGS[cfg]
    base, u, npres, slots = a_seg(key, i)
    if npres < MIN_PRESENT or not base:
        return []
    cand = u >= k
    if kind == "D":
        sel = runs_ge(cand, r)
    else:
        ina = nemo_inactive(key)[i]
        if ina is None:
            return []
        sel = cand & ina
    return [g for g in range(len(base)) if sel[g] and slots[2 * g + 1] == base[g]]


def a_text(key, i, dels):
    slots = list(a_seg(key, i)[3])
    for g in dels:
        slots[2 * g + 1] = ""
    return "".join(slots)


def dev_a_rows():
    """ORACLE/dev: per (segment, variant) changed / net of the extra deletions vs the adopted fused text."""
    rows = []
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        tw = RX.oracle_targets(k, 1.0)
        for i in ids:
            base, u, npres, slots = a_seg(k, i)
            fused = list("".join(slots))
            w = list(tw[i])
            e0 = None

            def rec(var, dels):
                nonlocal e0
                if not dels:
                    return
                if e0 is None:
                    e0 = CS.semiglobal(fused, w)
                new = list(a_text(k, i, dels))
                rows.append(dict(recording=k, i=i, var=var, changed=len(dels), n_present=npres,
                                 net=CS.semiglobal(new, w) - e0))
            for c in A_CONFIGS:
                d = a_deletions(k, i, c)
                rec(f"cfg:{c}", d)
                if c == "D-k3-r1":
                    for uu in range(3, 8):
                        rec(f"u=={uu}", [g for g in d if u[g] == uu])
                    rec(f"npres=={npres}", d)
    return rows


def a_build(cfgs):
    var = {c: {} for c in cfgs}
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        for c in cfgs:
            new = {i: a_text(k, i, a_deletions(k, i, c)) for i in ids}
            var[c][k] = RX.with_texts(k, new, f"{A_PREFIX}__{c}", r16a=c)
    return var


def cmd_a():
    import pandas as pd
    od = OUT / "a"
    od.mkdir(parents=True, exist_ok=True)
    # reproduction check: slot-level vote with no extra deletions == adopted hyps
    var0 = {}
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        var0[k] = RX.with_texts(k, {i: "".join(a_seg(k, i)[3]) for i in ids}, ADOPTED)
    mism = 0
    for k in RECS:
        ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")
        mism += sum(toks(a.text) != toks(b.text) or a.speaker != b.speaker for a, b in zip(ad, var0[k]))
    print("R16-A reproduction check: segments differing from adopted =", mism, flush=True)
    df = pd.DataFrame(dev_a_rows())
    df.to_csv(od / "dev_segments.csv", index=False)
    pt = FF.prec_table(df)
    pt.to_csv(od / "prec.csv", index=False)

    def pooled(c):
        r = pt[(pt.group == "pooled") & (pt["var"] == f"cfg:{c}")]
        return float(r.prec.iloc[0]) if len(r) else float("nan")
    pp = {c: pooled(c) for c in A_CONFIGS}
    gated = [c for c in A_CONFIGS if pp[c] >= GATE_PREC]
    print("R16-A pooled precision", json.dumps({c: round(v, 4) for c, v in pp.items()}), "gated", gated, flush=True)
    var = a_build(gated)
    for c in gated:
        for k in RECS:
            write_jsonl(var[c][k], HYPS_ROOT / f"{A_PREFIX}__{c}" / f"{k}.jsonl")
    rows = []
    for c in gated:
        rows += FF.full_rows(f"{A_PREFIX}__{c}", var[c], "in-sample", lambda k, c=c: c)
    adopted = FF.full_rows(ADOPTED, {k: list(read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")) for k in RECS},
                           "adopted", lambda k: "adopted")
    loso = {}
    if gated:
        for fam, members in (("primary", list(gated)), ("with-adopted", list(gated) + ["adopted"])):
            grid = {c: {r["recording"]: r["cpCER"] for r in rows if r["cfg"] == c} for c in gated}
            if "adopted" in members:
                grid["adopted"] = {r["recording"]: r["cpCER"] for r in adopted}
            sel = CS.loso_shared(grid)
            name = f"{A_PREFIX}__loso" if fam == "primary" else f"{A_PREFIX}__loso-{fam}"
            per = {}
            for k in RECS:
                s = sel[split_recording(k)[0]]
                src = var[s][k] if s != "adopted" else list(read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl"))
                per[k] = [h.replace(system=name) for h in src]
                write_jsonl(per[k], HYPS_ROOT / name / f"{k}.jsonl")
            rows += FF.full_rows(name, per, f"LOSO-{fam}", lambda k, sel=sel: sel[split_recording(k)[0]])
            loso[fam] = sel
    counts = df[df["var"].str.startswith("cfg:")].groupby(["var", "recording"]).changed.sum().unstack(fill_value=0)
    write_json(od / "scores.json", {"pooled_prec": pp, "gated": gated, "loso_sel": loso, "rows": rows,
                                    "adopted": adopted, "repro_mismatch": mism,
                                    "deleted": {v: {k: int(x) for k, x in r.items()} for v, r in counts.iterrows()}})
    print(json.dumps({"gated": gated, "loso": loso}), flush=True)



def cmd_diag_a():
    """ORACLE/dev diagnostic (post hoc, not a config): precision of the same extra deletions under alternative targets
    (semiglobal vs [start-1, end+1] = pre-registered; semiglobal vs [start, end]; full Levenshtein vs [start, end]),
    share of deletions at segment edges, and the system-level precision implied by the cpCER change."""
    from .schema import load_reference
    out = {}
    keys = ("net_sg", "net_sg0", "net_lev0")
    pr = lambda a, key: (a["changed"] - a[key]) / (2 * a["changed"]) if a["changed"] else float("nan")
    for c in A_CONFIGS:
        agg = dict(changed=0, edge=0, **{x: 0 for x in keys})
        per = {}
        for k in RECS:
            ids, _, _ = RX.extract_info(k)
            t0, t1 = RX.oracle_targets(k, 0.0), RX.oracle_targets(k, 1.0)
            a = dict(changed=0, edge=0, **{x: 0 for x in keys})
            for i in ids:
                d = a_deletions(k, i, c)
                if not d:
                    continue
                base, _, _, slots = a_seg(k, i)
                fused, new = list("".join(slots)), list(a_text(k, i, d))
                w1, w0 = list(t1[i]), list(t0[i])
                a["changed"] += len(d)
                a["net_sg"] += CS.semiglobal(new, w1) - CS.semiglobal(fused, w1)
                a["net_sg0"] += CS.semiglobal(new, w0) - CS.semiglobal(fused, w0)
                a["net_lev0"] += Levenshtein.distance(new, w0) - Levenshtein.distance(fused, w0)
                a["edge"] += sum(1 for g in d if g < 2 or g >= len(base) - 2)
            per[k] = a
            for x in agg:
                agg[x] += a[x]
        out[c] = dict(changed=agg["changed"], edge_share=agg["edge"] / max(1, agg["changed"]),
                      pooled={x: pr(agg, x) for x in keys},
                      per={k: dict(changed=v["changed"], **{x: pr(v, x) for x in keys}) for k, v in per.items()})
        print(c, json.dumps({x: round(v, 3) for x, v in out[c]["pooled"].items()}), round(out[c]["edge_share"], 3),
              flush=True)
    sc = json.loads((OUT / "a" / "scores.json").read_text("utf-8"))
    ad = {r["recording"]: r["cpCER"] for r in sc["adopted"]}
    nref = {k: sum(len(toks(u.text)) for u in load_reference(k)) for k in RECS}
    for c in A_CONFIGS:
        rr = {r["recording"]: r["cpCER"] for r in sc["rows"] if r["cfg"] == c and r["kind"] == "in-sample"}
        if not rr:
            continue
        net = {k: (rr[k] - ad[k]) * nref[k] / 100 for k in RECS}
        ch = sc["deleted"][f"cfg:{c}"]
        out[c]["sys_prec"] = (sum(ch.values()) - sum(net.values())) / (2 * sum(ch.values()))
        out[c]["sys_prec_per"] = {k: (ch[k] - net[k]) / (2 * ch[k]) for k in RECS}
        print(c, "system-level", round(out[c]["sys_prec"], 3), flush=True)
    out["nref"] = nref
    write_json(OUT / "a" / "diag_metric.json", out)


# ============================================================================ R16-B ====
B_PREFIX = "moss-r16b"
ROUND4 = r14.ROUND4
BASELINE = "C-nonovl-m0.05"
BASE_B = {"D1": 32.44, "R1": 32.33}
B_CONFIGS = {f"P-b{b:g}-c{c:g}-t{t:g}": (1.0, b, c, t) for b in (0.5, 1.0) for c in (0.0, 0.05) for t in (0.05, 0.1)}


@functools.lru_cache(maxsize=None)
def b_share(key):
    """share[i, j] = Nemotron activity (s) of the partner of speaker spks[j] inside segment i / duration."""
    dg = r14._dg()
    En, Ef, ns, spks, M = r14.b_emb(key)
    hyps = dg.anchor(key)
    A = dg.diar(NEMO, key).seg_matrix(hyps)
    dur = np.array([h.end - h.start for h in hyps])
    mp = r14.b_nemo(key)[3]                       # {nemotron column: L3 label}
    inv = {s: k for k, s in mp.items()}
    S = np.zeros((len(hyps), len(spks)))
    for j, s in enumerate(spks):
        if s in inv:
            S[:, j] = A[:, inv[s]] / np.maximum(dur, 1e-9)
    return S


def soft(key, a, b, c, t, strict=False):
    from .reattribute import MIN_S
    En, Ef, ns, spks, M = r14.b_emb(key)
    lab = list(r14.L3(key))
    S = b_share(key)
    new = list(lab)
    for i, l in enumerate(lab):
        if l not in spks or not ns[i] >= MIN_S or np.isnan(En[i]).any():
            continue
        cs = En[i] @ M.T
        jl = spks.index(l)
        s = a * cs + b * S[i] + c * (np.arange(len(spks)) == jl)     # own label = L3 label
        z = s - s[jl]
        z[jl] = -np.inf
        j = int(np.argmax(z))
        if (z[j] > t) if strict else (z[j] >= t):
            new[i] = spks[j]
    return new


def cmd_b():
    import pandas as pd
    from . import reattr_sens as RS
    dg = r14._dg()
    od = OUT / "b"
    od.mkdir(parents=True, exist_ok=True)
    labs, sc, ms = {}, {}, []
    for k in RECS:
        r4 = [h.speaker for h in read_jsonl(HYPS_ROOT / ROUND4 / f"{k}.jsonl")]
        mine = soft(k, 1.0, 0.0, 0.0, 0.05, strict=True)
        assert mine == r4, f"soft(b=0,c=0,strict 0.05) does not reproduce round 4 on {k}"
        labs[(BASELINE, k)] = r4
    print("R16-B reproduction check passed (soft(a=1,b=0,c=0,>0.05) == round-4 labels on all 6)", flush=True)
    for cfg, (a, b, c, t) in B_CONFIGS.items():
        for k in RECS:
            labs[(cfg, k)] = soft(k, a, b, c, t)
    names = [BASELINE, *B_CONFIGS]
    for cfg in names:
        sc[cfg] = {}
        nm = f"{B_PREFIX}__{cfg}"
        dg.write_hyps(nm, {k: labs[(cfg, k)] for k in RECS},
                      {"method": "r16b soft posterior" if cfg != BASELINE else "r16b baseline (round-4 centroid step)",
                       "config": cfg})
        for k in RECS:
            hy = [h.replace(speaker=l) for h, l in zip(dg.anchor(k), labs[(cfg, k)])]
            sc[cfg][k] = P.score("r16b", k, hy, fast=True)["cpCER"]
            r = dict(config=cfg, recording=k, **r14.oracle_moves(k, labs[(cfg, k)], r14.L3(k)))
            base = labs[(BASELINE, k)]
            L3 = r14.L3(k)
            r["vs_base_added"] = sum(1 for i, (x, y) in enumerate(zip(labs[(cfg, k)], base)) if x != y and x != L3[i])
            r["vs_base_removed"] = sum(1 for i, (x, y) in enumerate(zip(labs[(cfg, k)], base)) if x != y and y != L3[i])
            r["cpCER"] = 100 * sc[cfg][k]
            ms.append(r)
        print("R16-B", cfg, {k[-13:]: round(100 * v, 2) for k, v in sc[cfg].items()}, flush=True)
    mdf = pd.DataFrame(ms)
    mdf.to_csv(od / "moves.csv", index=False)
    loso = {}
    for fam, members in (("P", list(B_CONFIGS)), ("P+C", [BASELINE, *B_CONFIGS])):
        sel, cv = RS.loso_shared({c: sc[c] for c in members}, members)
        name = f"{B_PREFIX}__loso-{fam.replace('+', '_')}"
        dg.write_hyps(name, {k: labs[(sel[split_recording(k)[0]], k)] for k in RECS},
                      {"method": "r16b LOSO", "family": json.dumps(members), "selected": json.dumps(sel)})
        per = {k: 100 * sc[sel[split_recording(k)[0]]][k] for k in RECS}
        worst = max(per[k] - 100 * sc[BASELINE][k] for k in RECS)
        loso[fam] = dict(sel=sel, D1=100 * cv["D1"], R1=100 * cv["R1"], per=per, worst=worst,
                         passed=bool(100 * cv["D1"] <= BASE_B["D1"] + 1e-9 and 100 * cv["R1"] <= BASE_B["R1"] + 1e-9
                                     and worst <= 0.3 + 1e-9))
    ins = {c: {**{k: 100 * sc[c][k] for k in RECS},
               **{d: 100 * float(np.mean([sc[c][f"{x}_{d}"] for x in SESSIONS])) for d in DEVICES}} for c in names}
    print("R16-B in-sample", json.dumps({c: (round(v["D1"], 2), round(v["R1"], 2)) for c, v in ins.items()}), flush=True)
    print("R16-B LOSO", json.dumps({f: (round(v["D1"], 2), round(v["R1"], 2), v["sel"], v["passed"])
                                    for f, v in loso.items()}), flush=True)
    # full pipeline only if the primary family passes at stage 3 (pre-registered)
    full = {}
    if loso["P"]["passed"]:
        from .ovl_tse import enrol_segments  # noqa: F401  (r14.enrol_under wraps it)
        cfgs = list(dict.fromkeys(loso["P"]["sel"].values()))
        adopted = {k: read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl") for k in RECS}
        enr0 = {k: r14.enrol_under(RX.ANCHOR, k) for k in RECS}
        nm0 = {k: E.nemo_of(RX.ANCHOR, k) for k in RECS}
        for cfg in B_CONFIGS:
            info = {}
            for k in RECS:
                S = RX.s_set(k)
                base = labs[(BASELINE, k)]
                enr = r14.enrol_under(f"{B_PREFIX}__{cfg}", k)
                nm = E.nemo_of(f"{B_PREFIX}__{cfg}", k)
                info[k] = dict(S_label_changes=sum(1 for i in S if labs[(cfg, k)][i] != base[i]),
                               enrol_changed=enr != enr0[k],
                               enrol_changed_spk=sorted(s for s in set(enr) | set(enr0[k]) if enr.get(s) != enr0[k].get(s)),
                               vv_map_changed_S=sum(1 for i in S if nm[i] != nm0[k][i]),
                               relabelled=[i for i in range(len(base)) if labs[(cfg, k)][i] != base[i]])
            feasible = all(v["S_label_changes"] == 0 and not v["enrol_changed"] and v["vv_map_changed_S"] == 0
                           for v in info.values())
            full[cfg] = dict(info=info, cpu_exact=feasible, in_family_selection=cfg in cfgs)
            print("R16-B full-pipeline check", cfg, feasible, flush=True)
            if feasible:
                name = f"{B_PREFIX}__full-{cfg}"
                for k in RECS:
                    write_jsonl([h.replace(speaker=l, system=name, provenance={**(h.provenance or {}), "r16b": cfg})
                                 for h, l in zip(adopted[k], labs[(cfg, k)])], HYPS_ROOT / name / f"{k}.jsonl")
    write_json(od / "scores.json", {"insample": ins, "loso": loso, "full": full})


# ============================================================================ report ====
def _m(rows, d):
    return float(np.mean([r["cpCER"] for r in rows if r["recording"].endswith(d)]))


def _rec(k):
    return k.replace("2026", "")


def report_a(L, csv):
    import pandas as pd
    od = OUT / "a"
    sc = json.loads((od / "scores.json").read_text("utf-8"))
    pt = pd.read_csv(od / "prec.csv")
    dg = json.loads((od / "diag_metric.json").read_text("utf-8")) if (od / "diag_metric.json").exists() else {}
    L += ["## R16-A — deletion-focused rule on S after the adopted fusion", "",
          f"Reproduction check: the slot-level re-implementation of V7-F2-w3 differs from `{ADOPTED}` on "
          f"{sc['repro_mismatch']} segments.", "",
          "### Dev (ORACLE): extra deletions per recording and their precision (pre-registered definition)", "",
          "precision = (changed − net) / (2·changed), net = Δ semiglobal edit distance vs the own-speaker reference in "
          "[start−1, end+1] (R12-A definition); gate pooled ≥ 0.55.", ""]
    t = []
    for c in A_CONFIGS:
        d = dict(cfg=c)
        for k in RECS:
            d[f"del {_rec(k)}"] = sc["deleted"].get(f"cfg:{c}", {}).get(k, 0)
        for g in [*RECS, "pooled"]:
            r = pt[(pt.group == g) & (pt["var"] == f"cfg:{c}")]
            d[f"prec {_rec(g)}"] = round(float(r.prec.iloc[0]), 3) if len(r) else None
        d["gate"] = "PASS" if c in sc["gated"] else "fail"
        t.append(d)
        csv.append(dict(part="A", kind="dev", cfg=c, **{k: v for k, v in d.items() if k != "cfg"}))
    L += [md_table(pd.DataFrame(t)), ""]
    t = []
    for v in [*(f"u=={u}" for u in range(3, 8)), *(f"npres=={n}" for n in range(4, 8))]:
        r = pt[(pt.group == "pooled") & (pt["var"] == v)]
        if len(r):
            t.append(dict(subset=f"D-k3-r1 deletions with {v.replace('==', ' = ')}", changed=int(r.changed.iloc[0]),
                          net=int(r.net.iloc[0]), prec=round(float(r.prec.iloc[0]), 3)))
    L += ["Split of the `D-k3-r1` deletions by number of unsupporting voters u and by number of present voters "
          "(pooled, same definition):", "", md_table(pd.DataFrame(t)), ""]
    if dg:
        t = []
        for c in A_CONFIGS:
            x = dg[c]
            t.append(dict(cfg=c, deleted=x["changed"], edge_share=round(x["edge_share"], 3),
                          prec_semiglobal_ctx1=round(x["pooled"]["net_sg"], 3),
                          prec_semiglobal_ctx0=round(x["pooled"]["net_sg0"], 3),
                          prec_levenshtein_ctx0=round(x["pooled"]["net_lev0"], 3),
                          prec_system_level=round(x.get("sys_prec", float("nan")), 3),
                          **{f"sys {_rec(k)}": round(v, 3) for k, v in x.get("sys_prec_per", {}).items()}))
            csv.append(dict(part="A", kind="diag-metric", **t[-1]))
        L += ["### Post-hoc diagnostic (ORACLE; not a config, no selection): why the gate let everything through", "",
              "Same deletions, precision under other targets: semiglobal vs [start, end]; full Levenshtein vs the "
              "own-speaker reference in [start, end] (no free prefix / suffix); and the system-level precision implied "
              "by the cpCER change, (deleted − Δerrors) / (2·deleted) with Δerrors = ΔcpCER · |ref|. edge_share = "
              "share of deletions within the first / last 2 characters of a segment.", "", md_table(pd.DataFrame(t)), ""]
    ad = {r["recording"]: r for r in sc["adopted"]}
    rows = sc["rows"] + sc["adopted"]
    t = []
    for name in dict.fromkeys(r["system"] for r in rows):
        rr = [r for r in rows if r["system"] == name]
        d = dict(system=name, kind=rr[0]["kind"], D1=round(_m(rr, "D1"), 2), R1=round(_m(rr, "R1"), 2))
        for r in rr:
            d[_rec(r["recording"])] = f"{r['cpCER']:.2f} ({r['cpCER'] - ad[r['recording']]['cpCER']:+.2f})"
        d["worst Δ"] = round(max(r["cpCER"] - ad[r["recording"]]["cpCER"] for r in rr), 2)
        if rr[0]["kind"].startswith("LOSO"):
            d["picks"] = " ".join(f"{r['recording'][:10]}:{r['cfg']}" for r in rr if r["recording"].endswith("D1"))
        t.append(d)
        for r in rr:
            csv.append(dict(part="A", **r))
    L += ["### System scores (cpCER %, Δ vs adopted best per recording)", "", md_table(pd.DataFrame(t)), ""]
    t = []
    for name in dict.fromkeys(r["system"] for r in rows):
        d = dict(system=name)
        for r in [r for r in rows if r["system"] == name]:
            d[_rec(r["recording"])] = f"{r['cpCER_sub_rate']:.1f} / {r['cpCER_ins_rate']:.1f} / {r['cpCER_del_rate']:.1f}"
        t.append(d)
    L += ["S / I / D rates per recording (% of reference characters):", "", md_table(pd.DataFrame(t)), ""]
    for fam in sc["loso_sel"]:
        lo = [r for r in sc["rows"] if r["kind"] == f"LOSO-{fam}"]
        m = {d: _m(lo, d) for d in DEVICES}
        worst = max(r["cpCER"] - ad[r["recording"]]["cpCER"] for r in lo)
        ok = m["D1"] <= ADOPTED_LOSO["D1"] + 1e-9 and m["R1"] <= ADOPTED_LOSO["R1"] + 1e-9 and worst <= 0.3 + 1e-9
        L += [f"- **Rule ({fam} family)**: LOSO D1 {m['D1']:.2f} / R1 {m['R1']:.2f} vs 31.29 / 31.54, worst recording "
              f"{worst:+.2f} pp → **{'PASS' if ok else 'FAIL'}**" + (" (secondary, information only)" if fam != "primary" else "")]
    L += [""]


def report_b(L, csv):
    import pandas as pd
    od = OUT / "b"
    sc = json.loads((od / "scores.json").read_text("utf-8"))
    mv = pd.read_csv(od / "moves.csv")
    L += ["## R16-B — soft attribution posterior (stage 3)", "",
          "Reproduction check passed: this module's score with a = 1, b = 0, c = 0 and strict margin 0.05 equals the "
          "labels of `moss-diarg__nemotron3__beam2__M3-diar+c0.05` on all 6 recordings.", "",
          "### Moves vs L3 and ORACLE move accuracy (dev)", "",
          "acc_clean = moved segments with a clean reference label whose new label's dominant ref speaker equals it "
          "(old = same for the pre-move label); acc_dom = all moved segments, new label's dominant ref speaker == the "
          "segment's time-dominant ref speaker. vs base: moves added / removed relative to the adopted centroid step.", ""]
    cols = ["moves", "moves_clean", "clean_correct_new", "clean_correct_old", "moves_dom", "dom_correct_new",
            "dom_correct_old", "vs_base_added", "vs_base_removed"]

    def acc(g):
        g = g.copy()
        g["acc_clean"] = (g.clean_correct_new / g.moves_clean).round(3)
        g["acc_clean_old"] = (g.clean_correct_old / g.moves_clean).round(3)
        g["acc_dom"] = (g.dom_correct_new / g.moves_dom).round(3)
        g["acc_dom_old"] = (g.dom_correct_old / g.moves_dom).round(3)
        return g[["config", "moves", "vs_base_added", "vs_base_removed", "moves_clean", "acc_clean", "acc_clean_old",
                  "moves_dom", "acc_dom", "acc_dom_old"]]
    g = acc(mv.groupby("config", sort=False)[cols].sum().reset_index())
    L += ["All 6 recordings:", "", md_table(g), ""]
    for k in ("20260909-6_R1", "20260909-6_D1"):
        L += [f"{k} only:", "", md_table(acc(mv[mv.recording == k].groupby("config", sort=False)[cols].sum()
                                             .reset_index())), ""]
    piv = mv.assign(rec=mv.recording.map(_rec)).pivot(index="config", columns="rec", values="moves")
    L += ["Moves per recording:", "", md_table(piv.loc[list(dict.fromkeys(mv.config))].reset_index()), ""]
    for r in mv.to_dict("records"):
        csv.append(dict(part="B", kind="moves", **r))
    ins = sc["insample"]
    b = ins[BASELINE]
    t = []
    for c, v in ins.items():
        d = dict(config=c, D1=round(v["D1"], 2), R1=round(v["R1"], 2))
        for k in RECS:
            d[_rec(k)] = f"{v[k]:.2f} ({v[k] - b[k]:+.2f})"
        d["worst Δ"] = round(max(v[k] - b[k] for k in RECS), 2)
        t.append(d)
        csv.append(dict(part="B", kind="stage3-in-sample", system=f"{B_PREFIX}__{c}", cfg=c,
                        **{k: v[k] for k in RECS}, D1=v["D1"], R1=v["R1"]))
    L += ["### Stage-3 cpCER (in-sample, %, Δ vs the adopted centroid step per recording)", "", md_table(pd.DataFrame(t)), ""]
    t = []
    for f, v in sc["loso"].items():
        t.append(dict(family=f, n_configs=8 if f == "P" else 9, D1=round(v["D1"], 2), R1=round(v["R1"], 2),
                      **{_rec(k): f"{v['per'][k]:.2f} ({v['per'][k] - b[k]:+.2f})" for k in RECS},
                      worst=round(v["worst"], 2), picks=" ".join(f"{s}:{x}" for s, x in v["sel"].items()),
                      rule="PASS" if v["passed"] else "FAIL"))
        csv.append(dict(part="B", kind=f"stage3-LOSO-{f}", system=f"{B_PREFIX}__loso-{f.replace('+', '_')}",
                        D1=v["D1"], R1=v["R1"], **v["per"]))
    L += ["### Stage-3 LOSO (vs 32.44 / 32.33; rule also: no recording worse than the baseline by > 0.3 pp)", "",
          md_table(pd.DataFrame(t)), "",
          "The primary family fails at stage 3 → no full-pipeline propagation (pre-registered); no GPU question arises.", ""]


def cmd_report():
    import pandas as pd
    L = ["# R16 — deletion-focused rule on S (A) and a soft attribution posterior (B)", ""]
    it = OUT / "interpretation.md"
    if it.exists():
        L += [it.read_text("utf-8"), ""]
    csv = []
    report_a(L, csv)
    report_b(L, csv)
    L += ["## Pre-registration (verbatim, written before any number)", "",
          (OUT / "PREREG.md").read_text("utf-8").split("\n", 1)[1], ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")
    pd.DataFrame(csv).to_csv(OUT / "results.csv", index=False)
    print("written", OUT / "results.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["a", "b", "diag-a", "report"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    {"a": cmd_a, "b": cmd_b, "diag-a": cmd_diag_a, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
