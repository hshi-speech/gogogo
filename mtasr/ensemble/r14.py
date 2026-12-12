"""Phase 2 R14: (A) VibeVoice-ASR v2 as a 7th voter in the cross-front-end fusion on S; (B) joint attribution rule
(ERes2Net-aug centroid AND Nemotron dominant speaker) replacing the round-4 centroid step.
Pre-registration: results/phase2/r14/PREREG.md (written before any number).

Library reuse (nothing modified): fe_fusion (seg_voters / top_edits / apply / prec_table / full_rows / _apply_ops),
fe_fusion2.err_sets, ovl_retx (s_set / extract_info / oracle_targets / with_texts), asr_ens (nemo_of / candidates /
align / vote), diar_guided (set_segments / m3 / centroid_step / diar / cooc / hungarian / write_hyps), reattr2
(seg_E / transform / per_model_scores), reattr_sens (oracle_move_correct / oracle_seg_labels / loso_shared),
ovl_tse (enrol_segments), clean_seg_asr (semiglobal / loso_shared), p2score. References only in `dev_*` / `oracle_*`.
CPU only.

    .venv/bin/python -m mtasr.ensemble.r14 a        # R14-A
    .venv/bin/python -m mtasr.ensemble.r14 b        # R14-B
    .venv/bin/python -m mtasr.ensemble.r14 report
"""
from __future__ import annotations

import argparse
import functools
import json
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from .common import md_table, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, read_jsonl, write_jsonl, split_recording, recordings
from . import asr_ens as E
from . import clean_seg_asr as CS
from . import fe_fusion as FF
from . import fe_fusion2 as FF2
from . import ovl_retx as RX
from . import p2score as P

OUT = RESULTS_ROOT / "phase2" / "r14"
RECS = RX.RECS
ADOPTED = "moss-fefuse__v6-F2-w3"
ADOPTED_LOSO = {"D1": 31.43, "R1": 31.74}
GATE_PREC = 0.55
VV = "vibevoice_asr-v2"
toks = RX.toks

# ============================================================================ R14-A ====
A_PREFIX = "moss-r14a"
A_CONFIGS = {"V7-F2-w3": (1.0, 3.0), "V7-F2-w4": (1.0, 4.0), "V7b-F2-w3": (2.0, 3.0), "V7b-F2-w4": (2.0, 4.0)}
A_CHECK = "V6-F2-w3"
V6 = FF.voter_names("v6")


@functools.lru_cache(maxsize=None)
def vv_info(key):
    """Per S segment: VV chars (list) or None (abstain), with the abstention reason; mapping diagnostics."""
    an = E.nemo_of(RX.ANCHOR, key)
    hs = list(RX.load(VV, key))
    nm = E.nemo_of(VV, key)
    order = sorted(range(len(hs)), key=lambda i: hs[i].start)
    segs, nms = [hs[i] for i in order], [nm[i] for i in order]
    starts = [h.start for h in segs]
    maxdur = max((h.end - h.start for h in segs), default=0.0)
    anc = RX.load(RX.ANCHOR, key)
    ids, _, _ = RX.extract_info(key)
    out, why = {}, {}
    for i in ids:
        h = anc[i]
        if an[i] is None:
            out[i], why[i] = None, "anchor_unmapped"
            continue
        cs = E.candidates(h.start, h.end, an[i], segs, nms, starts, maxdur)
        out[i] = cs
        why[i] = "covered" if cs is not None else "no_vv_segment"
    nch = [len(toks(h.text)) for h in hs]
    diag = dict(recording=key, vv_speakers=len({h.speaker for h in hs}),
                vv_chars_on_mapped=sum(c for c, n in zip(nch, nm) if n is not None) / max(1, sum(nch)),
                anchor_unmapped_S=sum(1 for i in ids if why[i] == "anchor_unmapped"))
    return out, why, diag


def a_seg(key, i):
    base = toks(RX.load(RX.ANCHOR, key)[i].text)
    vs = FF.seg_voters("v6", key, i)
    al6 = [(n, *E.align(base, c)) for n, c in vs]
    vv = vv_info(key)[0][i]
    al7 = al6 + ([("VV_raw", *E.align(base, vv))] if vv is not None else [])
    out = {A_CHECK: E.vote(base, [(f, ins, 1.0) for _, f, ins in al6], 3.0, 1, False)}
    for c, (wv, wa) in A_CONFIGS.items():
        out[c] = E.vote(base, [(f, ins, wv if n == "VV_raw" else 1.0) for n, f, ins in al7], wa, 1, False)
    return base, al7, vv, out


def dev_a_cer():
    """ORACLE/dev: segment CER on S (covered subset and all S), error-overlap Jaccard on the covered subset."""
    names = ["MOSS"] + V6 + ["VV"]
    rows = []
    E_same, E_pos = defaultdict(set), defaultdict(set)
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        tg = RX.oracle_targets(k, 0.0)
        vt = FF.voter_texts("v6", k)
        vvs, why, _ = vv_info(k)
        for i in ids:
            r = list(tg[i])
            hyp = {"MOSS": toks(RX.load(RX.ANCHOR, k)[i].text), **{n: toks(vt[n][i]) for n in V6},
                   "VV": vvs[i] if vvs[i] is not None else []}
            row = dict(recording=k, i=i, n_ref=len(r), covered=vvs[i] is not None, why=why[i])
            for n in names:
                row[n] = Levenshtein.distance(hyp[n], r)
                if vvs[i] is not None:
                    s, p = FF2.err_sets(hyp[n], r)
                    E_same[n] |= {(k, i, *x) for x in s}
                    E_pos[n] |= {(k, i, *x) for x in p}
            rows.append(row)
    jac = []
    for a in names:
        for b in names:
            jac.append(dict(a=a, b=b, J_same=len(E_same[a] & E_same[b]) / max(1, len(E_same[a] | E_same[b])),
                            J_pos=len(E_pos[a] & E_pos[b]) / max(1, len(E_pos[a] | E_pos[b]))))
    return rows, jac


def dev_a_rows():
    rows = []
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        tw = RX.oracle_targets(k, 1.0)
        for i in ids:
            base, al, vv, outs = a_seg(k, i)
            w = list(tw[i])
            e0 = CS.semiglobal(base, w)

            def rec(var, new):
                new = list(new)
                if new == base:
                    return
                rows.append(dict(recording=k, i=i, var=var, changed=Levenshtein.distance(base, new),
                                 net=CS.semiglobal(new, w) - e0))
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
            cells = defaultdict(list)
            for e in ed:
                cells[(sum(1 for n in e[3] if n != "VV_raw"), "VV_raw" in e[3])].append(e)
            for (k6, v), es in cells.items():
                rec(f"k6={k6}|vv={int(v)}", FF.apply(base, es))
            for c, t in outs.items():
                rec(f"cfg:{c}", t)
                ops = Levenshtein.editops(base, list(t))
                for typ, tag in (("sub", "replace"), ("del", "delete"), ("ins", "insert")):
                    o = [op for op in ops if op.tag == tag]
                    if o and len(o) < len(ops):
                        rec(f"cfg:{c}|{typ}", FF._apply_ops(base, list(t), o))
    return rows


def a_build(cfgs):
    var = {c: {} for c in cfgs}
    for k in RECS:
        ids, _, _ = RX.extract_info(k)
        new = {c: {} for c in cfgs}
        for i in ids:
            outs = a_seg(k, i)[3]
            for c in cfgs:
                new[c][i] = outs[c]
        for c in cfgs:
            var[c][k] = RX.with_texts(k, new[c], f"{A_PREFIX}__{c}", r14a=c)
    return var


def cmd_a():
    import pandas as pd
    od = OUT / "a"
    od.mkdir(parents=True, exist_ok=True)
    diag = [vv_info(k)[2] for k in RECS]
    cer, jac = dev_a_cer()
    pd.DataFrame(diag).to_csv(od / "vv_mapping.csv", index=False)
    pd.DataFrame(cer).to_csv(od / "dev_cer.csv", index=False)
    pd.DataFrame(jac).to_csv(od / "dev_jaccard.csv", index=False)
    df = pd.DataFrame(dev_a_rows())
    df.to_csv(od / "dev_segments.csv", index=False)
    pt = FF.prec_table(df)
    pt.to_csv(od / "prec.csv", index=False)

    def pooled(c):
        r = pt[(pt.group == "pooled") & (pt["var"] == f"cfg:{c}")]
        return float(r.prec.iloc[0]) if len(r) else float("nan")
    pp = {c: pooled(c) for c in [*A_CONFIGS, A_CHECK]}
    gated = [c for c in A_CONFIGS if pp[c] >= GATE_PREC]
    print("R14-A pooled precision", pp, "gated", gated, flush=True)
    var = a_build(gated + [A_CHECK])
    # reproduction check: V6-F2-w3 == adopted text everywhere
    mism = 0
    for k in RECS:
        ad = read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")
        mism += sum(toks(a.text) != toks(b.text) or a.speaker != b.speaker for a, b in zip(ad, var[A_CHECK][k]))
    print("R14-A reproduction check: segments differing from adopted =", mism, flush=True)
    for c in gated:
        for k in RECS:
            write_jsonl(var[c][k], HYPS_ROOT / f"{A_PREFIX}__{c}" / f"{k}.jsonl")
    rows = []
    for c in gated:
        rows += FF.full_rows(f"{A_PREFIX}__{c}", var[c], "in-sample", lambda k, c=c: c)
    loso = None
    if gated:
        grid = {c: {r["recording"]: r["cpCER"] for r in rows if r["cfg"] == c} for c in gated}
        loso = CS.loso_shared(grid)
        name = f"{A_PREFIX}__loso-F2"
        per = {}
        for k in RECS:
            per[k] = [h.replace(system=name) for h in var[loso[split_recording(k)[0]]][k]]
            write_jsonl(per[k], HYPS_ROOT / name / f"{k}.jsonl")
        rows += FF.full_rows(name, per, "LOSO-F2", lambda k: loso[split_recording(k)[0]])
    adopted = FF.full_rows(ADOPTED, {k: list(read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl")) for k in RECS},
                           "adopted", lambda k: "adopted")
    write_json(od / "scores.json", {"pooled_prec": pp, "gated": gated, "loso_sel": loso, "rows": rows,
                                    "adopted": adopted, "repro_mismatch": mism})
    print(json.dumps({"gated": gated, "loso": loso}), flush=True)


# ============================================================================ R14-B ====
B_PREFIX = "moss-r14b"
ROUND4 = "moss-diarg__nemotron3__beam2__M3-diar+c0.05"
NEMO = "nemotron3"
B_CONFIGS = {f"J-{sc}-m{m:g}-s{s:g}": (sc, m, s) for sc in ("nonovl", "all") for m in (0.05, 0.0) for s in (0.5, 0.7)}
BASELINE = "C-nonovl-m0.05"
BASE_B = {"D1": 32.44, "R1": 32.33}


def _dg():
    from . import diar_guided as dg
    if dg.SEG != "moss__beam2":
        dg.set_segments("moss__beam2", {"beam2": "moss__beam2"})
    return dg


@functools.lru_cache(maxsize=None)
def L3(key):
    dg = _dg()
    return tuple(dg.m3(key, NEMO, dg.anchor_labels("beam2", key), "diar", post=None))


@functools.lru_cache(maxsize=None)
def b_emb(key):
    from . import reattr2 as R
    _dg()
    En = R.transform(R.seg_E("eres2net_aug_zh", key)[0], "raw")
    ns = R.seg_E("eres2net_aug_zh", key)[1]
    z = np.load(R.EMB_NEW / "eres2net_aug_zh" / f"{key}.npz", allow_pickle=False)
    Ef = R.transform(z["full"].astype(np.float32), "raw")
    spks, Ms = R.per_model_scores([En], ns, list(L3(key)))
    return En, Ef, ns, spks, Ms[0]


@functools.lru_cache(maxsize=None)
def b_nemo(key):
    dg = _dg()
    hyps = dg.anchor(key)
    A = dg.diar(NEMO, key).seg_matrix(hyps)
    dur = np.array([h.end - h.start for h in hyps])
    W, spk = dg.cooc(A, list(L3(key)))
    mp = dg.hungarian(W, list(range(A.shape[1])), spk)
    dom = A.argmax(1)
    share = A[np.arange(len(hyps)), dom] / np.maximum(dur, 1e-9)
    has = A.max(1) > 0
    return dom, share, has, mp


def joint(key, scope, m, s):
    """s=None: embedding rule alone (the adopted centroid step when scope='nonovl', m=0.05)."""
    from .reattribute import MIN_S
    En, Ef, ns, spks, M = b_emb(key)
    lab = list(L3(key))
    dom, share, has, mp = b_nemo(key)
    new = list(lab)
    for i, l in enumerate(lab):
        if l not in spks:
            continue
        if ns[i] >= MIN_S and not np.isnan(En[i]).any():
            e = En[i]
        elif scope == "all" and not np.isnan(Ef[i]).any():
            e = Ef[i]
        else:
            continue
        cs = e @ M.T
        j = int(np.argmax(cs))
        if spks[j] == l or not cs[j] - cs[spks.index(l)] > m:
            continue
        k = spks[j]
        if s is not None and not (has[i] and share[i] >= s and mp.get(int(dom[i])) == k):
            continue
        new[i] = k
    return new


def oracle_moves(key, lab, ref_lab):
    """ORACLE/dev: move accuracy of `lab` vs `ref_lab` (moved segments)."""
    from . import reattr_sens as RS
    from .reattribute import MIN_S
    ns = b_emb(key)[2]
    corr, clean, domr = RS.oracle_move_correct(key, lab)
    corr0, _, domr0 = RS.oracle_move_correct(key, list(ref_lab))
    _, ovs = RS.oracle_seg_labels(key)
    mv = [i for i in range(len(lab)) if lab[i] != ref_lab[i]]
    mvc = [i for i in mv if clean[i] is not None]
    tdom = [max(o, key=o.get) if o else None for o in ovs]
    mvd = [i for i in mv if tdom[i] is not None]
    return dict(moves=len(mv), moves_nonovl=sum(ns[i] >= MIN_S for i in mv), moves_ovl=sum(ns[i] < MIN_S for i in mv),
                moves_clean=len(mvc), clean_correct_new=sum(bool(corr[i]) for i in mvc),
                clean_correct_old=sum(bool(corr0[i]) for i in mvc),
                moves_dom=len(mvd), dom_correct_new=sum(domr.get(lab[i]) == tdom[i] for i in mvd),
                dom_correct_old=sum(domr0.get(ref_lab[i]) == tdom[i] for i in mvd))


def enrol_under(system, key):
    from . import ovl_tse as OT
    old = OT.ANCHOR
    try:
        OT.ANCHOR = system
        OT.nemo_map.cache_clear()
        return OT.enrol_segments(key)
    finally:
        OT.ANCHOR = old
        OT.nemo_map.cache_clear()


def cmd_b():
    import pandas as pd
    from . import reattr_sens as RS
    dg = _dg()
    od = OUT / "b"
    od.mkdir(parents=True, exist_ok=True)
    labs, sc, ms = {}, {}, []
    # baseline + reproduction checks
    for k in RECS:
        r4 = [h.speaker for h in read_jsonl(HYPS_ROOT / ROUND4 / f"{k}.jsonl")]
        cs = dg.centroid_step(k, list(L3(k)), 0.05)
        mine = joint(k, "nonovl", 0.05, None)
        assert cs == r4, f"centroid_step does not reproduce round 4 on {k}"
        assert mine == r4, f"joint(s=None) does not reproduce the centroid step on {k}"
        labs[(BASELINE, k)] = r4
    print("R14-B reproduction check passed (centroid_step == joint(s=None) == round-4 labels on all 6)", flush=True)
    for c, (scope, m, s) in B_CONFIGS.items():
        for k in RECS:
            labs[(c, k)] = joint(k, scope, m, s)
    names = [BASELINE, *B_CONFIGS]
    for c in names:
        sc[c] = {}
        nm = f"{B_PREFIX}__{c}"
        dg.write_hyps(nm, {k: labs[(c, k)] for k in RECS},
                      {"method": "r14b joint rule" if c != BASELINE else "r14b baseline (round-4 centroid step)",
                       "config": c})
        for k in RECS:
            hy = [h.replace(speaker=l) for h, l in zip(dg.anchor(k), labs[(c, k)])]
            sc[c][k] = P.score("r14b", k, hy, fast=True)["cpCER"]
            r = dict(config=c, recording=k, **oracle_moves(k, labs[(c, k)], L3(k)))
            base = labs[(BASELINE, k)]
            r["vs_base_added"] = sum(1 for i, (a, b) in enumerate(zip(labs[(c, k)], base)) if a != b and a != L3(k)[i])
            r["vs_base_removed"] = sum(1 for i, (a, b) in enumerate(zip(labs[(c, k)], base)) if a != b and b != L3(k)[i])
            r["cpCER"] = 100 * sc[c][k]
            ms.append(r)
    mdf = pd.DataFrame(ms)
    mdf.to_csv(od / "moves.csv", index=False)
    loso = {}
    for fam, members in (("J", list(B_CONFIGS)), ("J+C", [BASELINE, *B_CONFIGS])):
        sel, cv = RS.loso_shared({c: sc[c] for c in members}, members)
        name = f"{B_PREFIX}__loso-{fam.replace('+', '_')}"
        dg.write_hyps(name, {k: labs[(sel[split_recording(k)[0]], k)] for k in RECS},
                      {"method": "r14b LOSO", "family": json.dumps(members), "selected": json.dumps(sel)})
        per = {k: 100 * sc[sel[split_recording(k)[0]]][k] for k in RECS}
        loso[fam] = dict(sel=sel, D1=100 * cv["D1"], R1=100 * cv["R1"], per=per)
    ins = {c: {**{k: 100 * sc[c][k] for k in RECS},
               **{d: 100 * float(np.mean([sc[c][f"{x}_{d}"] for x in SESSIONS])) for d in DEVICES}} for c in names}
    gated = []
    for c in B_CONFIGS:
        b = ins[BASELINE]
        ok = (ins[c]["D1"] <= BASE_B["D1"] + 1e-9 and ins[c]["R1"] <= BASE_B["R1"] + 1e-9 and
              min(BASE_B["D1"] - ins[c]["D1"], BASE_B["R1"] - ins[c]["R1"]) > -1e-9 and
              max(BASE_B["D1"] - ins[c]["D1"], BASE_B["R1"] - ins[c]["R1"]) >= 0.005 and
              max(ins[c][k] - b[k] for k in RECS) <= 0.3 + 1e-9)
        if ok:
            gated.append(c)
    print("R14-B in-sample", json.dumps({c: (round(v["D1"], 2), round(v["R1"], 2)) for c, v in ins.items()}), flush=True)
    print("R14-B LOSO", json.dumps({f: (round(v["D1"], 2), round(v["R1"], 2), v["sel"]) for f, v in loso.items()}),
          flush=True)
    print("R14-B stage-3 gated", gated, flush=True)
    # full pipeline feasibility (CPU-exact only if S labels and enrolments are unchanged)
    full = {}
    adopted = {k: read_jsonl(HYPS_ROOT / ADOPTED / f"{k}.jsonl") for k in RECS}
    for k in RECS:
        r4 = read_jsonl(HYPS_ROOT / ROUND4 / f"{k}.jsonl")
        assert len(r4) == len(adopted[k]) and all(abs(a.start - b.start) < 1e-6 and a.speaker == b.speaker
                                                  for a, b in zip(r4, adopted[k]))
    enr0 = {k: enrol_under(RX.ANCHOR, k) for k in RECS}
    for c in gated:
        info = {}
        for k in RECS:
            S = RX.s_set(k)
            base = labs[(BASELINE, k)]
            s_changed = sum(1 for i in S if labs[(c, k)][i] != base[i])
            enr = enrol_under(f"{B_PREFIX}__{c}", k)
            info[k] = dict(S_label_changes=s_changed, enrol_changed=enr != enr0[k],
                           enrol_changed_spk=sorted(s for s in set(enr) | set(enr0[k]) if enr.get(s) != enr0[k].get(s)))
        feasible = all(v["S_label_changes"] == 0 and not v["enrol_changed"] for v in info.values())
        full[c] = dict(info=info, cpu_exact=feasible)
        print("R14-B full-pipeline check", c, json.dumps(full[c]), flush=True)
        if feasible:
            name = f"{B_PREFIX}__full-{c}"
            for k in RECS:
                write_jsonl([h.replace(speaker=l, system=name, provenance={**(h.provenance or {}), "r14b": c})
                             for h, l in zip(adopted[k], labs[(c, k)])], HYPS_ROOT / name / f"{k}.jsonl")
    rows = []
    comp = [c for c in gated if full[c]["cpu_exact"]]
    if comp:
        per = {c: {k: list(read_jsonl(HYPS_ROOT / f"{B_PREFIX}__full-{c}" / f"{k}.jsonl")) for k in RECS} for c in comp}
        for c in comp:
            rows += FF.full_rows(f"{B_PREFIX}__full-{c}", per[c], "full-in-sample", lambda k, c=c: c)
        grid = {c: {r["recording"]: r["cpCER"] for r in rows if r["cfg"] == c} for c in comp}
        sel = CS.loso_shared(grid)
        name = f"{B_PREFIX}__full-loso"
        pl = {k: [h.replace(system=name) for h in per[sel[split_recording(k)[0]]][k]] for k in RECS}
        for k in RECS:
            write_jsonl(pl[k], HYPS_ROOT / name / f"{k}.jsonl")
        rows += FF.full_rows(name, pl, "full-LOSO", lambda k: sel[split_recording(k)[0]])
        full["loso_sel"] = sel
    adopted_rows = FF.full_rows(ADOPTED, {k: list(adopted[k]) for k in RECS}, "adopted", lambda k: "adopted")
    write_json(od / "scores.json", {"insample": ins, "loso": loso, "gated": gated, "full": full, "full_rows": rows,
                                    "adopted": adopted_rows})


# ============================================================================ report ====
def _fmt(x, nd=2):
    return f"{x:.{nd}f}"


def report_a(L, csv):
    import pandas as pd
    od = OUT / "a"
    sc = json.loads((od / "scores.json").read_text("utf-8"))
    mp = pd.read_csv(od / "vv_mapping.csv")
    c = pd.read_csv(od / "dev_cer.csv")
    names = ["MOSS", *V6, "VV"]
    L += ["## R14-A — VibeVoice-ASR v2 as a 7th voter on S", "",
          f"Reproduction check: `V6-F2-w3` recomputed here differs from `{ADOPTED}` on {sc['repro_mismatch']} segments.", "",
          "### Mapping and abstention (reference-free)", ""]
    t = []
    for k in RECS:
        g = c[c.recording == k]
        m = mp[mp.recording == k].iloc[0]
        t.append(dict(recording=k, n_S=str(len(g)), VV_speakers=str(int(m.vv_speakers)),
                      VV_chars_on_mapped_spk=f"{float(m.vv_chars_on_mapped):.3f}",
                      anchor_unmapped=str(int((g.why == "anchor_unmapped").sum())),
                      no_same_spk_VV_segment=str(int((g.why == "no_vv_segment").sum())),
                      abstain_rate=f"{float((~g.covered).mean()):.3f}"))
    t.append(dict(recording="pooled", n_S=str(len(c)), abstain_rate=f"{float((~c.covered).mean()):.3f}"))
    L += [md_table(pd.DataFrame(t)), ""]

    def cer_rows(df, title):
        rows = []
        groups = [*((k, df[df.recording == k]) for k in RECS), *((f"all {d}", df[df.recording.str.endswith(d)])
                                                                  for d in DEVICES), ("pooled", df)]
        for lab, g in groups:
            r = dict(group=lab, n_seg=len(g), ref_chars=int(g.n_ref.sum()))
            for n in names:
                r[n] = round(100 * g[n].sum() / max(1, g.n_ref.sum()), 1)
            rows.append(r)
            csv.append(dict(part="A", kind=f"dev-segCER-{title}", **r))
        return rows
    L += ["### Dev (ORACLE target): segment CER on S vs own-speaker reference in [start, end] (%)", "",
          "(a) VV-covered subset (all texts on the same segments):", "",
          md_table(pd.DataFrame(cer_rows(c[c.covered], "covered"))), "",
          "(b) all of S, VV abstentions counted as empty text (so VV ≈ 100 % deletions there):", "",
          md_table(pd.DataFrame(cer_rows(c, "allS"))), ""]
    j = pd.read_csv(od / "dev_jaccard.csv")
    for col in ("J_same", "J_pos"):
        piv = j.pivot(index="a", columns="b", values=col).loc[names, names].round(3).reset_index()
        L += [f"Error overlap on the VV-covered subset, **{col}** (Jaccard of error sets, R13-A definition):", "",
              md_table(piv), ""]
    for r in j.to_dict("records"):
        csv.append(dict(part="A", kind="dev-jaccard", **r))
    pt = pd.read_csv(od / "prec.csv")
    t = []
    for kk in range(1, 8):
        for op in ("==", ">="):
            d = dict(support=f"{op} {kk}")
            for g in [*RECS, "pooled"]:
                r = pt[(pt.group == g) & (pt["var"] == f"sup{op}{kk}")]
                d[g.replace("2026", "")] = round(float(r.prec.iloc[0]), 3) if len(r) else None
                if g == "pooled":
                    d["pooled changed"] = int(r.changed.iloc[0]) if len(r) else 0
                    d["pooled net"] = int(r.net.iloc[0]) if len(r) else 0
            t.append(d)
    L += ["### Precision-by-support (ORACLE/dev; 7 voters, VV abstaining = not supporting)", "",
          "precision = (changed − net) / (2·changed) vs own-speaker reference in [start−1, end+1]; net < 0 = fewer errors.",
          "", md_table(pd.DataFrame(t)), ""]
    t = []
    for kk in range(1, 8):
        d = dict(support=f"== {kk}")
        for typ in ("sub", "del", "ins"):
            r = pt[(pt.group == "pooled") & (pt["var"] == f"sup=={kk}|{typ}")]
            d[f"{typ} prec"] = round(float(r.prec.iloc[0]), 3) if len(r) else None
            d[f"{typ} changed"] = int(r.changed.iloc[0]) if len(r) else 0
        t.append(d)
    L += ["Pooled, by edit type:", "", md_table(pd.DataFrame(t)), ""]
    t = []
    for k6 in range(0, 7):
        d = {"k6 (old voters)": k6}
        for v in (0, 1):
            r = pt[(pt.group == "pooled") & (pt["var"] == f"k6={k6}|vv={v}")]
            d["VV does not support" if v == 0 else "VV supports"] = \
                f"{float(r.prec.iloc[0]):.3f} ({int(r.changed.iloc[0])})" if len(r) else ""
        t.append(d)
    L += ["Top option split by support among the 6 old voters and whether VV gives it (pooled precision, changed chars):",
          "", md_table(pd.DataFrame(t)), ""]
    t = []
    for cfg in [A_CHECK, *A_CONFIGS]:
        d = dict(cfg=cfg)
        for g in [*RECS, "pooled"]:
            r = pt[(pt.group == g) & (pt["var"] == f"cfg:{cfg}")]
            d[g.replace("2026", "")] = round(float(r.prec.iloc[0]), 3) if len(r) else None
        r = pt[(pt.group == "pooled") & (pt["var"] == f"cfg:{cfg}")]
        d["pooled changed"], d["pooled net"] = int(r.changed.iloc[0]), int(r.net.iloc[0])
        for typ in ("sub", "del", "ins"):
            r = pt[(pt.group == "pooled") & (pt["var"] == f"cfg:{cfg}|{typ}")]
            d[f"{typ} prec"] = round(float(r.prec.iloc[0]), 3) if len(r) else None
        d["gate"] = "check (adopted)" if cfg == A_CHECK else ("PASS" if cfg in sc["gated"] else "fail")
        t.append(d)
    L += ["### Per-config precision (ORACLE/dev) and gate (pooled ≥ 0.55)", "", md_table(pd.DataFrame(t)), ""]
    for r in pt.to_dict("records"):
        csv.append(dict(part="A", kind="dev-precision", **r))
    ad = {r["recording"]: r["cpCER"] for r in sc["adopted"]}
    t = []
    rows = sc["rows"] + sc["adopted"]
    for name in dict.fromkeys(r["system"] for r in rows):
        rr = [r for r in rows if r["system"] == name]
        d = dict(system=name, kind=rr[0]["kind"],
                 D1=round(float(np.mean([r["cpCER"] for r in rr if r["recording"].endswith("D1")])), 2),
                 R1=round(float(np.mean([r["cpCER"] for r in rr if r["recording"].endswith("R1")])), 2))
        for r in rr:
            d[r["recording"].replace("2026", "")] = f"{r['cpCER']:.2f} ({r['cpCER'] - ad[r['recording']]:+.2f})"
        d["worst Δ vs adopted"] = round(max(r["cpCER"] - ad[r["recording"]] for r in rr), 2)
        if rr[0]["kind"].startswith("LOSO"):
            d["picks"] = " ".join(f"{s}:{v}" for s, v in sc["loso_sel"].items())
        t.append(d)
        for r in rr:
            csv.append(dict(part="A", **r))
    L += ["### System scores (cpCER %, Δ vs adopted best per recording)", "", md_table(pd.DataFrame(t)), ""]
    lo = [r for r in sc["rows"] if r["kind"] == "LOSO-F2"]
    if lo:
        m = {d: float(np.mean([r["cpCER"] for r in lo if r["recording"].endswith(d)])) for d in DEVICES}
        worst = max(r["cpCER"] - ad[r["recording"]] for r in lo)
        ok = m["D1"] <= ADOPTED_LOSO["D1"] and m["R1"] <= ADOPTED_LOSO["R1"] and worst <= 0.3
        L += [f"**Rule**: family LOSO D1 {m['D1']:.2f} / R1 {m['R1']:.2f} vs 31.43 / 31.74, worst recording "
              f"{worst:+.2f} pp → **{'PASS' if ok else 'FAIL'}**.", ""]


def report_b(L, csv):
    import pandas as pd
    od = OUT / "b"
    sc = json.loads((od / "scores.json").read_text("utf-8"))
    mv = pd.read_csv(od / "moves.csv")
    L += ["## R14-B — joint attribution rule (embedding AND Nemotron)", "",
          "Reproduction check passed: `diar_guided.centroid_step(L3, 0.05)` and this module's rule without (b) both equal "
          "the labels of `moss-diarg__nemotron3__beam2__M3-diar+c0.05` on all 6 recordings.", "",
          "### Moves vs L3 (after M3, before the centroid step) and ORACLE move accuracy (dev)", "",
          "acc_clean = moved segments with a clean reference label whose new label's dominant ref speaker equals it "
          "(old = same for the pre-move label); acc_dom = all moved segments, new label's dominant ref speaker == the "
          "segment's time-dominant ref speaker. vs base: moves added / removed relative to the adopted centroid step.", ""]
    cols = ["moves", "moves_nonovl", "moves_ovl", "moves_clean", "clean_correct_new", "clean_correct_old", "moves_dom",
            "dom_correct_new", "dom_correct_old", "vs_base_added", "vs_base_removed"]
    g = mv.groupby("config", sort=False)[cols].sum().reset_index()
    g["acc_clean"] = (g.clean_correct_new / g.moves_clean).round(3)
    g["acc_clean_old"] = (g.clean_correct_old / g.moves_clean).round(3)
    g["acc_dom"] = (g.dom_correct_new / g.moves_dom).round(3)
    g["acc_dom_old"] = (g.dom_correct_old / g.moves_dom).round(3)
    L += [md_table(g[["config", "moves", "moves_nonovl", "moves_ovl", "vs_base_added", "vs_base_removed", "moves_clean",
                      "acc_clean", "acc_clean_old", "moves_dom", "acc_dom", "acc_dom_old"]]), ""]
    piv = mv.assign(rec=mv.recording.str.replace("2026", "")).pivot(index="config", columns="rec", values="moves")
    piv = piv.loc[list(dict.fromkeys(mv.config))].reset_index()
    L += ["Moves per recording:", "", md_table(piv), ""]
    for r in mv.to_dict("records"):
        csv.append(dict(part="B", kind="moves", **r))
    ins = sc["insample"]
    b = ins[BASELINE]
    t = []
    for c, v in ins.items():
        d = dict(config=c, D1=round(v["D1"], 2), R1=round(v["R1"], 2))
        for k in RECS:
            d[k.replace("2026", "")] = f"{v[k]:.2f} ({v[k] - b[k]:+.2f})"
        d["stage-3 gate"] = "baseline" if c == BASELINE else ("PASS" if c in sc["gated"] else "fail")
        t.append(d)
        csv.append(dict(part="B", kind="stage3-in-sample", system=f"{B_PREFIX}__{c}", cfg=c,
                        **{k: v[k] for k in RECS}, D1=v["D1"], R1=v["R1"]))
    L += ["### Stage-3 cpCER (in-sample, %, Δ vs the adopted centroid step per recording)", "", md_table(pd.DataFrame(t)), ""]
    t = []
    for f, v in sc["loso"].items():
        d = dict(family=f, n_configs=8 if f == "J" else 9, D1=round(v["D1"], 2), R1=round(v["R1"], 2),
                 **{k.replace("2026", ""): round(v["per"][k], 2) for k in RECS},
                 picks=" ".join(f"{s}:{x}" for s, x in v["sel"].items()))
        t.append(d)
        csv.append(dict(part="B", kind=f"stage3-LOSO-{f}", system=f"{B_PREFIX}__loso-{f.replace('+', '_')}",
                        D1=v["D1"], R1=v["R1"], **v["per"]))
    L += ["### Stage-3 LOSO (vs 32.44 / 32.33)", "", md_table(pd.DataFrame(t)), "",
          f"Stage-3 gate passed by: {sc['gated'] or 'none'} → " +
          ("full pipeline computed for the gated configs." if sc["gated"] else
           "no full-pipeline run (pre-registered; no GPU question arises)."), ""]


def cmd_report():
    import pandas as pd
    L = ["# R14 — VibeVoice as a 7th fusion voter (A) and a joint embedding-AND-Nemotron attribution rule (B)", ""]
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
    ap.add_argument("cmd", choices=["a", "b", "report"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    {"a": cmd_a, "b": cmd_b, "report": cmd_report}[a.cmd]()


if __name__ == "__main__":
    main()
