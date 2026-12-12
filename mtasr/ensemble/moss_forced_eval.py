"""R2-D analysis: MOSS forced-speaker continuations (raw rows from mtasr.e2e.moss_forced).

1. Classification of every non-original continuation (reference-free):
   E  empty continuation (no normalised chars)
   A  near-duplicate of the original segment text (rapidfuzz ratio >= 0.8, normalised chars) = label ambiguity
   B  near-duplicate of (or contained in) another MOSS segment starting within +-10 s (echo)
   C  novel text
2. ORACLE labelling (dev only, reference-aware): the forced MOSS speaker S_y is mapped to the anchor's
   label (majority of S_y's segments, via provenance.orig_speaker) and through the anchor's cpCER
   assignment to a reference speaker r. Reference chars of r whose spread time lies in
   [start - 1, end + 1] form the window; correct = char-sim(continuation, window) >= 0.6.
   Recovered = continuation chars aligned (Levenshtein, equal ops) to window chars that the anchor
   currently misses (unpaired deletions in overlapped reference speech, error_budget definitions).
3. Harvesting: insert gated class-C continuations as new segments of S_y onto the MOSS greedy output
   and onto the best anchor. Gates: forced-digit log-prob, mean text-token log-prob, min length.
   Thresholds chosen in-sample and LOSO (leave one session out, both devices, shared D1/R1).
   ORACLE gate = insert only correct class-C continuations (ceiling).

    .venv/bin/python -m mtasr.ensemble.moss_forced_eval [--jobs 16]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .. import evaluate as EV
from ..textnorm import tokenize
from .common import md_table, char_similarity
from .error_budget import align, mark_paired
from .schema import (HYPS_ROOT, RESULTS_ROOT, SESSIONS, Hyp, read_jsonl, load_reference, recordings,
                     split_recording, write_jsonl)
from .score import score_hyps

RAW = RESULTS_ROOT / "phase2" / "moss_forced" / "raw"
OUT = RESULTS_ROOT / "phase2" / "moss_forced"
ANCHORS = {"moss": "moss_transcribe_diarize", "best": "moss-reattr__split+centroid-m0.05-nonovlonly"}
DUP_SIM, ECHO_WIN, CORRECT_SIM, PAD = 0.8, 10.0, 0.6, 1.0


def norm(t):
    return "".join(tokenize(t or ""))


def ratio(a, b):
    if not a and not b:
        return 1.0
    return fuzz.ratio(a, b) / 100.0


# ------------------------------------------------------------------ loading / classification
def load_rows(key):
    p = RAW / f"{key}.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]
    seen, out = set(), []
    for r in rows:  # resume duplicates
        k = (r["seg"], r["forced_digit"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def classify(rows):
    segs = {}
    for r in rows:
        segs.setdefault(r["seg"], dict(seg=r["seg"], start=r["start"], end=r["orig_end"], spk=r["orig_spk"],
                                       n=norm(r["orig_text"])))
    order = sorted(segs.values(), key=lambda s: s["start"] or 0)
    starts = [s["start"] or 0 for s in order]
    import bisect
    for r in rows:
        if r["is_orig"]:
            r["cls"] = "orig"
            continue
        c = norm(r["cont_text"])
        r["cont_norm"] = c
        r["n_chars"] = len(c)
        r["sim_orig"] = ratio(c, segs[r["seg"]]["n"])
        st = r["start"] or 0
        lo, hi = bisect.bisect_left(starts, st - ECHO_WIN), bisect.bisect_right(starts, st + ECHO_WIN)
        best, contained = 0.0, False
        for s in order[lo:hi]:
            if s["seg"] == r["seg"] or not s["n"]:
                continue
            best = max(best, ratio(c, s["n"]))
            if len(c) >= 2 and c in s["n"]:
                contained = True
        r["sim_neigh"] = best
        r["contained_neigh"] = contained
        if not c:
            r["cls"] = "E"
        elif r["sim_orig"] >= DUP_SIM or (len(c) >= 2 and c in segs[r["seg"]]["n"]):
            r["cls"] = "A"
        elif best >= DUP_SIM or contained:
            r["cls"] = "B"
        else:
            r["cls"] = "C"
        e = r["cont_end"]
        r["ins_end"] = e if (e is not None and e > (r["start"] or 0) + 0.05) else r["orig_end"]
    return rows


# ------------------------------------------------------------------ ORACLE labelling
def speaker_map(anchor_hyps):
    """MOSS speaker -> anchor label (majority of chars of the MOSS speaker's segments)."""
    cnt = {}
    for h in anchor_hyps:
        o = (h.provenance or {}).get("orig_speaker", h.speaker)
        cnt.setdefault(o, {}).setdefault(h.speaker, 0)
        cnt[o][h.speaker] += max(1, len(h.text or ""))
    return {o: max(d, key=d.get) for o, d in cnt.items()}


def oracle_label(key, rows, anchor_hyps):
    ref = load_reference(key)
    al = align(ref, anchor_hyps)
    mark_paired(al)
    assign = al["assign"]
    inv = {h: r for r, h in assign.items() if h is not None}
    smap = speaker_map(anchor_hyps)
    # reference char streams with ids; missing = unpaired deletions in overlapped speech
    R = {}
    missing = set()
    for o in al["ops"]:
        if o["r"] is not None:
            rid = (o["rspk"], o["r"]["seg"], o["r"]["ci"])
            if o["op"] == "D" and o["r"]["ovl"] and not o.get("paired"):
                missing.add(rid)
    from .error_budget import char_streams, _region
    refu = [h.to_utterance() for h in ref]
    flags, _ = _region(refu)
    Rs = char_streams(ref, ref_flags=flags)
    for spk, lst in Rs.items():
        R[spk] = [(x["t"], x["c"], (spk, x["seg"], x["ci"]), x["ovl"]) for x in lst]
    n_ovl_missing_all = sum(1 for o in al["ops"] if o["op"] == "D" and o["r"]["ovl"])
    for r in rows:
        if r["cls"] == "orig":
            continue
        lab = smap.get(r["forced_spk"])
        rs = inv.get(lab)
        r["anchor_label"] = lab
        r["ref_spk"] = rs
        st, en = (r["start"] or 0) - PAD, r["ins_end"] + PAD
        win = [x for x in R.get(rs, []) if st <= x[0] <= en] if rs else []
        wstr = "".join(x[1] for x in win)
        c = r["cont_norm"]
        r["ref_win_chars"] = len(wstr)
        r["ref_win_text"] = wstr
        r["sim_ref"] = char_similarity(c, wstr) if (c or wstr) else 0.0
        r["correct"] = bool(c) and r["sim_ref"] >= CORRECT_SIM
        rec_ids, n_match = [], 0
        if c and wstr:
            for blk in Levenshtein.opcodes(c, wstr):
                if blk.tag == "equal":
                    for jj in range(blk.dest_start, blk.dest_end):
                        n_match += 1
                        rec_ids.append(win[jj][2])
        r["n_match"] = n_match
        r["match_prec"] = n_match / len(c) if c else 0.0
        r["_rec_missing"] = [x for x in rec_ids if x in missing]
        r["n_recover_missing"] = len(r["_rec_missing"])
        # any speaker: does the continuation match ANY reference speaker's window better?
        best_any, best_spk = 0.0, None
        if c:
            for spk, lst in R.items():
                ws = "".join(x[1] for x in lst if st <= x[0] <= en)
                if ws:
                    s = char_similarity(c, ws)
                    if s > best_any:
                        best_any, best_spk = s, spk
        r["sim_ref_anyspk"] = best_any
        r["best_ref_spk"] = best_spk
    return dict(missing=missing, n_missing=len(missing), n_ovl_del_all=n_ovl_missing_all,
                ref_chars=al["ref_chars"], assign=assign, smap=smap)


# ------------------------------------------------------------------ harvesting
GRID_LPF = [-math.inf, -12, -8, -6, -4, -3, -2, -1]
GRID_MLP = [-math.inf, -1.5, -1.0, -0.7, -0.5, -0.35, -0.2]
GRID_LEN = [1, 2, 4, 6, 10]


def configs():
    out = [("none", None)]
    for a, b, L in itertools.product(GRID_LPF, GRID_MLP, GRID_LEN):
        out.append((f"lpf{a:g}_mlp{b:g}_len{L}", (a, b, L)))
    return out


def select(rows, cfg, oracle=False):
    if cfg is None and not oracle:
        return []
    out = []
    for r in rows:
        if r["cls"] != "C":
            continue
        if oracle:
            if r.get("correct"):
                out.append(r)
            continue
        a, b, L = cfg
        mlp = r["mean_lp"] if r["mean_lp"] is not None else -99
        if r["lp_forced"] >= a and mlp >= b and r["n_chars"] >= L:
            out.append(r)
    # dedupe: same speaker, time-overlapping, near-identical text -> keep the higher mean_lp
    out.sort(key=lambda r: -(r["mean_lp"] if r["mean_lp"] is not None else -99))
    kept = []
    for r in out:
        dup = False
        for k in kept:
            if k["forced_spk"] == r["forced_spk"] and min(k["ins_end"], r["ins_end"]) > max(k["start"], r["start"]):
                if ratio(k["cont_norm"], r["cont_norm"]) >= DUP_SIM or r["cont_norm"] in k["cont_norm"] \
                        or k["cont_norm"] in r["cont_norm"]:
                    dup = True
                    break
        if not dup:
            kept.append(r)
    return kept


def build(key, anchor_hyps, sel, smap, system):
    sess, dev = split_recording(key)
    new = [h.replace(system=system) for h in anchor_hyps]
    for r in sel:
        new.append(Hyp(sess, dev, smap.get(r["forced_spk"], r["forced_spk"]), float(r["start"]), float(r["ins_end"]),
                       r["cont_text"], None, system,
                       {"r2d": "forced-speaker continuation", "seg": r["seg"], "orig_speaker": r["forced_spk"],
                        "forced_from": r["orig_spk"], "lp_forced": r["lp_forced"], "mean_lp": r["mean_lp"]}))
    new.sort(key=lambda h: (h.start, h.end, h.speaker))
    return new


_G = {}


def _cp_task(args):
    key, anchor, ids = args
    st = _G[(key, anchor)]
    sel = [st["rows_by_id"][i] for i in ids]
    hyps = build(key, st["hyps"], sel, st["smap"], "tmp")
    ref = [h.to_utterance() for h in st["ref"]]
    cp = EV.compute_cpcer(ref, [h.to_segment() for h in hyps])
    return args, cp["cpCER"]


def _init(g):
    _G.update(g)


def main(argv=None):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = [k for k in recordings() if (RAW / f"{k}.jsonl").exists()]
    allrows, info, G = [], {}, {}
    for key in keys:
        rows = classify(load_rows(key))
        for an, sysn in ANCHORS.items():
            hy = read_jsonl(HYPS_ROOT / sysn / f"{key}.jsonl")
            rr = [dict(r) for r in rows]
            inf = oracle_label(key, rr, hy)
            info[(key, an)] = inf
            for i, r in enumerate(rr):
                r["anchor"] = an
                r["rid"] = i
            G[(key, an)] = dict(rows_by_id=rr, hyps=hy, smap=inf["smap"], ref=load_reference(key))
            allrows += rr
        print(f"[r2d] {key}: {len(rows)} rows labelled", flush=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in allrows])
    df.to_csv(OUT / "continuations.csv", index=False)

    # ---------------- feasibility (anchor = best for ORACLE labels)
    feas = []
    for key in keys:
        d = df[(df.rec == key) & (df.anchor == "best")]
        o = d[d.cls == "orig"]
        alt = d[d.cls != "orig"]
        C = alt[alt.cls == "C"].copy(); C["correct"] = C.correct.astype(bool)
        inf = info[(key, "best")]
        recC = set()
        for r in G[(key, "best")]["rows_by_id"]:
            if r["cls"] == "C":
                recC.update(r["_rec_missing"])
        recCcorr = set()
        for r in G[(key, "best")]["rows_by_id"]:
            if r["cls"] == "C" and r.get("correct"):
                recCcorr.update(r["_rec_missing"])
        recAll = set()
        for r in G[(key, "best")]["rows_by_id"]:
            if r["cls"] != "orig":
                recAll.update(r["_rec_missing"])
        row = dict(rec=key, n_segments=d.seg.nunique(), n_alt=len(alt),
                   sanity_checked=len(o), sanity_exact=int(o.sanity_match.fillna(False).sum()) if len(o) else 0,
                   E=int((alt.cls == "E").sum()), A=int((alt.cls == "A").sum()), B=int((alt.cls == "B").sum()),
                   C=len(C), C_chars=int(C.n_chars.sum()),
                   prec_C=C.correct.mean() if len(C) else math.nan,
                   prec_C_charweighted=(C.correct * C.n_chars).sum() / C.n_chars.sum() if len(C) else math.nan,
                   prec_C_anyspk=(C.sim_ref_anyspk >= CORRECT_SIM).mean() if len(C) else math.nan,
                   match_prec_C=C.n_match.sum() / max(1, C.n_chars.sum()),
                   n_missing_ovl_unpaired=inf["n_missing"], n_ovl_del_all=inf["n_ovl_del_all"],
                   ref_chars=inf["ref_chars"],
                   recall_C=len(recC) / max(1, inf["n_missing"]),
                   recall_C_correct=len(recCcorr) / max(1, inf["n_missing"]),
                   recall_anyclass=len(recAll) / max(1, inf["n_missing"]))
        for f in ("lp_forced", "mean_lp", "n_chars", "sim_neigh"):
            cc = C.dropna(subset=[f]) if f != "n_chars" else C
            row[f"AUC_{f}"] = roc_auc_score(cc.correct.astype(bool), cc[f].astype(float)) if cc.correct.nunique() == 2 else math.nan
        feas.append(row)
    F = pd.DataFrame(feas)
    Ctot = df[(df.anchor == "best") & (df.cls == "C")].copy(); Ctot["correct"] = Ctot.correct.astype(bool)
    pooled = dict(rec="POOLED", n_alt=int(F.n_alt.sum()), E=int(F.E.sum()), A=int(F.A.sum()), B=int(F.B.sum()),
                  C=int(F.C.sum()), C_chars=int(F.C_chars.sum()), prec_C=Ctot.correct.mean(),
                  prec_C_charweighted=(Ctot.correct * Ctot.n_chars).sum() / max(1, Ctot.n_chars.sum()),
                  prec_C_anyspk=(Ctot.sim_ref_anyspk >= CORRECT_SIM).mean(),
                  match_prec_C=Ctot.n_match.sum() / max(1, Ctot.n_chars.sum()),
                  n_missing_ovl_unpaired=int(F.n_missing_ovl_unpaired.sum()),
                  recall_C=(F.recall_C * F.n_missing_ovl_unpaired).sum() / F.n_missing_ovl_unpaired.sum(),
                  recall_C_correct=(F.recall_C_correct * F.n_missing_ovl_unpaired).sum() / F.n_missing_ovl_unpaired.sum(),
                  recall_anyclass=(F.recall_anyclass * F.n_missing_ovl_unpaired).sum() / F.n_missing_ovl_unpaired.sum(),
                  sanity_checked=int(F.sanity_checked.sum()), sanity_exact=int(F.sanity_exact.sum()))
    for f in ("lp_forced", "mean_lp", "n_chars", "sim_neigh"):
        cc = Ctot.dropna(subset=[f])
        pooled[f"AUC_{f}"] = roc_auc_score(cc.correct.astype(bool), cc[f].astype(float)) if cc.correct.nunique() == 2 else math.nan
    F = pd.concat([F, pd.DataFrame([pooled])], ignore_index=True)
    F.to_csv(OUT / "feasibility.csv", index=False)
    # log-prob distribution correct vs wrong
    dist = []
    for f in ("lp_forced", "mean_lp", "n_chars"):
        for lab, g in Ctot.groupby("correct"):
            q = g[f].dropna().quantile([0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
            dist.append(dict(feature=f, correct=lab, n=len(g), mean=g[f].mean(), p10=q[0], p25=q[1], p50=q[2],
                             p75=q[3], p90=q[4]))
    D = pd.DataFrame(dist)
    D.to_csv(OUT / "logprob_dist.csv", index=False)
    print(F.to_string())

    # ---------------- harvesting grid (cpCER only, cached by inserted-id set)
    cfgs = configs()
    tasks, sel_ids = {}, {}
    for key in keys:
        for an in ANCHORS:
            rows = G[(key, an)]["rows_by_id"]
            for name, cfg in cfgs + [("ORACLE", "oracle")]:
                s = select(rows, None, oracle=True) if cfg == "oracle" else select(rows, cfg)
                ids = tuple(sorted(r["rid"] for r in s))
                sel_ids[(key, an, name)] = ids
                tasks[(key, an, ids)] = None
    print(f"[r2d] {len(tasks)} distinct (rec, anchor, insertion set) to score", flush=True)
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(G,)) as ex:
        for args_, cp in ex.map(_cp_task, list(tasks), chunksize=4):
            tasks[args_] = cp
    grid = []
    for (key, an, name), ids in sel_ids.items():
        sess, dev = split_recording(key)
        rows = G[(key, an)]["rows_by_id"]
        grid.append(dict(anchor=an, config=name, rec=key, session=sess, device=dev, cpCER=100 * tasks[(key, an, ids)],
                         n_ins=len(ids), ins_chars=sum(rows[i]["n_chars"] for i in ids),
                         ins_correct=sum(bool(rows[i].get("correct")) for i in ids)))
    GR = pd.DataFrame(grid)
    GR.to_csv(OUT / "grid.csv", index=False)

    # ---------------- selection: in-sample (mean over all recs, both devices) and LOSO
    def mean_over(g, recs):
        return g[g.rec.isin(recs)].groupby("config").agg(cp=("cpCER", "mean"), ch=("ins_chars", "sum"))

    results, written = [], {}
    full_keys = keys
    for an, sysn in ANCHORS.items():
        g = GR[(GR.anchor == an) & (GR.config != "ORACLE")]
        m = mean_over(g, full_keys).sort_values(["cp", "ch"])
        best_cfg = m.index[0]
        loso = {}
        for s in SESSIONS:
            tr = [k for k in full_keys if not k.startswith(s)]
            te = [k for k in full_keys if k.startswith(s)]
            if not te:
                continue
            mm = mean_over(g, tr).sort_values(["cp", "ch"])
            for k in te:
                loso[k] = mm.index[0] if len(mm) else "none"
        variants = {"anchor": {k: "none" for k in full_keys}, "insample": {k: best_cfg for k in full_keys},
                    "LOSO": loso, "ORACLE": {k: "ORACLE" for k in full_keys}}
        for vname, mp in variants.items():
            sysname = {"anchor": sysn, "insample": f"moss-forced__{an}__{best_cfg}",
                       "LOSO": f"moss-forced__{an}__loso", "ORACLE": f"ORACLE-moss-forced__{an}"}[vname]
            for k in full_keys:
                ids = sel_ids[(k, an, mp[k])]
                st = G[(k, an)]
                hy = build(k, st["hyps"], [st["rows_by_id"][i] for i in ids], st["smap"], sysname)
                sc = score_hyps(st["ref"], hy)
                sess, dev = split_recording(k)
                results.append(dict(anchor=an, variant=vname, system=sysname, config=mp[k], rec=k, session=sess,
                                    device=dev, cpCER=100 * sc["cpCER"], S=sc["cpCER_sub"], I=sc["cpCER_ins"],
                                    D=sc["cpCER_del"], ref_chars=sc["ref_chars"], CER=100 * sc["CER"],
                                    CER_ovl=100 * sc["CER_ovl"], CER_nonovl=100 * sc["CER_nonovl"],
                                    n_ins=len(ids), ins_chars=sum(st["rows_by_id"][i]["n_chars"] for i in ids)))
                if vname in ("insample", "LOSO") and not a.no_write:
                    write_jsonl(hy, HYPS_ROOT / sysname / f"{k}.jsonl")
                    written[sysname] = True
    Rz = pd.DataFrame(results)
    Rz.to_csv(OUT / "results.csv", index=False)
    summ = Rz.groupby(["anchor", "variant", "device"]).agg(
        cpCER=("cpCER", "mean"), S=("S", "sum"), I=("I", "sum"), D=("D", "sum"), CER_ovl=("CER_ovl", "mean"),
        CER_nonovl=("CER_nonovl", "mean"), n_ins=("n_ins", "sum"), ins_chars=("ins_chars", "sum"),
        n_rec=("rec", "count")).reset_index()
    summ.to_csv(OUT / "summary.csv", index=False)
    print(summ.to_string())
    json.dump({"written_hyps": sorted(written)}, open(OUT / "written.json", "w"), indent=1)
    return F, D, GR, Rz, summ


if __name__ == "__main__":
    main()
