"""Phase-2 validation of the adopted system on cached outputs (CPU only, dev references only).

    .venv/bin/python -m mtasr.ensemble.validation [--B 2000] [--win 60]

1. Whole-pool sequential LOSO: selection over every deployable curated system (results/phase2/final/results.csv),
   and over the 7 systems of the adoption chain -> selection-bias estimates.
2. Paired block bootstrap of each adoption step: errors are localised in time with the speaker mapping fixed to
   the full-recording cpCER assignment, contiguous windows are resampled with replacement within each recording
   (same windows for both systems), Delta cpCER per device = macro over the 3 sessions. Plus a per-recording sign
   table with exact binomial p-values.
3. Reference-free health diagnostics of the adopted system (dev baseline for a test-set run).

Nothing here changes a system or the scorer; references are read only for sections 1-2.
Outputs: results/phase2/validation/{results.md,results.csv,health_baseline.json,bootstrap.csv,loso.csv}.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy.stats import binomtest

from .. import evaluate as EV
from ..textnorm import tokenize
from .common import md_table
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, read_jsonl, load_reference

P2 = RESULTS_ROOT / "phase2"
OUT = P2 / "validation"
FINAL_CSV = P2 / "final" / "results.csv"
NEMO_FRAMES = P2 / "diar_guided" / "frames" / "nemotron3"

CHAIN = ["moss_transcribe_diarize",
         "moss__beam2",
         "moss-reattr2-beam2__split_A-raw-cos-m0.05",
         "moss-diarg__nemotron3__beam2__M3-diar+c0.05",
         "moss-asrens__cleanrover__rover3w1.5-L1",
         "moss-asrens2__ovldom__B-dom80",
         "moss-fefuse__v6-F2-w3"]
STEP_NAMES = ["1 beam-2 decode", "2 split + ERes2Net-aug centroids", "3 Nemotron M3 count + centroid",
              "4 clean-segment ROVER", "4-ext dominated-overlap ROVER", "5 cross-front-end fusion (F2-w3)"]
ADOPT = CHAIN[-1]
REFPTS = {"adopted in-sample": (31.30, 31.62), "adopted family-LOSO (v6-loso-F2)": (31.43, 31.74),
          "R6-A factorial-LOSO": (32.58, 32.53), "ORACLE best-per-recording (55 systems)": (31.24, 30.22)}
EXCL_STATUS = {"ORACLE", "LOSO composite"}
VEST = 0.01         # diar_guided.VEST (vestigial speaker: < 1 % of chars)
MIN_SHARE = 0.03    # diar_guided.m3 min_share (Nemotron speakers counted by M3)
NEMO_THR = 0.5


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


LOG = RESULTS_ROOT.parent / "logs" / "phase2" / "validation.log"


# ======================================================================= 1. sequential LOSO ===
def load_final():
    d = pd.read_csv(FINAL_CSV)
    r = d[d.row == "recording"].copy()
    status = r.groupby("system", sort=False).status.first()
    return r, status


def loso_select(tab, systems):
    """tab: DataFrame index system, columns (session, device) cpCER. Shared D1+R1 selection."""
    out = []
    for s in SESSIONS:
        train = [t for t in SESSIONS if t != s]
        crit = {x: np.mean([tab.loc[x, (t, d)] for t in train for d in DEVICES]) for x in systems}
        best = min(systems, key=lambda x: (crit[x], systems.index(x)))
        ranked = sorted(systems, key=lambda x: crit[x])
        out.append(dict(heldout=s, chosen=best, train_crit=crit[best],
                        runner_up=ranked[1] if len(ranked) > 1 else "", runner_up_gap=crit[ranked[1]] - crit[best]
                        if len(ranked) > 1 else math.nan,
                        D1=tab.loc[best, (s, "D1")], R1=tab.loc[best, (s, "R1")]))
    return pd.DataFrame(out)


SUBST = {  # in-sample tuned curated row -> its LOSO composite (None = dropped: no composite, not competitive)
    "moss-fefuse__v6-F2-w3": "moss-fefuse__v6-loso-F2",
    "moss-asrens__cleanrover__rover3w1.5-L1": "moss-asrens__cleanrover__loso",
    "moss-asrens__cleanrover__rover4w2-L2": "moss-asrens__cleanrover__loso",
    "moss-diarg__nemotron3__beam2__M3-diar+c0.05": "moss-diarg__nemotron3__beam2__loso-M3",
    "moss-reattr2-beam2__split_A-raw-cos-m0.05": "moss-reattr2-beam2__loso-third",
    "moss-reattr2__split_A-raw-cos-m0.05": "moss-reattr2__loso-third",
    "moss-reattr2__split_A-raw-cos-m0.025": "moss-reattr2__loso-third",
    "moss-reattr2__split_A-raw-cos-m0": "moss-reattr2__loso-third",
    "moss-seg__rover4": "moss-seg__rover4-loso",
    "moss-pf__beam2__M3stream__A-m0__M1__none": "FACTORIAL-LOSO (pipeline_factorial/loso_fold_top5.csv rank 1)",
    "moss-diarg__nemotron3__beam2__M3-then-M1": "moss-diarg__nemotron3__beam2__loso-chain-M3-then-M1",
    "moss-reattr3__split_merge(A_silge0.2_t0.7)_A-m0": None,   # family LOSO 38.55 / 35.19, not competitive
    "moss-vens__sel__intra-inter-max": None,                   # in-sample candidate 34.28 / 34.08, not competitive
}


def honest_extend(tab, rec):
    """Add the two LOSO composites that are not curated rows: the R6-A factorial-LOSO (per fold, the cell chosen
    on the other two sessions; from pipeline_factorial/loso_fold_top5.csv) and the M3-then-M1 chain composite
    (scored with the project scorer, mtasr.ensemble.p2score.score fast=cpCER)."""
    from .p2score import score
    tab = tab.copy()
    f = pd.read_csv(P2 / "pipeline_factorial" / "loso_fold_top5.csv")
    f = f[f["rank"] == 1].set_index("held-out")
    nm = SUBST["moss-pf__beam2__M3stream__A-m0__M1__none"]
    for s in SESSIONS:
        tab.loc[nm, (s, "D1")] = 100 * f.loc[s, "held-out D1"] if f.loc[s, "held-out D1"] < 1 else f.loc[s, "held-out D1"]
        tab.loc[nm, (s, "R1")] = 100 * f.loc[s, "held-out R1"] if f.loc[s, "held-out R1"] < 1 else f.loc[s, "held-out R1"]
    ch = SUBST["moss-diarg__nemotron3__beam2__M3-then-M1"]
    for s in SESSIONS:
        for d in DEVICES:
            k = f"{s}_{d}"
            tab.loc[ch, (s, d)] = 100 * score(ch, k, read_jsonl(HYPS_ROOT / ch / f"{k}.jsonl"), fast=True)["cpCER"]
    for nm2 in (nm, ch):
        log(f"[s1] {nm2}: D1 {np.mean([tab.loc[nm2, (s, 'D1')] for s in SESSIONS]):.2f} "
            f"R1 {np.mean([tab.loc[nm2, (s, 'R1')] for s in SESSIONS]):.2f}")
    return tab


def section1(rec, status):
    tab = rec.pivot_table(index="system", columns=["session", "device"], values="cpCER")
    allsys = list(status.index)
    pools = {}
    pools["whole pool (excl. ORACLE + LOSO-composite rows)"] = [s for s in allsys if status[s] not in EXCL_STATUS]
    pools["whole pool, also excl. composite-built rows (*loso*)"] = [s for s in pools[
        "whole pool (excl. ORACLE + LOSO-composite rows)"] if "loso" not in s]
    pools["adoption chain (7 systems)"] = list(CHAIN)
    # LOSO-honest pool: in-sample-tuned rows replaced by their own LOSO composite (whose per-session values
    # come from parameters chosen without that session); rows without one are dropped if competitive-tuned.
    tab = honest_extend(tab, rec)
    hp = []
    for s in pools["whole pool (excl. ORACLE + LOSO-composite rows)"] + [x for x in allsys if status[x] == "LOSO composite"]:
        s2 = SUBST.get(s, s)
        if s2 is not None and s2 not in hp:
            hp.append(s2)
    pools["LOSO-honest pool (tuned rows -> their LOSO composites, + all composite rows)"] = hp
    rows, folds = [], []
    for name, systems in pools.items():
        f = loso_select(tab, systems)
        f.insert(0, "pool", name)
        folds.append(f)
        ins = {x: np.mean([tab.loc[x, (t, d)] for t in SESSIONS for d in DEVICES]) for x in systems}
        ins_best = min(systems, key=lambda x: (ins[x], systems.index(x)))
        rows.append(dict(pool=name, n_systems=len(systems), LOSO_D1=f.D1.mean(), LOSO_R1=f.R1.mean(),
                         chosen=" / ".join(f.chosen), insample_best=ins_best,
                         insample_best_D1=np.mean([tab.loc[ins_best, (t, "D1")] for t in SESSIONS]),
                         insample_best_R1=np.mean([tab.loc[ins_best, (t, "R1")] for t in SESSIONS])))
    summ = pd.DataFrame(rows)
    folds = pd.concat(folds, ignore_index=True)
    # spread of the top of the pool: how many systems within 0.5 pp (mean D1+R1, all 6 rec.) of the in-sample best
    wp = pools["whole pool (excl. ORACLE + LOSO-composite rows)"]
    m6 = pd.Series({x: tab.loc[x].mean() for x in wp}).sort_values()
    top = m6.head(10)
    return summ, folds, top, wp


# ================================================================ 2. paired block bootstrap ===
def _speaker_streams(items):
    """items: list of (start, end, spk, text) in file order -> {spk: (chars str, times array)}; the order
    reproduces mtasr.evaluate._per_speaker (stable sort on start only)."""
    d = defaultdict(lambda: ([], []))
    for st, en, spk, txt in sorted(items, key=lambda x: x[0]):
        ch = tokenize(txt)
        n = len(ch)
        d[spk][0].extend(ch)
        d[spk][1].extend(st + (np.arange(n) + 0.5) / max(n, 1) * (en - st))
    return {k: ("".join(v[0]), np.asarray(v[1], float)) for k, v in d.items()}


def error_times(key, system):
    """Per-character error events of `system` on recording `key` under the full-recording cpCER speaker
    assignment. Returns (ref_char_times, err_times, cp_err_meeteval)."""
    ref_h, hyp_h = load_reference(key), read_jsonl(HYPS_ROOT / system / f"{key}.jsonl")
    ref = [h.to_utterance() for h in ref_h]
    segs = [h.to_segment() for h in hyp_h]
    cp = EV.compute_cpcer(ref, segs)
    R = _speaker_streams([(u.start, u.end, u.speaker, u.text) for u in ref])
    H = _speaker_streams([(s.start, s.end, s.speaker, s.text or "") for s in segs])
    assign = cp["speaker_assignment"]
    err_t, matched = [], set()
    for r, (rs, rt) in R.items():
        h = assign.get(r)
        if h is None or h not in H:
            err_t.append(rt)  # missed speaker: all deletions
            continue
        matched.add(h)
        hs, ht = H[h]
        ops = Levenshtein.editops(rs, hs)
        t = [rt[o.src_pos] if o.tag in ("replace", "delete") else
             ht[o.dest_pos] for o in ops]
        err_t.append(np.asarray(t, float))
    for h, (hs, ht) in H.items():
        if h not in matched:
            err_t.append(ht)  # false-alarm speaker: all insertions
    ref_t = np.concatenate([v[1] for v in R.values()])
    err_t = np.concatenate(err_t) if err_t else np.zeros(0)
    return ref_t, err_t, cp["cpCER_errors"]


def block_counts(ref_t, err_t, win, T):
    nb = int(math.ceil(T / win))
    rc = np.bincount(np.minimum((ref_t // win).astype(int), nb - 1), minlength=nb)
    ec = np.bincount(np.minimum((err_t // win).astype(int), nb - 1), minlength=nb)
    return rc.astype(float), ec.astype(float)


def section2(systems, wins=(60, 30, 120), B=2000, seed=0):
    ev, checks = {}, []
    for s in systems:
        for sess in SESSIONS:
            for d in DEVICES:
                k = f"{sess}_{d}"
                rt, et, cperr = error_times(k, s)
                ev[(s, k)] = (rt, et)
                checks.append(dict(system=s, recording=k, err_localised=len(et), cp_err_meeteval=cperr,
                                   ref_chars=len(rt), cpCER=100 * len(et) / len(rt)))
    chk = pd.DataFrame(checks)
    bad = chk[chk.err_localised != chk.cp_err_meeteval]
    log(f"[s2] localised errors == meeteval cp errors on {len(chk) - len(bad)}/{len(chk)} (system, recording)")
    pairs = [(CHAIN[i], CHAIN[i + 1], STEP_NAMES[i]) for i in range(6)] + [(CHAIN[0], ADOPT, "all: MOSS greedy -> adopted")]
    rng = np.random.default_rng(seed)
    rows, sign = [], []
    for win in wins:
        for a, b, nm in pairs:
            for d in DEVICES:
                deltas = np.zeros(B)
                full = []
                for sess in SESSIONS:
                    k = f"{sess}_{d}"
                    T = max(ev[(a, k)][0].max(), ev[(b, k)][0].max(), ev[(a, k)][1].max(initial=0),
                            ev[(b, k)][1].max(initial=0)) + 1e-6
                    rc, ea = block_counts(*ev[(a, k)], win, T)
                    _, eb = block_counts(*ev[(b, k)], win, T)
                    nb = len(rc)
                    idx = rng.integers(0, nb, size=(B, nb))
                    cnt = np.zeros((B, nb))
                    np.add.at(cnt, (np.repeat(np.arange(B), nb), idx.ravel()), 1)
                    deltas += 100 * (cnt @ eb - cnt @ ea) / (cnt @ rc)
                    full.append(100 * (eb.sum() - ea.sum()) / rc.sum())
                    if win == wins[0]:
                        sign.append(dict(step=nm, old=a, new=b, recording=k, device=d,
                                         delta_pp=full[-1], n_windows=nb))
                deltas /= len(SESSIONS)
                lo, hi = np.percentile(deltas, [2.5, 97.5])
                rows.append(dict(window_s=win, step=nm, old=a, new=b, device=d, delta_macro_pp=np.mean(full),
                                 ci_lo=lo, ci_hi=hi, p_boot_ge0=float((deltas >= 0).mean()), B=B))
    return pd.DataFrame(rows), pd.DataFrame(sign), chk


def sign_table(sign):
    out = []
    for nm, g in sign.groupby("step", sort=False):
        k = int((g.delta_pp < -1e-9).sum())
        w = int((g.delta_pp > 1e-9).sum())
        n = k + w  # ties (recording unchanged) are excluded from the sign test
        out.append(dict(step=nm, improved=f"{k}/{len(g)}", worse=w, unchanged=len(g) - n,
                        D1=" ".join(f"{x:+.2f}" for x in g[g.device == "D1"].delta_pp),
                        R1=" ".join(f"{x:+.2f}" for x in g[g.device == "R1"].delta_pp),
                        p_one_sided=binomtest(k, n, 0.5, alternative="greater").pvalue if n else math.nan,
                        p_two_sided=binomtest(k, n, 0.5).pvalue if n else math.nan))
    return pd.DataFrame(out)


# ============================================================ 3. reference-free health =====
def _union_len(iv):
    tot, cs, ce = 0.0, None, None
    for a, b in sorted(iv):
        if cs is None or a > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    return tot + (ce - cs if cs is not None else 0.0)


def sanity(hyps):
    """Identical to scripts/phase2_final_report.py::sanity."""
    by = defaultdict(list)
    for h in hyps:
        by[h.speaker].append((h.start, h.end))
    n_ov, sec = 0, 0.0
    for v in by.values():
        v.sort()
        run = -1e9
        for a, b in v:
            if a < run - 1e-6:
                n_ov += 1
            run = max(run, b)
        sec += sum(max(0.0, b - a) for a, b in v) - _union_len(v)
    keys = [(h.speaker, round(h.start, 3), round(h.end, 3), h.text or "") for h in hyps]
    return dict(self_ovl_segs=n_ov, self_ovl_s=round(sec, 3), dup_rows=len(keys) - len(set(keys)),
                nonpos_dur=sum(1 for h in hyps if h.end <= h.start),
                empty_text=sum(1 for h in hyps if not tokenize(h.text or "")))


def text_change(old, new):
    """Characters changed by a text-only step: sum of per-segment Levenshtein distances between normalised
    texts (segments matched by (speaker, start, end)), / total normalised chars of the step's input."""
    ko = {(h.speaker, round(h.start, 3), round(h.end, 3)): "".join(tokenize(h.text or "")) for h in old}
    kn = {(h.speaker, round(h.start, 3), round(h.end, 3)): "".join(tokenize(h.text or "")) for h in new}
    same = len(old) == len(new) and set(ko) == set(kn)
    dist = sum(Levenshtein.distance(ko[k], kn.get(k, "")) for k in ko)
    tot = sum(len(v) for v in ko.values())
    nseg = sum(1 for k in ko if ko[k] != kn.get(k, ""))
    return dict(frac=dist / max(tot, 1), segs_changed_frac=nseg / max(len(ko), 1), aligned=same)


def health(key):
    H = {s: read_jsonl(HYPS_ROOT / s / f"{key}.jsonl") for s in CHAIN[1:]}
    adopted, moss = H[ADOPT], H["moss__beam2"]
    z = np.load(NEMO_FRAMES / f"{key}.npz")
    act = np.asarray(z["probs"]) >= NEMO_THR
    hop = float(z["hop"])
    share = act.sum(0) / max(act.sum(), 1)
    audio_s = act.shape[0] * hop
    chars = defaultdict(int)
    for h in moss:
        chars[h.speaker] += len(tokenize(h.text or ""))
    tot = sum(chars.values()) or 1
    m = {"nemotron_spk_M3": int((share >= MIN_SHARE).sum()), "nemotron_spk_any": int((act.sum(0) > 0).sum()),
         "moss_spk": len(chars), "moss_spk_nonvest": sum(1 for v in chars.values() if v / tot >= VEST),
         "adopted_spk": len({h.speaker for h in adopted})}
    m["spk_nemo_minus_moss"] = m["nemotron_spk_M3"] - m["moss_spk_nonvest"]
    for nm, (a, b) in {"step4": (CHAIN[3], CHAIN[4]), "step4ext": (CHAIN[4], CHAIN[5]),
                       "step5": (CHAIN[5], CHAIN[6])}.items():
        tc = text_change(H[a], H[b])
        m[f"chg_{nm}_pct_chars"] = 100 * tc["frac"]
        m[f"chg_{nm}_pct_segs"] = 100 * tc["segs_changed_frac"]
        if not tc["aligned"]:
            log(f"[s3] WARNING {key} {nm}: segments not 1:1")
    m["chg_text_steps_pct_chars"] = 100 * Levenshtein.distance(
        "".join("".join(tokenize(h.text or "")) for h in sorted(H[CHAIN[3]], key=lambda h: (h.start, h.speaker))),
        "".join("".join(tokenize(h.text or "")) for h in sorted(adopted, key=lambda h: (h.start, h.speaker)))) / max(
        sum(len(tokenize(h.text or "")) for h in H[CHAIN[3]]), 1)
    dur = np.array([h.end - h.start for h in adopted])
    nch = sum(len(tokenize(h.text or "")) for h in adopted)
    hyp_union = _union_len([(h.start, h.end) for h in adopted])
    nemo_speech = act.any(1).sum() * hop
    m.update(n_segments=len(adopted), seg_dur_total_s=float(dur.sum()), seg_dur_mean_s=float(dur.mean()),
             seg_dur_median_s=float(np.median(dur)), seg_dur_max_s=float(dur.max()),
             segs_per_min=len(adopted) / audio_s * 60, chars_total=nch, chars_per_speech_s=nch / max(hyp_union, 1e-9),
             hyp_speech_union_s=hyp_union, hyp_speech_over_nemo_speech=hyp_union / max(nemo_speech, 1e-9),
             audio_s=audio_s)
    s = sanity(adopted)
    m.update(self_ovl_s=s["self_ovl_s"], self_ovl_segs=s["self_ovl_segs"], dup_rows=s["dup_rows"],
             empty_text_segs=s["empty_text"], nonpos_dur_segs=s["nonpos_dur"],
             self_ovl_s_per_hour=s["self_ovl_s"] / audio_s * 3600)
    return m


def section3():
    per = {f"{s}_{d}": health(f"{s}_{d}") for s in SESSIONS for d in DEVICES}
    df = pd.DataFrame(per).T
    summ = {}
    for c in df.columns:
        v = df[c].astype(float)
        summ[c] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), std=float(v.std(ddof=0)),
                       D1_mean=float(v[[k for k in df.index if k.endswith("D1")]].mean()),
                       R1_mean=float(v[[k for k in df.index if k.endswith("R1")]].mean()))
    return df, summ


# ===================================================================================== main ===
def f2(x, n=2):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--win", type=int, default=60)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text("", "utf-8")
    log("[validation] start")
    rec, status = load_final()
    assert len(status) == 56, len(status)

    s1, folds, top, wp = section1(rec, status)
    log(s1.to_string())
    log(folds.to_string())

    wins = tuple(dict.fromkeys([a.win, 30, 120]))
    boot, sign, chk = section2(CHAIN, wins=wins, B=a.B)
    st = sign_table(sign)
    log(boot[boot.window_s == a.win].to_string())
    log(st.to_string())

    hdf, hsum = section3()
    log(hdf.T.to_string())

    # ------------------------------------------------------------------ files
    folds.to_csv(OUT / "loso_folds.csv", index=False)
    boot.to_csv(OUT / "bootstrap.csv", index=False)
    sign.to_csv(OUT / "sign_per_recording.csv", index=False)
    chk.to_csv(OUT / "error_localisation_check.csv", index=False)
    hdf.to_csv(OUT / "health_per_recording.csv")
    allrows = pd.concat([
        s1.assign(section="1_loso_summary"),
        folds.assign(section="1_loso_fold"),
        boot.assign(section="2_bootstrap_ci"),
        sign.assign(section="2_sign_per_recording"),
        st.assign(section="2_sign_summary"),
        hdf.reset_index(names="recording").assign(section="3_health_per_recording"),
    ], ignore_index=True)
    cols = ["section"] + [c for c in allrows.columns if c != "section"]
    allrows[cols].to_csv(OUT / "results.csv", index=False)
    base = dict(
        description="Reference-free health diagnostics of the adopted system on the 6 dev recordings "
                    "(EAR-1, 3 sessions x D1/R1). Compare a test-set run per recording against [min, max]; "
                    "values well outside the dev range flag a pipeline / domain problem before any scoring.",
        system=ADOPT, chain=CHAIN, generated_by="mtasr/ensemble/validation.py",
        definitions={
            "nemotron_spk_M3": f"Nemotron-3 channels with >= {MIN_SHARE:.0%} of the diarizer speech time (prob >= {NEMO_THR}); the count the M3 step uses",
            "nemotron_spk_any": "Nemotron-3 channels with any active frame",
            "moss_spk / moss_spk_nonvest": f"distinct speakers in hyps/moss__beam2 (all / with >= {VEST:.0%} of chars)",
            "spk_nemo_minus_moss": "nemotron_spk_M3 - moss_spk_nonvest (> 0 -> M3 splits, < 0 -> M3 merges)",
            "chg_<step>_pct_chars": "sum of per-segment Levenshtein distances between the step's input and output normalised text / input chars, %; step4 = round-6 clean ROVER, step4ext = round-7 dominated-overlap ROVER, step5 = round-12 cross-front-end fusion",
            "chg_<step>_pct_segs": "% of segments whose normalised text the step changes",
            "chg_text_steps_pct_chars": "char edit distance round-4 system -> adopted over the whole start-ordered text / round-4 chars, %",
            "self_ovl_s": "same-speaker double-covered seconds (sum dur - |union| per speaker), as in the final report",
            "dup_rows": "duplicate (speaker, start, end, text) rows", "empty_text_segs": "segments with no normalised characters",
            "hyp_speech_over_nemo_speech": "|union of adopted segments| / Nemotron speech time"},
        summary_over_6_recordings=hsum,
        per_recording={k: {c: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                           for c, v in r.items()} for k, r in hdf.iterrows()})
    (OUT / "health_baseline.json").write_text(json.dumps(base, indent=1, ensure_ascii=False), "utf-8")
    write_md(s1, folds, top, wp, status, boot, st, sign, chk, hdf, hsum, a)
    log("[validation] done ->", OUT)


def write_md(s1, folds, top, wp, status, boot, st, sign, chk, hdf, hsum, a):
    L = ["# Phase 2 validation — selection bias, step CIs, health baseline (dev, cached outputs)", "",
         "Generated by `mtasr/ensemble/validation.py` (CPU only; no system or scorer changed). Data: per-recording "
         "cpCER of the 56 curated systems in `results/phase2/final/results.csv` (scorer `mtasr.ensemble.score.score_hyps`, "
         "meeteval cpWER on normalised characters) and the hyps in `hyps/`. 3 sessions × 2 devices; D1 and R1 are "
         "never combined in a metric (LOSO selection uses the mean of D1+R1 cpCER on the training sessions — the "
         "project's shared-parameter protocol — but every reported number is per device).", "",
         "__SUMMARY__", "",
         "## 1. Whole-pool sequential LOSO (selection-bias estimate)", "",
         f"Pool = every curated row except ORACLE and LOSO-composite rows ({len(wp)} systems: adopted, previous bests, "
         "family members, variants, negative results and controls, Phase-1 baselines). For each held-out session the "
         "system with the lowest mean D1+R1 cpCER on the other two sessions is chosen and scored on the held-out "
         "session; the composite is the macro over the 3 folds. This replays the whole project's selection "
         "(any system it ever kept) under LOSO. Caveat: many pool members were themselves tuned on all 3 sessions "
         "(in-sample parameters), so even this LOSO is optimistic — it only removes the *final* selection step.", ""]
    hdr = ["pool", "# systems", "LOSO D1", "LOSO R1", "fold choices (held out 20260909-1 / 20260909-6 / 20260915-6)",
           "in-sample best of the pool (D1 / R1)"]
    rows = [[r.pool, r.n_systems, f2(r.LOSO_D1), f2(r.LOSO_R1), " / ".join(f"`{c}`" for c in r.chosen.split(" / ")),
             f"`{r.insample_best}` ({f2(r.insample_best_D1)} / {f2(r.insample_best_R1)})"] for r in s1.itertuples()]
    L += [md_table(pd.DataFrame(rows, columns=hdr)), ""]
    L += ["Reference points (macro cpCER D1 / R1):", ""]
    ref_rows = [[k, f2(v[0]), f2(v[1])] for k, v in REFPTS.items()] + [["MOSS greedy (Phase 1)", "38.72", "37.83"]]
    L += [md_table(pd.DataFrame(ref_rows, columns=["reference point", "D1", "R1"])), ""]
    L += ["Per fold:", ""]
    fr = [[f.pool, f.heldout, f"`{f.chosen}`", f2(f.train_crit), f"`{f.runner_up}` (+{f2(f.runner_up_gap, 3)})",
           f2(f.D1), f2(f.R1)] for f in folds.itertuples()]
    L += [md_table(pd.DataFrame(fr, columns=["pool", "held out", "chosen", "train mean (D1+R1, 4 rec.)",
                                             "runner-up (gap pp)", "held-out D1", "held-out R1"])), ""]
    L += ["Top of the pool (in-sample mean over all 6 recordings, D1+R1 pooled only for ranking):", "",
          md_table(pd.DataFrame([[f"`{k}`", status[k], f2(v)] for k, v in top.items()],
                                columns=["system", "status", "mean cpCER (6 rec.)"])), "", "__S1INTERP__", ""]
    w = a.win
    b = boot[boot.window_s == w]
    L += ["## 2. Paired block-bootstrap CIs for each adoption step", "",
          f"Errors are localised in time with each system's speaker mapping fixed to its full-recording cpCER "
          "assignment (meeteval `cp_word_error_rate` assignment; per mapped speaker pair a character Levenshtein "
          "alignment (rapidfuzz `editops`) of the start-ordered streams exactly as `mtasr.evaluate.compute_cpcer` "
          "builds them; substitutions/deletions take the reference character's time, insertions the hypothesis "
          "character's time, characters spread uniformly over their segment; unmapped reference / hypothesis "
          "speakers contribute all their characters as deletions / insertions). The localised error count equals "
          f"the meeteval cpCER error count on {int((chk.err_localised == chk.cp_err_meeteval).sum())}/{len(chk)} "
          f"(system, recording) pairs, so the full-sample Δ below are the exact cpCER differences.", "",
          f"**Resampled:** each recording is tiled into contiguous {w} s windows; B = {a.B} times the windows of each "
          "recording are drawn with replacement (as many as it has), the *same* draw for both systems; cpCER* = Σ "
          "errors / Σ reference chars over the drawn windows; Δ per device = mean over the 3 sessions (macro). "
          "95 % percentile CI. **Caveats:** windows within a recording are not independent (speaker mapping, "
          "conversation topic and acoustic conditions persist across windows), and the bootstrap holds the 3 sessions "
          "fixed — it measures within-recording (window-sampling) uncertainty only, not the between-session "
          "variation that matters for a new session; the mapping is fixed rather than re-optimised per resample. "
          "Treat the CIs as lower bounds on the true uncertainty. Sensitivity with 30 s and 120 s windows in "
          "`bootstrap.csv`.", ""]
    rows = []
    for nm in list(dict.fromkeys(b.step)):
        g = b[b.step == nm].set_index("device")
        s = st[st.step == nm].iloc[0]
        rows.append([nm, f"`{g.loc['D1', 'old']}` → `{g.loc['D1', 'new']}`"] +
                    [f"{f2(g.loc[d, 'delta_macro_pp'])} [{f2(g.loc[d, 'ci_lo'])}, {f2(g.loc[d, 'ci_hi'])}]" for d in DEVICES] +
                    [f"{s.improved} ({s.worse} worse, {s.unchanged} unchanged)", f2(s.p_one_sided, 3), s.D1, s.R1])
    L += [md_table(pd.DataFrame(rows, columns=["step", "old → new", f"Δ D1 pp [95 % CI, {w} s]", f"Δ R1 pp [95 % CI, {w} s]",
                                               "recordings improved", "sign test p (1-sided, ties dropped)",
                                               "per-rec Δ D1 (09-1, 09-6, 15-6)", "per-rec Δ R1"])), ""]
    sens = boot.pivot_table(index=["step", "device"], columns="window_s", values=["ci_lo", "ci_hi"], sort=False)
    srows = [[i[0], i[1]] + [f"[{f2(sens.loc[i, ('ci_lo', ww)])}, {f2(sens.loc[i, ('ci_hi', ww)])}]" for ww in sorted(boot.window_s.unique())]
             for i in sens.index]
    L += ["Window-length sensitivity (95 % CI of Δ, pp):", "",
          md_table(pd.DataFrame(srows, columns=["step", "device"] + [f"{ww} s" for ww in sorted(boot.window_s.unique())])),
          "", "Exact binomial sign test: with 6 recordings the smallest attainable one-sided p is 1/64 = 0.016 (6/6); "
          "5/6 gives 0.109, i.e. no step can reach p < 0.05 unless it improves every recording. The 6 recordings are "
          "3 sessions × 2 devices, so they are not 6 independent trials either (the two devices of a session share "
          "the conversation).", "", "__S2INTERP__", ""]
    L += ["## 3. Reference-free health diagnostics (dev baseline for a test-set run)", "",
          f"Adopted system `{ADOPT}` per recording; no reference used. Saved with definitions and per-recording values "
          "as `health_baseline.json`. On a test set, compute the same quantities and flag recordings outside the dev "
          "[min, max] (especially speaker-count disagreement, change fractions of the text steps, self-overlap / "
          "duplicates / empty segments).", ""]
    cols = ["nemotron_spk_M3", "nemotron_spk_any", "moss_spk", "moss_spk_nonvest", "adopted_spk", "spk_nemo_minus_moss",
            "chg_step4_pct_chars", "chg_step4_pct_segs", "chg_step4ext_pct_chars", "chg_step4ext_pct_segs",
            "chg_step5_pct_chars", "chg_step5_pct_segs", "chg_text_steps_pct_chars",
            "n_segments", "segs_per_min", "seg_dur_mean_s", "seg_dur_median_s", "seg_dur_max_s", "seg_dur_total_s",
            "hyp_speech_over_nemo_speech", "chars_per_speech_s", "self_ovl_s", "self_ovl_segs", "self_ovl_s_per_hour",
            "dup_rows", "empty_text_segs", "nonpos_dur_segs", "audio_s"]
    rows = [[c, f"{f2(hsum[c]['mean'])} [{f2(hsum[c]['min'])}, {f2(hsum[c]['max'])}]",
             f2(hsum[c]["D1_mean"]), f2(hsum[c]["R1_mean"])] +
            [f2(float(hdf.loc[k, c])) for k in hdf.index] for c in cols]
    L += [md_table(pd.DataFrame(rows, columns=["diagnostic", "mean [min, max] (6 rec.)", "D1 mean", "R1 mean"] + list(hdf.index))),
          "", "__S3INTERP__", ""]
    L += ["## Files", "",
          "- `results.csv` — all tables in long form (`section` column)",
          "- `loso_folds.csv`, `bootstrap.csv` (all windows), `sign_per_recording.csv`, `error_localisation_check.csv`, "
          "`health_per_recording.csv`, `health_baseline.json`",
          "- log: `logs/phase2/validation.log`; code: `mtasr/ensemble/validation.py`", ""]
    txt = "\n".join(L)
    for k, v in interpretation(s1, folds, st, boot[boot.window_s == w], hdf, hsum).items():
        txt = txt.replace(k, v)
    (OUT / "results.md").write_text(txt, "utf-8")


def interpretation(s1, folds, st, b, hdf, hsum):
    rec, _ = load_final()
    t = rec.pivot_table(index="system", columns=["session", "device"], values="cpCER")
    g = s1.set_index("pool")
    wp = g.loc["whole pool (excl. ORACLE + LOSO-composite rows)"]
    hp = g.loc[[i for i in g.index if i.startswith("LOSO-honest")][0]]
    ch = g.loc["adoption chain (7 systems)"]
    ins, fam, fac, orc = (REFPTS[k] for k in REFPTS)
    per = {d: [t.loc[ADOPT, (s, d)] for s in SESSIONS] for d in DEVICES}
    mo = {d: [t.loc[CHAIN[0], (s, d)] for s in SESSIONS] for d in DEVICES}
    rel = {d: [100 * (a - m) / m for a, m in zip(per[d], mo[d])] for d in DEVICES}
    sd = {d: float(np.std(per[d], ddof=1)) for d in DEVICES}
    s1i = (
        f"**Interpretation.** Replaying the whole selection under LOSO costs little: the whole-pool composite is "
        f"{f2(wp.LOSO_D1)} / {f2(wp.LOSO_R1)}, i.e. +{f2(wp.LOSO_D1 - ins[0])} / +{f2(wp.LOSO_R1 - ins[1])} pp over "
        f"the adopted system's in-sample {f2(ins[0])} / {f2(ins[1])} (the fold that holds out 20260915-6 picks the "
        f"8-voter `moss-fefuse__v8-F2-w3`, 0.03 pp ahead of the adopted system on that fold's training sessions and slightly worse on the held-out session). The 7-system adoption chain "
        f"picks the adopted system on every fold, so its sequential LOSO equals the in-sample number "
        f"({f2(ch.LOSO_D1)} / {f2(ch.LOSO_R1)}): each chain step improves the training sessions of every fold, "
        f"so the *order* of adoption is not where the optimism is. Replacing every in-sample-tuned row by its own "
        f"LOSO composite (the adopted family by `moss-fefuse__v6-loso-F2`, the round-6 ROVER family, round-2/4 "
        f"re-attribution grids, the R6-A factorial by its factorial-LOSO, M3→M1 by its chain composite) and "
        f"re-running the selection gives {f2(hp.LOSO_D1)} / {f2(hp.LOSO_R1)} (+{f2(hp.LOSO_D1 - ins[0])} / "
        f"+{f2(hp.LOSO_R1 - ins[1])} pp vs in-sample; vs the family-LOSO {f2(fam[0])} / {f2(fam[1])}: "
        f"{hp.LOSO_D1 - fam[0]:+.2f} / {hp.LOSO_R1 - fam[1]:+.2f} pp). Measured selection bias of the final pick + "
        f"within-family tuning is therefore ~0.05–0.2 pp, an order of magnitude below the R6-A factorial's "
        f"in-sample→LOSO gap on R1 (30.96 → 32.53) and well inside the per-recording ORACLE headroom "
        f"({f2(orc[0])} / {f2(orc[1])}). What these numbers cannot measure: the *design* choices of 12 rounds "
        f"(which steps to build, which segments to target, thresholds fixed by inspection) were all made on these "
        f"3 sessions, and the pool is curated (hundreds of discarded configs are not in it). The honest point "
        f"estimate for a new session is therefore **≈ {f2(hp.LOSO_D1, 1)} / {f2(hp.LOSO_R1, 1)} macro cpCER, "
        f"read as a lower bound**; more useful than the absolute number is the between-session spread of the "
        f"adopted system — per session D1 {', '.join(f2(x) for x in per['D1'])} (SD {f2(sd['D1'], 1)}), R1 "
        f"{', '.join(f2(x) for x in per['R1'])} (SD {f2(sd['R1'], 1)}) — so a single new session's cpCER is "
        f"dominated by session difficulty, not by the 0.1-pp selection effects. The transferable quantity is the "
        f"relative gain over MOSS greedy: D1 {', '.join(f'{x:+.1f} %' for x in rel['D1'])}; R1 "
        f"{', '.join(f'{x:+.1f} %' for x in rel['R1'])} per session (6/6 recordings improve).")
    stp = st.set_index("step")
    bb = b.set_index(["step", "device"])

    def ci(nm, d):
        r = bb.loc[(nm, d)]
        return f"{f2(r.delta_macro_pp)} [{f2(r.ci_lo)}, {f2(r.ci_hi)}]"
    n = STEP_NAMES
    s2i = (
        "**Which steps are supported by the 6 recordings.** "
        f"(i) **Steps 4-ext and 5 (text ROVER on dominated overlap; cross-front-end fusion)** improve 6/6 recordings "
        f"(sign p = 0.016, the minimum attainable) and the window bootstrap excludes 0 for step 5 on both devices "
        f"({ci(n[5], 'D1')} / {ci(n[5], 'R1')}) and for step 4-ext on D1 ({ci(n[4], 'D1')}); step 4-ext's R1 CI "
        f"includes 0 ({ci(n[4], 'R1')}; two R1 recordings move by only -0.02/-0.04). Step 5's smallest gain is "
        f"20260915-6_R1 (-0.02). These are many small, independent character decisions spread over each recording "
        f"and are the best-supported steps, but they are also small (≤ 0.5 pp). "
        f"(ii) **Step 4 (clean-segment ROVER)**: 5/6 (20260915-6_R1 +0.12), sign p = 0.11, bootstrap CI excludes 0 on "
        f"both devices but only just ({ci(n[3], 'D1')} / {ci(n[3], 'R1')}) — supported as a small gain, not "
        f"conclusively. (iii) **Steps 2 and 3 (speaker structure: vestigial split + centroid re-attribution; Nemotron "
        f"count-guided split/merge)** carry most of the gain ({ci(n[1], 'D1')} / {ci(n[1], 'R1')} and "
        f"{ci(n[2], 'D1')} / {ci(n[2], 'R1')}) but each rests on a handful of discrete speaker-structure decisions: "
        f"step 2 changes 4 recordings, and its gain is dominated by one (20260909-6_D1 -11.17, 20260909-6_R1 -5.27; "
        f"20260909-1_R1 +0.12); step 3 changes exactly 3 recordings (20260909-6_D1 -4.94 and 20260909-1_R1 -4.51: "
        f"a 3-speaker MOSS output split to the 4 Nemotron speakers; 20260915-6_R1 -6.04: 5 MOSS speakers merged to 4) "
        f"and leaves the other 3 bit-identical. Their window-bootstrap CIs exclude 0 only because the within-recording "
        f"effect of each such event is large; they say nothing about how often such events occur, which is what "
        f"matters on a new session. With 2–3 events per step, the sign test cannot support them (p = 0.31 / 0.13), "
        f"and they should be regarded as resting on two or three decisions each (all in the right direction on dev). "
        f"(iv) **Step 1 (beam-2)**: 4/6, CI includes 0 on both devices ({ci(n[0], 'D1')} / {ci(n[0], 'R1')}) — not "
        f"supported on its own; it was kept as the anchor of the later steps, not for its own gain. "
        f"(v) **MOSS greedy → adopted**: 6/6, {ci('all: MOSS greedy -> adopted', 'D1')} / "
        f"{ci('all: MOSS greedy -> adopted', 'R1')}; the overall gain is robust in sign on every recording, but "
        f"its size is driven by 20260909-6 (-17.5 / -7.7 pp) — the session where MOSS's speaker structure failed.")
    h = hsum

    def rg(c, n=2):
        return f"{f2(h[c]['mean'], n)} [{f2(h[c]['min'], n)}, {f2(h[c]['max'], n)}]"
    s3i = (
        "**Reading the baseline.** On dev, Nemotron-3 always finds 4 speakers (M3 rule and any-activity count agree) "
        "and the adopted system always outputs 4 (the reference has 5 on 20260915-6: neither MOSS beam-2 nor "
        "Nemotron recovers the fifth); MOSS beam-2 disagrees with Nemotron on 3/6 recordings (two 3-speaker outputs → "
        "M3 split, one 5-speaker output → M3 merge), which is exactly where step 3 acted. The three text steps "
        f"change {rg('chg_step4_pct_chars')} / {rg('chg_step4ext_pct_chars')} / {rg('chg_step5_pct_chars')} % of "
        f"the characters (step 4 / 4-ext / 5), {rg('chg_text_steps_pct_chars')} % together. Segments: "
        f"{rg('n_segments', 0)} per recording, {rg('segs_per_min', 1)} per minute, mean {rg('seg_dur_mean_s')} s; "
        f"the hard session 20260909-6 has ~2× the segment rate and almost all of the same-speaker self-overlap "
        f"(19 s / 63–64 segments vs ≤ 2.2 s elsewhere). No duplicate rows, ≤ 2 empty-text segments, no non-positive "
        "durations. Suggested test-set alarms (to check before trusting a score): adopted speakers ≠ Nemotron M3 "
        "count; |Nemotron − MOSS non-vestigial| ≥ 2; a text step changing > 1.5× its dev maximum of characters "
        "(> 5 % for step 4, > 3 % for 4-ext, > 7.5 % for step 5) or 0 %; self-overlap > 50 s/h; any duplicate rows; "
        "hyp speech / Nemotron speech outside 1.0–1.35. Dev has only 6 recordings, so the ranges are narrow and an "
        "excursion is a prompt to inspect, not proof of failure.")
    summ = (
        "## Summary\n\n"
        f"- **Selection bias is small for the final pick:** whole-pool sequential LOSO {f2(wp.LOSO_D1)} / {f2(wp.LOSO_R1)} "
        f"and LOSO-honest pool {f2(hp.LOSO_D1)} / {f2(hp.LOSO_R1)} vs adopted in-sample {f2(ins[0])} / {f2(ins[1])} and "
        f"family-LOSO {f2(fam[0])} / {f2(fam[1])} (R6-A factorial-LOSO {f2(fac[0])} / {f2(fac[1])}, ORACLE "
        f"{f2(orc[0])} / {f2(orc[1])}). Chain-only LOSO = in-sample (the adopted system wins every fold). "
        f"Expected cpCER on a new session ≈ {f2(hp.LOSO_D1, 1)} / {f2(hp.LOSO_R1, 1)} as a lower bound (design "
        "choices were made on these sessions), with between-session SD of ~14 / ~19 pp.\n"
        "- **Statistically supported steps:** text steps 4-ext and 5 (6/6 recordings, sign p = 0.016; bootstrap CI "
        "excludes 0 except 4-ext on R1); step 4 weakly (5/6). **Steps 2 and 3 carry most of the gain but rest on 2–3 "
        "discrete speaker-structure events each** (4/6 and 3/6 recordings changed at all; the gain is concentrated in 1–3 of them). Step 1 (beam-2) is not supported "
        "on its own.\n"
        "- **Health baseline** for a test-set run in `health_baseline.json` (speaker counts, text-step change "
        "fractions, segment statistics, self-overlap, duplicates, empty segments; per recording + mean/min/max).")
    return {"__SUMMARY__": summ, "__S1INTERP__": s1i, "__S2INTERP__": s2i, "__S3INTERP__": s3i}


if __name__ == "__main__":
    main()
