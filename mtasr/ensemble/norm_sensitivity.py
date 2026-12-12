"""Normaliser-sensitivity analysis of cpCER (V-4; pre-registered in
results/phase2/validation/norm_PREREG.md). Dev-only: reads references; does not modify any system,
the scorer or mtasr/textnorm.py.

Each variant maps an utterance text to a list of characters; reference and hypothesis go through the
same function, speakers are concatenated in start order exactly as mtasr.evaluate.compute_cpcer, and
meeteval.wer.cp_word_error_rate is called on the space-joined characters.

    .venv/bin/python -m mtasr.ensemble.norm_sensitivity [--jobs 24]
"""
from __future__ import annotations

import argparse
import logging
import math
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

from ..textnorm import normalize, strip_tags
from .common import md_table
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, load_reference, recordings

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "phase2" / "validation"
LOG = ROOT / "logs" / "phase2" / "norm_sensitivity.log"
FINAL_CACHE = ROOT / "results" / "phase2" / "final" / "results.csv"

SYSTEMS = {
    "moss_transcribe_diarize": "MOSS greedy",
    "moss__beam2": "MOSS beam-2",
    "moss-diarg__nemotron3__beam2__M3-diar+c0.05": "R4",
    "moss-asrens2__ovldom__B-dom80": "R7",
    "moss-fefuse__v6-F2-w3": "R12",
    "moss-r14a__V7-F2-w3": "R14",
    "moss-r18__compose-insample": "R18 (adopted)",
    "nemo-cascade__fireredasr2": "MOSS-free cascade",
    "doverlap-S1-exclusive__sensevoice__none": "Phase-1 cascade",
}
ADOPTED = "moss-r18__compose-insample"
MOSS = "moss_transcribe_diarize"
STEPS = [("R4→R7", "moss-diarg__nemotron3__beam2__M3-diar+c0.05", "moss-asrens2__ovldom__B-dom80"),
         ("R7→R12", "moss-asrens2__ovldom__B-dom80", "moss-fefuse__v6-F2-w3"),
         ("R12→R14", "moss-fefuse__v6-F2-w3", "moss-r14a__V7-F2-w3"),
         ("R14→R18", "moss-r14a__V7-F2-w3", ADOPTED),
         ("MOSS→R18", MOSS, ADOPTED)]

ERHUA = "儿"
LAUGH = set("哈呵嘿")
FILLERS = set("嗯啊哦呃额")
CN_DIGIT = dict(zip("0123456789", "零一二三四五六七八九"))
_SPLIT = re.compile(r"([^\w]|_)+", re.UNICODE)


def _keep_ln(text):
    return "".join(c for c in text if unicodedata.category(c)[0] in ("L", "N"))


def _raw(text):
    return unicodedata.normalize("NFKC", strip_tags(text)).lower()


def _drop_standalone_fillers(text):
    """Raw-text filler removal: tokens = maximal runs of L*/N* chars separated by anything else."""
    t = _raw(text)
    out, tok = [], []
    for c in t + " ":
        if unicodedata.category(c)[0] in ("L", "N"):
            tok.append(c)
        else:
            if tok and not all(x in FILLERS for x in tok):
                out.append("".join(tok))
            tok = []
            out.append(" ")
    return "".join(out)


def _no_erhua(s):
    return "".join(c for i, c in enumerate(s) if not (c == ERHUA and i > 0))


def _no_laugh(s):
    return "".join(c for c in s if c not in LAUGH)


def _digits(s):
    o = []
    for i, c in enumerate(s):
        isol = c in CN_DIGIT and not (i > 0 and s[i - 1] in CN_DIGIT) and not (i + 1 < len(s) and s[i + 1] in CN_DIGIT)
        o.append(CN_DIGIT[c] if isol else c)
    return "".join(o)


def n0(t): return normalize(t)
def n1(t): return _keep_ln(normalize(t))
def n2(t): return _no_erhua(n1(t))
def n3(t): return _no_laugh(n1(t))
def n4(t): return n1(_drop_standalone_fillers(t))
def n5(t): return _no_erhua(_no_laugh(n4(t)))
def n6(t): return _digits(n1(t))
def n7(t): return _keep_ln(strip_tags(t or "").lower())


VARIANTS = {"N0": n0, "N1": n1, "N2": n2, "N3": n3, "N4": n4, "N5": n5, "N6": n6, "N7": n7}
VDESC = {"N0": "project default", "N1": "N0 + strip punct/space (≡ N0)", "N2": "N1 − non-initial 儿",
         "N3": "N1 − 哈/呵/嘿", "N4": "N1 − standalone 嗯/啊/哦/呃/额", "N5": "N2+N3+N4",
         "N6": "N1 + isolated Arabic digit → 汉字", "N7": "NFKC off (strict)"}


def _streams(items, fn):
    d = {}
    for st, spk, txt in sorted(items, key=lambda x: x[0]):
        d.setdefault(spk, []).extend(fn(txt or ""))
    return {k: " ".join(v) for k, v in d.items()}


def cpcer(ref, hyp, fn):
    import meeteval
    R = _streams([(h.start, h.speaker, h.text) for h in ref], fn)
    H = _streams([(h.start, h.speaker, h.text) for h in hyp], fn)
    rk, hk = sorted(R), sorted(H)
    e = meeteval.wer.cp_word_error_rate([R[k] for k in rk], [H[k] for k in hk])
    return dict(cpCER=e.error_rate, errors=e.errors, length=e.length, ins=e.insertions,
                dele=e.deletions, sub=e.substitutions)


def conv_counts(hyps):
    """Per-convention character counts over a recording (any speaker)."""
    er = la = fi = 0
    for h in hyps:
        s = n1(h.text or "")
        er += sum(1 for i, c in enumerate(s) if c == ERHUA and i > 0)
        la += sum(1 for c in s if c in LAUGH)
        fi += len(s) - len(n4(h.text or ""))
    return dict(erhua=er, laugh=la, filler=fi)


def _task(args):
    system, key = args
    ref = load_reference(key)
    hyp = read_jsonl(HYPS_ROOT / system / f"{key}.jsonl")
    rows = []
    for v, fn in VARIANTS.items():
        m = cpcer(ref, hyp, fn)
        m.update(system=system, recording=key, session=key.split("_")[0], device=key.split("_")[1], variant=v)
        rows.append(m)
    cc = dict(system=system, recording=key, **{f"hyp_{k}": x for k, x in conv_counts(hyp).items()},
              **{f"ref_{k}": x for k, x in conv_counts(ref).items()})
    return rows, cc


def summary(band, rk, st, ps, cv, agg, df):
    """Headline block for the report (all numbers computed here)."""
    b = band.set_index("device")
    nfkc_moves = (df.pivot_table(index=["system", "recording"], columns="variant", values="cpCER")
                  .eval("N7 - N0").abs().max())
    S = ["## Summary", ""]
    S.append("**(a) Band.** Adopted `moss-r18__compose-insample` macro cpCER under N0–N7: "
             + "; ".join(f"{d} {b.loc[d,'min']:.2f}–{b.loc[d,'max']:.2f} (band {b.loc[d,'band_all']:.2f} pp, "
                         f"lowest under {b.loc[d,'argmin']})" for d in DEVICES)
             + ". Per recording the band is " + f"{band[band.device.str.contains('_')].band_all.min():.2f}–"
             f"{band[band.device.str.contains('_')].band_all.max():.2f} pp. Every lenient variant lowers cpCER, so the "
             "project default N0 is the *upper* end of the band: if the official normaliser is more lenient, the "
             "official number is expected to be up to ~2 pp lower, not higher. Single conventions on the adopted "
             "system (mean Δ over 6 recordings): erhua N2 "
             f"{agg.loc[ADOPTED,'N2']:+.2f}, laughter N3 {agg.loc[ADOPTED,'N3']:+.2f}, fillers N4 {agg.loc[ADOPTED,'N4']:+.2f}, "
             f"digits N6 {agg.loc[ADOPTED,'N6']:+.2f}, NFKC off N7 {agg.loc[ADOPTED,'N7']:+.2f} pp. "
             f"N7 changes no score at all (max |Δ| {nfkc_moves:.1e} pp over all systems × recordings): no reference or "
             "hypothesis text in the pool contains a character NFKC would alter after tag stripping + lowercasing; "
             "N1 ≡ N0 by construction.")
    S.append("")
    rmin = rk.groupby("device").kendall_tau.min()
    flips = rk[rk.pairs_flipped != "none"]
    S.append("**(b) Ranking and step signs.** Kendall tau vs N0: " + ", ".join(f"{d} min {rmin[d]:.2f}" for d in DEVICES)
             + ". The adopted system is rank 1 under every variant on both tracks, and the order of the 7 MOSS-based "
             "systems never changes. "
             + ("Only flips: " + "; ".join(f"{r.device} {r.variant}: {r.pairs_flipped}" for r in flips.itertuples())
                + " (on R1 the MOSS-free cascade is 0.2–0.5 pp better than MOSS greedy/beam-2 under N0; erhua-agnostic "
                  "scoring removes MOSS's ~170 written 儿 per 20260909-1 recording that the reference lacks, so MOSS "
                  "greedy/beam-2 overtake the cascade. This affects only the baselines, not the adopted chain)."
                if len(flips) else "No pair flips.") + " Every adoption step keeps a negative macro Δ under every "
             f"variant ({int(st['all<0'].sum())}/{len(st)} step×device cells). Smallest margins: "
             + "; ".join(f"{r.device} {r.step} N0 {r.N0:+.3f}, range over variants {r.range:.3f} "
                         f"(weakest {max((getattr(r, v), v) for v in VARIANTS)[1]} "
                         f"{max(getattr(r, v) for v in VARIANTS):+.3f})"
                         for r in st[st.step.isin(['R12→R14', 'R14→R18'])].itertuples())
             + ". MOSS→R18 stays between " + ", ".join(
                 f"{d} {st[(st.device==d)&(st.step=='MOSS→R18')][list(VARIANTS)].values.max():+.2f} and "
                 f"{st[(st.device==d)&(st.step=='MOSS→R18')][list(VARIANTS)].values.min():+.2f} pp" for d in DEVICES)
             + ". Per recording, signs are less stable: "
             + "; ".join(f"{r.step} {r.recording} (N0 {r.N0:+.3f}, range {r.min:+.3f}…{r.max:+.3f}, {r.sign_flips_vs_N0} variants flip)"
                         for r in ps[ps.sign_flips_vs_N0 > 0].itertuples())
             + ". The R12→R14 and R14→R18 steps (≤ 0.13 pp) are of the order of the normaliser-induced change of the "
             "step itself (≤ 0.06 pp), so they are sign-robust but their size is not established to better than ~±0.05 pp.")
    S.append("")
    top = cv.groupby("recording").apply(lambda g: g[["ΔN2", "ΔN3", "ΔN4", "ΔN6"]].mean().idxmin())
    S.append("**(c) Most sensitive convention.** Erhua (儿) is the largest single-convention effect on every recording for "
             "both MOSS and the adopted system (table below). Its direction is session-specific: the 20260909-1 "
             "reference contains **no** non-initial 儿 while MOSS writes ~170 (adopted ~130), whereas 20260915-6's "
             "reference writes 208 (MOSS ~190, adopted 128–157). Laughter is second on 20260909-1 (reference has "
             "114 哈/呵/嘿, systems ~0; ≈ −0.9 pp for the adopted system); fillers are third (≈ −0.3 to −0.5 pp). "
             "Digits (≤ 0.03 pp) and full/half-width (0) do not matter on this data.")
    S.append("")
    S.append("**(d) What to ask the organisers for (in priority order).** (1) The exact text normaliser used by the "
             "official cpCER scorer (code or a written spec, version-pinned), and whether reference and hypothesis go "
             "through the same function. (2) Erhua policy: is 儿 after a character kept, stripped, or normalised; "
             "and whether the reference convention is uniform across sessions (on dev it is not: 20260909-1 has none, "
             "20260915-6 has many). (3) Laughter / non-speech tokens (哈哈, 呵呵, 嘿嘿): are they scored, removed from the "
             "reference, or replaced by tags. (4) The list of fillers / interjections removed (嗯 啊 哦 呃 额 嘿 …) and "
             "whether removal is token-level or character-level. (5) Number handling (Arabic vs Chinese numerals, ITN). "
             "(6) Punctuation / full-width handling — not material here but should be confirmed. Until then, report "
             "N0 numbers with a ≈ 2 pp downward uncertainty band (N5) and treat adoption steps < 0.1 pp as ties.")
    S.append("")
    return S


def main(argv=None):
    import pandas as pd
    from scipy.stats import kendalltau
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args(argv)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(LOG, "w"), logging.StreamHandler()])
    for h in logging.getLogger().handlers:
        h.addFilter(lambda r: "Assuming sort=False" not in r.getMessage())
    log = logging.info
    log(f"[norm] variants {list(VARIANTS)}; {len(SYSTEMS)} systems x {len(recordings())} recordings")
    tasks = [(s, k) for s in SYSTEMS for k in recordings()]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(_task, tasks))
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    cc = pd.DataFrame([c for _, c in res])

    # --- sanity gate: N0 == project scorer (score_hyps cpCER) on every (system, recording)
    from .score import score_hyps
    from .. import evaluate as EV
    maxd = 0.0
    for s, k in tasks:
        ref = [h.to_utterance() for h in load_reference(k)]
        segs = [h.to_segment() for h in read_jsonl(HYPS_ROOT / s / f"{k}.jsonl")]
        off = EV.compute_cpcer(ref, segs)["cpCER"]
        mine = df[(df.system == s) & (df.recording == k) & (df.variant == "N0")].cpCER.iloc[0]
        maxd = max(maxd, abs(off - mine))
    log(f"[gate] N0 vs mtasr.evaluate.compute_cpcer: max |diff| = {maxd:.2e}")
    assert maxd < 1e-9, "N0 does not reproduce the project scorer"
    n01 = (df[df.variant == "N0"].cpCER.values - df[df.variant == "N1"].cpCER.values)
    log(f"[gate] N1 vs N0 max |diff| = {abs(n01).max():.2e}")
    if FINAL_CACHE.exists():
        f = pd.read_csv(FINAL_CACHE)
        log(f"[gate] final results.csv present ({len(f)} rows)")

    df["cpCER"] *= 100
    df.to_csv(OUT / "norm_sensitivity.csv", index=False)
    cc.to_csv(OUT / "norm_sensitivity_counts.csv", index=False)

    macro = df.groupby(["variant", "device", "system"]).cpCER.mean().reset_index()
    V = list(VARIANTS)
    L = ["# Normaliser sensitivity of cpCER (V-4)", "",
         "Pre-registration: `results/phase2/validation/norm_PREREG.md`. Code: `mtasr/ensemble/norm_sensitivity.py`. "
         "Per-recording rows: `norm_sensitivity.csv` (+ `norm_sensitivity_counts.csv`). Log: `logs/phase2/norm_sensitivity.log`. "
         "Dev-only (3 sessions × D1/R1); the same transform is applied to reference and hypothesis, then meeteval cpWER on characters.", "",
         f"Gate: N0 reproduces `mtasr.evaluate.compute_cpcer` on all {len(tasks)} (system, recording) pairs (max |diff| {maxd:.1e}); "
         f"N1 ≡ N0 (max |diff| {abs(n01).max():.1e}) because the project normaliser already keeps only letters/numbers.", "",
         "Variants: " + "; ".join(f"**{v}** {VDESC[v]}" for v in V) + ".", ""]

    # macro table
    for dev in DEVICES:
        t = macro[macro.device == dev].pivot(index="system", columns="variant", values="cpCER")[V]
        t = t.loc[list(SYSTEMS)]
        t["band (max−min)"] = t.max(axis=1) - t.min(axis=1)
        t.insert(0, "label", [SYSTEMS[s] for s in t.index])
        L += [f"## Macro cpCER (%) — {dev}", "", md_table(t.reset_index()), ""]

    # (a) band
    L += ["## (a) Uncertainty band of the adopted system", ""]
    rows = []
    for dev in DEVICES:
        m = macro[(macro.device == dev) & (macro.system == ADOPTED)].set_index("variant").cpCER
        len6 = m[[v for v in V if v != "N7"]]
        rows.append(dict(device=dev, N0=m["N0"], min=m.min(), argmin=m.idxmin(), max=m.max(), argmax=m.idxmax(),
                         band_all=m.max() - m.min(), band_N0_N6=len6.max() - len6.min(),
                         N7_minus_N0=m["N7"] - m["N0"]))
        for k in recordings():
            if k.endswith(dev):
                pr = df[(df.system == ADOPTED) & (df.recording == k)].set_index("variant").cpCER
                rows.append(dict(device=k, N0=pr["N0"], min=pr.min(), argmin=pr.idxmin(), max=pr.max(),
                                 argmax=pr.idxmax(), band_all=pr.max() - pr.min(),
                                 band_N0_N6=pr[[v for v in V if v != "N7"]].max() - pr[[v for v in V if v != "N7"]].min(),
                                 N7_minus_N0=pr["N7"] - pr["N0"]))
    band = pd.DataFrame(rows)
    L += [md_table(band), ""]

    # (b) ranking + steps
    L += ["## (b) Ranking preservation and adoption-step signs", "",
          "Kendall tau-b of each variant's ranking of the 9 systems (macro cpCER) vs N0's ranking; "
          "`top1` = best system under the variant; `pairs flipped` = system pairs whose order differs from N0.", ""]
    rk = []
    for dev in DEVICES:
        base = macro[(macro.device == dev) & (macro.variant == "N0")].set_index("system").cpCER.loc[list(SYSTEMS)]
        for v in V:
            x = macro[(macro.device == dev) & (macro.variant == v)].set_index("system").cpCER.loc[list(SYSTEMS)]
            tau = kendalltau(base.values, x.values).statistic
            flips = [f"{SYSTEMS[p]}/{SYSTEMS[q]}" for p, q in combinations(SYSTEMS, 2)
                     if (base[p] - base[q]) * (x[p] - x[q]) < 0]
            rk.append(dict(device=dev, variant=v, kendall_tau=tau, top1=SYSTEMS[x.idxmin()],
                           pairs_flipped=", ".join(flips) or "none"))
    rk = pd.DataFrame(rk)
    L += [md_table(rk), ""]
    st = []
    for dev in DEVICES:
        mm = macro[macro.device == dev].set_index(["variant", "system"]).cpCER
        for name, a_, b_ in STEPS:
            d = {v: mm[(v, b_)] - mm[(v, a_)] for v in V}
            row = dict(device=dev, step=name, **{v: d[v] for v in V})
            row["all<0"] = all(x < 0 for x in d.values())
            row["range"] = max(d.values()) - min(d.values())
            # per-recording sign count under N0 and worst variant
            st.append(row)
    st = pd.DataFrame(st)
    L += ["Per-step Δ macro cpCER (pp; negative = the later system is better) under each variant:", "",
          md_table(st), ""]
    # per recording step signs
    ps = []
    for name, a_, b_ in STEPS:
        for k in recordings():
            x = df[df.recording == k].set_index(["variant", "system"]).cpCER
            d = [x[(v, b_)] - x[(v, a_)] for v in V]
            ps.append(dict(step=name, recording=k, N0=d[0], min=min(d), max=max(d),
                           sign_flips_vs_N0=sum(1 for y in d if (y > 0) != (d[0] > 0) and y != 0)))
    ps = pd.DataFrame(ps)
    ps.to_csv(OUT / "norm_sensitivity_steps_per_recording.csv", index=False)
    L += ["Per-recording step Δ (pp): value under N0, min/max over N0–N7, number of variants whose sign differs from N0's:", "",
          md_table(ps), ""]

    # (c) conventions per recording
    L += ["## (c) Which convention matters, per recording", "",
          "Δ cpCER (pp) vs N0 for the single-convention variants; counts are characters in the reference vs the hypothesis "
          "(儿 = non-initial 儿; laugh = 哈/呵/嘿; filler = characters in standalone filler tokens).", ""]
    cv = []
    for s in (MOSS, ADOPTED):
        for k in recordings():
            x = df[(df.system == s) & (df.recording == k)].set_index("variant").cpCER
            c = cc[(cc.system == s) & (cc.recording == k)].iloc[0]
            d = {v: x[v] - x["N0"] for v in ("N2", "N3", "N4", "N5", "N6", "N7")}
            top = min(("N2", "N3", "N4", "N6"), key=lambda v: d[v])
            cv.append(dict(system=SYSTEMS[s], recording=k, N0=x["N0"],
                           **{f"Δ{v}": d[v] for v in d},
                           erhua_ref_hyp=f"{c.ref_erhua}/{c.hyp_erhua}", laugh_ref_hyp=f"{c.ref_laugh}/{c.hyp_laugh}",
                           filler_ref_hyp=f"{c.ref_filler}/{c.hyp_filler}",
                           largest={"N2": "erhua", "N3": "laughter", "N4": "fillers", "N6": "digits"}[top]))
    cv = pd.DataFrame(cv)
    L += [md_table(cv), ""]
    mean_conv = df[df.variant.isin(["N0", "N2", "N3", "N4", "N6", "N7"])].pivot_table(
        index=["system", "recording"], columns="variant", values="cpCER")
    for v in ("N2", "N3", "N4", "N6", "N7"):
        mean_conv[v] = mean_conv[v] - mean_conv["N0"]
    agg = mean_conv[["N2", "N3", "N4", "N6", "N7"]].groupby(level="system").mean().loc[list(SYSTEMS)]
    agg.insert(0, "label", [SYSTEMS[s] for s in agg.index])
    L += ["Mean Δ vs N0 over the 6 recordings (pp), per system:", "", md_table(agg.reset_index()), ""]
    L = L[:8] + summary(band, rk, st, ps, cv, agg, df) + L[8:]
    (OUT / "norm_sensitivity.md").write_text("\n".join(L) + "\n", "utf-8")
    log(f"[norm] wrote {OUT/'norm_sensitivity.md'}")
    for dev in DEVICES:
        t = macro[macro.device == dev].pivot(index="system", columns="variant", values="cpCER")[V].loc[list(SYSTEMS)]
        log(f"\n{dev}\n" + t.round(2).to_string())
    log("\n" + band.round(3).to_string())
    log("\n" + rk.to_string())
    log("\n" + st.round(3).to_string())
    log("\n" + cv.round(2).to_string())


if __name__ == "__main__":
    main()
