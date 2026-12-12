"""Writes results/phase2/moss_variant_ens/poolsize/results.md and results/phase2/reattr2/beam2.md from the CSVs of
mtasr.ensemble.poolsize and mtasr.ensemble.reattr2_anchor (no recomputation except reading cached scores)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtasr.ensemble.common import md_table  # noqa: E402

R = Path("results/phase2")
PS = R / "moss_variant_ens" / "poolsize"
B2 = R / "reattr2" / "beam2"
KEYS = ["20260909-1_D1", "20260909-6_D1", "20260915-6_D1", "20260909-1_R1", "20260909-6_R1", "20260915-6_R1"]
POOL_ORDER = ["p4", "seeds5", "seeds7", "tta6", "all12", "all13"]
CHAINS = [["p4", "seeds5", "seeds7", "all12", "all13"], ["tta6", "all12", "all13"]]
SELECTORS = ["sel-sil", "sel-ii", "sel-silA", "sel-nspkmax", "sel-nspkmode", "sel-mbr", "sel-sil-gate-loso", "loso-selectors"]
PREREG = ('"a selector is a mechanism if its regret vs ORACLE does not grow with pool size and stays <= 0.5 pp per '
          'recording; it is a lottery if regret grows with pool size as in F16"')
TOL = 0.05


def f2(x):
    return f"{x:.2f}"


def task1():
    sc = pd.read_csv(B2 / "scored.csv")
    rows = []
    label = {"moss_transcribe_diarize": "MOSS greedy (standalone)", "moss__beam2": "MOSS beam2 (standalone)",
             "moss-reattr2__split_A-raw-cos-m0.05": "greedy + adopted pipeline (current best), in-sample",
             "moss-reattr2-beam2__split_A-raw-cos-m0.05": "**beam2 + adopted pipeline, in-sample**",
             "moss-reattr2__loso-third": "greedy + reattr2 grid, LOSO `third` (current best LOSO)",
             "moss-reattr2-beam2__loso-third": "**beam2 + reattr2 grid, LOSO `third`**",
             "moss-reattr2-beam2__loso-third+base": "beam2, LOSO `third+base`",
             "moss-reattr2-beam2__loso-all": "beam2, LOSO `all` (whole grid)",
             "moss-reattr2__loso-posthoc-A-only": "greedy, LOSO `posthoc-A-only` (post hoc family)",
             "moss-reattr2-beam2__loso-posthoc-A-only": "beam2, LOSO `posthoc-A-only` (post hoc family)"}
    for s, lab in label.items():
        g = sc[sc.system == s].set_index("recording")
        r = {"system": lab, "hyps": f"`{s}`"}
        for k in KEYS:
            r[k] = g.loc[k, "cpCER"] * 100
        for d in ("D1", "R1"):
            r[f"MEAN {d}"] = np.mean([r[k] for k in KEYS if k.endswith(d)])
            r[f"DER {d}"] = g[g.device == d].DER.mean() * 100
        rows.append(r)
    t = pd.DataFrame(rows)
    lg = pd.read_csv(R / "reattr2" / "anchor_greedy_repro" / "loso_cv.csv")
    lb = pd.read_csv(B2 / "loso_cv.csv")
    lo = lg[["family", "n_configs", "LOSO_D1", "LOSO_R1"]].merge(
        lb[["family", "LOSO_D1", "LOSO_R1", "selected"]], on="family", suffixes=("_greedy", "_beam2"))
    lo["dD1"] = lo.LOSO_D1_beam2 - lo.LOSO_D1_greedy
    lo["dR1"] = lo.LOSO_R1_beam2 - lo.LOSO_R1_greedy
    g = pd.read_csv(B2 / "grid.csv")
    gg = pd.read_csv(R / "reattr2" / "anchor_greedy_repro" / "grid.csv")
    m = g[["config", "D1_mean", "R1_mean"]].merge(gg[["config", "D1_mean", "R1_mean"]], on="config", suffixes=("_b2", "_g"))
    nb_d1 = int((m.D1_mean_b2 < m.D1_mean_g).sum()); nb_r1 = int((m.R1_mean_b2 < m.R1_mean_g).sum())
    L = ["# Task 1 (ledger R3-B follow-up): adopted re-attribution on the beam-search anchor `moss__beam2`", "",
         "Anchor `moss__beam2` = MOSS-Transcribe-Diarize with `--num-beams 2` (hyps `hyps/moss__beam2`). Pipeline = the adopted "
         "`split_A-raw-cos-m0.05` (vestigial split on ERes2NetV2, centroid step m0.05 on ERes2Net-aug, non-overlapped segments), "
         "run through `reattr2`'s own grid/pipeline/LOSO code. Its anchor is hard-coded, so the wrapper "
         "`mtasr/ensemble/reattr2_anchor.py` re-points it to `moss__beam2` and the per-anchor embedding cache "
         "`results/phase2/reattr2/emb_anchor/moss__beam2/`. "
         "**Wrapper check on the greedy anchor**: all 25 LOSO families (figures and selected configs) and the adopted config "
         "(34.19 / 36.46) are reproduced exactly (`results/phase2/reattr2/anchor_greedy_repro/`).",
         "New embeddings (GPU, cap 2.5 GB, peak reserved 2.49 GB; the MOSS batch and other jobs were left untouched): "
         "ERes2NetV2, ERes2Net-aug, CAM++, WeSpeaker, ECAPA and turn re-embeddings of the beam2 segments. "
         "The turn re-embeddings needed batch 4 instead of 32 to fit under the cap, which only affects the `turn*` families. "
         "Logs: `logs/phase2/reattr2_beam2_embed.log`, `logs/phase2/reattr2_beam2_run.log`.",
         "LOSO = leave one session out (both devices of the held-out session), one parameter set shared by D1 and R1, chosen on "
         "the other two sessions by mean D1+R1 cpCER. Choosing beam2 as the anchor is one a-priori choice (R3-B), not a "
         "selection, but it is compared on the same six recordings.", "",
         "## cpCER per recording (%), D1 / R1 macro means", "",
         md_table(t.drop(columns=["hyps"]), 2), "",
         "Hyps dirs: " + ", ".join(t.hyps), "",
         "## LOSO per reattr2 family: greedy anchor vs beam2 anchor", "",
         md_table(lo, 2), "",
         f"Grid-wide: the beam2 anchor beats the greedy anchor on {nb_d1}/{len(m)} configs on D1 and {nb_r1}/{len(m)} on R1 "
         "(in-sample device means).", ""]
    return L, t, lo


def task2():
    picks = pd.read_csv(PS / "picks.csv")
    summ = pd.read_csv(PS / "regret_by_poolsize.csv")
    loso = pd.read_csv(PS / "loso.csv")
    ra = pd.read_csv(PS / "reattributed_variants.csv")
    meta = json.loads((PS / "meta.json").read_text())
    summ = summ[summ.selector.isin(SELECTORS)]
    L = ["# Task 2: selector trust versus pool size", "",
         "Pre-registered reading (applied as written): " + PREREG + ".", "",
         "Every decode is re-attributed with the **adopted pipeline A** (split on ERes2NetV2 + centroid m0.05 on ERes2Net-aug). "
         "Note: the `moss-vens__ra__*` hyps of the main `variant_ens run` are pipeline **E** (round-1, ERes2NetV2 centroids), not A. "
         "Only the TTA views had pipeline-A hyps (`moss-vens__tta6-A__ra-*`). So ERes2Net-aug embeddings were computed for "
         "s0–s5 and beam2 (GPU, cap 2.5 GB) and all 13 variants were re-attributed with `variant_ens.reattr_A`. "
         "Reproduction checks: " + "; ".join(f"{k}: {v}" for k, v in meta["reproduction"].items()) + ".",
         "Pools (nested): " + "; ".join(f"{p} = {{{', '.join(m)}}}" for p, m in meta["pools"].items()) + ".",
         "Selectors (reference-free, from `variant_ens.run_tta`): sel-sil = max cosine silhouette (ERes2NetV2) of the final "
         "partition; sel-silA = the same on ERes2Net-aug; sel-ii = intra − inter centroid cosine; sel-nspkmax; sel-nspkmode "
         "(the most common speaker count, ties to greedy's count); sel-mbr = medoid by symmetric cp distance; sel-sil-gate-loso = "
         "silhouette gated against greedy with τ chosen by LOSO (post hoc in R3-E); loso-selectors = LOSO over the six "
         "ungated selectors (the `loso__selection-criterion-*` logic).",
         "Regret = cpCER(pick) − cpCER(ORACLE best-of-pool) per recording, in pp. "
         "**ORACLE, regret, the greedy/random rows and Spearman use references: dev analysis only.** "
         "Selection rows are in-sample except the two LOSO rows. "
         f"CPU {meta['cpu_wall_s']:.0f} s. Hyps: `moss-vens__poolsize-A__ra-<v>` (13), "
         "`moss-vens__poolsize-<pool>-A__<selector>` (new names, nothing overwritten). Log: `logs/phase2/poolsize_run.log`.", ""]
    # re-attributed variants
    rv = ra.drop(columns=["system", "hyps_dir"]).copy()
    g = rv[rv.variant == "greedy"].iloc[0]
    rv["dD1_vs_greedy"] = rv.MEAN_D1 - g.MEAN_D1
    rv["dR1_vs_greedy"] = rv.MEAN_R1 - g.MEAN_R1
    L += ["## A. Each decode re-attributed with pipeline A (cpCER %; in-sample, no selection)", "",
          md_table(rv[["variant"] + KEYS + ["MEAN_D1", "MEAN_R1", "dD1_vs_greedy", "dR1_vs_greedy"]], 2), ""]
    alt = ra[ra.variant != "greedy"].set_index("variant")
    gr = ra[ra.variant == "greedy"].iloc[0]
    rows = []
    for d in ("D1", "R1"):
        ks = [k for k in KEYS if k.endswith(d)]
        dd = alt[ks].sub(gr[ks])
        rows.append({"device": d, "alternatives with better device MEAN": f"{int((alt['MEAN_' + d] < gr['MEAN_' + d]).sum())}/12",
                     "(alternative, recording) pairs better": f"{int((dd < 0).sum().sum())}/36",
                     **{f"{k}: n better / mean Δ": f"{int((dd[k] < 0).sum())}/12 / {dd[k].mean():+.2f}" for k in ks}})
    L += ["### How many of the 12 alternative decodes beat the greedy anchor after re-attribution", "",
          md_table(pd.DataFrame(rows)), ""]
    # summary pivots
    def piv(col_d1, col_d2, fmt=f2):
        out = []
        for s in SELECTORS:
            r = {"selector": s}
            for p in POOL_ORDER:
                x = summ[(summ.selector == s) & (summ.pool == p)]
                if len(x):
                    x = x.iloc[0]
                    r[f"{p} (n={x.pool_size})"] = f"{fmt(x[col_d1])} / {fmt(x[col_d2])}"
            out.append(r)
        return pd.DataFrame(out)
    base = []
    for nm, c1, c2 in (("greedy (no selection)", "D1_greedy_regret", "R1_greedy_regret"),
                       ("random pick (expected)", "D1_random_regret", "R1_random_regret")):
        r = {"selector": nm}
        for p in POOL_ORDER:
            x = summ[(summ.pool == p)].iloc[0]
            r[f"{p} (n={x.pool_size})"] = f"{x[c1]:.2f} / {x[c2]:.2f}"
        base.append(r)
    orc = {"selector": "ORACLE best-of-pool cpCER (ref-aware)"}
    for p in POOL_ORDER:
        x = summ[(summ.pool == p)].iloc[0]
        orc[f"{p} (n={x.pool_size})"] = f"{x.D1_ORACLE_cpCER:.2f} / {x.R1_ORACLE_cpCER:.2f}"
    L += ["## B. Mean regret per device vs pool size (pp, D1 / R1; mean over the 3 recordings of the device)", "",
          md_table(pd.concat([piv("D1_mean_regret", "R1_mean_regret"), pd.DataFrame(base)], ignore_index=True)), "",
          "### Max per-recording regret (pp, D1 / R1)", "", md_table(piv("D1_max_regret", "R1_max_regret")), "",
          "### Recordings with regret <= 0.5 pp (of 6)", "",
          md_table(pd.DataFrame([{"selector": s, **{p: int(summ[(summ.selector == s) & (summ.pool == p)].iloc[0]["n_rec_regret_le_0.5"])
                                                   for p in POOL_ORDER}} for s in SELECTORS])), "",
          "### Mean Spearman(criterion, cpCER) across pool members (D1 / R1; < 0 = criterion tracks cpCER; nan = constant criterion)", "",
          md_table(piv("D1_mean_spearman", "R1_mean_spearman")), "",
          "### cpCER of the selection (MEAN %, D1 / R1; in-sample except the LOSO rows)", "",
          md_table(pd.concat([piv("D1_cpCER_mean", "R1_cpCER_mean"), pd.DataFrame([orc])], ignore_index=True)), "",
          "Reference: current best `moss-reattr2__split_A-raw-cos-m0.05` 34.19 / 36.46 (= greedy row of section A), LOSO 34.73 / 36.59.", ""]
    # verdict per selector (automatic, by the pre-registered rule)
    vr = []
    for s in SELECTORS:
        x = summ[summ.selector == s].set_index("pool")
        grow = []
        for d in ("D1", "R1"):
            for ch in CHAINS:
                v = [x.loc[p, f"{d}_mean_regret"] for p in ch]
                inc = v[-1] - v[0]
                if inc > TOL:
                    grow.append(f"{d} {ch[0]}→{ch[-1]} {v[0]:.2f}→{v[-1]:.2f}")
        mx = max(x[f"{d}_max_regret"].max() for d in ("D1", "R1"))
        ok = not grow and mx <= 0.5
        vr.append({"selector": s, "regret grows with pool size (> 0.05 pp, first→largest pool of a chain)": "; ".join(grow) or "no",
                   "max per-recording regret over all pools": f"{mx:.2f}",
                   "verdict": "mechanism" if ok else ("lottery (regret grows)" if grow else "not a mechanism (regret > 0.5 pp)")})
    L += ["## C. Verdict per selector (pre-registered rule, applied mechanically)", "", md_table(pd.DataFrame(vr)), ""]
    L += ["## D. LOSO over selectors per pool (shared parameters, both devices of the held-out session held out)", "",
          md_table(loso, 2), ""]
    # picks for the largest pools
    pk = picks[(picks.selector.isin(SELECTORS)) & (picks.pool.isin(["p4", "tta6", "all13"]))]
    pv = pk.pivot_table(index=["pool", "selector"], columns="recording", values="pick", aggfunc="first", sort=False)[KEYS].reset_index()
    rg = pk.pivot_table(index=["pool", "selector"], columns="recording", values="regret", aggfunc="first", sort=False)[KEYS].reset_index()
    orx = picks[picks.selector == "sel-sil"].drop_duplicates(["pool", "recording"]).pivot_table(
        index="pool", columns="recording", values="ORACLE_pick", aggfunc="first")[KEYS].reindex(POOL_ORDER).reset_index()
    L += ["## E. Picks per recording (p4, tta6, all13; all pools in `picks.csv`)", "", md_table(pv), "",
          "Regret of those picks (pp):", "", md_table(rg, 2), "",
          "ORACLE pick per pool (ref-aware):", "", md_table(orx), ""]
    return L, summ, vr


if __name__ == "__main__":
    L1, t1, lo = task1()
    L2, summ, vr = task2()
    intro = Path(PS / "_verdict.md").read_text() if (PS / "_verdict.md").exists() else ""
    (R / "reattr2" / "beam2.md").write_text("\n".join(L1) + "\n", "utf-8")
    (PS / "results.md").write_text("# Pool-size study and beam2 anchor (2026-12-12)\n\n" + intro + "\n" +
                                   "\n".join(["#" + l if l.startswith("#") else l for l in L1]) + "\n" +
                                   "\n".join(["#" + l if l.startswith("#") else l for l in L2]) + "\n", "utf-8")
    print(pd.DataFrame(vr).to_string())
    print(lo.round(2).to_string())
