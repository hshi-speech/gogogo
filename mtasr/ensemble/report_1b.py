"""Write results/phase2/{reattribute_sens,merge_gated,confgate}/results.{md,csv} from the grid / LOSO
CSVs produced by reattr_sens.py (t1, t2) and confgate.py, plus full-metric tables of the written
systems (scored via p2score).

    .venv/bin/python -m mtasr.ensemble.report_1b
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import md_table
from .schema import SESSIONS, DEVICES, recordings
from . import p2score as P

ANCHOR = "moss_transcribe_diarize"
BEST = "moss-reattr__split+centroid-m0.05-nonovlonly"
RECS = recordings()

LOSO_NOTE = ("LOSO protocol: parameters shared across D1 and R1 (task rule). For each held-out session the config "
             "with the lowest mean cpCER over the 4 training recordings (2 other sessions x 2 devices) is chosen "
             "(ties -> first in grid order) and applied to both devices of the held-out session. `LOSO_perdev_*` "
             "= the older per-device selection (for comparison with results/phase2/reattribute/loso_cv.csv).")


def combined_csv(out, grid, sel, extra_rows=()):
    """results.csv: in-sample grid rows + LOSO composite rows (held-out cpCER per recording)."""
    rows = []
    for _, r in grid.iterrows():
        d = {"kind": "in-sample", "family": r["family"], "system/config": r["config"]}
        d.update({k: r[k] for k in RECS})
        d.update(D1_mean=r["D1_mean"], R1_mean=r["R1_mean"])
        rows.append(d)
    for fam, g in sel.groupby("family", sort=False):
        d = {"kind": "LOSO", "family": fam, "system/config": "; ".join(f"{a}:{b}" for a, b in zip(g.heldout, g.selected))}
        for _, x in g.iterrows():
            d[f"{x.heldout}_D1"] = x.cpCER_D1
            d[f"{x.heldout}_R1"] = x.cpCER_R1
        d["D1_mean"] = g.cpCER_D1.mean()
        d["R1_mean"] = g.cpCER_R1.mean()
        rows.append(d)
    rows += list(extra_rows)
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "results.csv", index=False)
    return df


def ref_rows():
    df = P.score_systems([ANCHOR, BEST], fast=True)
    out = []
    for s, lab in ((ANCHOR, "MOSS baseline"), (BEST, "current best (in-sample m=0.05)")):
        d = {"kind": "reference", "family": lab, "system/config": s}
        for _, r in df[df.system == s].iterrows():
            d[r.recording] = r.cpCER * 100
        d["D1_mean"] = np.mean([d[f"{x}_D1"] for x in SESSIONS])
        d["R1_mean"] = np.mean([d[f"{x}_R1"] for x in SESSIONS])
        out.append(d)
    return out


def full_tables(systems):
    df = P.score_systems([ANCHOR, BEST] + [s for s in systems if s not in (ANCHOR, BEST)])
    lines = []
    for dev in DEVICES:
        t = P.device_table(df, dev)
        lines += [f"### {dev} — full metrics, MEAN rows", "", md_table(t[t.session.astype(str).str.startswith("MEAN")]), ""]
    allt = pd.concat([P.device_table(df, d).assign(device=d) for d in DEVICES])
    return lines, allt


def short_grid(grid):
    cols = ["family", "config"] + RECS + ["D1_mean", "R1_mean"]
    return grid[cols]


# ----------------------------------------------------------------------------------- T1 ----
def t1():
    out = P.P2 / "reattribute_sens"
    grid = pd.read_csv(out / "grid.csv")
    sel = pd.read_csv(out / "loso_selection.csv")
    loso = pd.read_csv(out / "loso_cv.csv")
    meta = json.loads((out / "meta.json").read_text())
    refs = ref_rows()
    combined_csv(out, grid, sel, refs)
    vest = pd.read_csv(out / "vestigial.csv")
    crit = pd.read_csv(out / "split_criterion.csv")
    rev = pd.read_csv(out / "revert_topk.csv")
    mv = pd.read_csv(out / "moved_segments_ORACLE.csv")
    mvsum = mv.groupby(["recording", "step"]).agg(n_moved=("idx", "size"), moved_s=("dur_s", "sum"),
                                                 n_clean_label_ORACLE=("ORACLE_to_correct", lambda x: x.notna().sum()),
                                                 to_correct_ORACLE=("ORACLE_to_correct", lambda x: (x == True).sum()),
                                                 to_wrong_ORACLE=("ORACLE_to_correct", lambda x: (x == False).sum())).reset_index()
    top = mv[mv.step == "centroid"].sort_values("dur_s", ascending=False).head(15)
    full_md, allt = full_tables(meta["written"])
    allt.to_csv(out / "results_fullmetrics.csv", index=False)
    # compact table: one line per knob setting at the default elsewhere
    pick = ["noop(MOSS)", "split", "split+centroid-m0", "split+centroid-m0.025", "split+centroid-m0.05",
            "split+centroid-m0.075", "split+centroid-m0.1", "split+centroid-m0-campp", "split+centroid-m0.05-campp",
            "split+centroid-m0-avg", "split+centroid-m0.05-avg", "split[v2pct,het,d0]+centroid-m0.05",
            "split[v3pct,het,d0]+centroid-m0.05", "split[v10s,het,d0]+centroid-m0.05",
            "split[v1pct,gain,d0]+centroid-m0.05", "split[v1pct,het,d0.3]+centroid-m0.05",
            "split+centroid-m0.05,it2", "split+centroid-m0.05,it3", "split+centroid-m0,it3",
            "split+centroid-m0.05,min1s", "split+centroid-m0.05,min1.5s"]
    compact = short_grid(grid[grid.config.isin(pick)].drop_duplicates("config"))
    lines = ["# Phase 2 round 1b T1 — sensitivity of split+centroid-nonovlonly re-attribution", "",
             "Code: `mtasr/ensemble/reattr_sens.py t1` (CPU, cached embeddings). Only speaker labels of MOSS segments change. "
             "All configs use non-overlapped-only embeddings (segments with < 0.6 s non-overlapped speech are never moved). "
             f"Re-implementation reproduces `{BEST}` exactly on all 6 recordings: {meta['repro_of_current_best_exact']}. "
             f"{meta['n_configs']} configs, {meta['cpu_s']} s CPU.", "",
             "Config names: `split` = drop vestigial speakers (< 1% hyp chars) + split the most heterogeneous speaker (het) "
             "by spherical 2-means; `split[vX,crit,dY]` = vestigial rule (vX pct of chars or vXs of speech), criterion "
             "(het | gain = largest total drop in within-cluster cosine distance), min half-centroid cosine distance Y "
             "(split rejected -> step is a no-op); `centroid-mM` = non-overlapped centroid reassignment with margin M; "
             "`itN` = up to N passes with recomputed centroids; `minXs` = only segments with >= X s non-overlapped "
             "speech may move; suffix `-campp` / `-avg` = CAM++ / concat of unit ERes2NetV2+CAM++ embeddings "
             "(dot = mean of the two cosines).", "", LOSO_NOTE, "",
             "cpCER in %. MEAN = unweighted mean over the 3 sessions.", "",
             "## Compact table (in-sample cpCER, one knob changed at a time from the default m=0.05 ERes2NetV2)", "",
             md_table(compact), "",
             "## LOSO CV per sub-task family (honest numbers)", "",
             md_table(loso), "",
             "Reference: MOSS D1 38.72 / R1 37.83; current best in-sample (m=0.05) D1 34.71 / R1 36.57.", "",
             "## (b) Vestigial speakers dropped per recording", "", md_table(vest), "",
             "## (c) Split target per criterion (het = mean cos distance to centroid; gain = total 2-means gain)", "",
             md_table(crit), "",
             "## Stability of the current best (split+centroid-m0.05): moved segments", "",
             "ORACLE columns use the reference (clean segment label = dominant ref speaker covers >= 50% and others <= 20% "
             "of the segment; 'to_correct' = the new label's dominant ref speaker equals that label).", "",
             md_table(mvsum), "",
             "Revert the k longest centroid moves (back to the post-split label) and rescore (cpCER %, reference-aware scoring only):", "",
             md_table(rev), "",
             "Top-15 centroid moves by duration (ORACLE columns):", "",
             md_table(top[["recording", "start", "dur_s", "nonovl_s", "from", "to", "chars", "ORACLE_clean_ref", "ORACLE_to_correct", "text"]]), "",
             "## Judgement", "", T1_JUDGEMENT, "",
             "## Full metrics of the written systems (LOSO composites + fixed m=0/0.025 per embedder)", ""] + full_md + [
             "## Full grid (in-sample, every config)", "", md_table(short_grid(grid)), "",
             "## LOSO selections per held-out session", "", md_table(sel), ""]
    (out / "results.md").write_text("\n".join(lines) + "\n", "utf-8")


T1_JUDGEMENT = """\
* **Margin** (a): the grid edge was real but shallow. ERes2NetV2 D1 mean goes 34.19 (m=0) / 34.26 / 34.71 / 34.94 / 35.24 (m=0.10); R1 36.71 / 36.65 / 36.57 / 36.84 / 36.96. D1 keeps improving towards m=0 only because of 20260909-6_D1 (52.4 at m=0 vs 54.2 at m=0.05); every other recording moves by <= 0.2 pp across the whole grid. LOSO over m: D1 34.79 / R1 36.64 (vs in-sample 34.71 / 36.57 at m=0.05) — the choice of m within [0, 0.10] is not critical.
* **Embedder**: CAM++ is worse everywhere (LOSO 35.15 / 37.16). The averaged-cosine variant is the best in-sample (m=0: D1 33.68 / R1 36.56) but its LOSO (34.67 / 37.01) is no better than ERes2NetV2 alone, so there is no honest gain from combining embedders.
* **Vestigial threshold** (b): 0.5%, 1% and "< 10 s of speech" give identical output (they drop only 20260909-1_R1 S04, 30 chars / 7.5 s, and 20260909-6_D1 S01, 2 chars / 0.4 s). At 2–3% the rule also drops real speakers (114–164 chars, 31–39 s) on 20260909-1_D1 and 20260915-6_D1/R1 and costs ~+2 pp D1. The safe zone is a wide gap between 30 chars and 114 chars, but the trigger fires on only 2/6 recordings.
* **Split criterion** (c): "gain" splits S01 instead of S03 on 20260909-1_R1 and that recording drops from 32.8 to 28.6–28.8 (R1 in-sample mean 35.18 at m=0.05). It is the only recording where the two criteria differ, so LOSO cannot pick it up: when 20260909-1 is held out, het and gain tie on the training sessions and grid order picks het. Honest CV: no gain (34.79 / 36.64). Treat "gain" as a promising but untested hypothesis. The d gate does nothing for d <= 0.2 (half-centroid distances are 0.22 and 0.26) and at d = 0.3 it blocks both splits, including the helpful one on 20260909-6_D1 (+2.1 pp D1).
* **Iterations** (d): 3 passes at m=0 reach D1 33.81 / R1 36.05 in-sample, but the LOSO CV is worse (35.29 / 37.08). The extra passes only change 20260909-6, and they do not transfer.
* **Minimum moved length** (e): monotone degradation with 1.0 s and 1.5 s (D1 35.07 / 35.66 at m=0.05). Moves of short (0.6–1.0 s non-overlapped) segments contribute part of the gain on 20260909-6_D1.
* **Is the gain carried by a few long segments?** On 20260909-1_D1, yes: 12 centroid moves (21.8 s) carry it, and reverting the 10 longest gives back 1.86 of the 1.94 pp. On 20260909-6, no: there are 87–89 centroid moves (120–164 s), and reverting the 10 longest gives back only 1.2 pp of 4.3 (D1) and 2.4 pp of 4.0 (R1). Among the moves that have a clean ORACLE label, only ~70% go to the correct speaker (21/29 D1, 20/31 R1). The split on 20260909-6_D1 alone gives 5.8 pp: 82 segments (120 s) are moved, 12 correct and 10 wrong among the ORACLE-clean ones.
* **Overall**: the gain is robust to every knob in the stated grids. No setting in [0, 0.10] x {0.5%, 1%, 10 s} x {1–3 iterations} x {0.6 s} reverses it on average; LOSO CVs sit within ~0.6 pp of the in-sample best. But the gain is concentrated in 3 of 6 recordings (20260909-6 both devices and 20260909-1_D1). On 20260909-6, the session where the embeddings are worst (ORACLE EER 32–35%), it is a net effect of many noisy moves on a recording where MOSS's labels are poor, not a few confident corrections. With 3 sessions, that is weak evidence that it generalises."""


# ----------------------------------------------------------------------------------- T2 ----
def t2():
    out = P.P2 / "merge_gated"
    grid = pd.read_csv(out / "grid.csv")
    sel = pd.read_csv(out / "loso_selection.csv")
    loso = pd.read_csv(out / "loso_cv.csv")
    sep = pd.read_csv(out / "separability.csv")
    dec = pd.read_csv(out / "merge_decisions.csv")
    meta = json.loads((out / "meta.json").read_text())
    refs = ref_rows()
    combined_csv(out, grid, sel, refs)
    full_md, allt = full_tables(meta["written"])
    allt.to_csv(out / "results_fullmetrics.csv", index=False)
    corr = pd.DataFrame(meta["spearman_vs_ORACLE_EER"]).T.reset_index().rename(columns={"index": "embedder"})
    dsum = dec[dec.config.isin(["merge[t0.5]", "merge[t0.7]", "mergeG[sil>=0.1,t0.5]", "mergeG[sil>=0.1,t0.7]",
                                "mergeG[sil>=0.4,t0.5]"])]
    pick = ["noop(MOSS)", "split+centroid-m0.05", "merge[t0.5]", "merge[t0.7]", "mergeG[sil>=0.1,t0.5]",
            "mergeG[sil>=0.1,t0.7]", "mergeG[sil>=0.4,t0.5]", "split+mergeG[sil>=0.1,t0.7]+centroid-m0.05",
            "split+mergeG[sil>=0.4,t0.5]+centroid-m0.05", "split+mergeG[sil>=0.1,t0.7]+centroid-m0.025",
            "split+mergeG[ratio>=2.0,t0.7]+centroid-m0"]
    compact = short_grid(grid[grid.config.isin(pick)].drop_duplicates("config"))
    lines = ["# Phase 2 round 1b T2 — separability-conditioned speaker merge", "",
             "Code: `mtasr/ensemble/reattr_sens.py t2`. Separability = reference-free scores from the cached "
             "non-overlapped-only embeddings and the MOSS labels, on non-overlapped segments >= 1 s: (i) cosine "
             "silhouette, (ii) mean between-centroid cosine distance / mean segment-to-own-centroid distance, "
             "(iii) cosine of the two closest centroids. Merge rule: merge the two closest speakers (LONG_S centroids) "
             "iff separability >= s AND their cosine > t; at most one merge, never below 2 speakers, the shorter "
             "speaker is absorbed. (iii) is reported but not used as a gate (it conflicts by construction with the "
             "cosine > t condition). The s grids were fixed after looking at the reference-free separability values "
             f"(not at any reference): {meta['S_GRID']}; t in {meta['T_GRID']}. ERes2NetV2 embeddings throughout.", "",
             LOSO_NOTE, "",
             "`LOSO_consTB_*` = POST-HOC tie-break variant: among configs tied on the training sessions, prefer the most "
             "conservative gate (largest s; no merge = most conservative). It was added after seeing that grid-order "
             "tie-breaking selects s=0 (no gate) whenever both training sessions are well separated. It is reported "
             "for transparency and is not a pre-registered rule.", "",
             "## Separability vs ORACLE EER (EER/AUC from results/phase2/reattribute/ORACLE_cosine.csv, nonovl variant)", "",
             md_table(sep), "",
             "Spearman correlation with ORACLE EER over the 6 recordings:", "", md_table(corr), "",
             "## Compact table (in-sample cpCER %)", "", md_table(compact), "",
             "## Merge decisions (selected configs)", "", md_table(dsum), "",
             "## LOSO CV", "", md_table(loso), "",
             "Reference: MOSS D1 38.72 / R1 37.83; current best in-sample (m=0.05) D1 34.71 / R1 36.57.", "",
             "## Judgement", "", T2_JUDGEMENT, "",
             "## Full metrics of written systems (LOSO composites, consTB composites, in-sample bests)", ""] + full_md + [
             "## Full grid (in-sample)", "", md_table(short_grid(grid)), "",
             "## LOSO selections", "", md_table(sel), ""]
    (out / "results.md").write_text("\n".join(lines) + "\n", "utf-8")


T2_JUDGEMENT = """\
* The unsupervised scores track embedding quality closely. Silhouette (ERes2NetV2) is 0.075–0.088 on 20260909-6 and 0.36–0.55 on the other 4 recordings. Its Spearman correlation with ORACLE EER is -0.94 (ERes2NetV2) and -0.83 (CAM++); the between/within ratio gives -0.89 for both embedders. The closest-centroid cosine is a poor indicator (+0.54).
* As a safety gate it works: any s in [0.1, 0.35] (silhouette) or [1.0, 2.0] (ratio) blocks the catastrophic 20260909-6 merges (89.8 / 63.1 ungated).
* The merge itself helps only on 20260915-6_R1 (5→4 speakers, 20.92 → 14.97). It hurts 20260909-1_D1 whenever t <= 0.6 (closest cosine 0.67: 31.68 → 33.71) and is neutral elsewhere. Merge-gated alone has LOSO D1 39.40 / R1 37.84, i.e. no gain over MOSS (38.72 / 37.83).
* Hybrid (split → gated merge → centroid): in-sample best D1 34.26 / R1 34.54. LOSO with grid-order tie-breaking gives D1 38.63 / R1 35.49. With 20260909-6 held out, the training sessions cannot tell s=0 from s>0, s=0 is picked, and the merge collapses 20260909-6 (62.1 / 58.8). With the POST-HOC conservative tie-break, LOSO is D1 34.79 / R1 34.61, i.e. the R1 gain on 20260915-6_R1 survives held-out selection. Even so, both the merge threshold and the separability threshold are effectively identified by one or two recordings. Treat this as a plausible mechanism (gate merges by separability), not an established improvement. The pre-registered (grid-order) LOSO shows no D1 gain."""


# ----------------------------------------------------------------------------------- T3 ----
def t3():
    out = P.P2 / "confgate"
    grid = pd.read_csv(out / "grid.csv")
    sel = pd.read_csv(out / "loso_selection.csv")
    loso = pd.read_csv(out / "loso_cv.csv")
    cs = pd.read_csv(out / "ORACLE_calibration_summary.csv")
    bins = pd.read_csv(out / "ORACLE_calibration_bins.csv")
    meta = json.loads((out / "meta.json").read_text())
    refs = ref_rows()
    combined_csv(out, grid, sel, refs)
    keysys = [w for w in meta["written"] if w.endswith("-loso")]
    full_md, allt = full_tables(keysys)
    allt.to_csv(out / "results_fullmetrics.csv", index=False)
    gcols = ["family", "config"] + RECS + ["D1_mean", "R1_mean", "n_changed_total"] + [f"n_{k}" for k in RECS]
    lines = ["# Phase 2 round 1b T3 — confidence-gated deletion / replacement on MOSS segments", "",
             "Code: `mtasr/ensemble/confgate.py`. Confidence = `hyps/moss__greedy_conf` segment confidence "
             f"(exp(mean token log-prob); text identical to MOSS on all recordings: {meta['text_mismatch_conf_vs_anchor']}). "
             "Cascade texts = hyps/moss-seg__{paraformer,sensevoice,whisper_large_v3} (aligned by index/start/end). "
             "Similarity = 1 - normalised char Levenshtein on normalised characters.", "",
             "* `*-confdel__c{c}-a{a}`: delete a segment if conf < c AND (Whisper text empty OR max similarity of MOSS text to the 3 cascade texts < a).",
             "* `*-confrep__c{c}`: if conf < c and two cascade texts (both non-empty) agree (> 0.8) and both disagree with MOSS (< 0.6), replace the text with the pair's medoid (same rule as moss-seg__agree_replace). `__ungated` = no confidence condition (reference only).",
             "* `moss-reattr-*`: the same rules applied to `moss-reattr__split+centroid-m0.05-nonovlonly` (same segments, relabelled speakers).", "",
             LOSO_NOTE, "",
             "## (a) ORACLE calibration (reference-aware)", "",
             "Per MOSS segment: target = reference chars of the cp-mapped reference speaker inside the segment span (chars spread uniformly over "
             "their utterance, as in seg_fusion.oracle_best_of); seg_err = edits / max(len(target), 1). pure_ins(mapped spk) = target empty; "
             "pure_ins(any spk) = no reference chars of any speaker in the span. AUC(-conf) = AUC of low confidence for detecting the event "
             "(0.5 = chance, < 0.5 = the event has higher confidence). AUC(-max_sim) = the same for low cascade agreement.", "",
             md_table(cs), "", "Confidence bins (ORACLE, all recordings):", "", md_table(bins), "",
             "## (b)/(c) Grid (in-sample cpCER %, n = segments deleted / replaced)", "", md_table(grid[gcols]), "",
             "## LOSO CV", "", md_table(loso), "",
             "Reference: MOSS D1 38.72 / R1 37.83; current best in-sample D1 34.71 / R1 36.57.", "",
             "## Judgement", "", T3_JUDGEMENT, "",
             "## Full metrics of the LOSO composites", ""] + full_md + ["## LOSO selections", "", md_table(sel), ""]
    (out / "results.md").write_text("\n".join(lines) + "\n", "utf-8")


T3_JUDGEMENT = """\
* MOSS segment confidence is only weakly informative. ORACLE AUC for "segment CER > 0.5" is 0.60 overall (0.57–0.68 per recording), lower than the reference-free cascade-agreement signal max_sim (0.69). It does not detect insertions at all: AUC 0.48 for "no reference chars of the mapped speaker" (mostly cross-speaker attribution), and 0.33 for true insertions with no reference speech at all, meaning those segments get *higher* confidence. The top bin (conf > 0.95) has a higher CER>0.5 rate (47%) than the 0.9–0.95 bin (36%). Confidence is almost uncorrelated with duration (Spearman -0.09, Pearson +0.15).
* Deletion: the best in-sample setting (c0.7-a0.4) gains only -0.42 pp D1 / -0.06 pp R1, and it comes from 20260909-6 while 20260915-6 gets worse. LOSO: D1 38.95 / R1 37.89, worse than MOSS. On top of the re-attribution: LOSO 34.75 / 36.55 vs 34.71 / 36.57, i.e. no change.
* Replacement: confidence gating makes agree-replace less harmful (ungated +0.44 D1 / +1.05 R1) but never better than MOSS. LOSO picks the no-op or c0.5, which replaces 5 segments.
* Conclusion: no improvement from confidence-gated deletion or replacement."""


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["t1", "t2", "t3"]
    for w in which:
        globals()[w]()
        print("wrote", w)
