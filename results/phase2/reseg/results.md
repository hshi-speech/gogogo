# R5-A: intra-segment re-segmentation of MOSS segments at Nemotron speaker changes

Base (adopted best): `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05` — cpCER D1 32.44 / R1 32.33 (LOSO identical).
Code: `mtasr/ensemble/reseg.py`. Logs: `logs/phase2/reseg*.log`.

## Pre-registered plan and rules (written before any result was computed)

Definitions (shared by the ceiling and the method; decision code never reads references):
* Nemotron-3 offline activity = posteriors >= 0.5 (`frames/nemotron3`), mapped to the base system's speakers with the
  diar_guided Hungarian mapping (`cooc` + `hungarian` on the co-occurrence time of Nemotron activity inside the base's segments).
* Candidate segment: for an ordered pair (p, q) of mapped Nemotron speakers with distinct mapped labels, frames where p is active
  without q ("p-only") and q without p ("q-only"); the change frame j maximises (p-only before j − q-only before j) + (q-only after j − p-only after j).
  The segment is a candidate if p-only time before the change ≥ d_min, q-only time after it ≥ d_min, time with p and q both active
  < 20 % of the segment, and the segment's current label is the mapped label of p or of q (best pair = highest score).
  The part whose Nemotron speaker maps to the current label keeps it; the other part takes the other mapped label (usually the
  second part goes to the second speaker). Part times: [start, t*] and [t*, end].
* Character split: time-proportional (TP) k = round(N · (t* − start)/(end − start)) on the normalised characters (mapped back to the
  raw text); no split if k ∈ {0, N}. Snap variant: move the split to the nearest interior punctuation/space boundary in the raw MOSS
  text, if the text has any.
* ORACLE (dev, reference-aware) char split: per candidate (in time order, greedy) the k ∈ {1, …, N−1} or no split (whole-segment relabels excluded) minimising a local fixed-assignment
  error (Levenshtein of reference vs hypothesis per speaker inside a ±20 s window, ref→hyp assignment from the base's cpCER);
  ORACLE-select-TP = the TP split applied only where it lowers that local error.

**Step 1 gate (ORACLE ceiling).** Computed for d_min ∈ {0.5, 0.8, 1.2}. Gate figure = ORACLE-select-TP gain at d_min = 0.5
(the most permissive), full cpCER (p2score). If it is < 0.5 pp on both tracks, stop after the ceiling table (step 3 not run).

**Step 3 (only if the gate passes).** Reference-free method = TP split (and, as a separate variant, TP + snap) with knobs
d_min ∈ {0.5, 0.8, 1.2} s × minimum moved-part time share ∈ {0.2, 0.3} = 6 configs per variant; nothing else. LOSO over the 6 configs
(parameters shared across D1/R1, held-out session = both devices, chosen by mean cpCER on the other 4 recordings; ties → grid order).
Primary = TP; the snap variant is a separate 6-config LOSO family reported alongside.
**Adoption rule: adopt only if LOSO cpCER ≤ 32.44 (D1) and ≤ 32.33 (R1) and no recording is worse than the base by > 0.3 pp.**
The rule is applied to each family separately; if both pass, the one with the lower LOSO mean over D1+R1 is adopted.
Also reported: ORACLE accuracy of the splits = fraction of moved characters (interpolated times) whose single active reference
speaker maps (base cpCER assignment) to the label they were moved to, vs the same fraction for their label before the move.

**Step 2 (interpolation accuracy, dev).** Reference pseudo-segments = two consecutive reference utterances of different speakers
(gap ∈ [0, 0.5] s, ≥ 2 chars each); true change time = midpoint of the gap; predicted split index = round(N · time share);
error = |predicted − true| in characters.

## Headline

**The ORACLE ceiling fails the pre-registered gate, so step 3 (the reference-free grid, LOSO and `hyps/moss-reseg__*`) was not run.**
Even with the reference picking which splits to make, splitting at Nemotron change points gains only **0.17 pp (D1) / 0.13 pp (R1)**
(gate figure: ORACLE-select-TP at d_min 0.5), against the 0.5 pp threshold. With the best reference-aware character split it is
0.17 / 0.18 pp. The adopted best is unchanged: **32.44 / 32.33** (LOSO identical). No new system, so nothing to compare under the
adoption rule. All numbers below are in-sample dev figures. The ORACLE rows use references; the "TP-all" column uses none, but it
is a diagnostic outside the registered grid (share_min = 0) and has no LOSO.

## Step 1: ORACLE ceiling (dev; mean cpCER % over 3 sessions, D1 / R1)

| d_min | candidates D1/R1 | cand. char share % D1/R1 | base | ORACLE best-k | ORACLE-select-TP (gate) | gain select-TP (pp) | gain best-k (pp) | TP-all, no ref (diag.) |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 27 / 16 | 2.43 / 1.46 | 32.44 / 32.33 | 32.27 / 32.15 | 32.27 / 32.19 | 0.17 / 0.13 | 0.17 / 0.18 | 32.81 / 32.48 |
| 0.80 | 9 / 4 | 0.78 / 0.34 | 32.44 / 32.33 | 32.27 / 32.26 | 32.28 / 32.26 | 0.16 / 0.06 | 0.17 / 0.07 | 32.43 / 32.40 |
| 1.20 | 3 / 2 | 0.41 / 0.22 | 32.44 / 32.33 | 32.27 / 32.29 | 32.28 / 32.29 | 0.16 / 0.04 | 0.17 / 0.04 | 32.28 / 32.35 |
* candidates = segments that pass the sequential two-speaker test (base: 3515 segments over the 6 recordings). Character share =
  candidate characters / all hypothesis characters.
* ORACLE best-k = the best character split per candidate under the local reference error (or no split). ORACLE-select-TP = the
  time-proportional split, applied only where it lowers that local error. TP-all = the time-proportional split applied to every
  candidate, with no reference (= the method with share_min 0; diagnostic only).
* Splits chosen by ORACLE best-k at d_min 0.5: 15 of 43 candidates. Applied blindly, TP-all at d_min 0.5 is *worse* than the base
  (+0.37 / +0.15 pp). At d_min 1.2 it touches 3 + 2 segments: D1 −0.16 (all of it from 20260909-6_D1, 48.00 → 47.51), R1 +0.02.

### Per recording (dev; ORACLE columns are reference-aware; moved-char accuracy = ORACLE, TP-all splits, interpolated char times)

| d_min | recording | n_segments | n_candidates | cand_chars | cand_char_% | n_ORACLE_bestk_splits | n_ORACLE_selTP_splits | n_TP_splits | base | ORACLE-bestk | ORACLE-select-TP | TP-all | TP-all_moved_chars_scored | TP-all_moved_ORACLE_acc_new_% | TP-all_moved_ORACLE_acc_old_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.50 | 20260909-1_D1 | 478 | 9 | 199 | 2.74 | 1 | 0 | 9 | 29.40 | 29.39 | 29.40 | 30.13 | 16 | 43.75 | 50.00 |
| 0.50 | 20260909-1_R1 | 482 | 3 | 83 | 1.15 | 1 | 1 | 3 | 28.24 | 28.12 | 28.12 | 28.55 | 17 | 29.41 | 70.59 |
| 0.50 | 20260909-6_D1 | 943 | 13 | 176 | 2.60 | 7 | 4 | 13 | 48.00 | 47.50 | 47.49 | 47.99 | 30 | 70.00 | 30.00 |
| 0.50 | 20260909-6_R1 | 899 | 10 | 133 | 2.01 | 5 | 5 | 10 | 53.82 | 53.49 | 53.62 | 53.81 | 11 | 0.00 | 72.73 |
| 0.50 | 20260915-6_D1 | 366 | 5 | 169 | 1.94 | 0 | 0 | 5 | 19.92 | 19.92 | 19.92 | 20.32 | 2 | 50.00 | 50.00 |
| 0.50 | 20260915-6_R1 | 347 | 3 | 109 | 1.22 | 1 | 1 | 3 | 14.92 | 14.83 | 14.84 | 15.08 | 0 | 0.00 | 0.00 |
| 0.80 | 20260909-1_D1 | 478 | 3 | 47 | 0.65 | 0 | 0 | 3 | 29.40 | 29.40 | 29.40 | 29.62 | 10 | 10.00 | 80.00 |
| 0.80 | 20260909-1_R1 | 482 | 2 | 45 | 0.62 | 1 | 1 | 2 | 28.24 | 28.12 | 28.12 | 28.34 | 15 | 20.00 | 80.00 |
| 0.80 | 20260909-6_D1 | 943 | 5 | 105 | 1.55 | 3 | 3 | 5 | 48.00 | 47.50 | 47.51 | 47.66 | 21 | 100.00 | 0.00 |
| 0.80 | 20260909-6_R1 | 899 | 0 | 0 | 0.00 | 0 | 0 | 0 | 53.82 | 53.82 | 53.82 | 53.82 | 0 | 0.00 | 0.00 |
| 0.80 | 20260915-6_D1 | 366 | 1 | 12 | 0.14 | 0 | 0 | 1 | 19.92 | 19.92 | 19.92 | 20.00 | 1 | 0.00 | 100.00 |
| 0.80 | 20260915-6_R1 | 347 | 2 | 36 | 0.40 | 1 | 1 | 2 | 14.92 | 14.83 | 14.84 | 15.03 | 0 | 0.00 | 0.00 |
| 1.20 | 20260909-1_D1 | 478 | 0 | 0 | 0.00 | 0 | 0 | 0 | 29.40 | 29.40 | 29.40 | 29.40 | 0 | 0.00 | 0.00 |
| 1.20 | 20260909-1_R1 | 482 | 1 | 26 | 0.36 | 1 | 1 | 1 | 28.24 | 28.12 | 28.12 | 28.12 | 3 | 100.00 | 0.00 |
| 1.20 | 20260909-6_D1 | 943 | 3 | 83 | 1.23 | 3 | 3 | 3 | 48.00 | 47.50 | 47.51 | 47.51 | 21 | 100.00 | 0.00 |
| 1.20 | 20260909-6_R1 | 899 | 0 | 0 | 0.00 | 0 | 0 | 0 | 53.82 | 53.82 | 53.82 | 53.82 | 0 | 0.00 | 0.00 |
| 1.20 | 20260915-6_D1 | 366 | 0 | 0 | 0.00 | 0 | 0 | 0 | 19.92 | 19.92 | 19.92 | 19.92 | 0 | 0.00 | 0.00 |
| 1.20 | 20260915-6_R1 | 347 | 1 | 26 | 0.29 | 0 | 0 | 1 | 14.92 | 14.92 | 14.92 | 15.11 | 0 | 0.00 | 0.00 |
`TP-all_moved_ORACLE_acc_new_%` / `_old_%` = of the characters that TP-all moves (and that fall where exactly one reference speaker
is active), the share whose reference speaker maps to the new label vs to the old label. Pooled over 6 recordings at d_min 0.5:
76 characters scored. The new label is right for 34 of them (45 %), the old label for 38 (50 %), so blind moves are no better than chance
at this d_min. At d_min ≥ 0.8 the 20260909-6_D1 moves are 100 % right, but they involve only about 21 characters.

## Step 2: how accurate is linear character interpolation? (dev, reference)

MOSS gives only segment start and end times, so the time of each character has to be interpolated. Test set: 350 reference
pseudo-segments, each made of two consecutive reference utterances by different speakers (gap 0–0.5 s, ≥ 2 characters each; median
N = 17 characters). The split index is predicted from the true change time by linear time share.

| N (chars) | pairs | median abs. error (chars) | mean abs. error |
|---|---|---|---|
| ≤ 10 | 76 | 1.0 | 0.71 |
| 11–20 | 144 | 1.0 | 1.44 |
| 21–40 | 108 | 2.0 | 2.54 |
| > 40 | 22 | 2.0 | 3.36 |
| all | 350 | **1.0** | 1.74 |

20.6 % of pairs are exact and 78.9 % are within 2 characters; the median relative error is 8.3 % of N. So interpolation is not the
bottleneck. On the actual candidates where the ORACLE chose to split (15 at d_min 0.5, median N = 12), the time-proportional index
at the *Nemotron* change point is a median of 2 characters (mean 2.13) from the ORACLE-best index. That residual includes Nemotron's
change-point error. Files: `interp_reference_pairs.csv`, `ORACLE_candidates.csv`.

## Step 3: not run

The gate failed (0.17 / 0.13 pp < 0.5 on both tracks), so under the pre-registered plan the reference-free TP / snap grid, its LOSO
and the `hyps/moss-reseg__*` directories were not produced. The two ORACLE hyps directories the ceiling code wrote as a by-product were
deleted, to keep to "hyps only if step 3 runs". They can be regenerated with `python -m mtasr.ensemble.reseg ceiling`. The `run`
command exists in `reseg.py` but was never executed.

## Interpretation

* **Sequential two-speaker MOSS segments are rare.** MOSS already ends a segment at almost every speaker turn. Median segment
  duration is 1.0–2.3 s (20260909-6: 1.0 / 1.3 s). Only 75 of 3515 segments contain two mapped Nemotron speakers each alone for
  ≥ 0.5 s, in any order. After the order, overlap (< 20 %) and label conditions, 43 remain at d_min 0.5 (2.4 % / 1.5 % of characters)
  and 5 at d_min 1.2.
* **So the 1.5–1.9 pp of paired attribution error is mostly not of this kind.** Text under the wrong speaker comes from whole
  segments with the wrong label (handled by relabelling, already exploited) or from overlapped speech, where one MOSS segment
  carries words of two simultaneous speakers. Neither is a sequential A-then-B segment, so there is nothing for a split at a
  change point to fix. This agrees with the round-4 M2 finding: clean single-speaker masks give accurate labels but no cpCER gain.
* The only place with a consistent effect is 20260909-6_D1, the session where MOSS smeared P015: three long candidates, correct
  moves, −0.49 pp on that recording. It is too little and too local to clear the gate, and as a single recording's in-sample effect
  it would not survive LOSO-style scrutiny either.
* Character interpolation is accurate to about 1–2 characters, so a finer timing model would not raise the ceiling much. The
  ceiling is limited by how few candidates there are, not by where the text is cut.

## Files

`ceiling.csv` (summary), `ceiling_per_recording.csv`, `results.csv` (per recording × row, ORACLE rows marked), `ORACLE_candidates.csv`
(per-candidate local errors, k_TP vs k_ORACLE), `interp_reference_pairs.csv`, `ceiling_meta.json`. Log: `logs/phase2/reseg_ceiling.log`.
Code: `mtasr/ensemble/reseg.py` (`diar_guided.py` and `reattr2.py` were imported, not modified). CPU only, under 1 min (ceiling_meta.json: 4.9 s with cached scores).
