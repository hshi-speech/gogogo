# R17 pre-registration — (A) nested-greedy search over the fusion space; (B) multi-front-end fusion on dom80

Written 2026-12-12 15:45, before any R17 search score, dom80 voter CER, precision or system score existed. Numbers
computed before writing: voter coverage per class (reference-free, below), the reproduction check of the adopted
configuration (0 segment mismatches vs `hyps/moss-r14a__V7-F2-w3` on all 6 recordings) and the fast-scorer
verification (below). Known beforehand: all ledger rows up to R16 (in particular R12-A, R14-A, R15 — P1 voters on S
gave 31.25 in-sample but failed LOSO; FireRedASR2-LLM as an extra clean voter failed, F30). R13-A (fe_fusion2, another
agent, FL / MOSS-crop voters on S) results were not seen.

**Adopted best** `hyps/moss-r14a__V7-F2-w3`: D1 31.27 / R1 31.49 in-sample, LOSO **31.29 / 31.54**; per recording
D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95. **Adoption rule**: honest (nested / family-LOSO) composite ≤ 31.29
(D1) and ≤ 31.54 (R1), and no recording of that composite worse than the adopted best by > 0.3 pp.
Protocol: D1 and R1 independent tracks, never combined at inference; one parameter set shared by both devices;
LOSO = hold out one session (both devices), select on the other 4 recordings by the mean of the D1 mean and the R1
mean. References only in dev rows, in the fold-internal search objective (training recordings only) and in the scorer.
No training. Code `mtasr/ensemble/r17.py` (library reuse, nothing modified). No family / search space is extended after
results are seen.

## Classes, base text, voters

Classes per recording (as `pipeline_fusion.classes`): **C** = clean anchor segments ≥ 1 s (584), **D** = overlapped
segments ≥ 1 s with one Nemotron speaker alone on ≥ 80 % of frames (477), **S** = remaining overlapped segments ≥ 1 s
with extracted crops (1,238). Base = MOSS characters of the round-4 anchor
`moss-diarg__nemotron3__beam2__M3-diar+c0.05` (identical to the B-dom80 text on S). Labels / times never change.
Fusion = `asr_ens.vote(base, [(fill, ins, w_v)], w_anchor, k_min = 1, sub_only)` with every present voter of weight
w_v > 0 star-aligned to the base (`asr_ens.align`); a voter abstains on a segment where it has no text (FR / QW on C / D:
missing = empty text, as in the adopted rule; they are complete anyway). Ops: `full` = substitutions + agreed
insertions / deletions (sub_only = False, adopted), `sub` = substitutions only (sub_only = True).

Voter pools (coverage = share of the class's segments where the voter does not abstain; all caches complete, no
voter excluded — MOSS-crop and FireRed-LLM tse/sep caches finished 15:40):

| class | voters (coverage) |
|---|---|
| C (8) | FR-raw 1.00, QW-raw 1.00, FL-raw 1.00 (FireRedASR2-LLM, pad 0.2), SA 1.00 (Step-Audio-2-mini), VV 0.72 (VibeVoice v2, Nemotron-mapped), P1-FR 0.89, P1-QW 0.89 (Nemotron-segmented cascade), P2 0.91 (chunk600-nemolink MOSS) |
| D (7) | FR 1.00, QW 1.00, FL 1.00, VV 0.77, P1-FR 0.94, P1-QW 0.94, P2 0.91 |
| S (17) | FR × {raw, tse, sep} 1.00, QW × {raw, tse, sep} 1.00, VV 0.57 (r14 mapping), FL × {raw, tse, sep} 1.00, MO × {tse, sep} 1.00 (MOSS re-decoding the crops), P2 0.83, CSS-FR 1.00, CSS-QW 1.00, P1-FR 0.80, P1-QW 0.80 |

## R17-A — nested-greedy search

Configuration = per class: a weight w_v ∈ {0, 1, 2} for every voter of the class pool, anchor weight
w_a ∈ {1.5, 2, 3, 4}, ops ∈ {full, sub}. Start = adopted configuration (C, D: FR = QW = 1, others 0, w_a 1.5, full;
S: FR/QW × raw/tse/sep = VV = 1, others 0, w_a 3, full). **Move** = change one voter weight, or one class's anchor
weight, or one class's op set (76 single moves per step). **Objective** on a set of training recordings:
J = (mean D1 cpCER + mean R1 cpCER) / 2. **Search** (steepest-descent greedy, forward and backward by construction
since weights can go up or down): at each step evaluate every single move; a move is acceptable if it lowers J by
≥ 0.02 pp and does not raise the D1 mean or the R1 mean; take the acceptable move with the lowest J (ties → move
order: class C, D, S; within a class voters in pool order with weights 0, 1, 2, then anchor weights in grid order,
then ops); stop when no move is acceptable or after 40 accepted moves.

- **Nested LOSO (the honest number)**: for each held-out session s, run the search on the 4 recordings of the other
  two sessions, apply the fold's final configuration to both recordings of s; the 6 held-out outputs form
  `hyps/moss-r17a__nested`. This is the estimate compared with the rule.
- **In-sample optimum**: the same search on all 6 recordings → `hyps/moss-r17a__insample`. Selection bias of the search
  = in-sample score − nested score (per device). If the nested estimate passes the rule, the deployable system is the
  in-sample configuration (the search applied to all data), quoted with the nested estimate.
- **Control**: the identical procedure with the pool restricted to the 7 adopted voters on S and FR / QW on C / D
  (weights, anchor weights and ops only) → `hyps/moss-r17a__ctl-nested`, `hyps/moss-r17a__ctl-insample`.
- Search objective via a fast exact cpCER (Hungarian over Levenshtein with unassigned options, as
  `fusion.cpcer_hungarian`); verified before this document was written against `p2score` (meeteval cpWER) on 6
  systems × 6 recordings (adopted, v6, B-dom80, round-4, pf2 S-V7+P1-w3, r16a N-k4): max |diff| 7e-15 pp
  (`results/phase2/r17/verify_fast_scorer.json`). All reported numbers re-scored with `p2score` /
  `scripts/score_systems.py` (`results/phase2/r17/scored/`).
- Reported: trajectory per fold (move, J, D1, R1, number of acceptable moves), per-fold and in-sample configurations,
  nested composite D1 / R1 with per-recording numbers and S / I / D, control, selection bias, whether the adopted
  configuration is a local optimum (number of acceptable first moves on all 6 recordings), voter groups the folds agree on.

## R17-B — multi-front-end fusion on the dom80 class

D (477 segments): crops ± 0.3 s (`ovl_retx._crop_bounds`), WeSep BSRNN TSE with the segment's own speaker's
enrolment (`ovl_tse.enrol_segments`, ≤ 40 s, `_tse_long` windows) and MossFormer2 two-speaker separation with the
stream chosen by ERes2Net-aug cosine to the enrolment (gain-matched), exactly the `ovl_retx.cmd_extract` code path on
the new set (`results/phase2/r17/audio_dom80/`); FireRedASR2-AED and Qwen3-ASR on raw / tse / sep
(`results/phase2/r17/asr_dom80/<v>/<model>/`); VibeVoice v2 mapped as in R14-A / R15 (`pipeline_fusion.pipe_cand('P3')`,
abstains where uncovered). Segments whose speaker has no enrolment: tse / sep voters abstain.

**Family (fixed, 4 configs, tie order as listed)**: `D6-w2`, `D6-w3`, `D7-w2`, `D7-w3` — D text = `asr_ens.vote(MOSS,
voters weight 1, w_a ∈ {2, 3}, k_min 1, full ops)` over the 6 crop voters (D6) or 6 + VibeVoice (D7); C and S exactly
as adopted (rover3w1.5-L1, V7-F2-w3). Hyps `hyps/moss-r17b__<cfg>`, family LOSO composite `hyps/moss-r17b__loso`
(`clean_seg_asr.loso_shared`). No dev gate (dev reported descriptively).
**Dev (ORACLE)**: per-voter segment CER on D vs the own-speaker reference in [start, end] (`pipeline_fusion.oracle_own(k,
0)`); precision of the top non-MOSS option by voter support k (`fe_fusion.top_edits`) and of each config's change,
precision = (changed − net) / (2·changed) with **plain Levenshtein** on [start, end] (F34; not the semi-global measure),
plus the cpCER-implied change vs the adopted system. Verdict: family LOSO vs the adoption rule, per recording.
