# R13-A pre-registration — more independent voters for the fusion on S

> **AMENDMENT (2026-12-12 ≈ 15:30 JST, on resuming; written before any fusion / dev number of this experiment was computed
> and before the remaining caches existed).** Since the pre-registration the adopted best changed to R14-A
> `hyps/moss-r14a__V7-F2-w3` (V6 + VibeVoice-ASR v2 as 7th voter, weight 1, MOSS w3; D1 31.27 / R1 31.49 in-sample,
> family LOSO 31.29 / 31.54; per recording D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95). Consequently:
> - **Base:** V7 (= V6 + `VV_raw`, VibeVoice abstaining exactly as in `r14.vv_info`) replaces V6. Voter sets:
>   **V7** (reproduction check only: `V7-F2-w3` must reproduce `moss-r14a__V7-F2-w3`), **V7L** = V7+LLM = V7 + FL × {raw,
>   tse, sep}, **V7M** = V7+MOSSc = V7 + MO × {tse, sep}, **V7A** = V7+all = V7 + FL × 3 + MO × 2 (replacing V9 / V8m / V11).
>   Voter order: V6, VV, then FL, MO.
> - **Configs** (8, renamed one-to-one): `V7L-F2-w{3,4}`, `V7M-F2-w{3,4}`, `V7A-F2-w{3,4}`, `V7A-F1-n{2,3}`. F1 at V7A:
>   groups FR / QW / FL as pre-registered (≥ 2 of 3 versions), MO 2 of 2, plus **VV as a fifth group that supports iff
>   it gives the option** (it has a single version); n ≥ 2 / ≥ 3 of these 5 groups.
> - **Families** F2-V7L, F2-V7M, F2-V7A, F1-V7A (tie order F2-V7M, F2-V7A, F2-V7L, F1-V7A, as pre-registered); gate
>   unchanged (pooled precision ≥ 0.55).
> - **Adoption rule:** family LOSO ≤ **31.29 (D1) and ≤ 31.54 (R1)** and no recording worse than
>   `moss-r14a__V7-F2-w3` by > 0.3 pp.
> - **Descriptive additions:** VV added to the per-voter CER and Jaccard tables (pairs with VV on its covered segments
>   only, VV abstention = empty text in the all-S CER); precision-by-support for V7 / V7L / V7M / V7A, and at V7A the
>   precision of the top option by k7 (support among the 7 V7 voters) with vs without FL (resp. MO) agreeing, as R14-A
>   did for VV.
> - **GPU:** the remaining caches (MOSS tse × 2, sep × 3; FireRed-LLM raw × 2, tse × 3, sep × 3 recordings — fewer were
>   complete than the resume brief assumed) are decoded with the pre-registered settings, one recording per process.
> Everything else below is unchanged.

Written 2026-12-12 13:40 JST, before any new ASR output (FireRedASR2-LLM or MOSS on crops) existed and before any number
of this experiment was computed. Known beforehand: all R10-A / R12-A numbers (v6 / v8 precision tables, scores).

**Anchor / adopted best** = `hyps/moss-fefuse__v6-F2-w3` (D1 31.30 / R1 31.62 in-sample; family LOSO 31.43 / 31.74;
per recording D1 28.34 / 46.79 / 18.76, R1 27.55 / 52.32 / 14.99). All configs below *replace* the v6-F2-w3 text on S
(they are computed from the same MOSS base text of `moss-asrens2__ovldom__B-dom80` on S, with V6 ⊂ every voter set);
every segment outside S stays as in the adopted best. D1 and R1 independent tracks, never combined; parameters shared
across tracks; LOSO = hold out one session (both devices), choose on the other 4 recordings by mean cpCER
(`clean_seg_asr.loso_shared`, ties → config order as listed). cpCER only via `p2score` / `scripts/score_systems.py`.
References only in ORACLE/dev rows. Code `mtasr/ensemble/fe_fusion2.py` (reuses `fe_fusion` / `ovl_retx` / `asr_ens`
unchanged). No training.

## Segment set
S = R10-A set (1,248 segments), restricted to the 1,238 extracted segments (as in R12-A; the 10 segments of
20260915-6_D1 without enrolment keep the anchor text).

## New voters (GPU, decoded once, no tuning)
- **FL × {raw, tse, sep}**: FireRedASR2-LLM (`clean_seg_workers/fireredasr2llm_worker.py`, documented default:
  beam 3, repetition penalty 3.0, bf16, batch 1) on the same crop items as R10-A (`ovl_retx.asr_items`: raw =
  anchor segment ± 0.3 s from the 16 kHz recording; tse / sep = `results/phase2/ovl_retx/audio/{tse,sep}/<rec>/<i>.wav`).
  Cache `results/phase2/ovl_retx/asr/<version>/fireredasr2llm/<rec>.json`.
- **MO × {tse, sep}**: MOSS-Transcribe-Diarize re-decoding the TSE and sep crops (`mtasr/e2e/moss_crops.py`: same model,
  revision and official default prompt as `moss_transcribe.py`, official `generate_transcription`, greedy, bf16). The
  output's timestamps and speaker tags are stripped and **all** speakers' text is concatenated in output order to plain
  text (the crop is supposed to hold one speaker; no speaker selection). Cache `.../asr/<version>/moss/<rec>.json`.
  MOSS on the raw crop is not a voter (it is close to a re-decode of the same audio, F13 / F25).

## Voter sets
- **V6** = FR × {raw, tse, sep} + QW × {raw, tse, sep} (adopted; re-run as a reproduction check only, w3 must reproduce
  `moss-fefuse__v6-F2-w3`).
- **V9** = V6 + FL × {raw, tse, sep}.
- **V8m** = V6 + MO × {tse, sep}.
- **V11** = V6 + FL × 3 + MO × 2.
Voters are star-aligned to the MOSS base characters (`asr_ens.align`), as in R12-A.

## Descriptive (dev, ORACLE target; reported for every voter, regardless of any gate)
1. **Per-voter segment CER on S** = Σ Levenshtein(voter text, own-speaker reference in [start, end]) / Σ |ref|
   (`ovl_retx.oracle_targets(key, 0.0)`, R10-A definition), pooled and per recording; MOSS anchor text included.
2. **Pairwise error overlap.** Each text (MOSS + 11 voters) is aligned to the reference target per segment
   (Levenshtein editops). Error set of a text = {(seg, ref position, hyp char or "" for deletion)} ∪
   {(seg, gap position, inserted char)}. Primary: **J_same** = Jaccard of the error sets (both make the *same* wrong
   output at the same place — the errors that reinforce each other in a vote). Secondary: **J_pos** = Jaccard of the
   erroneous reference positions / gaps regardless of the hyp char. Pairwise matrix over the 12 texts.
3. **Precision-by-support table per voter set** (V6, V9, V8m, V11): top non-MOSS option per slot / gap and its support
   k (number of voters), precision (changed − net) / (2·changed) of applying exactly the k-support edits, == k and ≥ k,
   per recording and pooled, split by edit type (R12-A definition). Additionally, for V11, the same table by the number
   of distinct **ASR groups** (FR, QW, FL, MO; a group supports if ≥ 1 of its voters gives the option) behind the top
   option, and the precision of the top option by group pattern (which groups support).

## Configs (fixed; 8 in total)
- **F2 weighted char-ROVER** `asr_ens.vote(MOSS, voters weight 1, w_anchor = w, k_min = 1, sub_only = False)`, w ∈ {3, 4}:
  `V9-F2-w3`, `V9-F2-w4`, `V8m-F2-w3`, `V8m-F2-w4`, `V11-F2-w3`, `V11-F2-w4` (6 configs).
- **F1 cross-front-end + cross-ASR agreement at V11**: an ASR group *supports* a non-MOSS option (substitution, deletion
  or inserted string) at a slot / gap iff ≥ 2 of its crop versions give exactly that option (FR, QW, FL: ≥ 2 of 3; MO:
  2 of 2). The option is applied iff ≥ n groups support it; if several options qualify, the one with most supporting
  voters (ties → lexicographic). `V11-F1-n2` (≥ 2 of the 4 groups), `V11-F1-n3` (≥ 3 of the 4 groups) (2 configs).

**Gate**: system scoring and LOSO only for configs with pooled per-config precision (dev) ≥ 0.55.
**Families** (LOSO over each family's gated configs): F2-V9 {w3, w4}, F2-V8m {w3, w4}, F2-V11 {w3, w4}, F1-V11 {n2, n3}.
Also an all-gated-configs LOSO (reported, not an adoption candidate). Hyps `hyps/moss-fefuse2__<cfg>` and
`hyps/moss-fefuse2__loso-<family>`.

## Adoption rule
A family's LOSO composite replaces the adopted best only if family-LOSO ≤ 31.43 (D1) **and** ≤ 31.74 (R1) and no
recording is worse than the adopted best `moss-fefuse__v6-F2-w3` by > 0.3 pp. If several families qualify, the lowest
mean (D1 + R1) / 2 LOSO; ties → order F2-V8m, F2-V11, F2-V9, F1-V11 (fewest new GPU passes first). No family extension,
no new config, no change of the voter text post-processing after seeing results.

## Reported per gated config
In-sample and LOSO cpCER per recording and per track, Δ vs adopted best per recording, S / I / D rates, changed
characters (sub / ins vs anchor), ORACLE precision; GPU minutes per new voter group.
