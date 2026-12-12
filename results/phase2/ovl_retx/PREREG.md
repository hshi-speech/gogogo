# R10-A pre-registration — re-transcribe the anchor's own two-speaker overlapped segments with TSE / separation + FireRed / Qwen3 agreement

Written 2026-12-12 before any segment count, ceiling, extraction, ASR or score of this experiment was computed.

Anchor = adopted best `hyps/moss-asrens2__ovldom__B-dom80` (D1 31.81 / R1 31.99, LOSO identical; per recording
D1 28.88 / 47.51 / 19.05, R1 27.90 / 53.06 / 15.01). Segment times and labels are those of the round-4 text anchor
`moss-diarg__nemotron3__beam2__M3-diar+c0.05` (index i identical). D1 and R1 are independent tracks; parameters shared;
LOSO = hold out one session (both devices), pick the config with the lowest mean cpCER over the other 4 recordings
(ties → family order) (`clean_seg_asr.loso_shared`). cpCER only through `p2score` / `scripts/score_systems.py`.
References are read only by the scorer, the ORACLE ceiling, the ORACLE/dev feasibility table and ORACLE accuracy columns.
Code: `mtasr/ensemble/ovl_retx.py`.

## 1. Segment set S (reference-free)
Anchor segments with duration ≥ 1 s that overlap another anchor segment (`clean_seg_asr.clean_flags` False) and are
NOT in the R7-B dom80 set (`asr_ens2.ovl_targets(key, 0.8)`), i.e. single-dominant Nemotron share < 0.8
(`asr_ens2.dominance`). Disjoint from the adopted text step by construction (checked: anchor text on S == round-4 text).
Reported: count and duration per recording.

## 2. ORACLE ceiling and GATE 1
Each S segment's text := the reference characters of the reference speaker that the cpCER assignment of the anchor
maps to the segment's speaker, inside [start, end] (proportional cut, `ovl_tse.ref_text_in`); unassigned speaker → "".
Score per recording. **Gate 1: continue only if the ceiling improves the anchor by ≥ 1.0 pp (mean over sessions) on
at least one track.**

## 3. Enrolment
Per anchor speaker s (Hungarian-mapped to Nemotron column k, `ovl_tse.nemo_map`): anchor segments of s ≥ 1 s on which
exactly one Nemotron speaker, k, is active on ≥ 90 % of frames, longest first, concatenated up to 40 s
(`ovl_tse.enrol_segments`, 16 kHz). ERes2Net-aug (`reattr2.ERes2NetAugEmbedder`) embedding of the enrolment.
Speakers without enrolment: their S segments keep the anchor text (counted).

## 4. Extraction (crop = [start − 0.3, end + 0.3] s, 16 kHz mixture)
- `tse`: WeSep BSRNN + ECAPA (`tse.wesep.WeSepTSE`, `envs/wesep_model`), enrolment waveform of the segment's own speaker.
- `sep`: MossFormer2_SS_16K 2-speaker separation of the crop (`separation.mossformer2`), the stream with the higher
  ERes2Net-aug cosine to the own enrolment kept (least-squares gain to the crop).
- `raw`: the unprocessed crop.
- "Other speaker" of a segment: anchor speaker (≠ own) of the overlapping anchor segment with the largest time overlap;
  if it has no enrolment → none. Leakage diagnostic: ERes2Net-aug cosine of each output (tse/sep/raw) to own vs other
  enrolment; reported as means and share with cos_own − cos_other ≥ 0.1.

## 5. ASR and feasibility (dev) — GATE 2
FireRedASR2-AED and Qwen3-ASR-1.7B (existing workers, own venvs, `asr_ens.WORKER_BATCH`) on each version; caches
`results/phase2/ovl_retx/asr/<version>/<model>/<rec>.json`.
Target (ORACLE/dev) for a segment = own-speaker reference chars (as in §2). Feasibility table per session, per device
and pooled: segment CER = Σ Levenshtein(text, target in [start, end]) / Σ |target| for MOSS (anchor text) and FR / QW on
raw / tse / sep. Agreement (per version): FR and QW are each Levenshtein-aligned to the MOSS characters
(`asr_ens.align`); an **agreed substitution** = slot where both give the same character ≠ MOSS's (deletions excluded);
an **agreed insertion** = gap where both insert the same non-empty string. Agreement rate = agreed-substitution slots /
MOSS chars. **Agreement precision** = per segment apply all agreed substitutions (resp. insertions) to the MOSS text,
error = semi-global edit distance (`clean_seg_asr.semiglobal`) to the own-speaker reference chars in [start − 1, end + 1];
precision = (changed − net) / (2 · changed), summed over segments (the R6-B / R7-B O_acc formula, with the own speaker's
reference instead of all speakers'). Also reported with the R6-B/R7-B all-speaker window target (comparability).
**Gate 2: run §6 only if, on `tse` or `sep`, the pooled (all 6 recordings) agreement precision of agreed substitutions
(own-speaker target) is ≥ 0.55.** Otherwise write the table and stop.

## 6. Family (8 configs, fixed order) — on S only, all other segments = anchor
Voting = `asr_ens.vote` star alignment on the MOSS backbone, MOSS weight 1.5, FR 1, QW 1 (a non-MOSS option needs
both voters):
1. `tse-sub`: substitutions only (`vote(..., sub_only=True)`), FR/QW from `tse` audio;
2. `tse-subins`: substitutions + insertions where both agree (deletions never applied);
3. `sep-sub`; 4. `sep-subins`: the same on `sep` audio;
5. `tse-sub-cos`; 6. `tse-subins-cos`: as 1/2, applied only on segments whose `tse` output has
   cos_own − cos_other ≥ 0.1 (no other speaker → gate passes);
7. `sep-sub-cos`; 8. `sep-subins-cos`: as 5/6 with the `sep` output's cosines.
Reported: in-sample and family-LOSO per recording, cpCER with S/I/D rates, changed and inserted characters,
ORACLE accuracy (own-speaker target as §5 and `asr_ens.oracle_changes`), speaker-agnostic CER of the output.
Hyps `hyps/moss-ovlretx__<cfg>` and `hyps/moss-ovlretx__loso`.

## 7. Adoption rule
The family-LOSO composite replaces the adopted best only if LOSO ≤ 31.81 (D1) and ≤ 31.99 (R1) and no recording is
worse than the anchor by > 0.3 pp. The family is not extended after seeing results.

Note: the adopted "rover3w1.5" step (R6-B/R7-B) uses `asr_ens.vote(..., sub_only=False)`, i.e. agreed insertions and
deletions were already allowed there; on S the family above separates substitution-only and +insertion as specified.
