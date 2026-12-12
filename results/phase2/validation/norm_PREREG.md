# Normaliser-sensitivity analysis — pre-registration (V-4)

Written 2026-12-12 before any variant was scored. Dev-only analysis on the 3 EAR-1 dev sessions × D1/R1;
references are used for this analysis only; no system is modified. Code: `mtasr/ensemble/norm_sensitivity.py`.

## Scoring

For every variant the per-utterance texts of reference *and* hypothesis are transformed with the same
function into a character list, the utterances of each speaker are concatenated in start-time order
(exactly as `mtasr.evaluate.compute_cpcer`), and `meeteval.wer.cp_word_error_rate` is called on
space-joined characters. Neither `mtasr/textnorm.py` nor the scorer is changed. Sanity gate: N0 must
reproduce the cpCER of `mtasr.ensemble.score` / `results/phase2/final/results.md` to 1e-9 on every
(system, recording); otherwise the analysis stops.

## Variants

Let `base(t)` = strip SenseVoice tags → NFKC → lowercase → keep only Unicode L*/N* characters
(= `mtasr.textnorm.normalize`).

| id | definition |
|---|---|
| N0 | `base` (project default) |
| N1 | `base` + remove all punctuation/whitespace. `base` already keeps only L*/N* characters, so N1 ≡ N0 by construction; it is scored anyway and must be identical (reported as a check). |
| N2 | N1, then delete every 儿 that is not the first character of the normalised utterance (erhua-agnostic; applies to 女儿/儿子-internal 儿 too, symmetrically on both sides) |
| N3 | N1, then delete every 哈, 呵, 嘿 character (runs of any length; laughter / interjection-agnostic) |
| N4 | standalone fillers removed on the raw text first: after tag stripping + NFKC + lowercase, the text is split on maximal runs of non-L*/N* characters (punctuation, whitespace); a token consisting only of the characters 嗯 啊 哦 呃 额 (any length, e.g. 嗯嗯) is deleted; then `base`. Fillers inside a token (e.g. 好啊) are kept. |
| N5 | N4's raw filler removal, then `base`, then N3's deletion, then N2's deletion (most lenient) |
| N6 | N1, then an Arabic digit that has no Arabic-digit neighbour in the normalised utterance is mapped to its Chinese numeral (0→零 1→一 2→二 3→三 4→四 5→五 6→六 7→七 8→八 9→九). Multi-digit numbers are left alone: 15 vs 十五 has no simple reversible character rule (positional 十/百), so that part of digit unification is skipped. |
| N7 | strict control: tag stripping + lowercase + keep L*/N*, **without NFKC** (full-width/half-width forms kept distinct) |

## Systems (9)

`moss_transcribe_diarize`, `moss__beam2`, `moss-diarg__nemotron3__beam2__M3-diar+c0.05` (R4),
`moss-asrens2__ovldom__B-dom80` (R7), `moss-fefuse__v6-F2-w3` (R12), `moss-r14a__V7-F2-w3` (R14),
`moss-r18__compose-insample` (R18, adopted), `nemo-cascade__fireredasr2`, `doverlap-S1-exclusive__sensevoice__none`.

## Outputs and decision quantities

- macro cpCER (unweighted mean over the 3 sessions) per device and per recording cpCER for every (variant, system).
- (a) band of the adopted system = max − min of its macro cpCER over N0–N7 (per device); also over N0–N6 (lenient-only, excluding the strict control).
- (b) Kendall tau-b between each variant's ranking of the 9 systems and N0's (per device); per-step Δ macro
  cpCER under each variant for R4→R7, R7→R12, R12→R14, R14→R18 and MOSS→R18; a step's sign is "preserved"
  if it is < 0 under every variant. A step whose |Δ| under N0 is below the largest |Δ change| across variants is flagged as normaliser-fragile.
- (c) per recording: Δ cpCER of N2, N3, N4, N6, N7 vs N0 for MOSS and for the adopted system, plus the
  per-convention character counts (儿, 哈/呵/嘿, standalone fillers) in reference vs hypothesis; the
  convention with the largest |Δ| per session is named.
- (d) recommendation of what to request from the official scorer.
