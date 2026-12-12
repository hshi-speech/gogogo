# R2-D — MOSS forced-speaker continuation for overlap recovery (KILLED)

Dev analysis on 20260915-6_D1 (complete) and 20260909-6_D1 (complete). The other four recordings were deliberately not run
(the hypothesis is killed). Everything reference-aware here is **ORACLE** (dev-only labelling).
Code: `mtasr/e2e/moss_forced.py` (MOSS venv, forced decoding), `mtasr/ensemble/moss_forced_eval.py` (.venv, analysis).
Raw rows: `raw/<rec>.jsonl`; labelled rows: `continuations.csv`; `feasibility.csv`, `logprob_dist.csv`, `grid.csv`,
`results.csv`, `summary.csv`. No hyps were written (`--no-write`).

## Format finding
There is no literal `[start]` token. MOSS emits every segment as
`"[<start ts>]" "[S" "0" <digit> "]" <text> "[<end ts>]"` (token ids `[S`=42474, `0`=15, digits 1–9 = 16–24, `]`=60),
so the start timestamp comes **before** the speaker tag and the speaker is decided by one digit token after the fixed
prefix `[S0` (verified on all 359 / 938 segments). Forcing point = prompt + cached greedy ids through `[S0` of segment i;
then forced digit, `]`, greedy decoding until an end timestamp `[dd.dd]` is decoded (or EOS / 80 new tokens).
Forced-token log-prob = log p(digit) at that point; continuation log-prob = mean over text tokens.

Mechanics: one KV cache (pre-allocated buffer, roll-back = length pointer, no copies); prompt (audio) prefilled in one shot,
original generated tokens teacher-forced one at a time (chunked teacher forcing gave 2/25 sanity mismatches → not used).

## Sanity check (force the ORIGINAL speaker → must reproduce the original segment text + end timestamp)

| rec | checked | exact | note |
|---|---|---|---|
| 20260915-6_D1 | 359 | 352 (98.1 %) | 7 mismatches, all very long segments (> 50 chars) diverging late (bf16 near-ties, e.g. 记的→记着) |
| 20260909-6_D1 | 938 | 938 (100 %) | |

## Classification of the alternative-speaker continuations (reference-free)
Alternatives = every other MOSS speaker with ≥ 1 % of hyp chars (20260915-6_D1: S01–S04 → 3 per segment;
20260909-6_D1: S02–S04, S01 has 0.04 % → 2 per segment). A = rapidfuzz ratio ≥ 0.8 to the original segment (or contained
in it) = label ambiguity; B = ≥ 0.8 to / contained in another segment starting within ±10 s (echo); C = novel; E = empty.

| rec | alternatives | A | B | C | E | C chars | median log p(forced digit) A / C | median mean text-token log-prob A / C |
|---|---|---|---|---|---|---|---|---|
| 20260915-6_D1 | 1077 | 1000 (92.9 %) | 29 | 48 (4.5 %) | 0 | 222 | −19.6 / −14.9 | −0.07 / −0.33 |
| 20260909-6_D1 | 1877 | 1655 (88.2 %) | 94 | 128 (6.8 %) | 0 | 548 | −8.5 / −6.0 | −0.09 / −0.32 |

Forcing a different speaker almost always reproduces the original words under the new label: with the audio position
fixed, MOSS transcribes the same dominant speech regardless of the speaker tag. Several B rows are correct reference
speech of the forced speaker, but they are *look-ahead* (the speaker's next turn, which MOSS emits later anyway), not
recovered overlap.

## ORACLE feasibility (labels against the best anchor `moss-reattr__split+centroid-m0.05-nonovlonly`)
S_y → anchor label (majority of S_y's segments via provenance.orig_speaker) → reference speaker through the anchor's cpCER
assignment. Correct = char-sim(continuation, that reference speaker's chars within [start − 1 s, end + 1 s]) ≥ 0.6.
Missing = the anchor's unpaired deletions in overlapped reference speech (error_budget definitions).
Recall = missing chars aligned (Levenshtein equal ops) to C continuation chars.

| rec | prec C | prec C (char-weighted) | prec C (any ref speaker) | C chars aligned to ref | missing ovl chars | recall (any C) | recall (correct C) | AUC lp_forced / mean_lp / length (correct vs wrong C) |
|---|---|---|---|---|---|---|---|---|
| 20260915-6_D1 | 2.1 % (1/48) | 0.5 % | 10.4 % | 6.8 % | 923 | 0.76 % | 0.11 % | 0.77 / 0.53 / 0.24 (1 positive) |
| 20260909-6_D1 | 2.3 % (3/128) | 3.1 % | 7.0 % | 17.2 % | 1182 | 1.61 % | 0.00 % | 0.56 / 0.76 / 0.67 (3 positives) |
| pooled | 2.3 % (4/176) | 2.3 % | 8.0 % | 14.2 % | 2105 | 1.24 % | 0.05 % | 0.57 / 0.70 / 0.56 |

AUCs rest on 1–4 positive examples and are not interpretable. Log-prob distribution for C (pooled): forced-digit median
−8.2 (wrong, n = 172) vs −6.8 (correct, n = 4); mean text log-prob −0.32 vs −0.20 (`logprob_dist.csv`).
(Any-class "recall" is 18.6 % / 11.2 %, but it comes from class A duplicates — 25k / 12k inserted chars — aligning
by chance; it is not recovered speech.)

**Kill criterion** (ORACLE recall of missing overlapped chars < 15 % or precision < 50 %): recall 0.8 % / 1.6 %,
precision 2.1 % / 2.3 % → **KILLED** on both recordings, by more than an order of magnitude on each axis.

## Harvesting (for completeness; 2 recordings only, D1)
Grid over log p(forced digit) ≥ {−∞, −12, −8, −6, −4, −3, −2, −1}, mean text log-prob ≥ {−∞, −1.5, −1, −0.7, −0.5,
−0.35, −0.2}, min length {1, 2, 4, 6, 10} + "none"; dedupe of same-speaker overlapping near-identical inserts.
"LOSO" with two recordings = choose on one session, apply to the other.

| anchor | variant | 20260909-6_D1 | 20260915-6_D1 | mean | inserted segs / chars |
|---|---|---|---|---|---|
| MOSS greedy | as is | 64.25 | 20.23 | 42.24 | – |
| MOSS greedy | in-sample best (lpf ≥ −1, mlp ≥ −0.2, len ≥ 6) | 64.20 | 20.23 | 42.21 | 1 / 9 |
| MOSS greedy | leave-one-session-out | 67.00 | 20.23 | 43.62 | 59 / 288 |
| MOSS greedy | ORACLE gate (correct C only) | 64.22 | 20.23 | 42.23 | 4 / 18 |
| best anchor | as is | 54.15 | 20.23 | 37.19 | – |
| best anchor | in-sample best | 54.09 | 20.23 | 37.16 | 1 / 9 |
| best anchor | leave-one-session-out | 56.30 | 20.23 | 38.27 | 59 / 288 |
| best anchor | ORACLE gate | 54.19 | 20.23 | 37.21 | 4 / 18 |

ORACLE ceiling ≈ 0 pp (even correct continuations are too short / misaligned to reduce cpCER); the in-sample gain
(−0.03) is a single 9-char segment; transfer across sessions hurts (+1.1 to +1.4 pp).

## Cost
GPU (shared with TagSpeech ~16 GB and another MOSS job): 20260915-6_D1 847 s for 1436 continuations (0.59 s each,
42k new tokens); 20260909-6_D1 1070 s for the resumed 2490 continuations (0.43 s each) + ~2 min before the restart;
≈ 0.1–0.25 s per continuation with an idle GPU. Prompt prefill ≈ 1–2 s. Peak VRAM 6.38 GB / 7.56 GB.
Incident: in the first (multi-recording) process the 20260915-6_D1 cache was kept alive by closures, so 20260909-6_D1
started with a **11.56 GB** peak (over the 8 GB budget) for ~2 min; the process was stopped at 06:12 and the run resumed
one recording per process (fixed in the code: closures deleted after each recording). The remaining four recordings were
not started (sweep stopped cleanly after 20260909-6_D1).

## Verdict
**R2-D killed.** In MOSS the speaker tag does not steer which voice is transcribed: forcing another speaker at a segment
start yields the same words (88–93 %), look-ahead echoes, or short novel fragments that are almost never the forced
speaker's speech (precision ~2 %), recovering ~1 % of the anchor's missing overlapped chars. The heavy-overlap session
20260909-6 differs only in that MOSS is far less certain about the speaker there (17 % of alternatives have
log p(digit) > −3 vs 1.8 % on 20260915-6), which is consistent with F16 (variants differ in labels, not text) — the
uncertainty is about *who*, not about *what else was said*.
