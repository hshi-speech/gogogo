# R6 — ASR-level ensembling on the adopted best (R6-B / R6-C / R6-D)

## Summary and verdicts (pre-registered rule: LOSO ≤ 32.44 / 32.33 on both tracks, no recording worse by > 0.3 pp)

| experiment | LOSO D1 / R1 | worst recording | verdict |
|---|---|---|---|
| **R6-B** clean-segment char-ROVER (FireRedASR2-AED + Qwen3-ASR-1.7B [+ SenseVoice] vs MOSS on the anchor's clean ≥ L s segments) | **32.22 / 32.22** (anchor 32.44 / 32.33; −0.22 / −0.11) | 20260915-6_R1 +0.12 | **ADOPT** → `hyps/moss-asrens__cleanrover__loso` |
| R6-C Nemotron-anchored per-speaker char-ROVER over 13 MOSS decodes (36 configs) | 32.45 / 32.29 | 20260909-6_D1 +0.12 | NOT ADOPTED (D1 +0.01) |
| R6-D chunk600 re-linked by Nemotron, standalone ({link, link+c0.05}) | 34.50 / 32.96 | 20260909-6_D1 +5.15 | NOT ADOPTED |
| R6-D chunk600-nemolink as 14th voter in R6-C (12 configs) | 32.47 / 32.30 | +0.10 | NOT ADOPTED |
| R6-C ∪ P4 (48 configs) | 32.46 / 32.30 | +0.12 | NOT ADOPTED |

The R6-B LOSO composite uses `rover3w1.5-L1` in the folds that hold out 20260909-1 and 20260915-6, and `rover4w2-L2` in the fold that holds out 20260909-6. With all data, `rover3w1.5-L1` is chosen (32.19 / 32.13 in-sample), i.e. a MOSS character is replaced only where FireRedASR2-AED and Qwen3-ASR-1.7B both align a different character (or a deletion/insertion) against it, on segments that overlap no other segment and last ≥ 1 s. Speaker labels and segment times are unchanged. The official scorer (`scripts/score_systems.py`, `scored/`) reproduces every number. Scored with the full metric set, the composite has a lower speaker-agnostic CER (LOSO composite D1 33.48 / R1 31.42, rover3w1.5-L1 in-sample 33.46 / 31.32, vs anchor 33.71 / 31.53) and a lower CER_nonovl (26.40 / 24.96 vs 26.75 / 25.23). DER is identical, so the whole gain is text.

## Interpretation

**R6-B: why it works now when R3-D was killed.** R3-D's feasibility gate was measured on 20260909-1 only. There MOSS really is much better on clean ≥ 2 s segments (beam2 anchor: MOSS 23.2, FireRed 29.4, Qwen 31.4, SenseVoice 37.6). On the other two sessions the gap closes or reverses: 20260909-6: MOSS 32.8 vs FireRed 31.2 / Qwen 33.8; 20260915-6: 17.7 vs 18.3 / 18.7. Pooled over all six recordings the candidates are only 2.6–4.3 pp worse (≥ 2 s: 22.3 vs 24.9 / 26.3 / 31.2), not 7–8 pp. Because their errors are partly independent of MOSS's and of each other's, a character on which two independent general-domain ASRs agree against MOSS is more often right than MOSS. ORACLE change accuracy is about 0.56–0.62 of edit operations: 155 improved vs 112 worsened segments, and a net −103 window errors for rover3w1.5-L1 in-sample. That is modest but consistently positive. Every one of the 8 rover configs improves both track means in-sample at every length threshold (D1 −0.16 to −0.29, R1 −0.05 to −0.20). The segment-level `segagree` rule almost never fires (0–9 segments), as in R3-D. The R3-D by-product failed because it used the much weaker cached Paraformer + SenseVoice (11–27 pp behind MOSS). Caveats: (i) the gain is small, −0.22 / −0.11 pp, about one cpCER point per 400 changed characters. (ii) It loses slightly on 20260915-6_R1 in every rover config (+0.05 to +0.13), where MOSS is closest to perfect. (iii) In the LOSO fold for 20260909-6 the choice switches to rover4w2-L2, which changes only 14–15 segments there. So the S6 gain (−0.14 / −0.12) is small, and most of the effect is on 20260909-1 and 20260915-6_D1. (iv) Two new external models, both Apache-2.0 open weights; benchmark eligibility unverified, as for R3-D. **F20 should be amended:** "candidates 7–8 pp worse" holds for session 20260909-1 only. On all six recordings, two-model character agreement against MOSS is a small but real text gain.

**R6-C: why voting across MOSS decodes stays null even with a reliable speaker frame.** The Nemotron frame did solve the alignment problem it was meant to solve. Every decode's speakers map onto Nemotron speakers: 87–100 % of each decode's characters land on a mapped speaker. On the easy recordings a voter abstains on only 2–14 % of anchor segments. On 20260909-6 it abstains on 23–40 %, because the decodes put those segments on a speaker other than the anchor's Nemotron speaker, i.e. the label lottery (F21) persists there. But where voters do contribute, the texts are near-copies of the anchor (same model, same audio, CER 33.7–34.5). Their disagreements are decoding noise without a quality signal. Substitution-only variants change 290–560 characters, with ORACLE accuracy 0.48–0.52 and net window errors between −18 and +12. This is a coin flip, so cpCER moves by ≤ ±0.06. Insertion/deletion variants are worse in every pool (+0.25 to +0.6 pp): voters insert words from neighbouring or overlapping speech that the anchor correctly left out. Adding the seeds (P1) is safer than adding the views (P2): views change more characters and are as accurate. The pool and weighting choices do not matter beyond ±0.05 for sub-only. This confirms F13 with the attribution confound removed: **MOSS's self-ensemble has no text diversity worth voting on.** It only had label diversity, and the label diversity is now absorbed by Nemotron.

**R6-D: Nemotron fixes chunked MOSS's speaker linking but not its quality gap.** Per-chunk Hungarian co-occurrence onto Nemotron speakers turns the failed chunk600 run (54.67 / 68.94, 5–10 hyp speakers) into a 4-speaker system at 37.44 / 34.90. That is already better than whole-file greedy MOSS (38.72 / 37.83) and beam2 (38.44 / 37.56). With the adopted centroid step it reaches 34.50 / 32.96. So F12's diagnosis is confirmed: chunked MOSS only lacked a global speaker frame. It stays behind the anchor (−2.06 / −0.63), mostly on 20260909-6_D1 (53.15 vs 48.00). There the anchor's M3 split creates a new speaker from Nemotron's P015 channel, which per-chunk Hungarian linking can only approximate. Its text is also slightly worse (CER 34.33 / 31.74 vs beam2 33.71 / 31.53). As a 14th voter in R6-C it adds nothing (32.47 / 32.30). Its text differs from whole-file decoding at chunk edges, but not in a direction voting can exploit: changes are ≈ 0.50–0.52 accurate (net −3 to −17 window errors over ≈ 450–1500 changed characters). No `moss__chunk300` exists, so the chunk300 arm was not run.

**Overall.** ASR-level ensembling helps only with genuinely different text sources. Two independent general-purpose ASRs that agree with each other against MOSS on clean segments give a small, pre-registration-passing gain. Another MOSS decode does not help, whether it differs by seed, front-end view, beam or chunking. Overlapped speech (≈ 80 % of the remaining error) is untouched by all three experiments: R6-B works only on clean segments, and R6-C/D keep the anchor's segmentation.


## Pre-registration (written before any R6 run; unchanged)

Anchor: `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05` — cpCER D1 32.44 / R1 32.33 (LOSO identical);
per recording D1 29.40 / 48.00 / 19.92, R1 28.24 / 53.82 / 14.92.

**Adoption rule (every experiment, every family):** adopt only if the LOSO cpCER (shared parameters across D1/R1,
held-out session = both devices, selection on the other two sessions by mean D1+R1 cpCER over their 4 recordings,
ties → grid order) is ≤ 32.44 on D1 **and** ≤ 32.33 on R1, **and** no recording of the LOSO composite is worse than
the anchor's by > 0.3 pp. The anchor itself is NOT a member of any family (no "do nothing" option).

## R6-B clean-segment ROVER (anchor segments = beam2 segments)
Segment set: anchor segments that overlap no other anchor segment (any speaker) and last ≥ 1.0 s; crop = segment
± 0.2 s of the 16 kHz mixture (R3-D rules). Candidates: FireRedASR2-AED (beam 3, fp32), Qwen3-ASR-1.7B (bf16, zh),
SenseVoice-Small (the R1-B1 funasr runner, main venv). Family (12 configs) = rule × L, L ∈ {1, 2, 3, 5} s:
- `rover3w1.5` char-ROVER {MOSS w=1.5, FireRed 1, Qwen 1}: a MOSS char changes only where FireRed and Qwen both agree
  against it (= the "agree" rule of the brief at char level);
- `rover4w2` char-ROVER {MOSS w=2, FireRed, Qwen, SenseVoice}: a change needs all three others to agree;
- `segagree` R3-D segment rule: replace the MOSS segment text by FireRed's when sim(FireRed, Qwen) ≥ 0.8 and both
  have sim < 0.6 to MOSS.

## R6-C Nemotron-anchored per-speaker char-ROVER across MOSS decodes
Decodes: greedy `moss_transcribe_diarize`, `moss__beam2` (= anchor text), `moss__sampleT0.7_s0..s5`,
`moss__fe-{wpe10,wpe20,wpe10_blk30,lufs23,peaknorm}` (13). Every decode's speakers (and the anchor's) are Hungarian-
mapped onto the Nemotron-3 speakers of the recording (diar_guided `Diar.seg_matrix` → `cooc` → `hungarian`, activity
threshold 0.5). Candidate text of decode d for anchor segment i (Nemotron speaker n_i): d's segments mapped to n_i that
overlap i by ≥ 50 % of their own duration (full text) or by ≥ 50 % of i's duration (text clipped to i's span by
uniform char spreading), concatenated in time order; no candidate → d abstains. Alignment: Levenshtein star alignment
to the anchor chars (the seg_fusion / fusion.RoverChar scheme: anchor chars = slots, gaps take insertions).
Grid (36 configs) = pool × weights × rule × ops:
- pool: P1 = {beam2(anchor), greedy} + 6 seeds (8 voters); P2 = {beam2, greedy} + 5 views (7); P3 = all 13;
- weights: `w` anchor 2.0, greedy 1.5, seeds/views 1.0; `u` all 1.0;
- rule: `plur` weighted plurality, ties → anchor; `k2` / `k3` additionally require the winning non-anchor option to be
  supported by ≥ 2 / ≥ 3 non-anchor voters;
- ops: `indel` substitutions, deletions and insertions allowed; `sub` substitutions only.
Anchor segmentation and labels are kept; only text changes.

## R6-D chunked MOSS re-linked by Nemotron
`hyps/moss__chunk600` (no chunk300 exists). Chunk membership of each output segment is reconstructed from the
decoder's dedup rule (midpoint between chunk boundaries, 600 s chunks, 30 s overlap); local speaker = (chunk, label).
Per chunk: Hungarian on co-occurrence (local speakers × Nemotron speakers, chunk segments only); a local speaker without a
Hungarian partner merges into its max-co-occurrence Nemotron speaker (kept as its own speaker if it never co-occurs).
Systems: `moss-chunk600-nemolink__hung` and `__hung+c0.05` (adopted centroid step, ERes2Net-aug, margin 0.05, on the
chunk600 segments). Family for the rule = these 2. Voter test: pool P4 = P3 + chunk600-nemolink (weight 1.0, its labels
are Nemotron ids so no further mapping) with the 12 weight × rule × ops configs (family of 12), and the union family
R6-C ∪ P4 (48).

## Reported for every experiment
In-sample and LOSO cpCER per device and per recording, changed characters (Levenshtein old→new summed over segments),
speaker-agnostic CER, ORACLE accuracy of the changes (per changed segment: semi-global edit distance of old and new
text against the reference chars in [start − 1 s, end + 1 s]; improved / worse / equal segments, net error change, and
approximate share of beneficial edit operations = (changed − net) / (2 · changed)). ORACLE rows are dev analysis only.
No grid is extended after seeing results.


## Anchor

| recording | cpCER | CER |
|---|---|---|
| 20260909-1_D1 | 29.40 | 29.93 |
| 20260909-1_R1 | 28.24 | 29.40 |
| 20260909-6_D1 | 48.00 | 48.14 |
| 20260909-6_R1 | 53.82 | 46.89 |
| 20260915-6_D1 | 19.92 | 23.07 |
| 20260915-6_R1 | 14.92 | 18.31 |

## R6-B clean-segment ROVER

#### Speaker-agnostic CER on the R6-B segment set (ORACLE/dev; time-window reference target, R3-D definition)

| device | min_len | n_seg | ref_chars | moss_beam2 | fireredasr2 | qwen3asr | sensevoice |
|---|---|---|---|---|---|---|---|
| D1 | 1.00 | 318 | 6933 | 27.59 | 31.07 | 32.44 | 38.02 |
| D1 | 2.00 | 185 | 5960 | 24.03 | 26.90 | 28.36 | 33.71 |
| D1 | 5.00 | 90 | 4394 | 19.57 | 22.01 | 23.12 | 28.88 |
| R1 | 1.00 | 266 | 6326 | 23.27 | 25.59 | 27.03 | 32.09 |
| R1 | 2.00 | 178 | 5740 | 20.51 | 22.91 | 24.25 | 28.59 |
| R1 | 5.00 | 83 | 4276 | 17.10 | 18.90 | 20.02 | 23.34 |
| all | 1.00 | 584 | 13259 | 25.53 | 28.46 | 29.86 | 35.19 |
| all | 2.00 | 363 | 11700 | 22.30 | 24.94 | 26.34 | 31.20 |
| all | 5.00 | 173 | 8670 | 18.35 | 20.47 | 21.59 | 26.15 |

#### R6-B: in-sample, all configs (cpCER %, per recording, changed chars; O_* = ORACLE dev)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rover3w1.5-L1 | 32.19 | 32.13 | 33.46 | 31.32 | 29.12 | 27.94 | 47.76 | 53.41 | 19.68 | 15.03 | 341 | 836 | 155/112 | -103 | 0.56 |
| rover4w2-L1 | 32.15 | 32.20 | 33.42 | 31.40 | 28.88 | 27.99 | 47.77 | 53.60 | 19.81 | 15.00 | 253 | 491 | 130/76 | -105 | 0.61 |
| segagree-L1 | 32.42 | 32.33 | 33.67 | 31.53 | 29.41 | 28.24 | 47.96 | 53.83 | 19.89 | 14.90 | 9 | 32 | 5/3 | -8 | 0.62 |
| rover3w1.5-L2 | 32.16 | 32.18 | 33.45 | 31.36 | 28.93 | 27.92 | 47.86 | 53.56 | 19.69 | 15.04 | 250 | 669 | 123/82 | -99 | 0.57 |
| rover4w2-L2 | 32.16 | 32.21 | 33.43 | 31.41 | 28.80 | 27.96 | 47.87 | 53.70 | 19.82 | 14.98 | 196 | 404 | 108/59 | -95 | 0.62 |
| segagree-L2 | 32.42 | 32.33 | 33.68 | 31.53 | 29.40 | 28.24 | 47.94 | 53.82 | 19.92 | 14.92 | 1 | 7 | 1/0 | -6 | 0.93 |
| rover3w1.5-L3 | 32.21 | 32.21 | 33.49 | 31.39 | 28.99 | 27.88 | 47.96 | 53.68 | 19.69 | 15.05 | 202 | 566 | 101/63 | -91 | 0.58 |
| rover4w2-L3 | 32.23 | 32.24 | 33.50 | 31.44 | 28.92 | 27.95 | 47.94 | 53.77 | 19.82 | 14.99 | 166 | 350 | 90/50 | -82 | 0.62 |
| segagree-L3 | 32.44 | 32.33 | 33.71 | 31.53 | 29.40 | 28.24 | 48.00 | 53.82 | 19.92 | 14.92 | 0 | 0 | 0/0 | 0 | - |
| rover3w1.5-L5 | 32.26 | 32.25 | 33.54 | 31.46 | 28.97 | 27.94 | 48.00 | 53.78 | 19.80 | 15.03 | 131 | 403 | 67/42 | -62 | 0.58 |
| rover4w2-L5 | 32.28 | 32.28 | 33.56 | 31.49 | 28.97 | 28.03 | 47.98 | 53.83 | 19.89 | 14.97 | 111 | 243 | 59/36 | -51 | 0.60 |
| segagree-L5 | 32.44 | 32.33 | 33.71 | 31.53 | 29.40 | 28.24 | 48.00 | 53.82 | 19.92 | 14.92 | 0 | 0 | 0/0 | 0 | - |

#### R6-B: LOSO composite (`moss-asrens__cleanrover__loso`)

| recording | selected | cpCER | anchor | delta | CER | anchor_CER | seg_changed | chars_changed | O_impr | O_worse | O_net_err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | rover3w1.5-L1 | 29.12 | 29.40 | -0.28 | 29.62 | 29.93 | 86 | 247 | 38 | 32 | -31 |
| 20260909-1_R1 | rover3w1.5-L1 | 27.94 | 28.24 | -0.31 | 29.08 | 29.40 | 73 | 173 | 34 | 23 | -23 |
| 20260909-6_D1 | rover4w2-L2 | 47.87 | 48.00 | -0.14 | 47.99 | 48.14 | 14 | 19 | 9 | 4 | -7 |
| 20260909-6_R1 | rover4w2-L2 | 53.70 | 53.82 | -0.12 | 46.75 | 46.89 | 15 | 24 | 8 | 1 | -8 |
| 20260915-6_D1 | rover3w1.5-L1 | 19.68 | 19.92 | -0.23 | 22.84 | 23.07 | 39 | 111 | 20 | 9 | -23 |
| 20260915-6_R1 | rover3w1.5-L1 | 15.03 | 14.92 | 0.12 | 18.44 | 18.31 | 33 | 101 | 12 | 17 | 11 |

LOSO mean: **D1 32.22 / R1 32.22** (anchor 32.44 / 32.33); worst recording delta +0.12 pp → **ADOPT** under the pre-registered rule.

## R6-C Nemotron-anchored per-speaker char-ROVER across MOSS decodes

#### Reference-free mapping diagnostics: share of each decode's characters on a Hungarian-mapped Nemotron speaker; voter abstentions per recording (anchor segments with no candidate from that decode)

| decode | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 |
|---|---|---|---|---|---|---|
| chunk | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| greedy | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| lufs23 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| peaknorm | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| s0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.87 |
| s1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| s2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| s3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| s4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| s5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| wpe10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| wpe10_blk30 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| wpe20 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |

| index | anchor_unmapped_segs | n_anchor_segs | greedy | s0 | s1 | s2 | s3 | s4 | s5 | wpe10 | wpe20 | wpe10_blk30 | lufs23 | peaknorm | chunk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 0 | 478 | 17 | 17 | 13 | 16 | 18 | 17 | 19 | 18 | 17 | 15 | 42 | 24 | 17 |
| 20260909-1_R1 | 0 | 482 | 27 | 31 | 30 | 31 | 30 | 26 | 35 | 32 | 31 | 30 | 29 | 28 | 34 |
| 20260909-6_D1 | 0 | 943 | 233 | 287 | 293 | 263 | 273 | 277 | 307 | 235 | 253 | 241 | 316 | 255 | 307 |
| 20260909-6_R1 | 0 | 899 | 316 | 219 | 300 | 270 | 316 | 231 | 301 | 318 | 333 | 273 | 218 | 331 | 356 |
| 20260915-6_D1 | 0 | 366 | 11 | 8 | 15 | 13 | 16 | 12 | 12 | 9 | 9 | 7 | 42 | 27 | 12 |
| 20260915-6_R1 | 0 | 347 | 13 | 37 | 23 | 31 | 24 | 23 | 25 | 26 | 18 | 15 | 49 | 46 | 43 |

#### R6-C: in-sample, all configs (cpCER %, per recording, changed chars; O_* = ORACLE dev)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1-w-plur-indel | 32.75 | 32.59 | 33.91 | 31.95 | 29.44 | 28.26 | 48.33 | 54.12 | 20.47 | 15.40 | 362 | 850 | 143/92 | -49 | 0.53 |
| P1-w-plur-sub | 32.49 | 32.30 | 33.78 | 31.55 | 29.48 | 28.20 | 48.00 | 53.78 | 20.00 | 14.90 | 205 | 299 | 49/49 | 7 | 0.49 |
| P1-w-k2-indel | 32.75 | 32.59 | 33.91 | 31.95 | 29.44 | 28.26 | 48.33 | 54.12 | 20.47 | 15.40 | 362 | 850 | 143/92 | -49 | 0.53 |
| P1-w-k2-sub | 32.49 | 32.30 | 33.78 | 31.55 | 29.48 | 28.20 | 48.00 | 53.78 | 20.00 | 14.90 | 205 | 299 | 49/49 | 7 | 0.49 |
| P1-w-k3-indel | 32.74 | 32.58 | 33.91 | 31.93 | 29.44 | 28.23 | 48.32 | 54.12 | 20.47 | 15.40 | 359 | 839 | 143/90 | -53 | 0.53 |
| P1-w-k3-sub | 32.49 | 32.30 | 33.78 | 31.55 | 29.48 | 28.20 | 48.00 | 53.78 | 19.99 | 14.90 | 202 | 291 | 48/49 | 7 | 0.49 |
| P1-u-plur-indel | 32.82 | 32.66 | 33.97 | 31.99 | 29.44 | 28.26 | 48.50 | 54.30 | 20.52 | 15.42 | 433 | 1006 | 170/107 | -52 | 0.53 |
| P1-u-plur-sub | 32.53 | 32.30 | 33.79 | 31.55 | 29.50 | 28.20 | 48.06 | 53.81 | 20.03 | 14.90 | 253 | 383 | 58/57 | 12 | 0.48 |
| P1-u-k2-indel | 32.82 | 32.66 | 33.97 | 31.99 | 29.44 | 28.26 | 48.50 | 54.30 | 20.52 | 15.42 | 433 | 1006 | 170/107 | -52 | 0.53 |
| P1-u-k2-sub | 32.53 | 32.30 | 33.79 | 31.55 | 29.50 | 28.20 | 48.06 | 53.81 | 20.03 | 14.90 | 253 | 383 | 58/57 | 12 | 0.48 |
| P1-u-k3-indel | 32.79 | 32.62 | 33.93 | 31.98 | 29.44 | 28.24 | 48.43 | 54.19 | 20.50 | 15.42 | 405 | 944 | 166/96 | -63 | 0.53 |
| P1-u-k3-sub | 32.50 | 32.29 | 33.76 | 31.54 | 29.50 | 28.20 | 48.00 | 53.75 | 20.00 | 14.90 | 233 | 343 | 56/52 | 6 | 0.49 |
| P2-w-plur-indel | 32.98 | 32.83 | 34.20 | 32.13 | 29.35 | 28.32 | 48.51 | 54.30 | 21.10 | 15.88 | 457 | 1452 | 197/124 | 45 | 0.48 |
| P2-w-plur-sub | 32.50 | 32.31 | 33.78 | 31.53 | 29.41 | 28.20 | 48.18 | 53.82 | 19.89 | 14.89 | 262 | 414 | 66/62 | -5 | 0.51 |
| P2-w-k2-indel | 32.98 | 32.83 | 34.20 | 32.13 | 29.35 | 28.32 | 48.51 | 54.30 | 21.10 | 15.88 | 457 | 1452 | 197/124 | 45 | 0.48 |
| P2-w-k2-sub | 32.50 | 32.31 | 33.78 | 31.53 | 29.41 | 28.20 | 48.18 | 53.82 | 19.89 | 14.89 | 262 | 414 | 66/62 | -5 | 0.51 |
| P2-w-k3-indel | 32.99 | 32.84 | 34.18 | 32.15 | 29.35 | 28.32 | 48.54 | 54.31 | 21.09 | 15.88 | 449 | 1429 | 196/120 | 41 | 0.49 |
| P2-w-k3-sub | 32.50 | 32.31 | 33.78 | 31.53 | 29.41 | 28.20 | 48.18 | 53.83 | 19.89 | 14.89 | 254 | 399 | 66/60 | -7 | 0.51 |
| P2-u-plur-indel | 32.98 | 32.92 | 34.24 | 32.17 | 29.43 | 28.48 | 48.50 | 54.28 | 21.03 | 15.99 | 564 | 1769 | 251/155 | 15 | 0.50 |
| P2-u-plur-sub | 32.49 | 32.28 | 33.80 | 31.49 | 29.49 | 28.22 | 48.11 | 53.74 | 19.86 | 14.89 | 324 | 557 | 85/77 | -6 | 0.51 |
| P2-u-k2-indel | 32.98 | 32.92 | 34.24 | 32.17 | 29.43 | 28.48 | 48.50 | 54.28 | 21.03 | 15.99 | 564 | 1769 | 251/155 | 15 | 0.50 |
| P2-u-k2-sub | 32.49 | 32.28 | 33.80 | 31.49 | 29.49 | 28.22 | 48.11 | 53.74 | 19.86 | 14.89 | 324 | 557 | 85/77 | -6 | 0.51 |
| P2-u-k3-indel | 32.99 | 32.90 | 34.23 | 32.19 | 29.43 | 28.39 | 48.52 | 54.32 | 21.01 | 15.99 | 529 | 1674 | 235/147 | 29 | 0.49 |
| P2-u-k3-sub | 32.49 | 32.30 | 33.79 | 31.51 | 29.49 | 28.22 | 48.13 | 53.79 | 19.86 | 14.89 | 301 | 511 | 79/71 | -1 | 0.50 |
| P3-w-plur-indel | 32.75 | 32.73 | 34.02 | 32.05 | 29.45 | 28.36 | 48.37 | 54.36 | 20.43 | 15.48 | 469 | 1241 | 205/119 | 14 | 0.49 |
| P3-w-plur-sub | 32.46 | 32.30 | 33.78 | 31.54 | 29.46 | 28.23 | 48.05 | 53.75 | 19.87 | 14.93 | 276 | 419 | 68/63 | 0 | 0.50 |
| P3-w-k2-indel | 32.75 | 32.73 | 34.02 | 32.05 | 29.45 | 28.36 | 48.37 | 54.36 | 20.43 | 15.48 | 469 | 1241 | 205/119 | 14 | 0.49 |
| P3-w-k2-sub | 32.46 | 32.30 | 33.78 | 31.54 | 29.46 | 28.23 | 48.05 | 53.75 | 19.87 | 14.93 | 276 | 419 | 68/63 | 0 | 0.50 |
| P3-w-k3-indel | 32.75 | 32.73 | 34.02 | 32.05 | 29.45 | 28.36 | 48.37 | 54.36 | 20.43 | 15.48 | 469 | 1241 | 205/119 | 14 | 0.49 |
| P3-w-k3-sub | 32.46 | 32.30 | 33.78 | 31.54 | 29.46 | 28.23 | 48.05 | 53.75 | 19.87 | 14.93 | 276 | 418 | 68/63 | 0 | 0.50 |
| P3-u-plur-indel | 32.79 | 32.90 | 34.07 | 32.21 | 29.40 | 28.40 | 48.41 | 54.65 | 20.55 | 15.64 | 564 | 1497 | 246/140 | -30 | 0.51 |
| P3-u-plur-sub | 32.45 | 32.29 | 33.77 | 31.52 | 29.39 | 28.23 | 48.13 | 53.78 | 19.85 | 14.86 | 330 | 522 | 83/71 | -18 | 0.52 |
| P3-u-k2-indel | 32.79 | 32.90 | 34.07 | 32.21 | 29.40 | 28.40 | 48.41 | 54.65 | 20.55 | 15.64 | 564 | 1497 | 246/140 | -30 | 0.51 |
| P3-u-k2-sub | 32.45 | 32.29 | 33.77 | 31.52 | 29.39 | 28.23 | 48.13 | 53.78 | 19.85 | 14.86 | 330 | 522 | 83/71 | -18 | 0.52 |
| P3-u-k3-indel | 32.77 | 32.88 | 34.04 | 32.21 | 29.40 | 28.40 | 48.37 | 54.58 | 20.55 | 15.64 | 547 | 1459 | 239/135 | -29 | 0.51 |
| P3-u-k3-sub | 32.43 | 32.29 | 33.75 | 31.54 | 29.39 | 28.23 | 48.05 | 53.78 | 19.85 | 14.86 | 320 | 499 | 79/69 | -13 | 0.51 |

#### R6-C: LOSO composite (`moss-asrens__nemorover__loso`)

| recording | selected | cpCER | anchor | delta | CER | anchor_CER | seg_changed | chars_changed | O_impr | O_worse | O_net_err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | P3-u-k3-sub | 29.39 | 29.40 | -0.01 | 29.92 | 29.93 | 72 | 111 | 18 | 16 | -3 |
| 20260909-1_R1 | P3-u-k3-sub | 28.23 | 28.24 | -0.01 | 29.40 | 29.40 | 49 | 72 | 11 | 10 | -1 |
| 20260909-6_D1 | P3-u-plur-sub | 48.13 | 48.00 | 0.12 | 48.37 | 48.14 | 71 | 123 | 16 | 19 | 6 |
| 20260909-6_R1 | P3-u-plur-sub | 53.78 | 53.82 | -0.04 | 46.93 | 46.89 | 79 | 120 | 26 | 13 | -18 |
| 20260915-6_D1 | P3-u-k3-sub | 19.85 | 19.92 | -0.06 | 23.03 | 23.07 | 38 | 66 | 6 | 9 | 3 |
| 20260915-6_R1 | P3-u-k3-sub | 14.86 | 14.92 | -0.05 | 18.25 | 18.31 | 21 | 29 | 6 | 4 | -5 |

LOSO mean: **D1 32.45 / R1 32.29** (anchor 32.44 / 32.33); worst recording delta +0.12 pp → **NOT ADOPTED** under the pre-registered rule.

## R6-D chunked MOSS re-linked by Nemotron

#### Standalone (in-sample; no tuned parameter except the {link, link+c0.05} family choice)

| system | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | D1 | R1 | CER_D1 | CER_R1 | n_spk |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-chunk600-nemolink__hung | 31.74 | 32.85 | 60.26 | 56.16 | 20.33 | 15.70 | 37.44 | 34.90 | 34.33 | 31.74 | 4/4/4/4/4/4 |
| moss-chunk600-nemolink__hung+c0.05 | 30.02 | 32.60 | 53.15 | 50.58 | 20.33 | 15.70 | 34.50 | 32.96 | 34.33 | 31.74 | 4/4/4/4/4/4 |
| moss__beam2 | 31.30 | 32.64 | 64.12 | 59.09 | 19.92 | 20.95 | 38.44 | 37.56 | 33.71 | 31.53 | 4/4/4/4/4/5 |
| moss__chunk600 | 34.76 | 34.35 | 60.28 | 60.97 | 68.96 | 111.51 | 54.67 | 68.94 | 34.33 | 31.74 | 5/6/5/5/6/10 |
| moss_transcribe_diarize | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 38.72 | 37.83 | 34.03 | 31.67 | 4/4/4/4/4/5 |

LOSO over {link, link+c0.05}: selections {'20260909-1': 'moss-chunk600-nemolink__hung+c0.05', '20260909-6': 'moss-chunk600-nemolink__hung+c0.05', '20260915-6': 'moss-chunk600-nemolink__hung+c0.05'}; **D1 34.50 / R1 32.96**, worst recording delta vs anchor +5.15 pp → **NOT ADOPTED**.

#### R6-D voter: P4 = all 13 + chunk600-nemolink: in-sample, all configs (cpCER %, per recording, changed chars; O_* = ORACLE dev)

| cfg | D1 | R1 | CER_D1 | CER_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | seg_changed | chars_changed | O_impr/worse | O_net_err | O_acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P4-w-plur-indel | 32.76 | 32.82 | 34.01 | 32.19 | 29.41 | 28.32 | 48.35 | 54.53 | 20.53 | 15.61 | 481 | 1324 | 209/113 | -15 | 0.51 |
| P4-w-plur-sub | 32.44 | 32.30 | 33.76 | 31.53 | 29.44 | 28.20 | 48.02 | 53.79 | 19.86 | 14.89 | 280 | 441 | 70/59 | -9 | 0.51 |
| P4-w-k2-indel | 32.76 | 32.82 | 34.01 | 32.19 | 29.41 | 28.32 | 48.35 | 54.53 | 20.53 | 15.61 | 481 | 1324 | 209/113 | -15 | 0.51 |
| P4-w-k2-sub | 32.44 | 32.30 | 33.76 | 31.53 | 29.44 | 28.20 | 48.02 | 53.79 | 19.86 | 14.89 | 280 | 441 | 70/59 | -9 | 0.51 |
| P4-w-k3-indel | 32.76 | 32.82 | 34.01 | 32.19 | 29.41 | 28.32 | 48.35 | 54.53 | 20.53 | 15.61 | 481 | 1324 | 209/113 | -15 | 0.51 |
| P4-w-k3-sub | 32.44 | 32.30 | 33.76 | 31.53 | 29.44 | 28.20 | 48.02 | 53.79 | 19.86 | 14.89 | 280 | 441 | 70/59 | -9 | 0.51 |
| P4-u-plur-indel | 32.76 | 33.02 | 34.02 | 32.39 | 29.36 | 28.31 | 48.39 | 54.95 | 20.55 | 15.79 | 545 | 1527 | 240/126 | -12 | 0.50 |
| P4-u-plur-sub | 32.45 | 32.29 | 33.77 | 31.53 | 29.40 | 28.19 | 48.10 | 53.81 | 19.86 | 14.88 | 317 | 508 | 80/64 | -17 | 0.52 |
| P4-u-k2-indel | 32.76 | 33.02 | 34.02 | 32.39 | 29.36 | 28.31 | 48.39 | 54.95 | 20.55 | 15.79 | 545 | 1527 | 240/126 | -12 | 0.50 |
| P4-u-k2-sub | 32.45 | 32.29 | 33.77 | 31.53 | 29.40 | 28.19 | 48.10 | 53.81 | 19.86 | 14.88 | 317 | 508 | 80/64 | -17 | 0.52 |
| P4-u-k3-indel | 32.77 | 33.00 | 34.01 | 32.40 | 29.36 | 28.31 | 48.40 | 54.91 | 20.55 | 15.79 | 524 | 1477 | 230/122 | -3 | 0.50 |
| P4-u-k3-sub | 32.43 | 32.29 | 33.75 | 31.54 | 29.40 | 28.19 | 48.02 | 53.81 | 19.86 | 14.88 | 304 | 479 | 75/61 | -12 | 0.51 |

#### R6-D voter: P4 = all 13 + chunk600-nemolink: LOSO composite (`moss-asrens__nemorover-chunk__loso`)

| recording | selected | cpCER | anchor | delta | CER | anchor_CER | seg_changed | chars_changed | O_impr | O_worse | O_net_err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | P4-w-plur-sub | 29.44 | 29.40 | 0.04 | 29.97 | 29.93 | 66 | 100 | 16 | 15 | 1 |
| 20260909-1_R1 | P4-w-plur-sub | 28.20 | 28.24 | -0.04 | 29.37 | 29.40 | 34 | 55 | 8 | 7 | 0 |
| 20260909-6_D1 | P4-u-plur-sub | 48.10 | 48.00 | 0.10 | 48.35 | 48.14 | 76 | 125 | 17 | 17 | 2 |
| 20260909-6_R1 | P4-u-plur-sub | 53.81 | 53.82 | -0.01 | 46.96 | 46.89 | 79 | 122 | 25 | 13 | -17 |
| 20260915-6_D1 | P4-u-k3-sub | 19.86 | 19.92 | -0.05 | 23.03 | 23.07 | 38 | 67 | 6 | 9 | 3 |
| 20260915-6_R1 | P4-u-k3-sub | 14.88 | 14.92 | -0.03 | 18.27 | 18.31 | 18 | 24 | 5 | 2 | -4 |

LOSO mean: **D1 32.47 / R1 32.30** (anchor 32.44 / 32.33); worst recording delta +0.10 pp → **NOT ADOPTED** under the pre-registered rule.

Union family R6-C ∪ P4 (48 configs) LOSO: selections {'20260909-1': 'P3-u-k3-sub', '20260909-6': 'P3-u-plur-sub', '20260915-6': 'P4-u-k3-sub'}; **D1 32.46 / R1 32.30**, worst delta +0.12 → **NOT ADOPTED**.

## Compute

GPU process wall time: candidate ASR 2.9 min (per-run log `gpu_runs.jsonl`), ERes2Net-aug embeddings of the chunk600 segments 0.5 min of embedding time; peaks: FireRedASR2-AED 5.98 GB, Qwen3-ASR-1.7B 5.55 GB, SenseVoiceSmall 2.05 GB, eres2net_aug_zh 1.73 GB (torch max allocated; all ≤ 7 GB)

## Verdicts

| experiment | LOSO_D1 | LOSO_R1 | worst_rec_delta | verdict |
|---|---|---|---|---|
| R6-B | 32.22 | 32.22 | 0.12 | ADOPT |
| R6-C | 32.45 | 32.29 | 0.12 | NOT ADOPTED |
| R6-D standalone | 34.50 | 32.96 | 5.15 | NOT ADOPTED |
| R6-D voter (P4, 12) | 32.47 | 32.30 | 0.10 | NOT ADOPTED |
| R6-C ∪ P4 (48) | 32.46 | 32.30 | 0.12 | NOT ADOPTED |

