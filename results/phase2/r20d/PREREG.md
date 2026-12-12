# R20d pre-registration — (1) Kimi-Audio-7B-Instruct as a different-family voter; (2) MOSS beam-5 n-best as the anchor's confusion network

Written 2026-12-12 ≈ 17:45, before any Kimi-Audio output on the dev crops and before any full-recording MOSS beam-5
decode existed (only a 120 s excerpt smoke test of the beam-5 wrapper, reference-free: 5 distinct sequences, the
shared-prefix KV cache gives token-identical sequences to the stock cache). Known beforehand: all ledger rows up to R18
(in particular R7-A / F26, R8-A / F30, R13-A / F35, R14-A, R18), F10, F13, F21, F25.

**Adopted best** `hyps/moss-r18__compose-insample` (CN-n5 on CD + CN-n5 on S): D1 31.18 / R1 31.41 in-sample, LOSO
**31.21 / 31.44**. **Adoption rule**: family-LOSO composite ≤ 31.21 (D1) and ≤ 31.44 (R1), and no recording of that
composite worse than the adopted best (in-sample, per recording) by > 0.3 pp.
Protocol (as R18): D1 / R1 independent, never combined at inference; one parameter set shared by both devices; LOSO =
hold out one session (both devices), select on the other 4 recordings by the mean of the D1 mean and the R1 mean
(`clean_seg_asr.loso_shared`, ties → family order as listed). References only in dev / ORACLE rows and the scorer
(`p2score`). No training. No family is extended after results are seen.

Common to both parts: classes, voters, alignment and voting exactly as R18 (`mtasr/ensemble/r18.py`, reused, not
modified): base = MOSS text of the round-4 anchor (beam-2), labels / times never change; CD = clean + dom80 (FR, QW as
5-best confusion networks, posterior from cumulative log-prob, MOSS 1.5); S = FR × {raw, tse, sep}, QW × {raw, tse, sep}
as 5-best CNs + VibeVoice 1-best (weight 1, abstains as R14-A), MOSS 3; weighted plurality per slot / gap, ties → MOSS
option, subs + ins + dels. Reproduction check before scoring: the rebuilt adopted rule (r18 `CN-n5` / `CN-n5`) must equal
`moss-r18__compose-insample` on every segment.

## Part 1 — Kimi-Audio-7B-Instruct

- Model `moonshotai/Kimi-Audio-7B-Instruct` rev `9a82a84c` (MIT; Qwen2.5-7B-derived parts Apache-2.0), official
  `kimia_infer` package (github MoonshotAI/Kimi-Audio @ 349251e), audio tokenizer `THUDM/glm-4-voice-tokenizer`
  (glm-4-voice licence: free for academic research, commercial use needs registration), own venv `envs/kimiaudio/venv`
  (torch 2.9.1+cu128, transformers 4.51.3, flash-attn 2.8.3 prebuilt cu128/torch2.9 wheel — works on sm_120).
- Decoding: official ASR prompt "请将音频内容转换为文字。", greedy text (text_temperature 0, repetition penalty 1.0 as
  `infer.py`), detokenizer not loaded, max_new_tokens = 10·dur + 40. The API decodes one sequence with its own loop:
  **no n-best** (1-best only). Same crops as the adopted voters (`r18.items`: clean / dom80 pad 0.2; S raw / tse / sep
  crop files). Worker `clean_seg_workers/kimiaudio_worker.py`; caches `results/phase2/r20d/asr/<set>/<version>/kimiaudio/`.
- Kimi is a **1-best voter of weight 1** per crop version (convention of R13-A V7L / R14-A: one voter per model ×
  front-end): CD → 1 Kimi voter (clean or dom80 crop); S → 3 Kimi voters (raw, tse, sep). Missing text = empty (adopted
  rule).

**Family K (fixed, 4 configs, LOSO tie order as listed)**, everything else = adopted:

| config | CD | S |
|---|---|---|
| `K-CD` | adopted CN-n5 + Kimi (w 1), MOSS 1.5 | adopted |
| `K-S` | adopted | adopted CN-n5 + VV + Kimi × {raw, tse, sep} (w 1 each), MOSS 3 |
| `K-both` | as K-CD | as K-S |
| `K-2ofN` (control) | **1-best 2-of-3 agreement**: FR, QW (adopted 1-best strings), Kimi, weight 1 each, MOSS 1.5 (a change needs ≥ 2 voters on the same option; R7-A F2 rule) | adopted |

(The control is CD-only: on S the adopted rule with MOSS 3 is already a k-of-N rule, and a 2-of-10 rule would only
test dilution, F35.)

## Part 2 — MOSS beam-5 n-best as the anchor's confusion network

- Decode (`mtasr/e2e/moss_nbest.py`, wrapper around `moss_transcribe.py`, which is not modified): same model / revision
  `10304d92` / bf16 / SDPA / default prompt / `max_new_tokens` 40000 / inputs_embeds path as `hyps/moss__beam2`, with
  `num_beams = 5`, `num_return_sequences = 5`; one recording per process. Memory: HF beam search stores one KV copy of
  the ≈ 21 k-token audio prompt per beam (≈ 12 GB for 5 beams); the wrapper stores the prompt KV once and only the
  generated part per beam (`SharedPrefixLayer`; token-identical to the stock cache on the excerpt smoke test). Each
  sequence is cut at its first eos, re-scored with the same teacher-forced pass as `--confidence` (untempered per-token
  log-probs, eos included) and parsed with the official parser.
- **Sequence posterior** π_j = softmax_j(L_j), L_j = sum of the sequence's token log-probs (as R18: cumulative log-prob,
  no length normalisation), j = 0..4 in the order returned by the beam search (0 = best beam score).
- **Alignment to the anchor**: each beam-5 sequence's segments are mapped onto the Nemotron speakers by the same
  co-occurrence + Hungarian mapping the pipeline uses for other decodes (`asr_ens.nemo_of`), and its text for an anchor
  segment is taken with the R6-C candidate rule (`asr_ens.candidates`: same Nemotron speaker, a decode segment counts if
  ≥ 50 % of it lies inside the anchor span, or if it covers ≥ 50 % of the anchor span — then only its characters whose
  linearly interpolated time falls inside the span; pieces in time order). No candidate → that sequence abstains for
  the segment.
- **Anchor CN**: the beam-2 1-best (the base, whose labels / times / segmentation are kept) **takes the weight share of
  the top beam-5 sequence (j = 0)**; the alternatives j = 1..4 enter with their aligned text and share π_j; an
  abstaining alternative's share goes back to the base; identical normalised strings are merged. Every member is aligned
  to the base like a voter (r18 `votes_of`, weight W·share). Total anchor weight W (where all alternatives agree with
  the base the anchor votes exactly as now with weight W). The beam-5 labels are not used anywhere (F21).

**Family A (fixed, 2 configs, LOSO tie order as listed)**, applied on all classes (CD and S), voters = adopted CN-n5:

| config | anchor-CN total weight W on S | on CD (scaled by the adopted CD : S ratio 1.5 : 3) |
|---|---|---|
| `A-w3` | 3 (as now) | 1.5 (as now) |
| `A-w4` | 4 | 2.0 |

## Evaluation

1. Each config scored as a full system, in-sample per recording (cpCER, S / I / D, characters changed vs the adopted
   system). Family LOSO (per fold the family's config with the best training mean, applied to the held-out session).
   Verdict per family under the adoption rule.
2. Dev / ORACLE (not used for any decision):
   - Kimi: segment CER (own-speaker reference in [start, end], `pipeline_fusion.oracle_own(·, 0)`, plain Levenshtein)
     per class (clean, dom80, S-raw / tse / sep) vs MOSS, FireRed-AED 1-best, Qwen3 1-best (and VibeVoice on S);
     error overlap (Jaccard of error sets, `fe_fusion2.err_sets` "same" definition) between Kimi and each existing
     voter, and among the existing voters for comparison; precision of the changes (R18 definition) per config.
   - MOSS n-best: oracle headroom = among anchor characters that are wrong (substituted / deleted against the reference
     in the Levenshtein alignment), the share where some beam-5 alternative's aligned option at that slot equals the
     reference character; segment-level n-best oracle CER (best of base + 4 alternatives) vs base, per class; share of
     segments where any alternative differs from the base; posterior concentration; **label agreement** between the
     beam-5 top sequence and beam-2 (time-weighted share of overlapping same-time segment pairs whose labels agree after
     Hungarian mapping; expected to be a lottery, F21 — reported only, never used).
3. Hyps `hyps/moss-r20d__<config>`, `hyps/moss-r20d__<family>-loso`; results `results/phase2/r20d/results.md`,
   `results.csv`; logs `logs/phase2/r20d*.log`; GPU minutes from `results/phase2/r20d/gpu_runs.jsonl`.
