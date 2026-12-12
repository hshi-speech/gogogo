# R18 pre-registration — richer voter outputs (n-best lists, character confidences) for the text fusion

Written 2026-12-12 ≈ 16:05, while the step-1 GPU decodes were running and before any R18 fusion output, precision or
cpCER existed. Known beforehand: all ledger rows up to R17 (in particular R6-B, R7-B, R12-A, R13-A, R14-A, R16-A, R17),
F10 (MOSS confidence uninformative), F26, F30, F34, F35. Known from the step-1 smoke tests (20260909-1_D1, clean set
only, reference-free): the FireRed beam-3 / 3-best top hypothesis and its confidence equal the adopted cache on 139 / 139
segments; the Qwen3 greedy decode with log-probs equals the adopted cache on 139 / 139; the beam-5 FireRed top-1 differs
from the adopted text on 24 / 139 segments, the Qwen3 beam-3 / beam-5 top-1 differs from greedy (raw string) on 48 / 49.

**Adopted best** `hyps/moss-r14a__V7-F2-w3`: D1 31.27 / R1 31.49 in-sample, LOSO **31.29 / 31.54**; per recording
D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95. **Adoption rule**: family-LOSO composite ≤ 31.29 (D1) and ≤ 31.54
(R1), and no recording of that composite worse than the adopted best by > 0.3 pp.
Protocol: D1 / R1 independent tracks, never combined at inference; one parameter set shared by both devices; LOSO = hold
out one session (both devices), select on the other 4 recordings by the mean of the D1 mean and the R1 mean
(`clean_seg_asr.loso_shared`, ties → family order as listed). References only in dev / ORACLE rows and the scorer
(`p2score`, the library behind `scripts/score_systems.py`). No training. No family is extended after results are seen.

## Step 1 — interfaces (feasibility)

- **FireRedASR2-AED** (`clean_seg_workers/fireredasr2_nbest_worker.py`): the package's beam search already keeps
  per-token probabilities (it returns only their mean as `confidence`) and supports `nbest ≤ beam`. The worker runs a
  verbatim copy of `batch_beam_search` that additionally returns, per n-best hypothesis, per-token log-probs (the smoothed
  distribution the search uses, softmax_smoothing 1.25), the eos log-prob, the cumulative log-prob before the length
  penalty and the final ranking score. Decodes: **b3n3** (beam 3, 3-best: the adopted decode; its top hypothesis is the
  adopted voter text) and **b5n5** (beam 5, 5-best). Same batching as the adopted run (8 crops / 120 s).
- **Qwen3-ASR-1.7B** (`clean_seg_workers/qwen3asr_nbest_worker.py`, transformers backend): `transcribe` is called exactly
  as by the adopted worker; the underlying HF `generate` is wrapped to add outputs. Decodes: **g1** (greedy = adopted,
  `output_logits`, log-probs = log-softmax of raw logits; same batching 16 / 240 s), **b3n3** and **b5n5** (`num_beams` =
  `num_return_sequences` = n, HF default length_penalty 1.0, log-probs from `compute_transition_scores`; batches of
  ≤ 2 crops / 40 s to stay under 8 GB; a first launch with 4 crops / 60 s reached 8.2 GB process memory and was
  stopped after 4 clean recordings, its caches deleted and re-run).
- Caches `results/phase2/r18/asr/<clean|dom80|S>/<raw|tse|sep>/<model>/<rec>.json`. 1-best check: b3n3 top-1 (FireRed)
  and g1 (Qwen3) must equal the adopted caches string for string; mismatches are reported, not repaired.

## Common definitions (step 2)

- **Classes** (as R17): **CD** = clean (C, 584 segments) + dom80 (D, 477) — one shared class config, voters FR, QW
  (missing text = empty, adopted rule), MOSS anchor weight 1.5; **S** (1,238 segments with crops) — voters FR × {raw,
  tse, sep}, QW × {raw, tse, sep} (weight 1 each) and VibeVoice (VV, 1-best only, weight 1, abstains as in R14-A), MOSS
  anchor weight 3. Base = MOSS text of the round-4 anchor; labels / times never change. The class not under test keeps
  the adopted rule (rover3w1.5 on CD; V7-F2-w3 on S). Reproduction check before scoring: the adopted rules rebuilt from
  the R18 caches (FR = b3n3 top-1, QW = g1) must give `moss-r14a__V7-F2-w3` exactly.
- **Voting** = `asr_ens.align` (Levenshtein star alignment to the MOSS base) + weighted plurality per slot / gap, ties →
  MOSS option, k_min = 1, substitutions + insertions + deletions (the adopted `asr_ens.vote`), with fractional weights.
- **Character confidence** c ∈ (0, 1] of a hypothesis character: tokens are mapped to bytes (FireRed: the dictionary piece,
  Qwen3: the byte-level BPE bytes); the log-prob of a character = sum of the log-probs of the tokens whose bytes overlap
  it (a token spanning several characters gives its log-prob to each); characters are then normalised one by one with
  `textnorm.normalize` (dropped characters drop their confidence). If the normalised token-level string differs from the
  normalised final text (e.g. Qwen3's repetition fix), the confidences are carried over by Levenshtein alignment and
  unmatched characters get the hypothesis mean. **Null confidence** c̄ (for a deletion vote at a slot and for the
  "no insertion" vote at a gap) = exp(sum_logp / (n_tokens + 1)), the per-token geometric-mean probability including eos
  (defined for an empty hypothesis too). An inserted string votes with the mean of c^γ over its characters.
- **Hypothesis posterior** within one voter's n-best list: π_j = exp(L_j) / Σ_k exp(L_k), L = cumulative log-prob
  (sum of token log-probs incl. eos; FireRed before its length penalty). Hypotheses are normalised (`textnorm.tokenize`)
  and identical normalised strings are merged (posteriors summed). A crop with no decode (< 0.1 s) = one empty hypothesis
  with π = 1 (as the adopted rule).

## Families (fixed; 5 configs per class)

| family | configs | vote weight of a voter v (base weight w_v = 1) |
|---|---|---|
| **F-CN** confusion network | `CN-n3`, `CN-n5` | each hypothesis j of v's n-best list (FireRed b3n3 / b5n5, Qwen3 b3n3 / b5n5) aligned to MOSS, all its slot / gap votes with weight w_v·π_j |
| **F-CW** confidence-weighted ROVER | `CW-g1`, `CW-g2` | v's adopted 1-best (FireRed b3n3 top-1, Qwen3 g1); a character vote has weight w_v·c^γ, null votes w_v·c̄^γ, γ ∈ {1, 2} |
| **F-CNW** CN × confidence | `CNW-n3` | n = 3 lists, hypothesis j's character votes w_v·π_j·c^γ (γ = 1), null votes w_v·π_j·c̄ |

MOSS keeps its fixed anchor weight (1.5 on CD, 3 on S; its own confidence is uninformative, F10). VibeVoice on S is a
1-best voter of weight 1 in every config (no confidences or n-best exist for it under the 8 GB cap: its decode is a
19.5 GB whole-file run). For S the CN / CW treatment applies to all six FR / QW front-end voters.

## Evaluation

1. **Per class and family**: each config is scored as a full system (other class adopted), in-sample per recording
   (cpCER, S / I / D, chars changed vs the round-4 base and vs the adopted system). **Family LOSO** = per fold the family's
   config with the best training mean (CN: 2 configs, CW: 2, CNW: 1 → its LOSO = in-sample), applied to the held-out
   session. Verdict for each (class, family) under the adoption rule.
2. **Composition** (pre-registered choice): per fold, for each class the best of its 5 R18 configs on the training
   recordings (the other class adopted), composed (CD pick + S pick) and applied to the held-out session → composed LOSO
   (`hyps/moss-r18__compose-loso`); in-sample composition = each class's in-sample best. Verdict under the rule.
3. **Dev / ORACLE** (not used for any decision): precision of the changes vs MOSS with **plain Levenshtein** on the
   own-speaker reference in [start, end] (`pipeline_fusion.oracle_own(·, 0)`; F34): prec = (changed − net) / (2·changed),
   by config × edit type (sub / ins / del) × weighted support of the winning option (bins); changed characters; n-best
   oracle (best hypothesis in the list) and 1-best segment CER per voter; informativeness of the character confidence
   (AUC for "character correct" against the reference alignment) per model and class.
4. Hyps `hyps/moss-r18__<class>-<cfg>`, `hyps/moss-r18__<class>-<family>-loso`, `hyps/moss-r18__compose-{insample,loso}`;
   results `results/phase2/r18/results.md`, `results.csv`; logs `logs/phase2/r18*.log`.
