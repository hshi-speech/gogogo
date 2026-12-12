# R20-C pre-registration — text-LLM tie-breaker on the adopted confusion-network fusion (selection only)

Written 2026-12-12 before any LLM score, tie-zone precision or cpCER of an R20-C system existed. Known beforehand: ledger
rows up to R18 (in particular R6-B, R12-A, R18, AUD-B), F17 (homophone post-correction null; "without a contextual LM"),
F32 (hotword biasing null), F34 (plain Levenshtein for precision), `results/phase2/fe_fusion/results.md` (3–4 agreeing
voters right only 0.41–0.52 of the time).

**Adopted best** `hyps/moss-r18__compose-insample` (CN-n5 on CD, CN-n5 on S): D1 31.18 / R1 31.41 in-sample,
LOSO **31.21 / 31.44**. **Adoption rule**: family-LOSO ≤ 31.21 (D1) and ≤ 31.44 (R1), and no recording of the family-LOSO
system worse than the adopted in-sample system by > 0.3 pp. Protocol as R18: D1 / R1 independent; one parameter set
shared by both devices and both classes; LOSO = hold out one session (both devices), select on the other 4 recordings by
the mean of the D1 and R1 means (`clean_seg_asr.loso_shared`, ties → family order). No training. References only in dev
rows and the scorer. No family extension after results are seen.

## LLM

`Qwen/Qwen3-8B-Base` (Apache-2.0, bf16, ≈ 16.4 GB), own venv `envs/textllm/venv` (torch 2.9.1+cu128, transformers
4.57.6). Selection only: the LLM scores given strings, it never generates. Worker
`mtasr/ensemble/clean_seg_workers/textllm_score_worker.py`; GPU use only when ≥ 18 GB are free (poll 60 s), process
memory fraction capped at 18 GB.

**Scored text.** All strings are normalised characters (`textnorm.tokenize`, as everywhere in the fusion; no punctuation).
Prompt = header `以下是中文口语对话中同一位说话人的连续发言转写（无标点）。\n` + the adopted system's texts of the
previous ≤ 2 non-empty segments of the same speaker label (anchor order), one per line, each followed by `\n`.
Continuation = candidate segment text + `\n`. Prompt and continuation are tokenised separately and concatenated;
LL = sum of the continuation tokens' log-probs; length-normalised LL = LL / number of continuation tokens (incl. `\n`).

## Positions and candidates (reference-free, from the adopted fusion)

The adopted CN-n5 voting is recomputed with full tallies (slots = MOSS characters, gaps = insertion points; option
weights incl. the MOSS anchor 1.5 on CD / 3 on S; must reproduce the adopted texts exactly). At each position:
m = MOSS option (base char at a slot, "" at a gap), w(o) = total weight of option o, a1 / a2 = the best / second-best
non-MOSS option with voter weight > 0, margin d = w(m) − w(a1), adopted option = the fusion winner.

- **Tie zone T_δ** (δ ∈ {0.5, 1.0}): positions with an a1 and |d| < δ. Candidates: m, a1, and a2 if w(a2) > w(m) − δ.
- **1-best agreement zone (S only, both δ)**: the 7 S voters' 1-best strings (FireRed b3n3 top-1, Qwen3 greedy, × raw /
  tse / sep; VibeVoice when present) aligned to MOSS as in the adopted rule; if the most frequent non-MOSS option b has
  3 or 4 agreeing voters, the position is in the zone with candidates m, a1 (if any), b (deduplicated, ≤ 3).
- Candidate strings = the adopted output of the segment with only that position set to the candidate option. The LLM
  picks the candidate with the highest length-normalised LL (ties → adopted option). Decisions are taken independently
  per position and then all applied to the segment.
- **Veto** (variant V): at every position outside the zone where the adopted option ≠ m, the two candidates "adopted"
  and "m" are scored; the position reverts to m if LL_total(m) − LL_total(adopted) > 2 nats (total, not length-normalised).

## Family (fixed, 4 configs; applied to CD and S together)

| config | rule |
|---|---|
| `T05` | δ = 0.5, LLM decides tie-zone positions only |
| `T10` | δ = 1.0, ties only |
| `TV05` | δ = 0.5, ties + veto |
| `TV10` | δ = 1.0, ties + veto |

## Evaluation

1. **Dev first (ORACLE, not used for any decision)**: tie-zone size per class (CD = clean + dom80, S) and δ (positions,
   segments, by sub-zone δ / 1-best); for each position the plain Levenshtein distance (F34) of every candidate segment
   string to the own-speaker reference in [start, end] (`pipeline_fusion.oracle_own(·, 0)`); "decidable" = candidates
   differ in distance; accuracy of the LLM pick vs the adopted rule vs always-MOSS vs always-a1 on decidable positions;
   precision of the LLM's changes vs the adopted output ((changed − net) / (2·changed)) and net error change; same for
   the veto decisions.
2. Each config scored as a full system in-sample per recording (cpCER, S / I / D, chars changed vs the adopted system);
   family LOSO (`hyps/moss-r20c__loso`); verdict under the rule.
3. Qualitative dump of 30 decisions (15 where the LLM agrees with the reference-better candidate, 15 where it does not;
   fixed seed 0, from decidable positions of T10/veto), GPU minutes.

Hyps `hyps/moss-r20c__<cfg>`, `hyps/moss-r20c__loso`; results `results/phase2/r20c/results.md`, `results.csv`;
logs `logs/phase2/r20c*.log`.
