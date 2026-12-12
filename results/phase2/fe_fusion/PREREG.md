# R12-A pre-registration — cross-front-end fusion on the overlapped segment set S

Written 2026-12-12 13:30 JST before any number of this experiment was computed (the R10-A per-version single-pair
numbers in `results/phase2/ovl_retx/results.md` were already known; no multi-front-end statistic had been computed).

Anchor = adopted best `hyps/moss-asrens2__ovldom__B-dom80` (D1 31.81 / R1 31.99, LOSO identical; per recording D1 28.88 /
47.51 / 19.05, R1 27.90 / 53.06 / 15.01). D1 and R1 independent tracks, parameters shared, LOSO = hold out one session
(both devices), choose on the other 4 recordings by mean cpCER (`clean_seg_asr.loso_shared`, ties → config order).
cpCER only via `p2score` / `scripts/score_systems.py`. References only in ORACLE/dev rows. Code: `mtasr/ensemble/fe_fusion.py`
(reuses `ovl_retx` sets / caches / targets / `with_texts`, `asr_ens.align` / `vote`). No training, no GPU.

## Segment set and voters
S = R10-A set (1,248 anchor-overlapped segments ≥ 1 s not in dom80; `ovl_retx.s_set`), restricted to the 1,238 extracted
segments (10 segments of 20260915-6_D1 without enrolment keep the anchor). All other segments = anchor.
- **6-voter run (v6)**: FR × {raw, tse, sep}, QW × {raw, tse, sep} from `results/phase2/ovl_retx/asr/<version>/<model>/<rec>.json`.
- **8-voter run (v8)**, only if `results/phase2/css_sc/asr/.done` appears within 90 min of the v6 run (poll 120 s): + FR × css,
  QW × css from `results/phase2/css_sc/asr/css/<model>/<rec>.json`. On segments where R11-B fell back to raw (no css
  item in the cache) the css voters **abstain** (they are not duplicated from raw).
Every voter is Levenshtein star-aligned to the MOSS characters (`asr_ens.align`): per MOSS slot a fill (char or "" =
deletion), per gap an inserted string.

## Feasibility (dev, ORACLE target) — written for every config regardless of the gate
Target = own-speaker reference chars in [start − 1, end + 1] (`ovl_retx.oracle_targets(key, 1.0)`). For a set of edits
applied to the MOSS text of a segment: changed = Levenshtein(MOSS, new), net = semiglobal(new) − semiglobal(MOSS);
**precision = Σ(changed − net) / (2 Σ changed)** (R10-A / R6-B formula), pooled over segments.
- **Support table**: at each slot / gap, the top non-MOSS option (most voters; ties → lexicographically first) and its
  support k = number of voters giving it. Precision and changed characters of applying exactly the support-k edits, for
  k = 1…n_voters and cumulatively ≥ k; per recording and pooled; also split by edit type (sub / del / ins).
- **Per-ASR support grid** (k_FR, k_QW) for the top option, pooled precision per cell (k_FR, k_QW ≥ 1).
- **Per-config precision** (the config's full edit set, i.e. new text vs MOSS), per recording and pooled, changed chars.

## Families (fixed; 5 configs per voter run)
1. **F1-t2 / F1-t3** cross-front-end agreement, same ASR: a non-MOSS option (substitution, deletion, or inserted string)
   at a slot / gap is applied iff ≥ t of FR's front-end outputs AND ≥ t of QW's front-end outputs give exactly that
   option (t = 2 or 3; v6: of 3 each, i.e. ≥ 4 / ≥ 6 voters; v8: of 4 each, abstaining css voters count as not supporting).
2. **F2-w2 / F2-w3** weighted char-ROVER over all voters: `asr_ens.vote(MOSS, voters (weight 1 each), w_anchor = w,
   k_min = 1, sub_only = False)` (weighted plurality per slot and gap including voters that agree with MOSS, ties → MOSS;
   substitution plus insertion / deletion as in the adopted rule).
3. **F3** front-end ROVER then ASR agreement: per ASR, `vote(raw text, [tse, sep (, css)] weight 1, w_anchor = 1, k_min = 1,
   sub_only = False)` (uniform plurality over that ASR's front-end outputs, raw is backbone / tie-breaker; if raw is empty
   the first non-empty of tse, sep, css is backbone) → one FR text and one QW text; then the adopted rover3w1.5 rule
   `vote(MOSS, [FRc, QWc], 1.5, 1, False)`.

**Gate**: system-level scoring and LOSO only for configs whose pooled per-config precision ≥ 0.55. Per family, LOSO over
that family's gated configs (`loso_shared`); also an all-gated-configs LOSO (reported). Hyps `hyps/moss-fefuse__<run>-<cfg>`
and `hyps/moss-fefuse__<run>-loso-<family>`.

## Direct replacement (user question; in-sample only, scored regardless of precision, never an adoption candidate)
MOSS text on S replaced by a cross-front-end consensus without a MOSS vote:
- **D-all** (primary): uniform plurality ROVER over all voters, backbone = the voter text with the smallest summed
  Levenshtein distance to the other voters (medoid; ties → order FR raw, tse, sep, (css), QW raw, tse, sep, (css)),
  `vote(backbone, others weight 1, w_anchor = 1, k_min = 1, sub_only = False)`.
- D-FRc, D-QWc (descriptive): the F3 per-ASR front-end consensus text alone.
Segments where every voter is empty: D-all gives "" (that is what replacement means).

## Adoption rule
A family's LOSO composite replaces the adopted best only if LOSO ≤ 31.81 (D1) and ≤ 31.99 (R1) and no recording is worse
than the anchor by > 0.3 pp; if several families qualify, the lowest mean (D1 + R1)/2 LOSO. No family extension after
seeing results. v6 and v8 reported separately.
