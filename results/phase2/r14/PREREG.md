# R14 pre-registration — (A) VibeVoice-ASR v2 as a 7th voter on S; (B) joint embedding AND Nemotron attribution rule

Written 2026-12-12 14:55 JST, before any R14 number was computed (no VibeVoice-on-S statistic, no joint-rule move or
score existed). Known beforehand: all ledger numbers up to R13-A (R1-D2 VibeVoice whole-file 63.14 / 51.13; R2-B
VibeVoice closed as INSERT/REASSIGN partner; R12-A v6/v8 tables; R4-B/R6-A centroid and M1/M2 results).

**Adopted best** = `hyps/moss-fefuse__v6-F2-w3`: D1 31.30 / R1 31.62 in-sample, family LOSO 31.43 / 31.74; per recording
D1 28.34 / 46.79 / 18.76, R1 27.55 / 52.32 / 14.99. **Adoption rule (both parts)**: a family's LOSO composite ≤ 31.43 (D1)
and ≤ 31.74 (R1), and no recording worse than the adopted best (in-sample per recording) by > 0.3 pp.
Protocol: D1 and R1 independent tracks, never combined; one parameter set shared by both devices; LOSO = hold out one
session (both devices), choose on the other 4 recordings by mean cpCER (`clean_seg_asr.loso_shared` /
`reattr_sens.loso_shared`, ties → config order as listed here). cpCER only via `p2score` (the library behind
`scripts/score_systems.py`); every final system is re-scored with `scripts/score_systems.py` into `scored/`.
References only in dev / ORACLE rows. No training. CPU only. Code `mtasr/ensemble/r14.py` (library reuse, nothing
modified: fe_fusion, fe_fusion2.err_sets, ovl_retx, asr_ens, diar_guided, reattr2, reattr_sens, ovl_tse, p2score).
No family is extended after results are seen.

## R14-A — VibeVoice-ASR v2 (`hyps/vibevoice_asr-v2`) as an independent 7th voter on S

Segment set S and MOSS base text exactly as R12-A: the 1,238 extracted segments of `ovl_retx.s_set` (base text =
`moss-asrens2__ovldom__B-dom80`; all segments outside S keep the adopted text, which equals B-dom80 there).
Voters V6 = FR × {raw, tse, sep} + QW × {raw, tse, sep} (R12-A caches, `fe_fusion.seg_voters("v6", …)`).

**VibeVoice voter (VV)**, per recording, reference-free, R6-C rule (`asr_ens.nemo_of` + `asr_ens.candidates`, unchanged):
- the anchor (B-dom80) speakers and the VibeVoice speakers are each Hungarian-mapped onto the Nemotron-3 speakers
  (`diar_guided` `Diar.seg_matrix` → `cooc` → `hungarian`, threshold 0.5); anchor segment i gets Nemotron speaker n_i
  (None if its label has no partner);
- candidate text for S segment i = VibeVoice segments mapped to n_i that overlap [start_i, end_i] by ≥ 50 % of their
  own duration (full text) or by ≥ 50 % of the anchor segment's duration (text clipped to the span by uniform char
  spreading), concatenated in time order;
- VV **abstains** if n_i is None or no VibeVoice segment qualifies. Abstention rate reported per recording with the
  reason (anchor unmapped / no qualifying same-speaker VibeVoice segment), plus the share of VibeVoice characters on a
  mapped speaker.
VV is Levenshtein star-aligned to the MOSS characters (`asr_ens.align`) like every other voter.

**Dev (ORACLE target; reported regardless of any gate)**
1. Segment CER on S = Σ Levenshtein(text, own-speaker reference in [start, end]) / Σ |ref| (`ovl_retx.oracle_targets(key,
   0.0)`, R10-A definition), for MOSS and the 6 voters and VV: (a) on the VV-covered subset (all texts on the same
   segments), (b) on all of S with VV's abstentions counted as empty text. Per recording, per device, pooled.
2. Error overlap on the VV-covered subset: `fe_fusion2.err_sets` (R13-A definition): J_same (Jaccard of identical wrong
   outputs at the same reference position) primary, J_pos secondary; pairwise matrix over MOSS + 6 voters + VV.
3. Precision-by-support (R12-A definition, (changed − net) / (2·changed) vs own-speaker reference in [start−1, end+1]):
   top non-MOSS option per slot / gap and its unweighted support k among the 7 voters (VV abstaining = not supporting),
   == k and ≥ k, per recording and pooled, by edit type; plus the split by (support among the 6 old voters k6, VV
   supports yes / no).

**Configs (fixed, 4)**: F2 weighted char-ROVER `asr_ens.vote(MOSS, voters, w_anchor = w, k_min = 1, sub_only = False)`:
`V7-F2-w3`, `V7-F2-w4` (6 voters weight 1 + VV weight 1), `V7b-F2-w3`, `V7b-F2-w4` (VV weight 2). When VV abstains a
segment is voted by V6 alone with the same w. Reproduction check (not a config): `V6-F2-w3` must reproduce
`moss-fefuse__v6-F2-w3` exactly.
**Gate**: system scoring + LOSO only for configs whose pooled per-config precision (dev) ≥ 0.55. Family = the gated
configs among the 4 (order as listed); LOSO composite `hyps/moss-r14a__loso-F2`; in-sample hyps `hyps/moss-r14a__<cfg>`.
Adoption rule as above.

## R14-B — joint attribution rule (ERes2Net-aug centroid AND Nemotron dominant speaker)

Stage: reproduce round 4 `moss-diarg__nemotron3__beam2__M3-diar+c0.05` with `diar_guided` on the beam2 segments
(`set_segments("moss__beam2", {"beam2": "moss__beam2", …})`): L3 = `m3(key, "nemotron3", labels(moss__beam2), "diar",
post=None)` (after M3, before the centroid step); baseline = `centroid_step(key, L3, 0.05)` — must reproduce the
round-4 hyps' labels exactly (check reported).

**Joint rule** (one simultaneous pass from L3, replacing the centroid step): segment i moves from its label l to
speaker k ≠ l only if BOTH
- (a) embedding: centroids = the adopted ones (`reattr2.per_model_scores` on L3: ERes2Net-aug non-overlapped
  embeddings, raw L2, `reattribute.centroids` LONG_S rule); k = argmax cosine of i's embedding to the centroids and
  cos_k − cos_l > m (the adopted step's strict inequality), m ∈ {0, 0.05};
- (b) Nemotron: d = the Nemotron speaker with the most active time in i (`Diar.seg_matrix`, threshold 0.5), share =
  active time of d / segment duration ≥ s, s ∈ {0.5, 0.7}, and the M1 Hungarian map (Nemotron speakers ↔ L3 labels by
  co-occurrence time, `diar_guided.cooc` / `hungarian`) maps d to k.
Scope (i) **nonovl**: only segments with ≥ 0.6 s anchor-non-overlapped speech, embedding = the non-overlapped one (as the
adopted step). Scope (ii) **all**: every segment; embedding = the non-overlapped one where it exists (≥ 0.6 s), else
the whole-segment ERes2Net-aug embedding (`full` in the same reattr2 cache file; NaN → not movable).
Configs (8, order): `J-nonovl-m0.05-s0.5`, `J-nonovl-m0.05-s0.7`, `J-nonovl-m0-s0.5`, `J-nonovl-m0-s0.7`,
`J-all-m0.05-s0.5`, `J-all-m0.05-s0.7`, `J-all-m0-s0.5`, `J-all-m0-s0.7`. Baseline (adopted centroid-only step) =
`C-nonovl-m0.05`.

**Reported**: moves per recording vs L3 (split anchor-non-overlapped / overlapped) and vs the baseline (added / removed);
**ORACLE move accuracy (dev)**: (1) primary `reattr_sens.oracle_move_correct` on moved segments that have a clean
reference label (dominant ref speaker ≥ 50 % of the segment, others ≤ 20 %): correct if the new label's dominant ref
speaker equals it; also the same for the moved segment's old label (was it right before?); (2) secondary, all moved
segments: correct if the new label's dominant ref speaker equals the segment's time-dominant ref speaker.
Stage-3 cpCER (`p2score`, in-sample per recording and means) for the 8 configs and the baseline; **LOSO primary = the
8-config family** (`hyps/moss-r14b__loso-J`), compared to 32.44 / 32.33; secondary = 9 configs (baseline + 8).

**Stage-3 gate** (for the full pipeline): in-sample stage-3 mean ≤ 32.44 (D1) and ≤ 32.33 (R1) with at least one track
strictly lower (by ≥ 0.005), and no recording worse than the baseline by > 0.3 pp.
**Full pipeline for gated configs**: stages 4–5 (asr_ens r6b, asr_ens2 r7b, ovl_retx sets/caches, fe_fusion v6 F2-w3)
change text only, and their segment sets (clean flags, Nemotron dominance ≥ 0.8, S) and the FR/QW raw-crop texts depend
on segment times only, which the joint rule does not change. The label-dependent inputs are the WeSep/MossFormer2
crops of S (target speaker = own label, enrolment = `ovl_tse.enrol_segments` on the labels). Hence for a gated config:
if (1) no S segment changes its label and (2) `enrol_segments` with the new labels equals the adopted one on every
recording, the full pipeline output is exactly the adopted texts with the new labels (CPU, written as
`hyps/moss-r14b__full-<cfg>`); otherwise re-extraction (GPU) would be needed → stop, report stage-3 only for that config
(no approximation is scored as a full-pipeline result). Full-pipeline family = the gated configs that are
computable; LOSO composite `hyps/moss-r14b__full-loso`; adoption rule as above (vs 31.43 / 31.74 and per recording vs
the adopted best).
