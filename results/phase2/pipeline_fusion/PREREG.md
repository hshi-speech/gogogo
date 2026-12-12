# Pipeline fusion (round 15) — pre-registration

Written 2026-12-12 15:10 JST, before any number of this experiment was computed (no P1 transcript, no candidate
mapping, no dev statistic, no score). Known beforehand: all ledger numbers up to R14 (adopted `moss-r14a__V7-F2-w3`
D1 31.27 / R1 31.49, family LOSO 31.29 / 31.54; per recording D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95;
P2 `moss-chunk600-nemolink__hung+c0.05` 34.50 / 32.96; P3 `vibevoice_asr-v2` 63.14 / 51.13; P4
`doverlap-S1-exclusive__sensevoice__none` 57.88 / 54.74; P1-11 fusion failure; R14-A precision-by-support).

**Adoption rule**: a family's LOSO composite ≤ 31.29 (D1) and ≤ 31.54 (R1), and no recording of the LOSO composite worse
than the adopted best (in-sample per recording) by > 0.3 pp. Protocol: D1 and R1 independent tracks, never combined;
one parameter set shared by both devices; LOSO = hold out one session (both devices), pick on the other 4 recordings by
mean cpCER (`clean_seg_asr.loso_shared`, ties → config order as listed here). cpCER only via `p2score` (library behind
`scripts/score_systems.py`); every final hyps set is re-scored with `scripts/score_systems.py` into `scored/`.
References only in dev / ORACLE rows. No training. No family is extended after results are seen.
Code: `mtasr/ensemble/pipeline_fusion.py` (library reuse, nothing modified: asr_ens, asr_ens2, ovl_retx, fe_fusion,
fe_fusion2, r14, diar_guided, clean_seg_asr, ovl_tse, p2score).

## Pipelines
- **P0** anchor = adopted `moss-r14a__V7-F2-w3` (segments, labels and times identical to the round-4 system
  `moss-diarg__nemotron3__beam2__M3-diar+c0.05`; base text for voting = round-4 text, as in R6-B/R7-B/R12-A/R14-A).
- **P1** Nemotron-segmented cascade (new): every segment of `results/phase2/diar_guided/rttm/nemotron3/<rec>.rttm` with
  duration ≥ 0.6 s (max RTTM segment is 8.5 s, so no splitting), crop padded 0.2 s, transcribed by FireRedASR2-AED
  (`P1-FR`) and Qwen3-ASR-1.7B (`P1-QW`) with the existing workers (`clean_seg_workers`, own venvs, batch settings of
  `asr_ens.WORKER_BATCH`); cache `results/phase2/pipeline_fusion/asr/nemo_seg/<model>/<rec>.json`. Speaker = the RTTM
  label (= Nemotron column, native, no mapping). Standalone systems `hyps/nemo-cascade__fireredasr2` and
  `hyps/nemo-cascade__qwen3asr` (all ≥ 0.6 s segments, text as decoded; empty texts dropped) scored for the record.
- **P2** `moss-chunk600-nemolink__hung+c0.05`; **P3** `vibevoice_asr-v2`; **P4** `doverlap-S1-exclusive__sensevoice__none`.
  P2–P4 speakers Hungarian-mapped onto Nemotron with `asr_ens.nemo_of` (R6-C/R14-A rule, threshold 0.5).

## Segment classes (on the anchor; all reference-free, existing definitions)
C = clean ≥ 1 s (`asr_ens.b_targets`), D = dom80 (`asr_ens2.ovl_targets(k, 0.8)`), S = the 1,238 extracted overlapped
segments (`ovl_retx.extract_info`). Segments < 1 s are never changed.

## A. Cross-pipeline text fusion, per class, anchor-privileged
**Candidate text** of pipeline p for anchor segment i (Nemotron speaker n_i = `asr_ens.nemo_of(anchor)`): the R6-C /
R14-A rule `asr_ens.candidates` (p's segments on n_i overlapping [start_i, end_i] by ≥ 50 % of their own duration — full
text — or by ≥ 50 % of the anchor segment's duration — text clipped by uniform char spreading), concatenated in time
order. p **abstains** if n_i is None or nothing qualifies (rates reported per pipeline × class × recording, with reason).
Abstaining voters do not vote (they are NOT counted as empty text).

**Dev (ORACLE target, reported regardless of any gate)**, per class (C, D, S), per pipeline (P1-FR, P1-QW, P2, P3, P4)
and the existing voters (C/D: MOSS, FR, QW of the clean/ovl80 caches; S: MOSS, 6 front-end voters, VV = P3):
1. segment CER vs the own-speaker reference in [start, end] (speaker = cpCER assignment of the adopted system,
   `ovl_tse.ref_text_in`), (a) on the subset covered by the pipeline (all texts on the same segments), (b) pipeline CER
   with abstentions as empty text;
2. error overlap J_same / J_pos (`fe_fusion2.err_sets`) between each new pipeline and the existing voters on its covered
   subset;
3. precision-by-support (R12-A/R14-A definition: (changed − net)/(2·changed) vs own-speaker reference in
   [start−1, end+1]) of the top non-MOSS option per slot/gap, split by support among the existing voters (C/D: k2 of
   FR, QW; S: k7 of the 6 voters + VV) × whether the new pipeline supports it (yes / no), per new pipeline (P1-FR,
   P1-QW, P1 = either P1 voter, P2, P4; P3 on C/D).

**Configs (fixed, 8)** — weighted char-ROVER `asr_ens.vote(base, voters, w_anchor=w, k_min=1, sub_only=False)`, every
voter weight 1:
- family (i) **C+D** (S keeps the adopted text): voters FR + QW + extra set X, MOSS weight w:
  `CD-P3-w1.5`, `CD-P3-w2`, `CD-P1-w1.5`, `CD-P1-w2`, `CD-P1P3-w1.5`, `CD-P1P3-w2`
  (X = {P3}; {P1-FR, P1-QW}; {P1-FR, P1-QW, P3}). FR/QW texts as in R7-B (`asr_ens2.cand`, missing = empty, exactly
  the adopted rule); reproduction check: X = ∅, w = 1.5 must give the adopted text on every C/D segment.
- family (ii) **S** (C/D keep the adopted text): V7 (6 voters + VV, R14-A `r14.a_seg` inputs) + X, MOSS w3:
  `S-V7+P1-w3` (X = {P1-FR, P1-QW}), `S-V7+P2-w3` (X = {P2}). Reproduction check: X = ∅ must give the adopted text.
**Gate**: pooled per-config precision (dev; config text vs MOSS base, on its class) ≥ 0.55. Scoring + LOSO only for
gated configs. Family LOSO composite = gated configs of that family (order as listed): `hyps/moss-pf2__loso-CD`,
`hyps/moss-pf2__loso-S`; in-sample hyps `hyps/moss-pf2__<cfg>`. If both families have a gated config, the composition
`hyps/moss-pf2__loso-CDxS` (per fold: the (i) pick's C/D texts + the (ii) pick's S texts; no new selection) is also
scored and tested with the same rule. Reported per family: in-sample + LOSO per recording, S/I/D, chars changed vs the
adopted system, ORACLE improved / worse segments of the change vs the adopted system (`asr_ens.oracle_changes`).
**P4** enters no scored config unless its pooled covered-subset segment CER on a class is within 10 pp of MOSS's on the
same segments; if that happens on a class, it is reported but NOT added (the family is fixed above; noted as a lead).

## B. Plain pipeline-level fusion (no anchor privilege), in-sample only
Pipelines {P0, P1-FR, P2, P3}. Common frame: the Nemotron RTTM segments ≥ 0.6 s (P1's segmentation; speaker N<k>).
For each such segment, each pipeline's candidate text by the same `candidates` rule (P1-FR: its own text; P0/P2/P3 via
their Nemotron mapping; abstention = no vote). **B-rover**: equal-weight char-ROVER — backbone = the medoid candidate
(min summed Levenshtein to the others; ties → order P0, P1-FR, P2, P3), all other non-abstaining candidates weight 1,
backbone weight 1 (`fe_fusion.medoid_rover`). **B-mbr**: per recording, choose the whole pipeline (its own complete
output, own segmentation) with the minimum summed reference-free cp distance to the other three (meeteval cpWER on
normalised characters with one system as pseudo-reference, symmetrised by averaging both directions). In-sample cpCER
per recording for both, compared with P0; no adoption claim (no parameters, but not LOSO-eligible as a tuned family —
reported as in-sample; selection by B-mbr is reference-free so its score is also its LOSO score).

## C. Segment-level union where the anchor has nothing
On top of the adopted system: each P1 segment ≥ 1 s with a non-empty P1-FR text whose Nemotron speaker n has an anchor
partner label (inverse of the anchor's Nemotron Hungarian map) is inserted (speaker = that label, times = the RTTM
segment, text = P1-FR) if the summed time overlap of anchor segments with that same label is < t × its duration.
Configs `U-t0.3`, `U-t0.5` (family of 2, LOSO `hyps/moss-pf2__loso-U`). Reported: inserted segments / chars per
recording, skipped for unmapped speaker, in-sample + LOSO per recording, S/I/D. Adoption rule as above.

## Bookkeeping
GPU minutes from worker logs (`gpu_runs.jsonl`); log `logs/phase2/pipeline_fusion*.log`; results `results.md`,
`results.csv`. In-sample vs LOSO stated on every number.
