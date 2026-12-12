# R21 — complete separation + single-speaker-ASR pipelines, fused with the adopted system as *systems* — pre-registration

Written 2026-12-12 19:10 JST, before any output of this experiment existed (no TSE stream, no VAD segment, no
transcript, no mapping, no dev statistic, no score). Known beforehand: all ledger numbers up to R20 (adopted
`moss-r18__compose-insample` D1 31.18 / R1 31.41 in-sample, family LOSO 31.21 / 31.44; per recording D1 28.48 / 46.48 /
18.57, R1 27.15 / 52.24 / 14.83; P1 Nemotron cascade 39.27 / 37.35; R1-C2 MOSS on MossFormer2 streams 62.7–92.2; R10-A,
R11-A/B/C, R12-A, R15, R20-A; F1 / F14 / F28 / F29 / F33 / F35). Two reference-free checks were run on 400 s of
20260909-1_D1 to fix the VAD input level (Silero speech time 258 s raw vs 336 s after RMS normalisation, Nemotron
speech share 74 % ≈ 297 s) — no transcript, no reference.

**Adoption rule**: a family's LOSO composite ≤ 31.21 (D1) and ≤ 31.44 (R1), and no recording of the LOSO composite worse
than the adopted system (in-sample, per recording) by > 0.3 pp. D1 / R1 independent tracks, never combined; one
parameter set shared by both devices; LOSO = hold out one session (both devices), pick on the other 4 recordings by mean
cpCER (`clean_seg_asr.loso_shared`, ties → config order as listed here). cpCER via `p2score` (library behind
`scripts/score_systems.py`); final hyps re-scored with `scripts/score_systems.py` into `scored/`. References only in
dev / ORACLE rows and the scorer. No training. No family extended after results are seen.
Code: `mtasr/ensemble/r21.py` (library reuse, nothing modified: asr_ens, clean_seg_asr, ovl_tse, ovl_retx, r17, r18,
pipeline_fusion, fe_fusion, fe_fusion2, diar_guided, reattr2, tse.wesep, p2score).

## Common inputs (reference-free)
- **Speaker set** = the adopted system's labels per recording (identical labels / times to the round-4 anchor and
  B-dom80). **Enrolment** per speaker = `ovl_tse.enrol_segments` (anchor segments ≥ 1 s that are ≥ 90 % Nemotron-single
  on the speaker's Hungarian-mapped Nemotron column, longest first, ≤ 40 s), audio cut from the mixture; speakers with
  < 1 s of enrolment get no stream / are no assignment target (as `ovl_retx`).
- **VAD** = Silero VAD 6.2.1 (MIT; local torch-hub copy, jit model, CPU) on the stream scaled to −30 dBFS RMS (VAD input
  only; streams with RMS < −90 dBFS have no speech): threshold 0.5, min speech 250 ms, min silence 300 ms, speech pad
  100 ms, max speech 15 s (Silero's own split); segments < 0.6 s dropped.
- **ASR** = the existing 1-best workers (`clean_seg_workers/fireredasr2_worker.py` beam 3, `qwen3asr_worker.py` greedy;
  own venvs; batch settings `asr_ens.WORKER_BATCH`), on the stream audio itself (no level change), pad 0. One recording per
  process; GPU check before each step (wait while < 10 GB free); ≤ 8 GB per process.
- Hyps: one segment per transcribed stream segment with non-empty normalised text; text as decoded.

## Pipelines (standalone systems, no parameters tuned)
- **P-TSE**: per enrolled speaker, WeSep BSRNN (`tse.wesep.WeSepTSE`, bsrnn_ecapa_vox1) over the whole recording in
  20 s windows advanced by 20 s with 2 s overlap and a linear cross-fade (wrapper's per-window least-squares gain) →
  `data/frontend/tse_wesep/<rec>/<spk>.wav`; stream = speaker.
  - segmentation **vad** (primary): VAD on the stream → `hyps/ss-asr__tse-fr`, `hyps/ss-asr__tse-qw`;
  - segmentation **nemoseg** (second variant): the speaker's own Nemotron activity (its Hungarian-mapped column,
    `ovl_tse.nemo_map`), dilated by 0.3 s on both sides, runs merged, ≥ 0.6 s, runs > 15 s split into equal pieces
    ≤ 15 s → `hyps/ss-asr__tse-fr-nemoseg`, `hyps/ss-asr__tse-qw-nemoseg`.
- **P-CSS**: the existing NOTSOFAR CSS streams `data/frontend/css_sc/<rec>/stream{0,1,2}.wav`; VAD per stream; each
  segment's stream audio embedded with ERes2Net-aug (`reattr2.ERes2NetAugEmbedder`), cosine to each enrolment embedding
  (mixture enrolment audio); assigned to the best speaker if best − second ≥ 0.05, else dropped (abstain); FireRed →
  `hyps/ss-asr__css-fr`.
- **P-MF2**: the round-1 MossFormer2 whole-file streams `data/frontend/ss2/<sess>/<dev>.s{1,2}.wav` (exist); same VAD /
  attribution / FireRed → `hyps/ss-asr__mf2-fr`.
- **Standalone report** (dev): cpCER, CER, DER, S/I/D, number of hypothesis speakers, per recording and D1 / R1 mean;
  VAD speech time, abstention of the embedding assignment, GPU minutes.

## Mapping onto the anchor (A, B)
Pipeline speaker label (an adopted label) → Nemotron column via the anchor's own label→column map
(`asr_ens.nemo_of(ANCHOR)`; labels without a column make their segments unmapped). Candidate text of pipeline p for
anchor segment i on column n_i: `asr_ens.candidates` (p's segments on n_i overlapping by ≥ 50 % of their own duration —
full text — or ≥ 50 % of the anchor segment — text clipped by uniform char spreading), concatenated in time order;
nothing qualifying = abstain (no vote). Classes as adopted: CD = clean ≥ 1 s + dom80, S = the 1,238 extracted
overlapped segments (`r17.classes` = `pipeline_fusion.classes`).

## A. Anchor-privileged per-class fusion with the adopted CN fusion (10 configs)
Adopted rule (R18 CN-n5): per segment, MOSS anchor weight w (CD 1.5, S 3), the FireRed / Qwen3 5-best confusion-network
voters (CD: FR, QW on the clean / dom80 crops; S: FR / QW × raw / tse / sep) + VV (S), weighted plurality per slot / gap,
ties → MOSS (`r18.votes_of` / `vote_detail`). Added: each listed pipeline's mapped candidate as a 1-best voter of weight 1
(abstaining pipelines do not vote). Sets X: `TSEfr` = {P-TSE-fr}; `TSEfrqw` = {P-TSE-fr, P-TSE-qw}; `CSS` = {P-CSS};
`MF2` = {P-MF2}; `ALL` = {P-TSE-fr, P-TSE-qw, P-CSS, P-MF2} (P-TSE = the vad segmentation).
Configs, in this order: `CD-TSEfr`, `CD-TSEfrqw`, `CD-CSS`, `CD-MF2`, `CD-ALL` (S keeps the adopted text), `S-TSEfr`,
`S-TSEfrqw`, `S-CSS`, `S-MF2`, `S-ALL` (CD keeps the adopted text). Reproduction check: X = ∅ must reproduce
`moss-r18__compose-insample` on every segment.
**Dev (ORACLE, reported regardless of any gate)**: abstention per pipeline × class × recording; segment CER vs own-speaker
reference in [start, end] (`pipeline_fusion.oracle_own`, ctx 0) of each pipeline on its covered subset vs MOSS and the
existing voters' 1-best; error overlap J_same (`fe_fusion2.err_sets`) with MOSS and each existing voter on the covered
subset; precision-by-support: top non-MOSS option per slot / gap (`fe_fusion.top_edits`) among the existing voters'
1-best (+ VV on S) and the new group, split by support among the existing voters (k_old) × whether the new group supports
it, precision = (changed − net)/(2·changed) with **plain Levenshtein** vs the own-speaker reference in [start, end]
(F34); per-config precision of the config's edits vs MOSS base (same measure).
**Gate**: pooled per-config precision ≥ 0.55 on its class. Families: CD = gated CD configs, S = gated S configs (LOSO
selection within the family); composition CDxS per fold (the CD pick's CD texts + the S pick's S texts) if both families
have a gated config. Each family / the composition is tested with the adoption rule. Hyps `hyps/moss-r21__<cfg>`,
`hyps/moss-r21__loso-{CD,S,CDxS}`. Reported: in-sample + LOSO per recording, S/I/D, chars changed vs adopted, ORACLE
better / worse segments.

## B. SS+ASR pipelines fused without MOSS (in-sample; no tuned parameters)
Common frame = the Nemotron RTTM segments ≥ 0.6 s (R15 P1 frame, speaker N<k>). For each, the candidates of
{P-TSE-fr, P-TSE-qw, P-CSS, P-MF2} by the mapping above (abstention = no vote); equal-weight medoid char-ROVER
(`fe_fusion.medoid_rover`); non-empty outputs → `hyps/ss-asr__B-rover`. Standalone score.
**B-mbr**: per recording choose between {adopted, B-rover} the one with the minimum summed symmetric reference-free cp
distance (meeteval cpWER on normalised characters with one system as pseudo-reference, averaged over both directions) to
the other systems of the evidence set {adopted, B-rover, P-TSE-fr, P-TSE-qw, P-CSS, P-MF2} → `hyps/moss-r21__B-mbr`.
Selection is reference-free, so its in-sample score is also its LOSO score; tested with the adoption rule.

## C. Union where the anchor has no segment of that speaker
On top of the adopted system: each P-TSE-fr segment ≥ 1 s with non-empty text (speaker = its stream's label) is inserted
(times = the segment, text = its FireRed text) if the summed time overlap of the adopted segments with the same label is
< t × its duration. t ∈ {0.3, 0.5} (the requested family); the segmentation variant is not fixed by the request, so both
are included: configs in order `C-vad-t0.3`, `C-vad-t0.5`, `C-nemo-t0.3`, `C-nemo-t0.5` (family of 4, LOSO
`hyps/moss-r21__loso-C`). Reported: inserted segments / chars per recording, in-sample + LOSO per recording, S/I/D.

## Bookkeeping
GPU minutes from the per-process logs (`results/phase2/r21/gpu_runs.jsonl`); logs `logs/phase2/r21*.log`; results
`results.md`, `results.csv`. In-sample vs LOSO stated on every number.
