# R19 pre-registration — target-speaker VAD (SOND) as the activity source for the dom80 / S classes

Written 2026-12-12 ≈ 17:35, after the SOND runs and the dev DER / overlap table (step 3, reference-aware, below), and
before any R19 class set was used for text fusion or any R19 cpCER existed. Known beforehand: all ledger rows up to R18,
F22, F27, the R19 dev table (`dev_der_macro.csv`): SOND (model-card binarisation) DER 32.65 / 39.41 (Nemotron 25.93 /
27.48), overlap recall 36.8 / 32.5 (29.8 / 27.1), overlap precision 77.5 / 73.5 (90.4 / 90.5), confusion 8.8 / 13.3
(2.4 / 2.6); union recall 54.6 / 57.1, precision 67.2 / 52.0; intersection recall 15.3 / 11.4.

**Adopted best** `hyps/moss-r18__compose-insample` (CN-n5 on CD + CN-n5 on S): D1 31.18 / R1 31.41 in-sample, LOSO
**31.21 / 31.44**. **Adoption rule**: family-LOSO composite ≤ 31.21 (D1) and ≤ 31.44 (R1) on both tracks, and no
recording of that composite worse than the adopted in-sample per-recording value by > 0.3 pp.
Protocol: D1 / R1 independent, one parameter set shared by both devices; LOSO = hold out one session (both devices),
select on the other 4 recordings by the mean of the D1 and R1 means (`clean_seg_asr.loso_shared`, ties → family order as
listed). References only in dev / ORACLE rows and in the scorer (`p2score`). No training. Family not extended after
results are seen.

## Model (step 1–2)

SOND `iic/speech_diarization_sond-zh-cn-alimeeting-16k-n16k4-pytorch` (Apache-2.0, AliMeeting-trained, 16 profile
slots, ≤ 4 simultaneous speakers, power-set output at 80 ms) with its own x-vector profile extractor
`iic/speech_xvector_sv-zh-cn-cnceleb-16k-spk3465-pytorch` (Apache-2.0). It cannot take ERes2Net-aug centroids (its
speaker encoder expects its own 256-d x-vectors), so each adopted speaker's profile = one x-vector of the concatenation
of that speaker's adopted single-speaker segments (anchor segments overlapping no other segment, ≥ 1 s, longest first,
≤ 60 s; fallback < 5 s → ≥ 0.5 s; < 3 s → all its segments — used for S04 of 20260915-6 on both devices). 16 s windows,
8 s shift, PSE posteriors averaged; activity = the model card's binarisation (PSE argmax, median filter 83 frames,
segments ≤ 10 frames dropped). Fixed before the dev table; the marginal-posterior > 0.5 variant is dev-only.

## Family (4 configs, fixed)

activity ∈ {**nemo** (adopted; Nemotron posteriors > 0.5), **sond**, **union** (frame OR after mapping Nemotron channels
to adopted speakers with `ovl_tse.nemo_map`; unmapped Nemotron channels kept), **inter** (frame AND; unmapped dropped)}.
Only the class definitions change: C (non-overlapped ≥ 1 s) unchanged; **D** = anchor-overlapped ≥ 1 s with one
speaker alone on ≥ 80 % of its 10 ms frames under the activity (formula of `asr_ens2.dominance`); **S** = the remaining
anchor-overlapped ≥ 1 s segments whose speaker has an enrolment. Speaker count / split-merge, labels, times, the
ERes2Net centroid step, and the TSE **enrolment** (Nemotron single-speaker segments, `ovl_tse.enrol_segments`) are
unchanged: re-deriving the enrolment from another activity would require re-extracting and re-decoding all ≈ 1,240 S
crops (≈ 60 GPU-min), above the step's budget. Text rule per class = the adopted R18 CN-n5 rule (CD: MOSS w 1.5 vs
FireRed / Qwen3 5-best confusion networks on pad-0.2 raw crops; S: MOSS w 3 vs FireRed / Qwen3 × raw / TSE / sep 5-best
CN (pad 0.3) + VibeVoice 1-best, VibeVoice abstaining as in R14-A). Check: `nemo` must reproduce
`moss-r18__compose-insample` exactly.

Segments that move into D need FireRed / Qwen3 5-best decodes (beam 5) of their pad-0.2 raw crops; segments that move
into S need WeSep-TSE / MossFormer2 crops (same code as `ovl_retx.cmd_extract`) + 6 × 5-best decodes. **Budget gate**:
if the new crops + decodes for the union over the 4 sources are estimated (from the R18 / R10 per-crop costs incl.
model loading) at > 15 GPU-min, the set changes are reported and the step stops before scoring.

Reported: class sizes / moves per source, in-sample cpCER per config and recording, family-LOSO composite (selection
per fold), verdict.
