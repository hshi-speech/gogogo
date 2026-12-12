# R19 — target-speaker VAD (SOND) as the activity source for the dom80 / S classes

Code: `mtasr/diar/tsvad_run.py` (SOND worker, own venv `envs/sond/venv`), `mtasr/ensemble/r19.py` (dev table,
class sets, new crops / decodes, fusion, scoring, LOSO), `scripts/run_tsvad_sond.sh`. Pre-registration:
`results/phase2/r19/PREREG.md`. Logs: `logs/phase2/r19_tsvad.log`, `r19_extract.log`, `r19_asr.log`.
Frames / RTTM: `results/phase2/diar_guided/{frames,rttm}/sond/` (Nemotron layout + `act_default`).

## Verdict

**Not adopted.** Family LOSO (activity ∈ {Nemotron, SOND, union, intersection}) = **31.22 / 31.49**
(31.215 / 31.493) vs the rule ≤ 31.21 / 31.44: fails on both tracks (worst recording +0.16, 20260909-1_R1). No single
alternative source is better in-sample on both tracks: SOND 31.17 / 31.52, union 31.18 / 31.45, intersection 31.18 /
31.44 vs adopted 31.18 / 31.41; every per-recording difference is within ±0.28 pp. The adopted system (Nemotron activity)
is unchanged. SOND's overlap recall is only modestly higher than Nemotron's (36.8 / 32.5 vs 29.8 / 27.1 %) at much
lower precision (77.5 / 73.5 vs 90.4 / 90.5 %) and with 3–5× the speaker confusion; the union reaches 55–57 % recall at
52–67 % precision. GPU 16.4 min (TS-VAD 1.3, new TSE / sep crops 1.2, new 5-best decodes 13.9) — 1.4 min above the
15-min gate; the pre-run estimate (≈ 12–13 min from the R18 / R10 per-crop costs, decodes batched across recordings)
was under the gate but was not written into PREREG.md, so this is stated here rather than hidden.

## 1. Availability (2026-12-12)

| system | what exists | licence | Chinese-meeting weights | runnable here |
|---|---|---|---|---|
| **NSD-MS2S** (USTC, CHiME-7/8 DASR winner; github `liyunlongaaa/NSD-MS2S`) | code (training / decoding scripts, Kaldi i-vector extractor `exp/nnet3_recipe_ivector`, decoded RTTMs of CHiME-7 eval / DiPCo dev); **no model checkpoint** in the repo, no GitHub release | none stated (no LICENSE file) | no (CHiME-6 / Mixer6 / DiPCo, English, simulated) | **no** (would need training) |
| NSD-MA-MSE (predecessor, `Maokui-He/NSD-MA-MSE`) | code + AMI decode outputs (`.npy` posteriors), i-vector extractor; no checkpoint | none stated | no (AMI) | no |
| **SOND** (Alibaba DAMO, EMNLP 2022; ModelScope `iic/speech_diarization_sond-zh-cn-alimeeting-16k-n16k4-pytorch`) | `sond.pth` (170 MB) + configs; profile extractor `iic/speech_xvector_sv-zh-cn-cnceleb-16k-spk3465-pytorch` (73 MB) | **Apache-2.0** (both) | **yes: AliMeeting** (reported DER 4.21 % on AliMeeting test with oracle profiles) | **yes** — funasr 0.8.8 pinned (`--no-deps`; its `umap` dependency does not resolve), modelscope 1.9.5, datasets 2.13.0, torch 2.7.1+cu128, py3.10; model built via `funasr.bin.diar_infer.Speech2DiarizationSOND` directly (no modelscope pipeline); ≈ 25 min setup incl. download |
| M2MeT / AliMeeting baselines (`yufan-aslp/AliMeeting`) | Kaldi / VBx clustering recipe, no TS-VAD weights | none stated | — | no |
| other ModelScope diarization models (search "diarization") | SOND en-us (CallHome / SWBD, 8 kHz), EEND-OLA CallHome, CAM++ / ERes2Net clustering pipelines, pyannote mirrors, Nemotron mirrors | — | no other TS-VAD | — |

SOND cannot take the ERes2Net-aug centroids (its speaker encoder expects its own 256-d x-vectors), so the profiles are SOND's own x-vectors of the adopted system's single-speaker segments (PREREG). Eligibility for the evaluation (AliMeeting-trained) is unverified, as for DiariZen.

## 2. Run

One recording per process, 16 s windows / 8 s shift, 200 windows per recording, ≈ 9 s inference + 5 s loading per recording, peak 2.4 GB. GPU minutes: TS-VAD 1.3, TSE / sep crops for new S segments 1.2, 5-best decodes for new D / S crops 13.9; **total 16.4 GPU-min**.

| recording | profiles | active_frac | max_profile_cos |
|---|---|---|---|
| 20260909-1_D1 | S01:63.8s S02:68.0s S03:27.3s S04:9.1s | 0.32 0.61 0.11 0.04 | 0.98 |
| 20260909-1_R1 | S01:61.4s S02:65.2s S03:13.4s S04:5.2s | 0.31 0.64 0.13 0.04 | 0.98 |
| 20260909-6_D1 | S01:31.5s S02:61.1s S03:60.2s S04:62.1s | 0.15 0.16 0.56 0.28 | 0.99 |
| 20260909-6_R1 | S01:61.1s S02:60.7s S03:60.8s S04:34.3s | 0.34 0.23 0.43 0.19 | 0.99 |
| 20260915-6_D1 | S01:13.6s S02:60.2s S03:63.4s S04:40.9s* | 0.09 0.83 0.13 0.04 | 0.98 |
| 20260915-6_R1 | S01:7.7s S02:64.0s S03:63.1s S04:41.1s* | 0.05 0.72 0.08 0.16 | 0.98 |

`*` = fallback profile (all of the speaker's segments, overlapped too). SOND x-vector profiles are very similar to each other (cosine 0.93–0.99 between speakers of a recording).

## 3. Dev analysis (ORACLE / dev: references used; collar 0.25, overlap scored; macro over sessions)

single_prec = share of the source's single-speaker frames that are single-speaker in the reference; single_in_refovl = share of them that are reference-overlapped (the error that pushes overlapped speech into dom80); agree_nemo_single = share of Nemotron single-speaker frames where the source also has exactly one speaker and it is the same (mapped) speaker.

| source | device | DER | miss | FA | confusion | ovl_recall | ovl_precision | single_prec | single_in_refovl | agree_nemo_single |
|---|---|---|---|---|---|---|---|---|---|---|
| inter | D1 | 33.31 | 31.15 | 0.94 | 1.23 | 15.26 | 93.34 | 77.40 | 21.03 | 87.43 |
| inter | R1 | 38.63 | 36.85 | 0.65 | 1.12 | 11.42 | 92.61 | 77.73 | 21.13 | 81.30 |
| nemo | D1 | 25.93 | 21.34 | 2.17 | 2.42 | 29.76 | 90.35 | 79.40 | 18.63 | 100.00 |
| nemo | R1 | 27.48 | 22.96 | 1.88 | 2.64 | 27.09 | 90.54 | 78.83 | 19.27 | 100.00 |
| sond | D1 | 32.65 | 13.34 | 10.55 | 8.77 | 36.78 | 77.53 | 71.80 | 16.40 | 81.47 |
| sond | R1 | 39.41 | 14.22 | 11.85 | 13.33 | 32.52 | 73.53 | 70.43 | 17.53 | 74.33 |
| sond@p0.5 | D1 | 32.13 | 13.67 | 10.99 | 7.47 | 40.24 | 70.10 | 73.13 | 16.17 | 79.97 |
| sond@p0.5 | R1 | 39.59 | 14.67 | 12.93 | 11.99 | 34.97 | 66.25 | 71.50 | 17.60 | 73.07 |
| union | D1 | 30.68 | 8.94 | 17.19 | 4.55 | 54.57 | 67.22 | 73.53 | 13.00 | 81.60 |
| union | R1 | 36.62 | 8.70 | 21.43 | 6.49 | 57.11 | 52.03 | 73.20 | 13.23 | 74.43 |

Per recording:

| recording | device | source | DER | miss | FA | confusion | ovl_recall | ovl_precision | single_s | single_prec | single_in_refovl | agree_nemo_single | n_cols |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | D1 | nemo | 12.57 | 11.60 | 0.54 | 0.43 | 30.62 | 95.60 | 1123.00 | 89.60 | 9.80 | 100.00 | 4 |
| 20260909-1_D1 | D1 | sond | 22.66 | 5.14 | 13.86 | 3.67 | 45.08 | 67.61 | 1461.00 | 76.60 | 7.50 | 89.00 | 4 |
| 20260909-1_D1 | D1 | sond@p0.5 | 23.14 | 4.87 | 15.56 | 2.71 | 49.86 | 52.93 | 1388.00 | 77.90 | 7.10 | 87.60 | 4 |
| 20260909-1_D1 | D1 | union | 21.89 | 3.79 | 16.67 | 1.43 | 57.02 | 57.58 | 1398.00 | 77.50 | 6.20 | 89.10 | 4 |
| 20260909-1_D1 | D1 | inter | 15.84 | 15.45 | 0.23 | 0.17 | 21.18 | 97.91 | 1089.00 | 89.10 | 10.50 | 95.20 | 4 |
| 20260909-1_R1 | R1 | nemo | 12.36 | 11.09 | 0.52 | 0.75 | 31.35 | 95.15 | 1135.00 | 89.60 | 9.70 | 100.00 | 4 |
| 20260909-1_R1 | R1 | sond | 25.23 | 4.76 | 16.15 | 4.32 | 50.27 | 55.99 | 1415.00 | 76.70 | 7.00 | 84.80 | 4 |
| 20260909-1_R1 | R1 | sond@p0.5 | 24.54 | 4.73 | 16.44 | 3.36 | 52.81 | 48.97 | 1342.00 | 78.30 | 6.90 | 83.70 | 4 |
| 20260909-1_R1 | R1 | union | 24.84 | 3.49 | 19.59 | 1.76 | 61.82 | 49.62 | 1346.00 | 77.40 | 5.70 | 84.90 | 4 |
| 20260909-1_R1 | R1 | inter | 15.86 | 15.47 | 0.17 | 0.22 | 22.77 | 97.94 | 1091.00 | 89.30 | 10.30 | 94.40 | 4 |
| 20260909-6_D1 | D1 | nemo | 40.97 | 28.72 | 5.66 | 6.58 | 34.38 | 80.57 | 923.00 | 69.00 | 25.70 | 100.00 | 4 |
| 20260909-6_D1 | D1 | sond | 58.24 | 19.44 | 17.03 | 21.78 | 36.50 | 72.39 | 1308.00 | 59.30 | 22.20 | 61.20 | 4 |
| 20260909-6_D1 | D1 | sond@p0.5 | 56.70 | 21.44 | 16.39 | 18.88 | 39.61 | 67.42 | 1151.00 | 61.50 | 22.40 | 58.30 | 4 |
| 20260909-6_D1 | D1 | union | 55.60 | 10.37 | 33.65 | 11.58 | 66.16 | 53.65 | 975.00 | 61.00 | 15.90 | 61.40 | 4 |
| 20260909-6_D1 | D1 | inter | 57.05 | 51.24 | 2.49 | 3.33 | 10.48 | 84.98 | 755.00 | 64.70 | 31.00 | 69.00 | 4 |
| 20260909-6_R1 | R1 | nemo | 44.24 | 32.73 | 4.84 | 6.68 | 29.50 | 81.81 | 900.00 | 68.10 | 27.00 | 100.00 | 4 |
| 20260909-6_R1 | R1 | sond | 61.91 | 18.19 | 19.02 | 24.70 | 40.59 | 66.28 | 1260.00 | 59.50 | 21.70 | 55.50 | 4 |
| 20260909-6_R1 | R1 | sond@p0.5 | 63.12 | 19.25 | 21.89 | 21.98 | 43.83 | 57.91 | 1101.00 | 60.80 | 22.30 | 53.10 | 4 |
| 20260909-6_R1 | R1 | union | 60.53 | 9.99 | 36.35 | 14.20 | 67.41 | 52.03 | 946.00 | 61.40 | 15.90 | 55.60 | 4 |
| 20260909-6_R1 | R1 | inter | 59.89 | 55.21 | 1.78 | 2.90 | 9.26 | 81.68 | 692.00 | 66.00 | 31.00 | 66.50 | 4 |
| 20260915-6_D1 | D1 | nemo | 24.26 | 23.70 | 0.30 | 0.26 | 24.28 | 94.89 | 1259.00 | 79.60 | 20.40 | 100.00 | 4 |
| 20260915-6_D1 | D1 | sond | 17.05 | 15.44 | 0.77 | 0.85 | 28.76 | 92.58 | 1435.00 | 79.50 | 19.50 | 94.20 | 4 |
| 20260915-6_D1 | D1 | sond@p0.5 | 16.54 | 14.70 | 1.01 | 0.83 | 31.25 | 89.95 | 1419.00 | 80.00 | 19.00 | 94.00 | 4 |
| 20260915-6_D1 | D1 | union | 14.54 | 12.66 | 1.25 | 0.64 | 40.52 | 90.44 | 1381.00 | 82.10 | 16.90 | 94.30 | 4 |
| 20260915-6_D1 | D1 | inter | 27.05 | 26.77 | 0.09 | 0.19 | 14.13 | 97.13 | 1278.00 | 78.40 | 21.60 | 98.10 | 4 |
| 20260915-6_R1 | R1 | nemo | 25.83 | 25.06 | 0.29 | 0.48 | 20.41 | 94.67 | 1265.00 | 78.80 | 21.10 | 100.00 | 4 |
| 20260915-6_R1 | R1 | sond | 31.08 | 19.72 | 0.37 | 10.98 | 6.70 | 98.32 | 1529.00 | 75.10 | 23.90 | 82.70 | 4 |
| 20260915-6_R1 | R1 | sond@p0.5 | 31.11 | 20.03 | 0.47 | 10.62 | 8.26 | 91.87 | 1510.00 | 75.40 | 23.60 | 82.40 | 4 |
| 20260915-6_R1 | R1 | union | 24.48 | 12.61 | 8.34 | 3.52 | 42.09 | 54.43 | 1254.00 | 80.80 | 18.10 | 82.80 | 4 |
| 20260915-6_R1 | R1 | inter | 40.13 | 39.86 | 0.01 | 0.25 | 2.24 | 98.21 | 1113.00 | 77.90 | 22.10 | 83.00 | 4 |

## 4. Class sets (reference-free)

D = anchor-overlapped ≥ 1 s with one speaker alone on ≥ 80 % of frames; S = the rest (with enrolment). C unchanged. `*_new` / `*_lost` relative to Nemotron (adopted).

| recording | source | C | D | S | D_new | D_lost | S_new | S_lost | new_D_s | new_S_s |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | nemo | 139 | 66 | 162 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| 20260909-1_D1 | sond | 139 | 115 | 113 | 54 | 5 | 5 | 54 | 294.90 | 8.50 |
| 20260909-1_D1 | union | 139 | 104 | 124 | 44 | 6 | 6 | 44 | 261.50 | 10.20 |
| 20260909-1_D1 | inter | 139 | 76 | 152 | 16 | 6 | 6 | 16 | 86.40 | 9.90 |
| 20260909-1_R1 | nemo | 112 | 77 | 217 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| 20260909-1_R1 | sond | 112 | 142 | 152 | 83 | 18 | 18 | 83 | 368.20 | 53.30 |
| 20260909-1_R1 | union | 112 | 118 | 176 | 59 | 18 | 18 | 59 | 284.90 | 54.60 |
| 20260909-1_R1 | inter | 112 | 82 | 212 | 14 | 9 | 9 | 14 | 59.40 | 28.10 |
| 20260909-6_D1 | nemo | 128 | 87 | 290 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| 20260909-6_D1 | sond | 128 | 168 | 209 | 105 | 24 | 24 | 105 | 283.50 | 59.00 |
| 20260909-6_D1 | union | 128 | 64 | 313 | 26 | 49 | 49 | 26 | 120.30 | 103.40 |
| 20260909-6_D1 | inter | 128 | 99 | 278 | 55 | 43 | 43 | 55 | 190.20 | 88.80 |
| 20260909-6_R1 | nemo | 105 | 103 | 399 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| 20260909-6_R1 | sond | 105 | 197 | 305 | 128 | 34 | 34 | 128 | 252.70 | 69.40 |
| 20260909-6_R1 | union | 105 | 89 | 413 | 41 | 55 | 55 | 41 | 91.40 | 125.50 |
| 20260909-6_R1 | inter | 105 | 106 | 396 | 43 | 40 | 40 | 43 | 110.60 | 75.10 |
| 20260915-6_D1 | nemo | 51 | 76 | 93 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| 20260915-6_D1 | sond | 51 | 101 | 71 | 31 | 6 | 5 | 27 | 228.70 | 12.50 |
| 20260915-6_D1 | union | 51 | 90 | 80 | 21 | 7 | 6 | 19 | 193.90 | 25.10 |
| 20260915-6_D1 | inter | 51 | 94 | 78 | 20 | 2 | 1 | 16 | 135.10 | 1.40 |
| 20260915-6_R1 | nemo | 49 | 68 | 77 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| 20260915-6_R1 | sond | 49 | 111 | 34 | 48 | 5 | 5 | 48 | 258.00 | 60.10 |
| 20260915-6_R1 | union | 49 | 68 | 77 | 11 | 11 | 11 | 11 | 104.80 | 92.50 |
| 20260915-6_R1 | inter | 49 | 75 | 70 | 18 | 11 | 11 | 18 | 110.50 | 92.50 |

Class purity (ORACLE / dev): mean over recordings of the segments' reference dominance (share of the segment's frames where one reference speaker talks alone, max over speakers) and the share of segments with reference dominance ≥ 0.8.

| source | cls | n | ref_dom_mean | ref_dom80_share |
|---|---|---|---|---|
| inter | D | 532 | 0.66 | 0.44 |
| inter | S | 1186 | 0.39 | 0.13 |
| nemo | D | 477 | 0.72 | 0.52 |
| nemo | S | 1238 | 0.39 | 0.11 |
| sond | D | 834 | 0.63 | 0.39 |
| sond | S | 884 | 0.35 | 0.09 |
| union | D | 533 | 0.71 | 0.47 |
| union | S | 1183 | 0.36 | 0.09 |

## 5. cpCER (in-sample per config, family LOSO)

| system | D1 | R1 | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | worst_vs_adopted | seg_changed |
|---|---|---|---|---|---|---|---|---|---|---|
| `moss-r19__act-nemo` | 31.18 | 31.41 | 28.48 | 27.15 | 46.48 | 52.24 | 18.57 | 14.83 | 0.00 | 0 |
| `moss-r19__act-sond` | 31.17 | 31.52 | 28.59 | 27.43 | 46.37 | 52.19 | 18.56 | 14.95 | 0.28 | 251 |
| `moss-r19__act-union` | 31.18 | 31.45 | 28.56 | 27.31 | 46.41 | 52.19 | 18.56 | 14.85 | 0.16 | 167 |
| `moss-r19__act-inter` | 31.18 | 31.44 | 28.51 | 27.09 | 46.43 | 52.29 | 18.60 | 14.93 | 0.10 | 121 |
| `moss-r19__family-loso` | 31.22 | 31.49 | 28.56 | 27.31 | 46.48 | 52.24 | 18.60 | 14.93 | 0.16 | 101 |

LOSO selection per held-out session: 20260909-1: union, 20260909-6: nemo, 20260915-6: inter

Reproduction: `act-nemo` = `moss-r18__compose-insample` text-for-text on all 6 recordings (mismatches {'20260909-1_D1': 0, '20260909-1_R1': 0, '20260909-6_D1': 0, '20260909-6_R1': 0, '20260915-6_D1': 0, '20260915-6_R1': 0}).

## 6. Interpretation

1. **A Chinese-meeting TS-VAD with external profiles exists and runs (SOND), but on ear1 it is not a better
activity source than Nemotron.** Its DER is 7–12 pp worse (32.7 / 39.4 vs 25.9 / 27.5): it trades Nemotron's misses
(21–23 % → 13–14 %) for false alarms (2 → 11–12 %) and speaker confusion (2.4–2.6 → 8.8–13.3 %), the confusion
concentrated on the hard session 20260909-6 (22–25 %; DER 58 / 62) and on 20260915-6_R1 (11 %, overlap recall 6.7 %).
Likely causes: the profiles are SOND's own CN-Celeb x-vectors, which barely separate these speakers (cosine 0.93–0.99
between speakers of one recording; SOND cannot consume the ERes2Net-aug centroids), single-distant-channel 48 → 16 kHz
audio vs AliMeeting's far-field array training data, and the fallback profile of S04 in 20260915-6 (no clean audio).
2. **Higher overlap recall did not translate into a better dom80 / S split.** Counter to the hypothesis, SOND makes
*more* anchor-overlapped segments look single-speaker-dominant (D 477 → 834 segments; 514 new D segments over the family)
because it assigns one speaker more decisively than Nemotron inside MOSS's overlapped segments; ORACLE purity of D drops
(segments with reference dominance ≥ 0.8: Nemotron 0.52, union 0.47, intersection 0.44, SOND 0.39). Nemotron's
single-speaker frames are also the most reliable (single-speaker precision vs reference 79.4 / 78.8 % vs SOND 71.8 /
70.4 %). The union lowers the share of single-speaker frames that are really overlapped (18.6 → 13.0 %) — the intended
effect — but adds false-alarm frames, and its D set ends up close to Nemotron's (533 vs 477), so the text barely moves
(167 segments change, net ±0.1 pp).
3. **The text rule is robust to the class boundary.** Moving ~100–250 segments between the CD rule (MOSS w 1.5 vs two
5-best CNs) and the S rule (MOSS w 3 vs six 5-best CNs + VibeVoice) changes cpCER by ≤ 0.28 pp per recording in either
direction, which is the fold-noise level of this project (F21). The dom80 / S boundary is not where the remaining error
lives; consistent with F27, the overlapped deletions sit inside MOSS's own segments and no activity source changes
that.
4. What was *not* tested (by PREREG): re-deriving the TSE enrolment from SOND activity (would re-extract and re-decode
all ≈ 1,240 S crops, ≈ 60 GPU-min) and using SOND for the speaker count (SOND is profile-driven: it cannot add a speaker).
Given SOND's higher confusion, a better enrolment from it is unlikely. NSD-MS2S (the stronger CHiME TS-VAD) has no
released checkpoint and would need training.
