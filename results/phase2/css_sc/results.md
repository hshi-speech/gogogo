# R11 — NOTSOFAR-1 single-channel CSS as an extraction source for overlapped anchor segments

## Summary and verdict

**Availability / licence.** Code: github.com/microsoft/NOTSOFAR1-Challenge (MIT licence), cloned (depth 1) to
`envs/notsofar/src`. Pretrained CSS checkpoints are distributed through the public, **non-gated** Hugging Face dataset
`microsoft/NOTSOFAR` (`css-models/notsofar/conformer1.0/{mc,sc}`). The repo's helper insists on an `HF_TOKEN`, but
anonymous `resolve/main` downloads work (HTTP 200). A **single-channel checkpoint exists**:
`css-models/notsofar/conformer1.0/sc/model_iter_0458000.pt` (698 MB, sha256 `036c1701…2f788c9` = LFS oid) +
`config.yaml` (Conformer-large: 18 blocks, 512-dim, 8 heads, 257 STFT bins, 3 output streams, trained on the NOTSOFAR
simulated set v1.5). Licence of the HF dataset (data and the models hosted in it): **CC BY 4.0** (`DATA_LICENSE`,
README "Data License"); there are no separate model terms. The legacy Azure blob (`notsofarsa.blob.core.windows.net/css-models`)
returns 403. Stored in `envs/notsofar/models/sc/`.

**Install.** Own venv `envs/notsofar/venv` (Python 3.11, torch 2.9.1+cu128, numpy/scipy/pandas/soundfile/omegaconf/
librosa/tqdm/matplotlib). The repo pins torch 1.13 + Whisper + NeMo; none of that is needed for CSS. Only code change
needed: the checkpoint pickles config dataclasses, so torch ≥ 2.6 `weights_only=True` loading needs an allow-list
(done in the worker, no unsafe unpickling). Repo code itself unmodified.

**Run cost.** Whole 26-min file at 16 kHz, default `CssCfg` (3 s windows, 1.5 s hop, mask-based permutation stitching,
activity threshold 0.4): **13–20 s per recording, peak 0.27 GiB** GPU (STFT on CPU), one process per recording.

**What the streams look like.** The model has 3 outputs but behaves as a 2-stream separator: stream 1 is fully silent
in 5/6 recordings (20260909-6_D1 uses 0/1/2 with stream 0 mostly idle). Two streams active at once on only 4–10 % of
frames. On single-speaker speech (a) the best stream keeps the speech (corr median 0.92, SI-SDR vs input median 7.6 dB,
the loss is mostly the activity gating and the mask) but in 38 % of segments the other stream carries > −10 dB leakage,
and in 12 % the speech is split. Speaker → stream assignment is not stable: purity 0.52–0.77, a speaker's consecutive
segments change stream 38–54 % of the time (CSS does not track speakers, as in R1-C2).

**Separation of overlapped segments (b)/(c).** On the R10-A set (1,194 segments with both speakers enrolled), the
own-speaker stream is identifiable (chosen-stream margin ≥ 0.1) in 58 % vs 55 % for the raw crop (+3 pp; 122 gained,
88 lost); exactly one matching stream in 52 % (lower than raw); a true separation (own and other speaker each on a
different stream) in only 21 % (4–6 % on session 20260909-6). Median margin unchanged (0.13 vs 0.13; CSS − raw −0.01).
For reference, R10-A WeSep TSE 61 % and MossFormer2 58 % on the same crops. **CSS does not separate these segments
clearly better than raw**; the step-5 criterion was therefore not met, and `stream_choice.jsonl` is written only because
the R11-B extension consumes it.

**R11-B (re-transcription).** S_strong (≥ 2 Nemotron speakers on ≥ 50 % of the segment) holds only 264 segments /
6.8 min (≈ 1,280 own-speaker reference chars, MOSS segment CER 86 %), and the CSS stream falls back to raw for 35–78 % of
them. FireRed / Qwen3 on CSS audio are **worse than on the raw crop** (S_all segment CER 67 / 69 % vs 59 / 58 %; MOSS 46 %),
also on the non-fallback subset (54 / 56 % vs 44 / 44 %; MOSS 35 %). Agreed-substitution precision vs MOSS: CSS 0.40
(S_all) / 0.38 (S_strong) vs raw 0.50 / 0.41 → **gate (≥ 0.55) FAILED, the 6-config family was not run, no
`moss-ovlcss__<rule>` / `__loso` hyps**. The direct replacement arm (reported regardless) is negative throughout:
replacing MOSS by single-speaker ASR on the CSS stream costs +1.0 / +1.0 pp (S_strong, FR; worst recording +1.6) and
+6.5 / +6.4 pp (S_all, FR), with ORACLE own-speaker accuracy of the changes 0.31–0.39 (< 0.5 = more wrong than right).
None passes the adoption rule; the adopted best stays 31.81 / 31.99.

**Verdict.** The NOTSOFAR-1 single-channel CSS model is obtainable (public HF, CC BY 4.0), cheap and easy to run, and
leaves single-speaker speech mostly intact, but on this far-field Chinese gaming chat it does not separate the
anchor's overlapped segments (true two-stream separation in 21 %, speaker identifiability ≈ raw) and its streams make
FireRed / Qwen3 worse than the raw mixture. It is **not usable** here as an extraction source for re-transcription,
neither via agreement gating nor by direct replacement. The only residual use is as one more (weak) view for a
cross-front-end fusion; its per-segment ASR outputs are cached for that (`asr/css/`, `.done` marker).


## R11-A diagnostics (dev, reference-free; `mtasr/frontend/css_sc_diag.py`)

### Streams (activity = CSS segmentation mask after dilate/erode, share of STFT frames) and run cost

| recording | wall_s | peak_gib | s0_active | s1_active | s2_active | two_active | none_active |
|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 20.30 | 0.27 | 0.42 | 0.00 | 0.43 | 0.04 | 0.19 |
| 20260909-1_R1 | 12.90 | 0.27 | 0.48 | 0.00 | 0.38 | 0.05 | 0.19 |
| 20260909-6_D1 | 16.10 | 0.27 | 0.09 | 0.28 | 0.49 | 0.10 | 0.24 |
| 20260909-6_R1 | 13.50 | 0.27 | 0.45 | 0.00 | 0.42 | 0.10 | 0.24 |
| 20260915-6_D1 | 13.60 | 0.27 | 0.50 | 0.00 | 0.39 | 0.04 | 0.15 |
| 20260915-6_R1 | 19.20 | 0.27 | 0.53 | 0.00 | 0.44 | 0.04 | 0.08 |

### (a) Pass-through on single-speaker speech

Anchor segments ≥ 1 s where one Nemotron speaker is the only active speaker on ≥ 90 % of frames. `best` = max-energy stream; rel_db = best-stream energy vs input crop; corr / SI-SDR of the best stream (and of the stream sum) vs the input crop; leak_db = energy of the other streams vs input (−100 dB ≈ gated to zero); `leak_gt_m10db` = share with leakage > −10 dB; `best_share_lt_0_8` = share where the best stream holds < 80 % of the output energy (speech split across streams).

| recording | n | best_rel_db_med | corr_med | corr_ge_0_9 | si_sdr_best_med | si_sdr_sum_med | leak_db_med | leak_gt_m10db | best_share_lt_0_8 |
|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 43 | 20.42 | 0.94 | 0.77 | 9.07 | 9.31 | -118.54 | 0.28 | 0.07 |
| 20260909-1_R1 | 17 | 20.34 | 0.94 | 0.71 | 8.90 | 9.71 | 2.76 | 0.59 | 0.18 |
| 20260909-6_D1 | 66 | 19.71 | 0.91 | 0.52 | 6.64 | 7.24 | -117.58 | 0.33 | 0.12 |
| 20260909-6_R1 | 33 | 19.61 | 0.86 | 0.46 | 4.67 | 7.16 | -1.27 | 0.55 | 0.30 |
| 20260915-6_D1 | 32 | 19.17 | 0.89 | 0.47 | 5.98 | 6.38 | -25.71 | 0.41 | 0.03 |
| 20260915-6_R1 | 35 | 21.85 | 0.97 | 0.80 | 12.85 | 13.30 | -105.65 | 0.29 | 0.06 |
| ALL | 226 | 20.09 | 0.92 | 0.61 | 7.57 | 8.27 | -107.27 | 0.38 | 0.12 |

Speaker → stream stability over these segments (`purity` = share of a speaker's segments on its majority stream; `swap_rate` = consecutive segments of the same anchor speaker on different streams):

| recording | speaker_stream_purity | swap_rate | best_stream_counts |
|---|---|---|---|
| 20260909-1_D1 | 0.56 | 0.44 | {"0": 22, "2": 21} |
| 20260909-1_R1 | 0.77 | 0.54 | {"0": 6, "2": 11} |
| 20260909-6_D1 | 0.52 | 0.47 | {"1": 33, "2": 33} |
| 20260909-6_R1 | 0.67 | 0.38 | {"0": 11, "2": 22} |
| 20260915-6_D1 | 0.75 | 0.38 | {"0": 19, "2": 13} |
| 20260915-6_R1 | 0.66 | 0.39 | {"0": 22, "2": 13} |

### (b)/(c) Stream–speaker match on the R10-A overlapped set (S_all) vs the raw crop

ERes2Net-aug cosine of each non-silent stream crop (≥ −20 dB vs mixture crop; crop ± 0.3 s) to the own vs the other speaker's enrolment. `raw_match` = raw crop margin ≥ 0.1; `css_one_match` = exactly one stream with margin ≥ 0.1; `css_chosen_match` = the stream with the highest cos_own has margin ≥ 0.1; `css_separated` = own and other each matched by a different stream; `r10a_*` = R10-A WeSep TSE / MossFormer2 on identical crops/enrolments (read-only; raw cosines agree exactly: `raw_cos_agree_r10a` = max abs diff).

| recording | n | raw_match | css_one_match | css_any_match | css_chosen_match | css_separated | raw_margin_med | css_chosen_margin_med | css_minus_raw_margin_med | n_active_mean | r10a_tse_match | r10a_sep_match | raw_cos_agree_r10a |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 161 | 0.74 | 0.73 | 0.80 | 0.79 | 0.39 | 0.30 | 0.30 | -0.05 | 1.81 | 0.82 | 0.74 | 0.00 |
| 20260909-1_R1 | 214 | 0.71 | 0.74 | 0.83 | 0.82 | 0.45 | 0.27 | 0.29 | -0.01 | 1.83 | 0.83 | 0.86 | 0.00 |
| 20260909-6_D1 | 278 | 0.51 | 0.41 | 0.47 | 0.42 | 0.06 | 0.10 | 0.07 | -0.02 | 1.77 | 0.50 | 0.38 | 0.00 |
| 20260909-6_R1 | 379 | 0.40 | 0.33 | 0.41 | 0.40 | 0.04 | 0.05 | 0.07 | -0.00 | 1.73 | 0.42 | 0.40 | 0.00 |
| 20260915-6_D1 | 86 | 0.58 | 0.63 | 0.73 | 0.73 | 0.31 | 0.26 | 0.23 | -0.02 | 1.84 | 0.66 | 0.74 | 0.00 |
| 20260915-6_R1 | 76 | 0.59 | 0.63 | 0.79 | 0.78 | 0.40 | 0.28 | 0.24 | -0.00 | 1.87 | 0.87 | 0.87 | 0.00 |
| ALL | 1194 | 0.55 | 0.52 | 0.60 | 0.58 | 0.21 | 0.13 | 0.13 | -0.01 | 1.79 | 0.61 | 0.58 | - |

| device | n | raw_match | css_one_match | css_chosen_match | css_separated |
|---|---|---|---|---|---|
| D1 | 525 | 0.59 | 0.55 | 0.58 | 0.20 |
| R1 | 669 | 0.52 | 0.50 | 0.58 | 0.21 |

Margin distribution (p10 / median / p90): {'raw': '-0.177 / +0.134 / +0.476', 'css_chosen': '-0.092 / +0.132 / +0.382', 'css_best': '-0.066 / +0.142 / +0.382', 'css_minus_raw': '-0.153 / -0.013 / +0.180'}. Raw-match × CSS-chosen-match crosstab: {'raw0_css0': 413, 'raw0_css1': 122, 'raw1_css0': 88, 'raw1_css1': 571}. Chosen streams: {'0': 511, '1': 96, '2': 587}. Segments without an enrolled other speaker (excluded above): 44.

## R11-B — re-transcription from CSS streams (`mtasr/ensemble/ovl_css.py`)

### R11-B step 1 — segment sets

| recording | set | n | dur_s | dur_median | moss_chars | n_enrolled | n_fallback_raw | fallback_share | n_no_other | n_margin_ge_0_2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | all | 162 | 602.00 | 2.81 | 2733 | 162 | 34 | 0.21 | 1 | 112 |
| 20260909-1_D1 | strong | 20 | 32.10 | 1.32 | 159 | 20 | 11 | 0.55 | 0 | 7 |
| 20260909-1_R1 | all | 217 | 703.30 | 2.33 | 3064 | 217 | 38 | 0.17 | 3 | 145 |
| 20260909-1_R1 | strong | 21 | 39.70 | 1.73 | 159 | 21 | 10 | 0.48 | 1 | 4 |
| 20260909-6_D1 | all | 290 | 644.40 | 1.63 | 2996 | 290 | 161 | 0.56 | 12 | 32 |
| 20260909-6_D1 | strong | 91 | 136.30 | 1.33 | 607 | 91 | 71 | 0.78 | 5 | 3 |
| 20260909-6_R1 | all | 399 | 776.70 | 1.56 | 3324 | 399 | 230 | 0.58 | 20 | 61 |
| 20260909-6_R1 | strong | 84 | 127.80 | 1.31 | 503 | 84 | 60 | 0.71 | 3 | 7 |
| 20260915-6_D1 | all | 103 | 428.80 | 2.10 | 2196 | 93 | 23 | 0.25 | 7 | 50 |
| 20260915-6_D1 | strong | 28 | 42.50 | 1.40 | 164 | 25 | 13 | 0.52 | 1 | 7 |
| 20260915-6_R1 | all | 77 | 375.10 | 3.13 | 1919 | 77 | 17 | 0.22 | 1 | 43 |
| 20260915-6_R1 | strong | 20 | 28.20 | 1.34 | 125 | 20 | 7 | 0.35 | 0 | 5 |

### R11-B step 3 — feasibility (ORACLE/dev)

Segment CER (%) vs the own speaker's reference chars in [start, end] (speaker-agnostic inside the segment). `css` = chosen CSS stream crop (raw crop on fallback segments); `raw` = mixture crop.

| set | group | n_seg | ref_chars | MOSS | FR_css | QW_css | FR_raw | QW_raw |
|---|---|---|---|---|---|---|---|---|
| S_all | D1 | 545 | 6720 | 42.92 | 63.08 | 64.20 | 53.33 | 53.15 |
| S_all | R1 | 693 | 6869 | 48.89 | 71.31 | 72.88 | 64.96 | 63.44 |
| S_all | pooled | 1238 | 13589 | 45.93 | 67.24 | 68.58 | 59.21 | 58.36 |
| S_strong | D1 | 136 | 683 | 84.19 | 118.30 | 113.47 | 115.96 | 113.47 |
| S_strong | R1 | 125 | 597 | 87.44 | 135.18 | 131.49 | 133.00 | 129.65 |
| S_strong | pooled | 261 | 1280 | 85.70 | 126.17 | 121.88 | 123.91 | 121.02 |
| S_all non-fallback | D1 | 327 | 5520 | 33.89 | 53.59 | 55.62 | 41.72 | 42.17 |
| S_all non-fallback | R1 | 408 | 5742 | 35.93 | 53.92 | 57.02 | 46.33 | 45.73 |
| S_all non-fallback | pooled | 735 | 11262 | 34.93 | 53.76 | 56.33 | 44.07 | 43.99 |
| S_strong non-fallback | D1 | 41 | 268 | 72.76 | 100.37 | 95.90 | 94.40 | 95.90 |
| S_strong non-fallback | R1 | 48 | 310 | 66.13 | 102.26 | 99.68 | 98.06 | 96.13 |
| S_strong non-fallback | pooled | 89 | 578 | 69.20 | 101.38 | 97.92 | 96.37 | 96.02 |

Agreement of FR and QW vs MOSS (agreed substitutions / insertions; precision = (changed − net)/(2·changed), own-speaker reference in [start − 1, end + 1]):

| set | group | version | agree_sub_rate | n_agree_sub | prec_sub_own | n_agree_ins_chars | prec_ins_own |
|---|---|---|---|---|---|---|---|
| S_all | D1 | css | 0.06 | 440 | 0.43 | 99 | 0.23 |
| S_all | D1 | raw | 0.06 | 446 | 0.51 | 120 | 0.28 |
| S_all | R1 | css | 0.06 | 510 | 0.37 | 105 | 0.10 |
| S_all | R1 | raw | 0.06 | 484 | 0.50 | 138 | 0.12 |
| S_all | pooled | css | 0.06 | 950 | 0.40 | 204 | 0.16 |
| S_all | pooled | raw | 0.06 | 930 | 0.50 | 258 | 0.19 |
| S_strong | D1 | css | 0.10 | 90 | 0.42 | 29 | 0.05 |
| S_strong | D1 | raw | 0.11 | 96 | 0.43 | 32 | 0.05 |
| S_strong | R1 | css | 0.11 | 90 | 0.34 | 44 | 0.02 |
| S_strong | R1 | raw | 0.13 | 105 | 0.40 | 58 | 0.04 |
| S_strong | pooled | css | 0.11 | 180 | 0.38 | 73 | 0.03 |
| S_strong | pooled | raw | 0.12 | 201 | 0.41 | 90 | 0.04 |
| S_all non-fallback | D1 | css | 0.05 | 285 | 0.39 | 41 | 0.33 |
| S_all non-fallback | D1 | raw | 0.05 | 291 | 0.53 | 62 | 0.38 |
| S_all non-fallback | R1 | css | 0.05 | 337 | 0.32 | 31 | 0.19 |
| S_all non-fallback | R1 | raw | 0.05 | 311 | 0.51 | 64 | 0.19 |
| S_all non-fallback | pooled | css | 0.05 | 622 | 0.36 | 72 | 0.27 |
| S_all non-fallback | pooled | raw | 0.05 | 602 | 0.52 | 126 | 0.28 |
| S_strong non-fallback | D1 | css | 0.05 | 18 | 0.39 | 0 | - |
| S_strong non-fallback | D1 | raw | 0.07 | 24 | 0.46 | 3 | 0.00 |
| S_strong non-fallback | R1 | css | 0.07 | 25 | 0.28 | 2 | 0.00 |
| S_strong non-fallback | R1 | raw | 0.11 | 40 | 0.44 | 16 | 0.09 |
| S_strong non-fallback | pooled | css | 0.06 | 43 | 0.33 | 2 | 0.00 |
| S_strong non-fallback | pooled | raw | 0.09 | 64 | 0.45 | 19 | 0.08 |

**GATE (pooled css agreed-substitution precision ≥ 0.55 on S_all or S_strong): FAILED** — S_all|css 0.397, S_all|raw 0.505, S_strong|css 0.381, S_strong|raw 0.413

### R11-B GPU

| step | runs | process_min | peak_gb |
|---|---|---|---|
| asr FireRedTeam/FireRedASR2-AED css | 6 | 1.69 | 5.89 |
| asr Qwen/Qwen3-ASR-1.7B css | 6 | 0.91 | 5.55 |


### R11-B direct replacement arm (Addendum A.2; in-sample = held-out, parameter-free)

cpCER (%) per recording, MOSS text of the set's enrolled segments replaced by the single-speaker ASR output on the chosen CSS stream (no fallback, no MOSS vote). Scored with `scripts/score_systems.py` (`results/phase2/css_sc/score_direct/`). S/I/D = mean of per-recording rates.

| cfg | mean_D1 | mean_R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | S_I_D_mean | worst_vs_anchor | seg_changed | O_own_acc | adopt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ANCHOR | 31.81 | 31.99 | 28.88 | 27.90 | 47.51 | 53.06 | 19.05 | 15.01 | 15.10/4.80/12.00 | - | - | - | - |
| strong-fr | 32.78 | 32.99 | 29.46 | 28.76 | 49.07 | 54.54 | 19.81 | 15.66 | 16.23/4.80/11.85 | 1.55 | 252.00 | 0.34 | False |
| strong-qw | 32.86 | 32.99 | 29.62 | 28.96 | 49.03 | 54.36 | 19.94 | 15.63 | 16.13/4.68/12.11 | 1.51 | 255.00 | 0.37 | False |
| strong-rover2 | 32.91 | 33.09 | 29.50 | 28.91 | 49.43 | 54.73 | 19.79 | 15.64 | 16.42/4.91/11.67 | 1.92 | 253.00 | 0.31 | False |
| all-fr | 38.27 | 38.43 | 35.77 | 36.58 | 53.62 | 59.92 | 25.41 | 18.79 | 19.57/4.23/14.55 | 8.68 | 1186.00 | 0.39 | False |
| all-qw | 39.29 | 39.35 | 37.35 | 39.14 | 54.53 | 59.62 | 25.99 | 19.27 | 20.07/3.73/15.52 | 11.25 | 1201.00 | 0.39 | False |
| all-rover2 | 38.52 | 39.15 | 36.26 | 37.94 | 54.64 | 60.75 | 24.65 | 18.75 | 20.55/4.84/13.45 | 10.04 | 1193.00 | 0.36 | False |

Segment-level CER (%, ORACLE/dev) on the replaced segments vs the own speaker's reference in [start, end]:

| cfg | group | n_seg | ref_chars | MOSS | replacement |
|---|---|---|---|---|---|
| strong-fr | D1 | 136 | 683 | 84.19 | 122.11 |
| strong-fr | R1 | 125 | 597 | 87.44 | 133.33 |
| strong-fr | pooled | 261 | 1280 | 85.70 | 127.34 |
| strong-qw | D1 | 136 | 683 | 84.19 | 115.23 |
| strong-qw | R1 | 125 | 597 | 87.44 | 129.31 |
| strong-qw | pooled | 261 | 1280 | 85.70 | 121.80 |
| strong-rover2 | D1 | 136 | 683 | 84.19 | 126.06 |
| strong-rover2 | R1 | 125 | 597 | 87.44 | 140.20 |
| strong-rover2 | pooled | 261 | 1280 | 85.70 | 132.66 |
| all-fr | D1 | 545 | 6720 | 42.92 | 64.12 |
| all-fr | R1 | 693 | 6869 | 48.89 | 70.94 |
| all-fr | pooled | 1238 | 13589 | 45.93 | 67.57 |
| all-qw | D1 | 545 | 6720 | 42.92 | 65.73 |
| all-qw | R1 | 693 | 6869 | 48.89 | 71.92 |
| all-qw | pooled | 1238 | 13589 | 45.93 | 68.86 |
| all-rover2 | D1 | 545 | 6720 | 42.92 | 65.30 |
| all-rover2 | R1 | 693 | 6869 | 48.89 | 74.12 |
| all-rover2 | pooled | 1238 | 13589 | 45.93 | 69.75 |


## Pre-registration (verbatim)


Written 2026-12-12, after the R11-A CSS diagnostics (stream–speaker cosines, reference-free) and BEFORE computing the
S_strong set, any ASR output on CSS audio, any feasibility number or any cpCER of this experiment.
Code: `mtasr/ensemble/ovl_css.py` (imports `ovl_retx` read-only; does not modify it).

Anchor = adopted best `hyps/moss-asrens2__ovldom__B-dom80` (D1 31.81 / R1 31.99, LOSO identical). D1 and R1 are
independent tracks (CSS ran per recording; enrolments per recording); parameters shared across devices.
References only in the scorer, the ORACLE/dev feasibility table and the ORACLE accuracy columns.

## 1. Segment sets (reference-free)
- **S_all** = R10-A set S: anchor segments ≥ 1 s that overlap another anchor segment and are not in the R7-B dom80 set
  (`ovl_retx.s_set` → `clean_seg_asr.clean_flags`, `asr_ens2.ovl_targets(key, 0.8)` / `asr_ens2.dominance`).
- **S_strong** ⊂ S_all = segments on which ≥ 2 Nemotron-3 speakers (frames `results/phase2/diar_guided/frames/nemotron3`,
  probs ≥ 0.5) are simultaneously active on ≥ 50 % of the segment's 10-ms frames.
- Reported per recording: count, duration, segments with own-speaker enrolment.
- Segments whose own speaker has no enrolment (`ovl_tse.enrol_segments`, ≥ 1 s) keep the anchor text (counted).

## 2. Extraction (crop = [start − 0.3, end + 0.3] s)
CSS streams = `data/frontend/css_sc/<rec>/stream{0,1,2}.wav` (NOTSOFAR-1 SC Conformer, default settings, whole file).
Per segment: among non-silent streams (crop energy ≥ −20 dB relative to the mixture crop) pick the one with the highest
ERes2Net-aug cosine to the own speaker's enrolment (`results/phase2/css_sc/stream_choice.jsonl`).
**Fallback**: if that stream's cos_own − cos_other < 0.1 (other = `ovl_retx.other_speaker`), use the raw crop instead
(frequency reported). If the other speaker has no enrolment the margin is undefined: the chosen stream is used
(counted as matched, excluded from rule iii).
Audio version `css` = chosen stream crop or raw-crop fallback; control version `raw` = raw crop for every segment.

## 3. ASR and feasibility (dev) — GATE
FireRedASR2-AED and Qwen3-ASR-1.7B (existing workers `mtasr/ensemble/clean_seg_workers/`, own venvs,
`asr_ens.WORKER_BATCH`) on the css-stream crops (non-fallback segments) and on the raw crops; cache
`results/phase2/css_sc/asr/<version>/<model>/<rec>.json` (a raw cache from R10-A with an identical item signature may be
copied instead of recomputed). The `css` text of a fallback segment = its `raw` text.
Feasibility table on S_all and S_strong (per device and pooled): speaker-agnostic segment CER = Σ Levenshtein(text,
own-speaker reference chars in [start, end]) / Σ |target| (target = `ovl_retx.oracle_targets`, cpCER assignment of the
anchor) for MOSS, FR-css, QW-css, FR-raw, QW-raw; agreement rate (agreed-substitution slots / MOSS chars) and
**agreement precision** = (changed − net) / (2·changed) after applying all agreed substitutions (resp. insertions) of
FR and QW vs MOSS, error = semi-global distance to the own-speaker reference in [start − 1, end + 1] (identical to
R10-A §5). Also on the non-fallback subset.
**GATE: run §4 only if the pooled agreed-substitution precision on `css` audio is ≥ 0.55 on S_all or on S_strong.**
Otherwise write the table and stop (no hyps).

## 4. Family (6 configs, fixed order), each applied on its set only, all other segments = anchor
Voting on the MOSS backbone, MOSS weight 1.5, FR 1, QW 1 (a non-MOSS option needs both voters), FR/QW from `css` audio:
1. `all-sub`: `asr_ens.vote(..., sub_only=True)` on S_all (= the adopted rover3w1.5 rule, substitution-only);
2. `all-subins`: substitutions + agreed insertions (`ovl_retx.vote_subins`; deletions never applied) on S_all;
3. `all-unan20`: unanimity edits (`ovl_retx.agreed_edits` → substitutions and insertions where FR == QW, applied with
   `ovl_retx.apply_edits`) only on S_all segments whose chosen stream is not a fallback and has cos_own − cos_other ≥ 0.2;
4. `strong-sub`, 5. `strong-subins`, 6. `strong-unan20`: the same on S_strong.
LOSO over the family: hold out one session (both devices), pick the config with the lowest mean cpCER over the other
4 recordings (ties → family order) (`clean_seg_asr.loso_shared`). Reported: per recording in-sample and LOSO cpCER with
S/I/D rates, changed / inserted characters, ORACLE accuracy (own-speaker, `ovl_retx.oracle_own`; all-speaker,
`asr_ens.oracle_changes`), speaker-agnostic CER. cpCER via `p2score` (the library behind `scripts/score_systems.py`);
the delivered hyps are additionally scored with `scripts/score_systems.py`. Hyps `hyps/moss-ovlcss__<cfg>`,
`hyps/moss-ovlcss__loso`.

## 5. Adoption rule
The family-LOSO composite replaces the adopted best only if LOSO ≤ 31.81 (D1) and ≤ 31.99 (R1) and no recording is
worse than the anchor by > 0.3 pp. The family is not extended after seeing results.

## Addendum A (2026-12-12, coordinator / user request; written before any ASR output on CSS audio was read and before any scoring)
1. **Cache layout for cross-front-end fusion.** `css` ASR outputs are computed for EVERY S_all segment with own-speaker
   enrolment (the chosen stream of §2 even when its margin is < 0.1; for the 4 segments where all streams are below
   −20 dB, the stream with the highest cos_own), crop = segment ± 0.3 s, in the R10-A schema
   (`{"sig": [[id, start, end], ...], "items": {id: text}, "meta": {...}}`, id = anchor segment index, start/end =
   0..crop length of `results/phase2/css_sc/audio/css/<rec>/<id>.wav`) under `results/phase2/css_sc/asr/css/<model>/<rec>.json`.
   The raw-crop control has exactly R10-A's segment set and signature → it is read from
   `results/phase2/ovl_retx/asr/raw/<model>/<rec>.json` (not duplicated). Marker `results/phase2/css_sc/asr/.done` when
   6 recordings × 2 models are written. The raw fallback of §2 is applied only inside this experiment's rules /
   feasibility (`css` text of a fallback segment = raw text), unchanged.
2. **Direct replacement arm (reported regardless of the gate; not part of the LOSO family).** On S_strong and on S_all,
   MOSS's text of each enrolled segment is replaced by single-speaker ASR output on the chosen CSS stream (no raw
   fallback, no MOSS vote): `<set>-fr` (FireRedASR2-AED), `<set>-qw` (Qwen3-ASR), `<set>-rover2` (FR and QW ROVER-ed
   without MOSS, uniform weights: character alignment `asr_ens.align` on the longer of the two outputs as backbone;
   with two equal-weight voters every disagreement is a tie, resolved toward the non-empty option and, for
   substitutions, toward the backbone, i.e. backbone + the other output's insertions). 6 configs, hyps
   `hyps/moss-ovlcss__direct-<set>-<asr>`, scored with `scripts/score_systems.py`; reported per recording in-sample
   cpCER and S/I/D next to the anchor, plus segment-level CER vs MOSS (dev). Each config is parameter-free, so
   in-sample = held-out; the adoption rule of §5 is applied to each of them as well (≤ 31.81 / 31.99, no recording
   worse by > 0.3 pp).


