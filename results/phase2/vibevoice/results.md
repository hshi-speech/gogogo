# VibeVoice-ASR v1 / v2 vs MOSS (Phase 2)

cpCER/sub/ins/del/DER in %. Reference used only for scoring. D1 and R1 are independent runs.
`vibevoice_asr` = v1 (single pass, repetition stop = truncation). `vibevoice_asr-v2` = loop recovery (resume after repetition stop). Baselines: moss_transcribe_diarize (D1 38.72 / R1 37.83) and current best moss-reattr__split+centroid-m0.05-nonovlonly (D1 34.71 / R1 36.57).

v2 settings: resume-on-loop (default) + `--repetition-penalty 1.05`, greedy, 16 kHz->24 kHz, latent noise seed 0;
chosen on a DEV-ONLY 300 s excerpt A/B (ab/ab.csv). No v2 recording is truncated (untranscribed empty, lost audio
5 s on 20260909-6_D1 only). The chunk600 fallback was not run because nothing was truncated.
20260909-6 D1/R1 remain very poor (2–3 hyp speakers vs 4 ref speakers, 35.6% overlap).

## MEAN rows

| system | device | session | cpCER | sub | ins | del | DER | n_hyp_spk | n_ref_spk | lost_audio_s | n_resumes | untranscribed | wall_s | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | D1 | MEAN | 38.72 | 15.63 | 8.09 | 15.0 | 26.65 | 4.0 | 4.33 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | D1 | MEAN | 34.71 | 15.39 | 6.21 | 13.11 | 24.66 | 4.0 | 4.33 |  |  |  |  |  |
| vibevoice_asr | D1 | MEAN | 90.68 | 2.65 | 0.69 | 87.35 | 88.7 | 2.67 | 4.33 |  |  |  | 74.53 | 19.4 |
| vibevoice_asr-v2 | D1 | MEAN | 63.14 | 22.27 | 11.93 | 28.94 | 39.1 | 4.0 | 4.33 | 1.67 | 3.33 |  | 195.39 | 19.4 |
| moss_transcribe_diarize | R1 | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | R1 | MEAN | 36.57 | 16.0 | 6.82 | 13.75 | 28.38 | 4.33 | 4.33 |  |  |  |  |  |
| vibevoice_asr | R1 | MEAN | 55.16 | 15.48 | 5.21 | 34.48 | 45.17 | 2.67 | 4.33 |  |  |  | 265.76 | 19.4 |
| vibevoice_asr-v2 | R1 | MEAN | 51.13 | 16.49 | 9.23 | 25.41 | 38.68 | 3.33 | 4.33 | 0.0 | 0.67 |  | 236.27 | 19.4 |

## All rows

| system | device | session | cpCER | sub | ins | del | DER | n_hyp_spk | n_ref_spk | lost_audio_s | n_resumes | untranscribed | wall_s | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | D1 | 20260909-1 | 31.68 | 16.25 | 5.54 | 9.89 | 12.38 | 4.0 | 4.0 |  |  |  |  |  |
| moss_transcribe_diarize | D1 | 20260909-6 | 64.25 | 22.73 | 16.76 | 24.76 | 49.13 | 4.0 | 4.0 |  |  |  |  |  |
| moss_transcribe_diarize | D1 | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.0 | 5.0 |  |  |  |  |  |
| moss_transcribe_diarize | D1 | MEAN | 38.72 | 15.63 | 8.09 | 15.0 | 26.65 | 4.0 | 4.33 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | D1 | 20260909-1 | 29.74 | 15.77 | 4.81 | 9.16 | 11.17 | 4.0 | 4.0 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | D1 | 20260909-6 | 54.15 | 22.48 | 11.83 | 19.83 | 44.36 | 4.0 | 4.0 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | D1 | 20260915-6 | 20.23 | 7.91 | 1.98 | 10.35 | 18.44 | 4.0 | 5.0 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | D1 | MEAN | 34.71 | 15.39 | 6.21 | 13.11 | 24.66 | 4.0 | 4.33 |  |  |  |  |  |
| vibevoice_asr | D1 | 20260909-1 | 95.09 | 2.71 | 1.01 | 91.37 | 92.35 | 3.0 | 4.0 |  |  | TRUNCATED (v1 stop) | 77.86 | 19.45 |
| vibevoice_asr | D1 | 20260909-6 | 99.99 | 0.0 | 0.0 | 99.99 | 100.07 | 1.0 | 4.0 |  |  | TRUNCATED (v1 stop) | 12.61 | 19.36 |
| vibevoice_asr | D1 | 20260915-6 | 76.98 | 5.24 | 1.05 | 70.69 | 73.68 | 4.0 | 5.0 |  |  | TRUNCATED (v1 stop) | 133.11 | 19.38 |
| vibevoice_asr | D1 | MEAN | 90.68 | 2.65 | 0.69 | 87.35 | 88.7 | 2.67 | 4.33 |  |  |  | 74.53 | 19.4 |
| vibevoice_asr-v2 | D1 | 20260909-1 | 52.53 | 29.31 | 5.55 | 17.67 | 23.28 | 5.0 | 4.0 | 0.0 | 3.0 |  | 229.22 | 19.45 |
| vibevoice_asr-v2 | D1 | 20260909-6 | 103.94 | 23.33 | 28.04 | 52.57 | 70.68 | 2.0 | 4.0 | 5.0 | 6.0 |  | 175.34 | 19.36 |
| vibevoice_asr-v2 | D1 | 20260915-6 | 32.96 | 14.16 | 2.21 | 16.59 | 23.36 | 5.0 | 5.0 | 0.0 | 1.0 |  | 181.62 | 19.38 |
| vibevoice_asr-v2 | D1 | MEAN | 63.14 | 22.27 | 11.93 | 28.94 | 39.1 | 4.0 | 4.33 | 1.67 | 3.33 |  | 195.39 | 19.4 |
| moss_transcribe_diarize | R1 | 20260909-1 | 32.57 | 15.02 | 6.52 | 11.03 | 12.78 | 4.0 | 4.0 |  |  |  |  |  |
| moss_transcribe_diarize | R1 | 20260909-6 | 60.0 | 26.71 | 11.4 | 21.9 | 51.52 | 4.0 | 4.0 |  |  |  |  |  |
| moss_transcribe_diarize | R1 | 20260915-6 | 20.92 | 8.19 | 3.48 | 9.25 | 22.67 | 5.0 | 5.0 |  |  |  |  |  |
| moss_transcribe_diarize | R1 | MEAN | 37.83 | 16.64 | 7.13 | 14.06 | 28.99 | 4.33 | 4.33 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | R1 | 20260909-1 | 32.8 | 15.08 | 6.6 | 11.11 | 13.27 | 4.0 | 4.0 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | R1 | 20260909-6 | 55.96 | 24.73 | 10.36 | 20.86 | 49.19 | 4.0 | 4.0 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | R1 | 20260915-6 | 20.96 | 8.19 | 3.5 | 9.27 | 22.7 | 5.0 | 5.0 |  |  |  |  |  |
| moss-reattr__split+centroid-m0.05-nonovlonly | R1 | MEAN | 36.57 | 16.0 | 6.82 | 13.75 | 28.38 | 4.33 | 4.33 |  |  |  |  |  |
| vibevoice_asr | R1 | 20260909-1 | 50.59 | 24.47 | 7.25 | 18.87 | 28.79 | 3.0 | 4.0 |  |  |  | 440.86 | 19.45 |
| vibevoice_asr | R1 | 20260909-6 | 94.1 | 17.06 | 6.5 | 70.54 | 82.44 | 1.0 | 4.0 |  |  | TRUNCATED (v1 stop) | 126.5 | 19.36 |
| vibevoice_asr | R1 | 20260915-6 | 20.79 | 4.89 | 1.88 | 14.02 | 24.29 | 4.0 | 5.0 |  |  |  | 229.91 | 19.38 |
| vibevoice_asr | R1 | MEAN | 55.16 | 15.48 | 5.21 | 34.48 | 45.17 | 2.67 | 4.33 |  |  |  | 265.76 | 19.4 |
| vibevoice_asr-v2 | R1 | 20260909-1 | 46.82 | 24.92 | 5.52 | 16.37 | 25.85 | 3.0 | 4.0 | 0.0 | 0.0 |  | 257.41 | 19.45 |
| vibevoice_asr-v2 | R1 | 20260909-6 | 85.74 | 19.64 | 20.32 | 45.79 | 65.99 | 3.0 | 4.0 | 0.0 | 2.0 |  | 234.15 | 19.36 |
| vibevoice_asr-v2 | R1 | 20260915-6 | 20.84 | 4.89 | 1.86 | 14.08 | 24.2 | 4.0 | 5.0 | 0.0 | 0.0 |  | 217.24 | 19.38 |
| vibevoice_asr-v2 | R1 | MEAN | 51.13 | 16.49 | 9.23 | 25.41 | 38.68 | 3.33 | 4.33 | 0.0 | 0.67 |  | 236.27 | 19.4 |
