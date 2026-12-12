# Phase 2 round 1c — local speaker-aware operations (INSERT / REASSIGN / DEDUPE)

Anchor `best` = `moss-reattr__split+centroid-m0.05-nonovlonly`, `moss` = `moss_transcribe_diarize`. Candidates are aligned to the anchor per recording (same device only). cpCER in %, mean over 3 sessions per device. LOSO = parameters shared across D1/R1, chosen on the other two sessions' 4 recordings; `LOSO+noop` additionally lets LOSO choose 'do nothing'. **ORACLE** rows use the reference (gate or mapping) and are ceilings, not achievable results.

Candidates scored: `doverlap-S1-exclusive__sensevoice__none` (dovsv), `doverlap-S1-exclusive__paraformer__none` (dovpf), `pyannote_community1_exclusive__paraformer__none` (pyc1expf), `pyannote31__paraformer__none` (py31pf), `vibevoice_asr` (vv1trunc), `vibevoice_asr-v2` (vv2), `moss__fe-ss2-s1` (ss2s1), `moss__fe-ss2-s2` (ss2s2), `moss__fe-ss2-union` (ss2u), `moss__fe-ss2-linked` (ss2l), `moss__fe-ss2-mixlinked` (ss2ml).
Unavailable at run time: `vibevoice_asr-v2chunk600`.

`vv1trunc` = `vibevoice_asr` v1, **truncated** by repetition loops on 4/6 recordings (20260909-1_D1 stops at ~200 s, 20260909-6_D1 is 1 segment, 20260915-6_D1 ~540 s, 20260909-6_R1 partial / 1 speaker); only 20260909-1_R1 and 20260915-6_R1 are complete. It is a null control; read its ORACLE recoverable rows on those two recordings only (oracle_recoverable_by_recording.csv).

## Main table (MEAN over sessions)

| anchor | cand | operation | D1 in-sample | D1 cfg | D1 LOSO | D1 LOSO+noop | R1 in-sample | R1 cfg | R1 LOSO | R1 LOSO+noop |
|---|---|---|---|---|---|---|---|---|---|---|
| best | - | anchor | 34.71 | - | 34.71 | 34.71 | 36.57 | - | 36.57 | 36.57 |
| best | - | +DEDUPE | 34.78 | minor | 34.78 | 34.77 | 36.48 | short | 36.48 | 36.58 |
| best | dovsv | +INSERT | 34.72 | L2k4-any | 34.75 | 34.79 | 36.60 | L2k2-any | 36.60 | 36.60 |
| best | dovsv | ORACLE +INSERT (perfect gate) | 34.66 | L2k2-any | - | - | 36.57 | L2k2-any | - | - |
| best | dovpf | +INSERT | 34.79 | L2k2-any | 34.79 | 34.83 | 36.63 | L2k4-any | 36.64 | 36.60 |
| best | dovpf | ORACLE +INSERT (perfect gate) | 34.67 | L2k2-any | - | - | 36.57 | L2k2-any | - | - |
| best | pyc1expf | +INSERT | 34.79 | L2k2-any | 34.79 | 34.83 | 36.63 | L2k4-any | 36.64 | 36.60 |
| best | pyc1expf | ORACLE +INSERT (perfect gate) | 34.66 | L1k2-any | - | - | 36.57 | L2k2-any | - | - |
| best | py31pf | +INSERT | 34.84 | L2k2-any | 34.84 | 34.88 | 36.64 | L2k4-any | 36.65 | 36.61 |
| best | py31pf | ORACLE +INSERT (perfect gate) | 34.67 | L2k2-any | - | - | 36.57 | L2k2-any | - | - |
| best | vv1trunc | +INSERT | 34.73 | L2k2-any | 34.73 | 34.71 | 36.60 | L2k2-any | 36.60 | 36.57 |
| best | vv1trunc | ORACLE +INSERT (perfect gate) | 34.73 | L1k2-any | - | - | 36.57 | L2k2-any | - | - |
| best | vv1trunc | +REASSIGN | 34.71 | emb0 | 34.71 | 34.71 | 36.98 | emb0 | 36.98 | 36.57 |
| best | vv2 | +INSERT | 34.67 | L2k4-any | 34.69 | 34.73 | 36.59 | L2k4-any | 36.60 | 36.60 |
| best | vv2 | ORACLE +INSERT (perfect gate) | 34.69 | L2k2-any | - | - | 36.57 | L2k2-any | - | - |
| best | vv2 | +REASSIGN | 35.00 | emb0 | 48.36 | 48.33 | 37.45 | emb0 | 43.75 | 43.74 |
| best | ss2s1 | +INSERT | 34.63 | L2k2-same-nd0.3-new | 34.66 | 34.71 | 36.57 | L0.5k4-any | 36.60 | 36.60 |
| best | ss2s1 | ORACLE +INSERT (perfect gate) | 34.56 | L2k2-same | - | - | 36.49 | L2k2-same-amax | - | - |
| best | ss2s1 | +REASSIGN | 34.83 | emb0 | 34.95 | 34.71 | 36.93 | emb05 | 36.97 | 36.57 |
| best | ss2s2 | +INSERT | 34.71 | L1k2-any | 34.71 | 34.71 | 36.57 | L0.5k4-any | 36.57 | 36.57 |
| best | ss2s2 | ORACLE +INSERT (perfect gate) | 34.71 | L1k2-any | - | - | 36.43 | L0.5k4-same | - | - |
| best | ss2s2 | +REASSIGN | 34.73 | emb05 | 34.90 | 34.71 | 37.07 | emb0 | 37.13 | 36.57 |
| best | ss2u | +INSERT | 34.66 | L1k2-any-amax | 34.83 | 34.78 | 36.57 | L0.5k4-any | 36.60 | 36.60 |
| best | ss2u | ORACLE +INSERT (perfect gate) | 34.62 | L2k2-same-amax | - | - | 36.23 | L1k4-same | - | - |
| best | ss2u | +REASSIGN | 34.66 | emb05 | 34.93 | 34.71 | 36.81 | emb0 | 36.83 | 36.57 |
| best | ss2l | +INSERT | 34.66 | L1k2-any | 38.38 | 38.43 | 36.57 | L0.5k4-any | 38.43 | 38.43 |
| best | ss2l | ORACLE +INSERT (perfect gate) | 34.57 | L2k2-same | - | - | 35.40 | L1k4-same | - | - |
| best | ss2l | +REASSIGN | 34.87 | emb0 | 34.88 | 34.71 | 36.91 | emb05 | 37.06 | 36.57 |
| best | ss2ml | +INSERT | 34.66 | L1k2-any | 34.73 | 34.78 | 36.57 | L0.5k4-any | 36.60 | 36.60 |
| best | ss2ml | ORACLE +INSERT (perfect gate) | 34.62 | L2k2-same | - | - | 36.49 | L2k2-same | - | - |
| best | ss2ml | +REASSIGN | 35.07 | emb0 | 35.07 | 34.71 | 37.58 | emb0 | 37.58 | 36.57 |
| best | casc4 | +REASSIGN | 35.23 | emb0 | 35.23 | 34.71 | 37.30 | emb0 | 37.30 | 36.57 |
| best | dovsv | +all (dedupe→reasg[casc4]→ins), LOSO+noop per op | - | - | - | 34.85 | - | - | - | 36.61 |
| best | dovpf | +all (dedupe→reasg[casc4]→ins), LOSO+noop per op | - | - | - | 34.90 | - | - | - | 36.61 |
| best | pyc1expf | +all (dedupe→reasg[casc4]→ins), LOSO+noop per op | - | - | - | 34.90 | - | - | - | 36.61 |
| best | py31pf | +all (dedupe→reasg[casc4]→ins), LOSO+noop per op | - | - | - | 34.94 | - | - | - | 36.62 |
| best | vv1trunc | +all (dedupe→reasg[vv1trunc]→ins), LOSO+noop per op | - | - | - | 34.77 | - | - | - | 36.58 |
| best | vv2 | +all (dedupe→reasg[vv2]→ins), LOSO+noop per op | - | - | - | 48.45 | - | - | - | 43.78 |
| best | ss2s1 | +all (dedupe→reasg[ss2s1]→ins), LOSO+noop per op | - | - | - | 34.77 | - | - | - | 36.60 |
| best | ss2s2 | +all (dedupe→reasg[ss2s2]→ins), LOSO+noop per op | - | - | - | 34.77 | - | - | - | 36.58 |
| best | ss2u | +all (dedupe→reasg[ss2u]→ins), LOSO+noop per op | - | - | - | 34.84 | - | - | - | 36.60 |
| best | ss2l | +all (dedupe→reasg[ss2l]→ins), LOSO+noop per op | - | - | - | 38.50 | - | - | - | 38.43 |
| best | ss2ml | +all (dedupe→reasg[ss2ml]→ins), LOSO+noop per op | - | - | - | 34.84 | - | - | - | 36.60 |
| moss | - | anchor | 38.72 | - | 38.72 | 38.72 | 37.83 | - | 37.83 | 37.83 |
| moss | - | +DEDUPE | 38.76 | short | 38.76 | 38.79 | 37.77 | short | 37.77 | 37.83 |
| moss | dovsv | +INSERT | 38.74 | L2k4-any | 38.76 | 38.81 | 37.86 | L2k2-any | 37.86 | 37.86 |
| moss | dovsv | ORACLE +INSERT (perfect gate) | 38.68 | L2k2-any | - | - | 37.76 | L2k2-same | - | - |
| moss | dovpf | +INSERT | 38.81 | L2k2-any | 38.81 | 38.85 | 37.89 | L2k4-any | 37.89 | 37.86 |
| moss | dovpf | ORACLE +INSERT (perfect gate) | 38.68 | L2k2-any | - | - | 37.83 | L2k2-any | - | - |
| moss | pyc1expf | +INSERT | 38.81 | L2k2-any | 38.81 | 38.85 | 37.89 | L2k4-any | 37.89 | 37.86 |
| moss | pyc1expf | ORACLE +INSERT (perfect gate) | 38.67 | L1k2-any | - | - | 37.83 | L2k2-same | - | - |
| moss | py31pf | +INSERT | 38.85 | L2k2-any | 38.85 | 38.89 | 37.90 | L2k4-any | 37.90 | 37.87 |
| moss | py31pf | ORACLE +INSERT (perfect gate) | 38.69 | L2k2-any | - | - | 37.82 | L2k2-same-nd0.3 | - | - |
| moss | vv1trunc | +INSERT | 38.74 | L2k2-any | 38.74 | 38.72 | 37.86 | L2k2-any | 37.86 | 37.83 |
| moss | vv1trunc | ORACLE +INSERT (perfect gate) | 38.74 | L1k2-any | - | - | 37.83 | L2k2-any | - | - |
| moss | vv1trunc | +REASSIGN | 38.73 | emb0 | 38.73 | 38.72 | 38.21 | emb0 | 38.21 | 37.83 |
| moss | vv2 | +INSERT | 38.72 | L2k4-any | 48.11 | 48.15 | 37.85 | L2k4-any | 41.76 | 41.76 |
| moss | vv2 | ORACLE +INSERT (perfect gate) | 38.70 | L2k2-any | - | - | 37.77 | L2k2-same | - | - |
| moss | vv2 | +REASSIGN | 37.89 | emb0 | 48.75 | 49.38 | 38.18 | emb0 | 43.73 | 43.75 |
| moss | ss2s1 | +INSERT | 38.65 | L2k2-same-nd0.3-new | 38.67 | 38.72 | 37.83 | L0.5k2-any | 37.87 | 37.87 |
| moss | ss2s1 | ORACLE +INSERT (perfect gate) | 38.54 | L2k2-same-amax | - | - | 37.66 | L2k2-same | - | - |
| moss | ss2s1 | +REASSIGN | 38.81 | emb0 | 38.81 | 38.72 | 37.99 | emb05 | 38.09 | 37.83 |
| moss | ss2s2 | +INSERT | 38.72 | L1k2-any | 38.72 | 38.72 | 37.83 | L0.5k4-any | 37.83 | 37.83 |
| moss | ss2s2 | ORACLE +INSERT (perfect gate) | 38.70 | L2k2-same | - | - | 37.48 | L0.5k4-same | - | - |
| moss | ss2s2 | +REASSIGN | 38.33 | emb0 | 38.33 | 38.33 | 37.65 | emb0 | 37.65 | 37.65 |
| moss | ss2u | +INSERT | 38.62 | L2k2-same-nd0.3-new | 38.64 | 38.69 | 37.83 | L0.5k4-any | 37.87 | 37.87 |
| moss | ss2u | ORACLE +INSERT (perfect gate) | 38.54 | L2k2-same-amax | - | - | 37.20 | L0.5k4-same | - | - |
| moss | ss2u | +REASSIGN | 38.76 | emb05 | 38.76 | 38.78 | 37.38 | emb05 | 37.38 | 37.88 |
| moss | ss2l | +INSERT | 38.65 | L2k2-same-nd0.3-amax | 41.89 | 41.94 | 37.83 | L0.5k4-any | 39.06 | 39.06 |
| moss | ss2l | ORACLE +INSERT (perfect gate) | 38.55 | L2k2-same-amax | - | - | 36.38 | L1k4-same | - | - |
| moss | ss2l | +REASSIGN | 38.57 | emb0 | 43.50 | 43.50 | 37.57 | emb05 | 40.36 | 40.36 |
| moss | ss2ml | +INSERT | 38.67 | L1k2-any | 38.74 | 38.79 | 37.83 | L0.5k4-any | 37.87 | 37.87 |
| moss | ss2ml | ORACLE +INSERT (perfect gate) | 38.54 | L2k2-same | - | - | 37.59 | L2k2-same | - | - |
| moss | ss2ml | +REASSIGN | 38.57 | emb0 | 38.57 | 38.72 | 38.50 | emb0 | 38.50 | 37.83 |
| moss | casc4 | +REASSIGN | 38.83 | emb0 | 38.83 | 38.72 | 38.61 | emb0 | 38.61 | 37.83 |
| moss | dovsv | +all (dedupe→reasg[casc4]→ins), LOSO+noop per op | - | - | - | 38.87 | - | - | - | 37.86 |
| moss | dovpf | +all (dedupe→reasg[casc4]→ins), LOSO+noop per op | - | - | - | 38.91 | - | - | - | 37.86 |
| moss | pyc1expf | +all (dedupe→reasg[casc4]→ins), LOSO+noop per op | - | - | - | 38.91 | - | - | - | 37.86 |
| moss | py31pf | +all (dedupe→reasg[casc4]→ins), LOSO+noop per op | - | - | - | 38.95 | - | - | - | 37.87 |
| moss | vv1trunc | +all (dedupe→reasg[vv1trunc]→ins), LOSO+noop per op | - | - | - | 38.79 | - | - | - | 37.83 |
| moss | vv2 | +all (dedupe→reasg[vv2]→ins), LOSO+noop per op | - | - | - | 50.21 | - | - | - | 43.90 |
| moss | ss2s1 | +all (dedupe→reasg[ss2s1]→ins), LOSO+noop per op | - | - | - | 38.79 | - | - | - | 37.87 |
| moss | ss2s2 | +all (dedupe→reasg[ss2s2]→ins), LOSO+noop per op | - | - | - | 38.39 | - | - | - | 37.69 |
| moss | ss2u | +all (dedupe→reasg[ss2u]→ins), LOSO+noop per op | - | - | - | 38.81 | - | - | - | 37.91 |
| moss | ss2l | +all (dedupe→reasg[ss2l]→ins), LOSO+noop per op | - | - | - | 44.27 | - | - | - | 40.22 |
| moss | ss2ml | +all (dedupe→reasg[ss2ml]→ins), LOSO+noop per op | - | - | - | 38.86 | - | - | - | 37.87 |

## Per recording (LOSO+noop systems; cpCER %)

| system | 20260909-1_D1 | 20260909-1_R1 | 20260909-6_D1 | 20260909-6_R1 | 20260915-6_D1 | 20260915-6_R1 | selection |
|---|---|---|---|---|---|---|---|
| anchor `best` | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | - |
| lo-all__best__dovsv__loso | 29.88 | 32.73 | 54.39 | 56.05 | 20.30 | 21.04 | - |
| lo-all__best__dovpf__loso | 29.88 | 32.73 | 54.51 | 56.05 | 20.30 | 21.04 | - |
| lo-all__best__pyc1expf__loso | 29.88 | 32.73 | 54.51 | 56.05 | 20.30 | 21.04 | - |
| lo-all__best__py31pf__loso | 29.88 | 32.73 | 54.65 | 56.08 | 20.30 | 21.04 | - |
| lo-all__best__vv1trunc__loso | 29.88 | 32.73 | 54.15 | 55.96 | 20.30 | 21.04 | - |
| lo-all__best__vv2__loso | 29.88 | 32.73 | 95.11 | 77.57 | 20.36 | 21.04 | - |
| lo-all__best__ss2s1__loso | 29.88 | 32.73 | 54.15 | 56.03 | 20.30 | 21.04 | - |
| lo-all__best__ss2s2__loso | 29.88 | 32.73 | 54.15 | 55.96 | 20.30 | 21.04 | - |
| lo-all__best__ss2u__loso | 29.88 | 32.73 | 54.35 | 56.03 | 20.30 | 21.04 | - |
| lo-all__best__ss2l__loso | 29.88 | 32.73 | 65.31 | 61.53 | 20.30 | 21.04 | - |
| lo-all__best__ss2ml__loso | 29.88 | 32.73 | 54.35 | 56.03 | 20.30 | 21.04 | - |
| lo-dedupe__best__loso+noop | 29.88 | 32.73 | 54.15 | 55.96 | 20.30 | 21.04 | 20260909-1:short;20260909-6:noop;20260915-6:short |
| lo-ins__best__dovsv__loso+noop | 29.74 | 32.80 | 54.39 | 56.05 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:L2k2-any;20260915-6:noop |
| lo-ins__best__dovpf__loso+noop | 29.74 | 32.80 | 54.51 | 56.05 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:L2k2-any;20260915-6:noop |
| lo-ins__best__pyc1expf__loso+noop | 29.74 | 32.80 | 54.51 | 56.05 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:L2k2-any;20260915-6:noop |
| lo-ins__best__py31pf__loso+noop | 29.74 | 32.80 | 54.65 | 56.08 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:L2k2-any;20260915-6:noop |
| lo-ins__best__vv1trunc__loso+noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-reasg__best__vv1trunc__loso+noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-ins__best__vv2__loso+noop | 29.74 | 32.80 | 54.15 | 56.05 | 20.30 | 20.96 | 20260909-1:noop;20260909-6:L2k2-any;20260915-6:L2k4-any |
| lo-reasg__best__vv2__loso+noop | 29.74 | 32.80 | 95.02 | 77.48 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:none;20260915-6:noop |
| lo-ins__best__ss2s1__loso+noop | 29.74 | 32.80 | 54.15 | 56.03 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:L2k2-same-nd0.3-new;20260915-6:L0.5k4-any |
| lo-reasg__best__ss2s1__loso+noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-ins__best__ss2s2__loso+noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-reasg__best__ss2s2__loso+noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-ins__best__ss2u__loso+noop | 29.74 | 32.80 | 54.35 | 56.03 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:L2k2-same-nd0.3-amax;20260915-6:L1k2-any-amax |
| lo-reasg__best__ss2u__loso+noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-ins__best__ss2l__loso+noop | 29.74 | 32.80 | 65.31 | 61.53 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:L2k2-same;20260915-6:L1k2-any |
| lo-reasg__best__ss2l__loso+noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-ins__best__ss2ml__loso+noop | 29.74 | 32.80 | 54.35 | 56.03 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:L2k2-same-nd0.3;20260915-6:L1k2-any |
| lo-reasg__best__ss2ml__loso+noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-reasg__best__casc4__loso+noop | 29.74 | 32.80 | 54.15 | 55.96 | 20.23 | 20.96 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| anchor `moss` | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | - |
| lo-all__moss__dovsv__loso | 31.82 | 32.51 | 64.51 | 60.08 | 20.30 | 20.99 | - |
| lo-all__moss__dovpf__loso | 31.82 | 32.51 | 64.63 | 60.08 | 20.30 | 20.99 | - |
| lo-all__moss__pyc1expf__loso | 31.82 | 32.51 | 64.63 | 60.08 | 20.30 | 20.99 | - |
| lo-all__moss__py31pf__loso | 31.82 | 32.51 | 64.74 | 60.13 | 20.30 | 20.99 | - |
| lo-all__moss__vv1trunc__loso | 31.82 | 32.51 | 64.25 | 60.00 | 20.30 | 20.99 | - |
| lo-all__moss__vv2__loso | 31.82 | 32.51 | 98.35 | 78.10 | 20.45 | 21.10 | - |
| lo-all__moss__ss2s1__loso | 31.82 | 32.51 | 64.25 | 60.11 | 20.30 | 20.99 | - |
| lo-all__moss__ss2s2__loso | 31.66 | 32.81 | 63.23 | 59.35 | 20.29 | 20.90 | - |
| lo-all__moss__ss2u__loso | 31.84 | 32.53 | 64.16 | 60.11 | 20.43 | 21.10 | - |
| lo-all__moss__ss2l__loso | 31.88 | 32.61 | 80.50 | 67.22 | 20.43 | 20.84 | - |
| lo-all__moss__ss2ml__loso | 31.82 | 32.51 | 64.46 | 60.11 | 20.30 | 20.99 | - |
| lo-dedupe__moss__loso+noop | 31.82 | 32.51 | 64.25 | 60.00 | 20.30 | 20.99 | 20260909-1:short;20260909-6:noop;20260915-6:short |
| lo-ins__moss__dovsv__loso+noop | 31.68 | 32.57 | 64.51 | 60.08 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:L2k2-any;20260915-6:noop |
| lo-ins__moss__dovpf__loso+noop | 31.68 | 32.57 | 64.63 | 60.08 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:L2k2-any;20260915-6:noop |
| lo-ins__moss__pyc1expf__loso+noop | 31.68 | 32.57 | 64.63 | 60.08 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:L2k2-any;20260915-6:noop |
| lo-ins__moss__py31pf__loso+noop | 31.68 | 32.57 | 64.74 | 60.13 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:L2k2-any;20260915-6:noop |
| lo-ins__moss__vv1trunc__loso+noop | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-reasg__moss__vv1trunc__loso+noop | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-ins__moss__vv2__loso+noop | 31.68 | 32.57 | 92.48 | 71.78 | 20.30 | 20.92 | 20260909-1:noop;20260909-6:L2k2-same;20260915-6:L2k4-any |
| lo-reasg__moss__vv2__loso+noop | 31.68 | 32.57 | 96.13 | 77.64 | 20.33 | 21.03 | 20260909-1:noop;20260909-6:none;20260915-6:emb0 |
| lo-ins__moss__ss2s1__loso+noop | 31.68 | 32.57 | 64.25 | 60.11 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:L2k2-same-nd0.3-new;20260915-6:L0.5k4-any |
| lo-reasg__moss__ss2s1__loso+noop | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-ins__moss__ss2s2__loso+noop | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-reasg__moss__ss2s2__loso+noop | 31.55 | 32.77 | 63.23 | 59.35 | 20.22 | 20.82 | 20260909-1:emb0;20260909-6:emb0;20260915-6:emb0 |
| lo-ins__moss__ss2u__loso+noop | 31.68 | 32.57 | 64.16 | 60.11 | 20.22 | 20.92 | 20260909-1:noop;20260909-6:L2k2-same-nd0.3-new;20260915-6:L2k2-same-nd0.3-new |
| lo-reasg__moss__ss2u__loso+noop | 31.71 | 32.60 | 64.25 | 60.00 | 20.38 | 21.03 | 20260909-1:emb05;20260909-6:noop;20260915-6:emb05 |
| lo-ins__moss__ss2l__loso+noop | 31.68 | 32.57 | 73.91 | 63.68 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:L2k2-same;20260915-6:L1k2-any |
| lo-reasg__moss__ss2l__loso+noop | 31.78 | 32.57 | 78.35 | 67.74 | 20.37 | 20.76 | 20260909-1:emb0;20260909-6:none;20260915-6:emb0 |
| lo-ins__moss__ss2ml__loso+noop | 31.68 | 32.57 | 64.46 | 60.11 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:L2k2-same-nd0.3;20260915-6:L1k2-any |
| lo-reasg__moss__ss2ml__loso+noop | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |
| lo-reasg__moss__casc4__loso+noop | 31.68 | 32.57 | 64.25 | 60.00 | 20.23 | 20.92 | 20260909-1:noop;20260909-6:noop;20260915-6:noop |

## ORACLE recoverable missing speech (mean over sessions)

miss_same = reference speech time of ref speaker r not covered by A's segments of the A speaker that the cpCER mapping assigns to r; miss_any = not covered by any A segment. Bsame_recov = part of miss_same covered by B segments aligned to that A speaker; Bany_recov = part of miss_any covered by any B segment. %t = % of time, %c = % of reference characters (chars spread uniformly over each utterance). All ORACLE.

| anchor | cand | align | device | miss_same_%t | Bsame_recov_of_miss_same_%t | miss_any_%t | Bany_recov_of_miss_any_%t | miss_same_%c | Bsame_recov_%c_of_ref | miss_any_%c | Bany_recov_%c_of_ref |
|---|---|---|---|---|---|---|---|---|---|---|---|
| best | dovpf | hung | D1 | 25.41 | 17.30 | 4.89 | 65.40 | 18.48 | 3.92 | 4.01 | 2.70 |
| best | dovpf | hung | R1 | 27.27 | 11.55 | 2.95 | 60.80 | 20.81 | 2.61 | 2.53 | 1.54 |
| best | dovsv | hung | D1 | 25.41 | 17.30 | 4.89 | 65.40 | 18.48 | 3.92 | 4.01 | 2.70 |
| best | dovsv | hung | R1 | 27.27 | 11.55 | 2.95 | 60.80 | 20.81 | 2.61 | 2.53 | 1.54 |
| best | ss2l | amax | D1 | 25.41 | 13.25 | 4.89 | 27.15 | 18.48 | 2.89 | 4.01 | 1.16 |
| best | ss2l | amax | R1 | 27.27 | 15.58 | 2.95 | 18.90 | 20.81 | 3.83 | 2.53 | 0.61 |
| best | ss2l | hung | D1 | 25.41 | 14.85 | 4.89 | 27.15 | 18.48 | 3.51 | 4.01 | 1.16 |
| best | ss2l | hung | R1 | 27.27 | 19.28 | 2.95 | 18.90 | 20.81 | 5.12 | 2.53 | 0.61 |
| best | ss2ml | amax | D1 | 25.41 | 13.64 | 4.89 | 27.15 | 18.48 | 2.99 | 4.01 | 1.16 |
| best | ss2ml | amax | R1 | 27.27 | 10.73 | 2.95 | 18.90 | 20.81 | 2.78 | 2.53 | 0.61 |
| best | ss2ml | hung | D1 | 25.41 | 13.64 | 4.89 | 27.15 | 18.48 | 2.99 | 4.01 | 1.16 |
| best | ss2ml | hung | R1 | 27.27 | 10.73 | 2.95 | 18.90 | 20.81 | 2.78 | 2.53 | 0.61 |
| best | ss2s1 | amax | D1 | 25.41 | 8.27 | 4.89 | 14.40 | 18.48 | 1.78 | 4.01 | 0.56 |
| best | ss2s1 | amax | R1 | 27.27 | 6.23 | 2.95 | 10.82 | 20.81 | 1.77 | 2.53 | 0.38 |
| best | ss2s1 | hung | D1 | 25.41 | 8.94 | 4.89 | 14.40 | 18.48 | 2.00 | 4.01 | 0.56 |
| best | ss2s1 | hung | R1 | 27.27 | 7.68 | 2.95 | 10.82 | 20.81 | 2.28 | 2.53 | 0.38 |
| best | ss2s2 | amax | D1 | 25.41 | 7.21 | 4.89 | 14.16 | 18.48 | 1.81 | 4.01 | 0.68 |
| best | ss2s2 | amax | R1 | 27.27 | 5.94 | 2.95 | 8.82 | 20.81 | 1.57 | 2.53 | 0.25 |
| best | ss2s2 | hung | D1 | 25.41 | 7.77 | 4.89 | 14.16 | 18.48 | 2.06 | 4.01 | 0.68 |
| best | ss2s2 | hung | R1 | 27.27 | 7.96 | 2.95 | 8.82 | 20.81 | 2.25 | 2.53 | 0.25 |
| best | ss2u | amax | D1 | 25.41 | 13.64 | 4.89 | 27.15 | 18.48 | 2.99 | 4.01 | 1.16 |
| best | ss2u | amax | R1 | 27.27 | 10.80 | 2.95 | 18.90 | 20.81 | 2.81 | 2.53 | 0.61 |
| best | ss2u | hung | D1 | 25.41 | 14.31 | 4.89 | 27.15 | 18.48 | 3.72 | 4.01 | 1.16 |
| best | ss2u | hung | R1 | 27.27 | 11.44 | 2.95 | 18.90 | 20.81 | 3.38 | 2.53 | 0.61 |
| best | py31pf | hung | D1 | 25.41 | 25.38 | 4.89 | 66.07 | 18.48 | 5.94 | 4.01 | 2.75 |
| best | py31pf | hung | R1 | 27.27 | 15.46 | 2.95 | 61.32 | 20.81 | 3.63 | 2.53 | 1.55 |
| best | pyc1expf | hung | D1 | 25.41 | 18.43 | 4.89 | 65.36 | 18.48 | 4.05 | 4.01 | 2.70 |
| best | pyc1expf | hung | R1 | 27.27 | 11.16 | 2.95 | 60.61 | 20.81 | 2.68 | 2.53 | 1.54 |
| best | vv1trunc | amax | D1 | 25.41 | 2.31 | 4.89 | 12.87 | 18.48 | 0.36 | 4.01 | 0.38 |
| best | vv1trunc | amax | R1 | 27.27 | 8.12 | 2.95 | 47.52 | 20.81 | 1.98 | 2.53 | 1.38 |
| best | vv1trunc | hung | D1 | 25.41 | 2.31 | 4.89 | 12.87 | 18.48 | 0.36 | 4.01 | 0.38 |
| best | vv1trunc | hung | R1 | 27.27 | 8.22 | 2.95 | 47.52 | 20.81 | 2.00 | 2.53 | 1.38 |
| best | vv2 | amax | D1 | 25.41 | 14.27 | 4.89 | 67.26 | 18.48 | 3.51 | 4.01 | 2.88 |
| best | vv2 | amax | R1 | 27.27 | 9.32 | 2.95 | 54.04 | 20.81 | 2.58 | 2.53 | 1.57 |
| best | vv2 | hung | D1 | 25.41 | 14.25 | 4.89 | 67.26 | 18.48 | 3.51 | 4.01 | 2.88 |
| best | vv2 | hung | R1 | 27.27 | 9.32 | 2.95 | 54.04 | 20.81 | 2.58 | 2.53 | 1.57 |
| moss | dovpf | hung | D1 | 27.28 | 16.93 | 4.89 | 65.40 | 20.37 | 4.18 | 4.01 | 2.70 |
| moss | dovpf | hung | R1 | 27.80 | 12.41 | 2.95 | 60.80 | 21.56 | 3.12 | 2.53 | 1.54 |
| moss | dovsv | hung | D1 | 27.28 | 16.93 | 4.89 | 65.40 | 20.37 | 4.18 | 4.01 | 2.70 |
| moss | dovsv | hung | R1 | 27.80 | 12.41 | 2.95 | 60.80 | 21.56 | 3.12 | 2.53 | 1.54 |
| moss | ss2l | amax | D1 | 27.28 | 12.73 | 4.89 | 27.15 | 20.37 | 3.13 | 4.01 | 1.16 |
| moss | ss2l | amax | R1 | 27.80 | 15.85 | 2.95 | 18.90 | 21.56 | 4.14 | 2.53 | 0.61 |
| moss | ss2l | hung | D1 | 27.28 | 13.55 | 4.89 | 27.15 | 20.37 | 3.47 | 4.01 | 1.16 |
| moss | ss2l | hung | R1 | 27.80 | 19.71 | 2.95 | 18.90 | 21.56 | 5.63 | 2.53 | 0.61 |
| moss | ss2ml | amax | D1 | 27.28 | 13.07 | 4.89 | 27.15 | 20.37 | 3.23 | 4.01 | 1.16 |
| moss | ss2ml | amax | R1 | 27.80 | 11.17 | 2.95 | 18.90 | 21.56 | 3.18 | 2.53 | 0.61 |
| moss | ss2ml | hung | D1 | 27.28 | 13.07 | 4.89 | 27.15 | 20.37 | 3.23 | 4.01 | 1.16 |
| moss | ss2ml | hung | R1 | 27.80 | 11.17 | 2.95 | 18.90 | 21.56 | 3.18 | 2.53 | 0.61 |
| moss | ss2s1 | amax | D1 | 27.28 | 7.40 | 4.89 | 14.40 | 20.37 | 1.86 | 4.01 | 0.56 |
| moss | ss2s1 | amax | R1 | 27.80 | 6.14 | 2.95 | 10.82 | 21.56 | 1.85 | 2.53 | 0.38 |
| moss | ss2s1 | hung | D1 | 27.28 | 7.55 | 4.89 | 14.40 | 20.37 | 1.83 | 4.01 | 0.56 |
| moss | ss2s1 | hung | R1 | 27.80 | 7.75 | 2.95 | 10.82 | 21.56 | 2.51 | 2.53 | 0.38 |
| moss | ss2s2 | amax | D1 | 27.28 | 6.97 | 4.89 | 14.16 | 20.37 | 1.92 | 4.01 | 0.68 |
| moss | ss2s2 | amax | R1 | 27.80 | 6.53 | 2.95 | 8.82 | 21.56 | 1.90 | 2.53 | 0.25 |
| moss | ss2s2 | hung | D1 | 27.28 | 7.24 | 4.89 | 14.16 | 20.37 | 2.11 | 4.01 | 0.68 |
| moss | ss2s2 | hung | R1 | 27.80 | 8.16 | 2.95 | 8.82 | 21.56 | 2.50 | 2.53 | 0.25 |
| moss | ss2u | amax | D1 | 27.28 | 13.07 | 4.89 | 27.15 | 20.37 | 3.23 | 4.01 | 1.16 |
| moss | ss2u | amax | R1 | 27.80 | 11.17 | 2.95 | 18.90 | 21.56 | 3.18 | 2.53 | 0.61 |
| moss | ss2u | hung | D1 | 27.28 | 10.56 | 4.89 | 27.15 | 20.37 | 2.45 | 4.01 | 1.16 |
| moss | ss2u | hung | R1 | 27.80 | 10.98 | 2.95 | 18.90 | 21.56 | 3.49 | 2.53 | 0.61 |
| moss | py31pf | hung | D1 | 27.28 | 25.01 | 4.89 | 66.07 | 20.37 | 6.29 | 4.01 | 2.75 |
| moss | py31pf | hung | R1 | 27.80 | 15.47 | 2.95 | 61.32 | 21.56 | 3.77 | 2.53 | 1.55 |
| moss | pyc1expf | hung | D1 | 27.28 | 17.90 | 4.89 | 65.36 | 20.37 | 4.29 | 4.01 | 2.70 |
| moss | pyc1expf | hung | R1 | 27.80 | 11.93 | 2.95 | 60.61 | 21.56 | 3.16 | 2.53 | 1.54 |
| moss | vv1trunc | amax | D1 | 27.28 | 2.24 | 4.89 | 12.87 | 20.37 | 0.36 | 4.01 | 0.38 |
| moss | vv1trunc | amax | R1 | 27.80 | 8.47 | 2.95 | 47.52 | 21.56 | 2.07 | 2.53 | 1.38 |
| moss | vv1trunc | hung | D1 | 27.28 | 2.24 | 4.89 | 12.87 | 20.37 | 0.36 | 4.01 | 0.38 |
| moss | vv1trunc | hung | R1 | 27.80 | 8.51 | 2.95 | 47.52 | 21.56 | 2.07 | 2.53 | 1.38 |
| moss | vv2 | amax | D1 | 27.28 | 16.13 | 4.89 | 67.26 | 20.37 | 3.99 | 4.01 | 2.88 |
| moss | vv2 | amax | R1 | 27.80 | 9.45 | 2.95 | 54.04 | 21.56 | 2.91 | 2.53 | 1.57 |
| moss | vv2 | hung | D1 | 27.28 | 16.11 | 4.89 | 67.26 | 20.37 | 3.99 | 4.01 | 2.88 |
| moss | vv2 | hung | R1 | 27.80 | 9.45 | 2.95 | 54.04 | 21.56 | 2.91 | 2.53 | 1.57 |

## Full grid (MEAN; delta vs anchor in pp; per-recording numbers and op counts in grid.csv)

| op | anchor | cand | config | oracle | D1_mean | D1_delta | R1_mean | R1_delta |
|---|---|---|---|---|---|---|---|---|
| dedupe | best | - | short | False | 34.78 | 0.07 | 36.48 | -0.09 |
| dedupe | best | - | minor | False | 34.78 | 0.07 | 36.58 | 0.01 |
| ins | best | dovsv | L0.5k2-same | False | 46.29 | 11.58 | 45.60 | 9.03 |
| ins | best | dovsv | L0.5k2-any | False | 35.50 | 0.80 | 37.07 | 0.50 |
| ins | best | dovsv | L0.5k2-same-nd0.3 | False | 37.20 | 2.49 | 38.06 | 1.49 |
| ins | best | dovsv | L0.5k2-same-nd0.5 | False | 38.76 | 4.05 | 39.36 | 2.79 |
| ins | best | dovsv | L0.5k4-same | False | 44.10 | 9.39 | 44.12 | 7.55 |
| ins | best | dovsv | L0.5k4-any | False | 34.92 | 0.21 | 36.77 | 0.20 |
| ins | best | dovsv | L0.5k4-same-nd0.3 | False | 36.12 | 1.41 | 37.42 | 0.84 |
| ins | best | dovsv | L0.5k4-same-nd0.5 | False | 37.37 | 2.67 | 38.52 | 1.95 |
| ins | best | dovsv | L1k2-same | False | 44.17 | 9.46 | 44.11 | 7.54 |
| ins | best | dovsv | L1k2-any | False | 34.96 | 0.25 | 36.75 | 0.18 |
| ins | best | dovsv | L1k2-same-nd0.3 | False | 36.14 | 1.44 | 37.37 | 0.80 |
| ins | best | dovsv | L1k2-same-nd0.5 | False | 37.47 | 2.76 | 38.50 | 1.93 |
| ins | best | dovsv | L1k4-same | False | 43.75 | 9.04 | 43.77 | 7.20 |
| ins | best | dovsv | L1k4-any | False | 34.88 | 0.17 | 36.74 | 0.17 |
| ins | best | dovsv | L1k4-same-nd0.3 | False | 35.99 | 1.28 | 37.24 | 0.66 |
| ins | best | dovsv | L1k4-same-nd0.5 | False | 37.22 | 2.52 | 38.32 | 1.74 |
| ins | best | dovsv | L2k2-same | False | 40.82 | 6.12 | 41.41 | 4.83 |
| ins | best | dovsv | L2k2-any | False | 34.75 | 0.04 | 36.60 | 0.03 |
| ins | best | dovsv | L2k2-same-nd0.3 | False | 35.26 | 0.55 | 36.84 | 0.27 |
| ins | best | dovsv | L2k2-same-nd0.5 | False | 36.11 | 1.40 | 37.59 | 1.02 |
| ins | best | dovsv | L2k4-same | False | 40.76 | 6.05 | 41.39 | 4.82 |
| ins | best | dovsv | L2k4-any | False | 34.72 | 0.01 | 36.60 | 0.03 |
| ins | best | dovsv | L2k4-same-nd0.3 | False | 35.23 | 0.52 | 36.83 | 0.25 |
| ins | best | dovsv | L2k4-same-nd0.5 | False | 36.05 | 1.35 | 37.58 | 1.00 |
| ins | best | dovsv | L0.5k2-same | True | 35.83 | 1.12 | 37.45 | 0.88 |
| ins | best | dovsv | L0.5k2-any | True | 34.85 | 0.14 | 36.65 | 0.08 |
| ins | best | dovsv | L0.5k2-same-nd0.3 | True | 35.11 | 0.40 | 36.90 | 0.33 |
| ins | best | dovsv | L0.5k2-same-nd0.5 | True | 35.22 | 0.52 | 37.06 | 0.49 |
| ins | best | dovsv | L0.5k4-same | True | 35.47 | 0.76 | 37.19 | 0.61 |
| ins | best | dovsv | L0.5k4-any | True | 34.71 | 0.00 | 36.59 | 0.02 |
| ins | best | dovsv | L0.5k4-same-nd0.3 | True | 34.88 | 0.17 | 36.73 | 0.15 |
| ins | best | dovsv | L0.5k4-same-nd0.5 | True | 34.98 | 0.27 | 36.87 | 0.30 |
| ins | best | dovsv | L1k2-same | True | 35.38 | 0.67 | 37.08 | 0.50 |
| ins | best | dovsv | L1k2-any | True | 34.69 | -0.02 | 36.59 | 0.02 |
| ins | best | dovsv | L1k2-same-nd0.3 | True | 34.82 | 0.11 | 36.66 | 0.09 |
| ins | best | dovsv | L1k2-same-nd0.5 | True | 34.89 | 0.19 | 36.81 | 0.23 |
| ins | best | dovsv | L1k4-same | True | 35.39 | 0.68 | 37.07 | 0.49 |
| ins | best | dovsv | L1k4-any | True | 34.69 | -0.01 | 36.59 | 0.02 |
| ins | best | dovsv | L1k4-same-nd0.3 | True | 34.82 | 0.12 | 36.65 | 0.08 |
| ins | best | dovsv | L1k4-same-nd0.5 | True | 34.90 | 0.19 | 36.79 | 0.22 |
| ins | best | dovsv | L2k2-same | True | 34.90 | 0.19 | 36.74 | 0.17 |
| ins | best | dovsv | L2k2-any | True | 34.66 | -0.04 | 36.57 | 0.00 |
| ins | best | dovsv | L2k2-same-nd0.3 | True | 34.66 | -0.04 | 36.57 | 0.00 |
| ins | best | dovsv | L2k2-same-nd0.5 | True | 34.69 | -0.02 | 36.66 | 0.09 |
| ins | best | dovsv | L2k4-same | True | 34.90 | 0.19 | 36.74 | 0.17 |
| ins | best | dovsv | L2k4-any | True | 34.66 | -0.04 | 36.57 | 0.00 |
| ins | best | dovsv | L2k4-same-nd0.3 | True | 34.66 | -0.04 | 36.57 | 0.00 |
| ins | best | dovsv | L2k4-same-nd0.5 | True | 34.69 | -0.02 | 36.66 | 0.09 |
| ins | best | dovpf | L0.5k2-same | False | 48.28 | 13.58 | 47.24 | 10.66 |
| ins | best | dovpf | L0.5k2-any | False | 35.78 | 1.07 | 37.26 | 0.68 |
| ins | best | dovpf | L0.5k2-same-nd0.3 | False | 37.91 | 3.20 | 38.60 | 2.02 |
| ins | best | dovpf | L0.5k2-same-nd0.5 | False | 40.20 | 5.50 | 40.31 | 3.74 |
| ins | best | dovpf | L0.5k4-same | False | 46.18 | 11.47 | 45.74 | 9.17 |
| ins | best | dovpf | L0.5k4-any | False | 35.06 | 0.35 | 36.83 | 0.25 |
| ins | best | dovpf | L0.5k4-same-nd0.3 | False | 36.80 | 2.09 | 37.91 | 1.34 |
| ins | best | dovpf | L0.5k4-same-nd0.5 | False | 38.84 | 4.13 | 39.46 | 2.88 |
| ins | best | dovpf | L1k2-same | False | 45.68 | 10.97 | 45.36 | 8.79 |
| ins | best | dovpf | L1k2-any | False | 35.03 | 0.32 | 36.80 | 0.23 |
| ins | best | dovpf | L1k2-same-nd0.3 | False | 36.51 | 1.81 | 37.74 | 1.17 |
| ins | best | dovpf | L1k2-same-nd0.5 | False | 38.48 | 3.78 | 39.22 | 2.65 |
| ins | best | dovpf | L1k4-same | False | 45.43 | 10.72 | 45.16 | 8.59 |
| ins | best | dovpf | L1k4-any | False | 34.96 | 0.26 | 36.78 | 0.20 |
| ins | best | dovpf | L1k4-same-nd0.3 | False | 36.40 | 1.69 | 37.70 | 1.13 |
| ins | best | dovpf | L1k4-same-nd0.5 | False | 38.37 | 3.66 | 39.14 | 2.56 |
| ins | best | dovpf | L2k2-same | False | 41.70 | 7.00 | 42.27 | 5.70 |
| ins | best | dovpf | L2k2-any | False | 34.79 | 0.08 | 36.64 | 0.06 |
| ins | best | dovpf | L2k2-same-nd0.3 | False | 35.17 | 0.46 | 37.11 | 0.54 |
| ins | best | dovpf | L2k2-same-nd0.5 | False | 36.53 | 1.83 | 38.11 | 1.54 |
| ins | best | dovpf | L2k4-same | False | 41.70 | 7.00 | 42.25 | 5.68 |
| ins | best | dovpf | L2k4-any | False | 34.79 | 0.08 | 36.63 | 0.06 |
| ins | best | dovpf | L2k4-same-nd0.3 | False | 35.17 | 0.46 | 37.10 | 0.53 |
| ins | best | dovpf | L2k4-same-nd0.5 | False | 36.53 | 1.83 | 38.10 | 1.52 |
| ins | best | dovpf | L0.5k2-same | True | 36.09 | 1.38 | 37.64 | 1.07 |
| ins | best | dovpf | L0.5k2-any | True | 34.87 | 0.16 | 36.65 | 0.08 |
| ins | best | dovpf | L0.5k2-same-nd0.3 | True | 35.27 | 0.56 | 36.97 | 0.39 |
| ins | best | dovpf | L0.5k2-same-nd0.5 | True | 35.40 | 0.69 | 37.17 | 0.59 |
| ins | best | dovpf | L0.5k4-same | True | 35.66 | 0.95 | 37.36 | 0.79 |
| ins | best | dovpf | L0.5k4-any | True | 34.71 | -0.00 | 36.60 | 0.03 |
| ins | best | dovpf | L0.5k4-same-nd0.3 | True | 34.98 | 0.27 | 36.79 | 0.22 |
| ins | best | dovpf | L0.5k4-same-nd0.5 | True | 35.08 | 0.37 | 36.98 | 0.40 |
| ins | best | dovpf | L1k2-same | True | 35.55 | 0.85 | 37.22 | 0.64 |
| ins | best | dovpf | L1k2-any | True | 34.69 | -0.02 | 36.59 | 0.02 |
| ins | best | dovpf | L1k2-same-nd0.3 | True | 34.91 | 0.20 | 36.70 | 0.13 |
| ins | best | dovpf | L1k2-same-nd0.5 | True | 35.00 | 0.29 | 36.89 | 0.32 |
| ins | best | dovpf | L1k4-same | True | 35.55 | 0.85 | 37.18 | 0.61 |
| ins | best | dovpf | L1k4-any | True | 34.69 | -0.02 | 36.59 | 0.02 |
| ins | best | dovpf | L1k4-same-nd0.3 | True | 34.91 | 0.20 | 36.69 | 0.12 |
| ins | best | dovpf | L1k4-same-nd0.5 | True | 35.00 | 0.30 | 36.88 | 0.30 |
| ins | best | dovpf | L2k2-same | True | 34.98 | 0.27 | 36.83 | 0.25 |
| ins | best | dovpf | L2k2-any | True | 34.67 | -0.04 | 36.57 | 0.00 |
| ins | best | dovpf | L2k2-same-nd0.3 | True | 34.70 | -0.00 | 36.63 | 0.05 |
| ins | best | dovpf | L2k2-same-nd0.5 | True | 34.77 | 0.06 | 36.70 | 0.13 |
| ins | best | dovpf | L2k4-same | True | 34.98 | 0.27 | 36.83 | 0.25 |
| ins | best | dovpf | L2k4-any | True | 34.67 | -0.04 | 36.57 | 0.00 |
| ins | best | dovpf | L2k4-same-nd0.3 | True | 34.70 | -0.00 | 36.63 | 0.05 |
| ins | best | dovpf | L2k4-same-nd0.5 | True | 34.77 | 0.06 | 36.70 | 0.13 |
| ins | best | pyc1expf | L0.5k2-same | False | 48.68 | 13.97 | 47.48 | 10.91 |
| ins | best | pyc1expf | L0.5k2-any | False | 35.87 | 1.16 | 37.21 | 0.63 |
| ins | best | pyc1expf | L0.5k2-same-nd0.3 | False | 38.27 | 3.57 | 38.55 | 1.98 |
| ins | best | pyc1expf | L0.5k2-same-nd0.5 | False | 40.69 | 5.98 | 40.10 | 3.53 |
| ins | best | pyc1expf | L0.5k4-same | False | 46.52 | 11.82 | 45.75 | 9.17 |
| ins | best | pyc1expf | L0.5k4-any | False | 35.09 | 0.38 | 36.79 | 0.21 |
| ins | best | pyc1expf | L0.5k4-same-nd0.3 | False | 37.09 | 2.38 | 37.76 | 1.19 |
| ins | best | pyc1expf | L0.5k4-same-nd0.5 | False | 39.34 | 4.63 | 39.14 | 2.57 |
| ins | best | pyc1expf | L1k2-same | False | 45.80 | 11.09 | 45.26 | 8.69 |
| ins | best | pyc1expf | L1k2-any | False | 35.03 | 0.32 | 36.78 | 0.20 |
| ins | best | pyc1expf | L1k2-same-nd0.3 | False | 36.82 | 2.11 | 37.68 | 1.11 |
| ins | best | pyc1expf | L1k2-same-nd0.5 | False | 38.97 | 4.26 | 38.97 | 2.39 |
| ins | best | pyc1expf | L1k4-same | False | 45.56 | 10.85 | 45.03 | 8.46 |
| ins | best | pyc1expf | L1k4-any | False | 34.98 | 0.27 | 36.75 | 0.18 |
| ins | best | pyc1expf | L1k4-same-nd0.3 | False | 36.72 | 2.01 | 37.61 | 1.04 |
| ins | best | pyc1expf | L1k4-same-nd0.5 | False | 38.87 | 4.16 | 38.85 | 2.28 |
| ins | best | pyc1expf | L2k2-same | False | 41.46 | 6.75 | 41.86 | 5.28 |
| ins | best | pyc1expf | L2k2-any | False | 34.79 | 0.08 | 36.64 | 0.06 |
| ins | best | pyc1expf | L2k2-same-nd0.3 | False | 35.32 | 0.61 | 36.93 | 0.36 |
| ins | best | pyc1expf | L2k2-same-nd0.5 | False | 36.82 | 2.12 | 37.74 | 1.17 |
| ins | best | pyc1expf | L2k4-same | False | 41.46 | 6.75 | 41.85 | 5.27 |
| ins | best | pyc1expf | L2k4-any | False | 34.79 | 0.08 | 36.63 | 0.06 |
| ins | best | pyc1expf | L2k4-same-nd0.3 | False | 35.32 | 0.61 | 36.93 | 0.36 |
| ins | best | pyc1expf | L2k4-same-nd0.5 | False | 36.82 | 2.12 | 37.74 | 1.17 |
| ins | best | pyc1expf | L0.5k2-same | True | 36.11 | 1.40 | 37.61 | 1.03 |
| ins | best | pyc1expf | L0.5k2-any | True | 34.88 | 0.17 | 36.66 | 0.09 |
| ins | best | pyc1expf | L0.5k2-same-nd0.3 | True | 35.31 | 0.61 | 36.90 | 0.33 |
| ins | best | pyc1expf | L0.5k2-same-nd0.5 | True | 35.39 | 0.69 | 37.10 | 0.53 |
| ins | best | pyc1expf | L0.5k4-same | True | 35.68 | 0.97 | 37.30 | 0.73 |
| ins | best | pyc1expf | L0.5k4-any | True | 34.68 | -0.03 | 36.59 | 0.02 |
| ins | best | pyc1expf | L0.5k4-same-nd0.3 | True | 35.01 | 0.30 | 36.69 | 0.12 |
| ins | best | pyc1expf | L0.5k4-same-nd0.5 | True | 35.08 | 0.37 | 36.86 | 0.29 |
| ins | best | pyc1expf | L1k2-same | True | 35.57 | 0.86 | 37.23 | 0.66 |
| ins | best | pyc1expf | L1k2-any | True | 34.66 | -0.05 | 36.59 | 0.02 |
| ins | best | pyc1expf | L1k2-same-nd0.3 | True | 34.95 | 0.24 | 36.67 | 0.09 |
| ins | best | pyc1expf | L1k2-same-nd0.5 | True | 35.02 | 0.32 | 36.82 | 0.25 |
| ins | best | pyc1expf | L1k4-same | True | 35.56 | 0.86 | 37.19 | 0.62 |
| ins | best | pyc1expf | L1k4-any | True | 34.66 | -0.05 | 36.59 | 0.02 |
| ins | best | pyc1expf | L1k4-same-nd0.3 | True | 34.95 | 0.24 | 36.64 | 0.07 |
| ins | best | pyc1expf | L1k4-same-nd0.5 | True | 35.02 | 0.31 | 36.79 | 0.21 |
| ins | best | pyc1expf | L2k2-same | True | 34.95 | 0.25 | 36.83 | 0.26 |
| ins | best | pyc1expf | L2k2-any | True | 34.67 | -0.04 | 36.57 | 0.00 |
| ins | best | pyc1expf | L2k2-same-nd0.3 | True | 34.70 | -0.00 | 36.58 | 0.00 |
| ins | best | pyc1expf | L2k2-same-nd0.5 | True | 34.74 | 0.03 | 36.63 | 0.06 |
| ins | best | pyc1expf | L2k4-same | True | 34.95 | 0.25 | 36.83 | 0.26 |
| ins | best | pyc1expf | L2k4-any | True | 34.67 | -0.04 | 36.57 | 0.00 |
| ins | best | pyc1expf | L2k4-same-nd0.3 | True | 34.70 | -0.00 | 36.58 | 0.00 |
| ins | best | pyc1expf | L2k4-same-nd0.5 | True | 34.74 | 0.03 | 36.63 | 0.06 |
| ins | best | py31pf | L0.5k2-same | False | 52.21 | 17.51 | 54.17 | 17.60 |
| ins | best | py31pf | L0.5k2-any | False | 35.88 | 1.18 | 37.36 | 0.79 |
| ins | best | py31pf | L0.5k2-same-nd0.3 | False | 38.51 | 3.80 | 39.00 | 2.43 |
| ins | best | py31pf | L0.5k2-same-nd0.5 | False | 41.11 | 6.41 | 40.88 | 4.31 |
| ins | best | py31pf | L0.5k4-same | False | 50.03 | 15.32 | 52.18 | 15.61 |
| ins | best | py31pf | L0.5k4-any | False | 35.18 | 0.47 | 36.90 | 0.32 |
| ins | best | py31pf | L0.5k4-same-nd0.3 | False | 37.36 | 2.65 | 38.09 | 1.52 |
| ins | best | py31pf | L0.5k4-same-nd0.5 | False | 39.73 | 5.02 | 39.73 | 3.16 |
| ins | best | py31pf | L1k2-same | False | 49.01 | 14.31 | 51.57 | 15.00 |
| ins | best | py31pf | L1k2-any | False | 35.15 | 0.44 | 36.86 | 0.29 |
| ins | best | py31pf | L1k2-same-nd0.3 | False | 37.03 | 2.32 | 37.94 | 1.37 |
| ins | best | py31pf | L1k2-same-nd0.5 | False | 39.24 | 4.53 | 39.51 | 2.94 |
| ins | best | py31pf | L1k4-same | False | 48.76 | 14.06 | 51.41 | 14.84 |
| ins | best | py31pf | L1k4-any | False | 35.08 | 0.37 | 36.83 | 0.26 |
| ins | best | py31pf | L1k4-same-nd0.3 | False | 36.87 | 2.16 | 37.86 | 1.29 |
| ins | best | py31pf | L1k4-same-nd0.5 | False | 39.07 | 4.36 | 39.38 | 2.80 |
| ins | best | py31pf | L2k2-same | False | 43.84 | 9.13 | 47.33 | 10.76 |
| ins | best | py31pf | L2k2-any | False | 34.84 | 0.13 | 36.65 | 0.07 |
| ins | best | py31pf | L2k2-same-nd0.3 | False | 35.50 | 0.80 | 37.06 | 0.49 |
| ins | best | py31pf | L2k2-same-nd0.5 | False | 36.91 | 2.21 | 38.02 | 1.45 |
| ins | best | py31pf | L2k4-same | False | 43.84 | 9.13 | 47.32 | 10.75 |
| ins | best | py31pf | L2k4-any | False | 34.84 | 0.13 | 36.64 | 0.07 |
| ins | best | py31pf | L2k4-same-nd0.3 | False | 35.50 | 0.80 | 37.05 | 0.48 |
| ins | best | py31pf | L2k4-same-nd0.5 | False | 36.91 | 2.21 | 38.02 | 1.44 |
| ins | best | py31pf | L0.5k2-same | True | 36.70 | 1.99 | 38.13 | 1.56 |
| ins | best | py31pf | L0.5k2-any | True | 34.90 | 0.19 | 36.67 | 0.09 |
| ins | best | py31pf | L0.5k2-same-nd0.3 | True | 35.49 | 0.78 | 37.01 | 0.44 |
| ins | best | py31pf | L0.5k2-same-nd0.5 | True | 35.79 | 1.08 | 37.26 | 0.69 |
| ins | best | py31pf | L0.5k4-same | True | 36.19 | 1.48 | 37.78 | 1.20 |
| ins | best | py31pf | L0.5k4-any | True | 34.71 | 0.00 | 36.61 | 0.04 |
| ins | best | py31pf | L0.5k4-same-nd0.3 | True | 35.18 | 0.47 | 36.83 | 0.26 |
| ins | best | py31pf | L0.5k4-same-nd0.5 | True | 35.41 | 0.71 | 37.07 | 0.50 |
| ins | best | py31pf | L1k2-same | True | 36.00 | 1.29 | 37.66 | 1.09 |
| ins | best | py31pf | L1k2-any | True | 34.69 | -0.02 | 36.60 | 0.03 |
| ins | best | py31pf | L1k2-same-nd0.3 | True | 35.10 | 0.39 | 36.78 | 0.20 |
| ins | best | py31pf | L1k2-same-nd0.5 | True | 35.32 | 0.61 | 36.99 | 0.42 |
| ins | best | py31pf | L1k4-same | True | 35.95 | 1.25 | 37.64 | 1.07 |
| ins | best | py31pf | L1k4-any | True | 34.69 | -0.02 | 36.60 | 0.03 |
| ins | best | py31pf | L1k4-same-nd0.3 | True | 35.08 | 0.37 | 36.78 | 0.20 |
| ins | best | py31pf | L1k4-same-nd0.5 | True | 35.29 | 0.58 | 36.98 | 0.41 |
| ins | best | py31pf | L2k2-same | True | 35.20 | 0.49 | 37.10 | 0.53 |
| ins | best | py31pf | L2k2-any | True | 34.67 | -0.04 | 36.57 | 0.00 |
| ins | best | py31pf | L2k2-same-nd0.3 | True | 34.83 | 0.13 | 36.58 | 0.01 |
| ins | best | py31pf | L2k2-same-nd0.5 | True | 35.01 | 0.30 | 36.67 | 0.10 |
| ins | best | py31pf | L2k4-same | True | 35.20 | 0.49 | 37.10 | 0.53 |
| ins | best | py31pf | L2k4-any | True | 34.67 | -0.04 | 36.57 | 0.00 |
| ins | best | py31pf | L2k4-same-nd0.3 | True | 34.83 | 0.13 | 36.58 | 0.01 |
| ins | best | py31pf | L2k4-same-nd0.5 | True | 35.01 | 0.30 | 36.67 | 0.10 |
| ins | best | vv1trunc | L0.5k2-same | False | 35.12 | 0.41 | 43.12 | 6.55 |
| ins | best | vv1trunc | L0.5k2-any | False | 34.87 | 0.17 | 37.65 | 1.07 |
| ins | best | vv1trunc | L0.5k2-same-nd0.3 | False | 34.96 | 0.25 | 38.20 | 1.62 |
| ins | best | vv1trunc | L0.5k2-same-nd0.5 | False | 34.96 | 0.25 | 39.10 | 2.52 |
| ins | best | vv1trunc | L0.5k4-same | False | 35.02 | 0.31 | 42.10 | 5.53 |
| ins | best | vv1trunc | L0.5k4-any | False | 34.79 | 0.08 | 37.04 | 0.47 |
| ins | best | vv1trunc | L0.5k4-same-nd0.3 | False | 34.88 | 0.17 | 37.54 | 0.97 |
| ins | best | vv1trunc | L0.5k4-same-nd0.5 | False | 34.88 | 0.17 | 38.36 | 1.79 |
| ins | best | vv1trunc | L1k2-same | False | 34.98 | 0.27 | 41.88 | 5.31 |
| ins | best | vv1trunc | L1k2-any | False | 34.77 | 0.06 | 36.78 | 0.21 |
| ins | best | vv1trunc | L1k2-same-nd0.3 | False | 34.84 | 0.14 | 37.25 | 0.68 |
| ins | best | vv1trunc | L1k2-same-nd0.5 | False | 34.84 | 0.14 | 38.08 | 1.50 |
| ins | best | vv1trunc | L1k4-same | False | 34.98 | 0.27 | 41.77 | 5.20 |
| ins | best | vv1trunc | L1k4-any | False | 34.77 | 0.06 | 36.75 | 0.18 |
| ins | best | vv1trunc | L1k4-same-nd0.3 | False | 34.84 | 0.14 | 37.24 | 0.67 |
| ins | best | vv1trunc | L1k4-same-nd0.5 | False | 34.84 | 0.14 | 38.06 | 1.48 |
| ins | best | vv1trunc | L2k2-same | False | 34.88 | 0.17 | 40.61 | 4.03 |
| ins | best | vv1trunc | L2k2-any | False | 34.73 | 0.02 | 36.60 | 0.03 |
| ins | best | vv1trunc | L2k2-same-nd0.3 | False | 34.76 | 0.06 | 36.78 | 0.21 |
| ins | best | vv1trunc | L2k2-same-nd0.5 | False | 34.76 | 0.06 | 37.49 | 0.91 |
| ins | best | vv1trunc | L2k4-same | False | 34.88 | 0.17 | 40.61 | 4.03 |
| ins | best | vv1trunc | L2k4-any | False | 34.73 | 0.02 | 36.60 | 0.03 |
| ins | best | vv1trunc | L2k4-same-nd0.3 | False | 34.76 | 0.06 | 36.78 | 0.21 |
| ins | best | vv1trunc | L2k4-same-nd0.5 | False | 34.76 | 0.06 | 37.49 | 0.91 |
| ins | best | vv1trunc | L0.5k2-same-new | False | 35.19 | 0.48 | 43.12 | 6.55 |
| ins | best | vv1trunc | L0.5k2-same-amax | False | 35.12 | 0.41 | 43.17 | 6.60 |
| ins | best | vv1trunc | L0.5k2-any-new | False | 34.87 | 0.17 | 37.65 | 1.07 |
| ins | best | vv1trunc | L0.5k2-any-amax | False | 34.87 | 0.17 | 37.65 | 1.07 |
| ins | best | vv1trunc | L0.5k2-same-nd0.3-new | False | 34.96 | 0.25 | 38.20 | 1.62 |
| ins | best | vv1trunc | L0.5k2-same-nd0.3-amax | False | 34.96 | 0.25 | 38.20 | 1.62 |
| ins | best | vv1trunc | L0.5k2-same-nd0.5-new | False | 34.97 | 0.26 | 39.10 | 2.52 |
| ins | best | vv1trunc | L0.5k2-same-nd0.5-amax | False | 34.96 | 0.25 | 39.09 | 2.52 |
| ins | best | vv1trunc | L0.5k4-same-new | False | 35.06 | 0.36 | 42.10 | 5.53 |
| ins | best | vv1trunc | L0.5k4-same-amax | False | 35.02 | 0.31 | 42.16 | 5.58 |
| ins | best | vv1trunc | L0.5k4-any-new | False | 34.79 | 0.08 | 37.04 | 0.47 |
| ins | best | vv1trunc | L0.5k4-any-amax | False | 34.79 | 0.08 | 37.04 | 0.47 |
| ins | best | vv1trunc | L0.5k4-same-nd0.3-new | False | 34.88 | 0.17 | 37.54 | 0.97 |
| ins | best | vv1trunc | L0.5k4-same-nd0.3-amax | False | 34.88 | 0.17 | 37.54 | 0.97 |
| ins | best | vv1trunc | L0.5k4-same-nd0.5-new | False | 34.88 | 0.17 | 38.36 | 1.79 |
| ins | best | vv1trunc | L0.5k4-same-nd0.5-amax | False | 34.88 | 0.17 | 38.36 | 1.78 |
| ins | best | vv1trunc | L1k2-same-new | False | 35.02 | 0.31 | 41.88 | 5.31 |
| ins | best | vv1trunc | L1k2-same-amax | False | 34.98 | 0.27 | 41.91 | 5.34 |
| ins | best | vv1trunc | L1k2-any-new | False | 34.77 | 0.06 | 36.78 | 0.21 |
| ins | best | vv1trunc | L1k2-any-amax | False | 34.77 | 0.06 | 36.78 | 0.21 |
| ins | best | vv1trunc | L1k2-same-nd0.3-new | False | 34.84 | 0.14 | 37.25 | 0.68 |
| ins | best | vv1trunc | L1k2-same-nd0.3-amax | False | 34.84 | 0.14 | 37.25 | 0.68 |
| ins | best | vv1trunc | L1k2-same-nd0.5-new | False | 34.84 | 0.14 | 38.08 | 1.50 |
| ins | best | vv1trunc | L1k2-same-nd0.5-amax | False | 34.84 | 0.14 | 38.07 | 1.50 |
| ins | best | vv1trunc | L1k4-same-new | False | 35.01 | 0.30 | 41.77 | 5.20 |
| ins | best | vv1trunc | L1k4-same-amax | False | 34.98 | 0.27 | 41.80 | 5.22 |
| ins | best | vv1trunc | L1k4-any-new | False | 34.77 | 0.06 | 36.75 | 0.18 |
| ins | best | vv1trunc | L1k4-any-amax | False | 34.77 | 0.06 | 36.75 | 0.18 |
| ins | best | vv1trunc | L1k4-same-nd0.3-new | False | 34.84 | 0.14 | 37.24 | 0.67 |
| ins | best | vv1trunc | L1k4-same-nd0.3-amax | False | 34.84 | 0.14 | 37.24 | 0.67 |
| ins | best | vv1trunc | L1k4-same-nd0.5-new | False | 34.84 | 0.14 | 38.06 | 1.48 |
| ins | best | vv1trunc | L1k4-same-nd0.5-amax | False | 34.84 | 0.14 | 38.05 | 1.48 |
| ins | best | vv1trunc | L2k2-same-new | False | 34.88 | 0.17 | 40.61 | 4.03 |
| ins | best | vv1trunc | L2k2-same-amax | False | 34.88 | 0.17 | 40.60 | 4.03 |
| ins | best | vv1trunc | L2k2-any-new | False | 34.73 | 0.02 | 36.60 | 0.03 |
| ins | best | vv1trunc | L2k2-any-amax | False | 34.73 | 0.02 | 36.60 | 0.03 |
| ins | best | vv1trunc | L2k2-same-nd0.3-new | False | 34.76 | 0.06 | 36.78 | 0.21 |
| ins | best | vv1trunc | L2k2-same-nd0.3-amax | False | 34.76 | 0.06 | 36.78 | 0.21 |
| ins | best | vv1trunc | L2k2-same-nd0.5-new | False | 34.76 | 0.06 | 37.49 | 0.91 |
| ins | best | vv1trunc | L2k2-same-nd0.5-amax | False | 34.76 | 0.06 | 37.48 | 0.91 |
| ins | best | vv1trunc | L2k4-same-new | False | 34.88 | 0.17 | 40.61 | 4.03 |
| ins | best | vv1trunc | L2k4-same-amax | False | 34.88 | 0.17 | 40.60 | 4.03 |
| ins | best | vv1trunc | L2k4-any-new | False | 34.73 | 0.02 | 36.60 | 0.03 |
| ins | best | vv1trunc | L2k4-any-amax | False | 34.73 | 0.02 | 36.60 | 0.03 |
| ins | best | vv1trunc | L2k4-same-nd0.3-new | False | 34.76 | 0.06 | 36.78 | 0.21 |
| ins | best | vv1trunc | L2k4-same-nd0.3-amax | False | 34.76 | 0.06 | 36.78 | 0.21 |
| ins | best | vv1trunc | L2k4-same-nd0.5-new | False | 34.76 | 0.06 | 37.49 | 0.91 |
| ins | best | vv1trunc | L2k4-same-nd0.5-amax | False | 34.76 | 0.06 | 37.48 | 0.91 |
| ins | best | vv1trunc | L0.5k2-same | True | 34.85 | 0.14 | 37.60 | 1.03 |
| ins | best | vv1trunc | L0.5k2-any | True | 34.81 | 0.10 | 36.77 | 0.20 |
| ins | best | vv1trunc | L0.5k2-same-nd0.3 | True | 34.85 | 0.14 | 36.91 | 0.33 |
| ins | best | vv1trunc | L0.5k2-same-nd0.5 | True | 34.85 | 0.14 | 37.11 | 0.54 |
| ins | best | vv1trunc | L0.5k4-same | True | 34.79 | 0.09 | 37.36 | 0.79 |
| ins | best | vv1trunc | L0.5k4-any | True | 34.75 | 0.04 | 36.67 | 0.10 |
| ins | best | vv1trunc | L0.5k4-same-nd0.3 | True | 34.79 | 0.08 | 36.79 | 0.21 |
| ins | best | vv1trunc | L0.5k4-same-nd0.5 | True | 34.79 | 0.08 | 36.98 | 0.41 |
| ins | best | vv1trunc | L1k2-same | True | 34.77 | 0.07 | 37.25 | 0.68 |
| ins | best | vv1trunc | L1k2-any | True | 34.73 | 0.02 | 36.61 | 0.04 |
| ins | best | vv1trunc | L1k2-same-nd0.3 | True | 34.77 | 0.07 | 36.67 | 0.10 |
| ins | best | vv1trunc | L1k2-same-nd0.5 | True | 34.77 | 0.07 | 36.87 | 0.30 |
| ins | best | vv1trunc | L1k4-same | True | 34.77 | 0.07 | 37.24 | 0.67 |
| ins | best | vv1trunc | L1k4-any | True | 34.73 | 0.02 | 36.61 | 0.04 |
| ins | best | vv1trunc | L1k4-same-nd0.3 | True | 34.77 | 0.07 | 36.67 | 0.10 |
| ins | best | vv1trunc | L1k4-same-nd0.5 | True | 34.77 | 0.07 | 36.87 | 0.30 |
| ins | best | vv1trunc | L2k2-same | True | 34.73 | 0.02 | 37.00 | 0.43 |
| ins | best | vv1trunc | L2k2-any | True | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | vv1trunc | L2k2-same-nd0.3 | True | 34.73 | 0.02 | 36.59 | 0.01 |
| ins | best | vv1trunc | L2k2-same-nd0.5 | True | 34.73 | 0.02 | 36.74 | 0.17 |
| ins | best | vv1trunc | L2k4-same | True | 34.73 | 0.02 | 37.00 | 0.43 |
| ins | best | vv1trunc | L2k4-any | True | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | vv1trunc | L2k4-same-nd0.3 | True | 34.73 | 0.02 | 36.59 | 0.01 |
| ins | best | vv1trunc | L2k4-same-nd0.5 | True | 34.73 | 0.02 | 36.74 | 0.17 |
| ins | best | vv1trunc | L0.5k2-same-amax | True | 34.85 | 0.14 | 37.61 | 1.04 |
| ins | best | vv1trunc | L0.5k2-any-amax | True | 34.81 | 0.10 | 36.77 | 0.20 |
| ins | best | vv1trunc | L0.5k2-same-nd0.3-amax | True | 34.85 | 0.14 | 36.91 | 0.33 |
| ins | best | vv1trunc | L0.5k2-same-nd0.5-amax | True | 34.85 | 0.14 | 37.11 | 0.54 |
| ins | best | vv1trunc | L0.5k4-same-amax | True | 34.79 | 0.09 | 37.37 | 0.80 |
| ins | best | vv1trunc | L0.5k4-any-amax | True | 34.75 | 0.04 | 36.67 | 0.10 |
| ins | best | vv1trunc | L0.5k4-same-nd0.3-amax | True | 34.79 | 0.08 | 36.79 | 0.21 |
| ins | best | vv1trunc | L0.5k4-same-nd0.5-amax | True | 34.79 | 0.08 | 36.98 | 0.41 |
| ins | best | vv1trunc | L1k2-same-amax | True | 34.77 | 0.07 | 37.25 | 0.68 |
| ins | best | vv1trunc | L1k2-any-amax | True | 34.73 | 0.02 | 36.61 | 0.04 |
| ins | best | vv1trunc | L1k2-same-nd0.3-amax | True | 34.77 | 0.07 | 36.67 | 0.10 |
| ins | best | vv1trunc | L1k2-same-nd0.5-amax | True | 34.77 | 0.07 | 36.87 | 0.30 |
| ins | best | vv1trunc | L1k4-same-amax | True | 34.77 | 0.07 | 37.24 | 0.67 |
| ins | best | vv1trunc | L1k4-any-amax | True | 34.73 | 0.02 | 36.61 | 0.04 |
| ins | best | vv1trunc | L1k4-same-nd0.3-amax | True | 34.77 | 0.07 | 36.67 | 0.10 |
| ins | best | vv1trunc | L1k4-same-nd0.5-amax | True | 34.77 | 0.07 | 36.87 | 0.30 |
| ins | best | vv1trunc | L2k2-same-amax | True | 34.73 | 0.02 | 37.00 | 0.43 |
| ins | best | vv1trunc | L2k2-any-amax | True | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | vv1trunc | L2k2-same-nd0.3-amax | True | 34.73 | 0.02 | 36.59 | 0.01 |
| ins | best | vv1trunc | L2k2-same-nd0.5-amax | True | 34.73 | 0.02 | 36.74 | 0.17 |
| ins | best | vv1trunc | L2k4-same-amax | True | 34.73 | 0.02 | 37.00 | 0.43 |
| ins | best | vv1trunc | L2k4-any-amax | True | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | vv1trunc | L2k4-same-nd0.3-amax | True | 34.73 | 0.02 | 36.59 | 0.01 |
| ins | best | vv1trunc | L2k4-same-nd0.5-amax | True | 34.73 | 0.02 | 36.74 | 0.17 |
| reasg | best | vv1trunc | none | False | 34.99 | 0.29 | 44.99 | 8.42 |
| reasg | best | vv1trunc | emb0 | False | 34.71 | 0.00 | 36.98 | 0.41 |
| reasg | best | vv1trunc | emb05 | False | 34.71 | 0.00 | 37.13 | 0.56 |
| ins | best | vv2 | L0.5k2-same | False | 48.26 | 13.55 | 44.42 | 7.84 |
| ins | best | vv2 | L0.5k2-any | False | 36.44 | 1.73 | 37.68 | 1.10 |
| ins | best | vv2 | L0.5k2-same-nd0.3 | False | 37.20 | 2.49 | 38.63 | 2.05 |
| ins | best | vv2 | L0.5k2-same-nd0.5 | False | 39.56 | 4.86 | 39.51 | 2.94 |
| ins | best | vv2 | L0.5k4-same | False | 47.11 | 12.40 | 43.18 | 6.61 |
| ins | best | vv2 | L0.5k4-any | False | 35.40 | 0.70 | 37.07 | 0.50 |
| ins | best | vv2 | L0.5k4-same-nd0.3 | False | 36.46 | 1.75 | 37.87 | 1.29 |
| ins | best | vv2 | L0.5k4-same-nd0.5 | False | 38.77 | 4.06 | 38.66 | 2.09 |
| ins | best | vv2 | L1k2-same | False | 46.99 | 12.28 | 42.86 | 6.29 |
| ins | best | vv2 | L1k2-any | False | 35.25 | 0.54 | 36.83 | 0.26 |
| ins | best | vv2 | L1k2-same-nd0.3 | False | 36.36 | 1.65 | 37.66 | 1.09 |
| ins | best | vv2 | L1k2-same-nd0.5 | False | 38.65 | 3.94 | 38.41 | 1.84 |
| ins | best | vv2 | L1k4-same | False | 46.82 | 12.11 | 42.68 | 6.11 |
| ins | best | vv2 | L1k4-any | False | 35.17 | 0.46 | 36.79 | 0.22 |
| ins | best | vv2 | L1k4-same-nd0.3 | False | 36.24 | 1.53 | 37.57 | 0.99 |
| ins | best | vv2 | L1k4-same-nd0.5 | False | 38.53 | 3.82 | 38.32 | 1.75 |
| ins | best | vv2 | L2k2-same | False | 45.11 | 10.41 | 41.01 | 4.44 |
| ins | best | vv2 | L2k2-any | False | 34.69 | -0.02 | 36.60 | 0.03 |
| ins | best | vv2 | L2k2-same-nd0.3 | False | 35.41 | 0.70 | 37.00 | 0.43 |
| ins | best | vv2 | L2k2-same-nd0.5 | False | 37.55 | 2.84 | 37.48 | 0.91 |
| ins | best | vv2 | L2k4-same | False | 45.10 | 10.39 | 41.00 | 4.43 |
| ins | best | vv2 | L2k4-any | False | 34.67 | -0.04 | 36.59 | 0.02 |
| ins | best | vv2 | L2k4-same-nd0.3 | False | 35.40 | 0.69 | 36.99 | 0.41 |
| ins | best | vv2 | L2k4-same-nd0.5 | False | 37.53 | 2.83 | 37.47 | 0.90 |
| ins | best | vv2 | L0.5k2-same-new | False | 48.46 | 13.75 | 44.42 | 7.84 |
| ins | best | vv2 | L0.5k2-same-amax | False | 48.36 | 13.65 | 44.42 | 7.84 |
| ins | best | vv2 | L0.5k2-any-new | False | 36.45 | 1.74 | 37.68 | 1.10 |
| ins | best | vv2 | L0.5k2-any-amax | False | 36.45 | 1.74 | 37.68 | 1.10 |
| ins | best | vv2 | L0.5k2-same-nd0.3-new | False | 37.31 | 2.60 | 38.63 | 2.05 |
| ins | best | vv2 | L0.5k2-same-nd0.3-amax | False | 37.31 | 2.60 | 38.63 | 2.05 |
| ins | best | vv2 | L0.5k2-same-nd0.5-new | False | 39.67 | 4.96 | 39.51 | 2.94 |
| ins | best | vv2 | L0.5k2-same-nd0.5-amax | False | 39.67 | 4.96 | 39.51 | 2.94 |
| ins | best | vv2 | L0.5k4-same-new | False | 47.30 | 12.59 | 43.18 | 6.61 |
| ins | best | vv2 | L0.5k4-same-amax | False | 47.21 | 12.50 | 43.18 | 6.61 |
| ins | best | vv2 | L0.5k4-any-new | False | 35.40 | 0.70 | 37.07 | 0.50 |
| ins | best | vv2 | L0.5k4-any-amax | False | 35.40 | 0.70 | 37.07 | 0.50 |
| ins | best | vv2 | L0.5k4-same-nd0.3-new | False | 36.55 | 1.85 | 37.87 | 1.29 |
| ins | best | vv2 | L0.5k4-same-nd0.3-amax | False | 36.55 | 1.85 | 37.87 | 1.29 |
| ins | best | vv2 | L0.5k4-same-nd0.5-new | False | 38.86 | 4.16 | 38.66 | 2.09 |
| ins | best | vv2 | L0.5k4-same-nd0.5-amax | False | 38.86 | 4.16 | 38.66 | 2.09 |
| ins | best | vv2 | L1k2-same-new | False | 47.16 | 12.45 | 42.86 | 6.29 |
| ins | best | vv2 | L1k2-same-amax | False | 47.09 | 12.38 | 42.86 | 6.29 |
| ins | best | vv2 | L1k2-any-new | False | 35.25 | 0.54 | 36.83 | 0.26 |
| ins | best | vv2 | L1k2-any-amax | False | 35.25 | 0.54 | 36.83 | 0.26 |
| ins | best | vv2 | L1k2-same-nd0.3-new | False | 36.46 | 1.75 | 37.66 | 1.09 |
| ins | best | vv2 | L1k2-same-nd0.3-amax | False | 36.46 | 1.75 | 37.66 | 1.09 |
| ins | best | vv2 | L1k2-same-nd0.5-new | False | 38.75 | 4.04 | 38.41 | 1.84 |
| ins | best | vv2 | L1k2-same-nd0.5-amax | False | 38.75 | 4.04 | 38.41 | 1.84 |
| ins | best | vv2 | L1k4-same-new | False | 46.99 | 12.28 | 42.68 | 6.11 |
| ins | best | vv2 | L1k4-same-amax | False | 46.92 | 12.21 | 42.68 | 6.11 |
| ins | best | vv2 | L1k4-any-new | False | 35.17 | 0.46 | 36.79 | 0.22 |
| ins | best | vv2 | L1k4-any-amax | False | 35.17 | 0.46 | 36.79 | 0.22 |
| ins | best | vv2 | L1k4-same-nd0.3-new | False | 36.34 | 1.63 | 37.57 | 0.99 |
| ins | best | vv2 | L1k4-same-nd0.3-amax | False | 36.34 | 1.63 | 37.57 | 0.99 |
| ins | best | vv2 | L1k4-same-nd0.5-new | False | 38.63 | 3.92 | 38.32 | 1.75 |
| ins | best | vv2 | L1k4-same-nd0.5-amax | False | 38.63 | 3.92 | 38.32 | 1.75 |
| ins | best | vv2 | L2k2-same-new | False | 45.25 | 10.54 | 41.01 | 4.44 |
| ins | best | vv2 | L2k2-same-amax | False | 45.18 | 10.47 | 41.01 | 4.44 |
| ins | best | vv2 | L2k2-any-new | False | 34.69 | -0.02 | 36.60 | 0.03 |
| ins | best | vv2 | L2k2-any-amax | False | 34.69 | -0.02 | 36.60 | 0.03 |
| ins | best | vv2 | L2k2-same-nd0.3-new | False | 35.47 | 0.76 | 37.00 | 0.43 |
| ins | best | vv2 | L2k2-same-nd0.3-amax | False | 35.47 | 0.76 | 37.00 | 0.43 |
| ins | best | vv2 | L2k2-same-nd0.5-new | False | 37.61 | 2.90 | 37.48 | 0.91 |
| ins | best | vv2 | L2k2-same-nd0.5-amax | False | 37.61 | 2.90 | 37.48 | 0.91 |
| ins | best | vv2 | L2k4-same-new | False | 45.23 | 10.53 | 41.00 | 4.43 |
| ins | best | vv2 | L2k4-same-amax | False | 45.16 | 10.45 | 41.00 | 4.43 |
| ins | best | vv2 | L2k4-any-new | False | 34.67 | -0.04 | 36.59 | 0.02 |
| ins | best | vv2 | L2k4-any-amax | False | 34.67 | -0.04 | 36.59 | 0.02 |
| ins | best | vv2 | L2k4-same-nd0.3-new | False | 35.46 | 0.75 | 36.99 | 0.41 |
| ins | best | vv2 | L2k4-same-nd0.3-amax | False | 35.46 | 0.75 | 36.99 | 0.41 |
| ins | best | vv2 | L2k4-same-nd0.5-new | False | 37.60 | 2.89 | 37.47 | 0.90 |
| ins | best | vv2 | L2k4-same-nd0.5-amax | False | 37.60 | 2.89 | 37.47 | 0.90 |
| ins | best | vv2 | L0.5k2-same | True | 35.66 | 0.95 | 37.33 | 0.75 |
| ins | best | vv2 | L0.5k2-any | True | 34.92 | 0.21 | 36.76 | 0.19 |
| ins | best | vv2 | L0.5k2-same-nd0.3 | True | 35.10 | 0.39 | 36.93 | 0.36 |
| ins | best | vv2 | L0.5k2-same-nd0.5 | True | 35.23 | 0.52 | 36.96 | 0.39 |
| ins | best | vv2 | L0.5k4-same | True | 35.46 | 0.75 | 37.07 | 0.50 |
| ins | best | vv2 | L0.5k4-any | True | 34.76 | 0.05 | 36.66 | 0.09 |
| ins | best | vv2 | L0.5k4-same-nd0.3 | True | 34.95 | 0.24 | 36.79 | 0.21 |
| ins | best | vv2 | L0.5k4-same-nd0.5 | True | 35.09 | 0.38 | 36.80 | 0.23 |
| ins | best | vv2 | L1k2-same | True | 35.45 | 0.74 | 36.93 | 0.36 |
| ins | best | vv2 | L1k2-any | True | 34.71 | 0.00 | 36.59 | 0.02 |
| ins | best | vv2 | L1k2-same-nd0.3 | True | 34.91 | 0.21 | 36.68 | 0.11 |
| ins | best | vv2 | L1k2-same-nd0.5 | True | 35.06 | 0.35 | 36.68 | 0.11 |
| ins | best | vv2 | L1k4-same | True | 35.43 | 0.72 | 36.90 | 0.33 |
| ins | best | vv2 | L1k4-any | True | 34.71 | -0.00 | 36.59 | 0.01 |
| ins | best | vv2 | L1k4-same-nd0.3 | True | 34.90 | 0.19 | 36.67 | 0.10 |
| ins | best | vv2 | L1k4-same-nd0.5 | True | 35.05 | 0.34 | 36.67 | 0.10 |
| ins | best | vv2 | L2k2-same | True | 35.12 | 0.41 | 36.81 | 0.24 |
| ins | best | vv2 | L2k2-any | True | 34.69 | -0.02 | 36.57 | 0.00 |
| ins | best | vv2 | L2k2-same-nd0.3 | True | 34.72 | 0.01 | 36.60 | 0.02 |
| ins | best | vv2 | L2k2-same-nd0.5 | True | 34.87 | 0.16 | 36.60 | 0.02 |
| ins | best | vv2 | L2k4-same | True | 35.12 | 0.41 | 36.81 | 0.24 |
| ins | best | vv2 | L2k4-any | True | 34.69 | -0.02 | 36.57 | 0.00 |
| ins | best | vv2 | L2k4-same-nd0.3 | True | 34.72 | 0.01 | 36.60 | 0.02 |
| ins | best | vv2 | L2k4-same-nd0.5 | True | 34.87 | 0.16 | 36.60 | 0.02 |
| ins | best | vv2 | L0.5k2-same-amax | True | 35.66 | 0.95 | 37.33 | 0.75 |
| ins | best | vv2 | L0.5k2-any-amax | True | 34.92 | 0.21 | 36.76 | 0.19 |
| ins | best | vv2 | L0.5k2-same-nd0.3-amax | True | 35.10 | 0.39 | 36.93 | 0.36 |
| ins | best | vv2 | L0.5k2-same-nd0.5-amax | True | 35.23 | 0.52 | 36.96 | 0.39 |
| ins | best | vv2 | L0.5k4-same-amax | True | 35.46 | 0.75 | 37.07 | 0.50 |
| ins | best | vv2 | L0.5k4-any-amax | True | 34.76 | 0.05 | 36.66 | 0.09 |
| ins | best | vv2 | L0.5k4-same-nd0.3-amax | True | 34.95 | 0.24 | 36.79 | 0.21 |
| ins | best | vv2 | L0.5k4-same-nd0.5-amax | True | 35.09 | 0.38 | 36.80 | 0.23 |
| ins | best | vv2 | L1k2-same-amax | True | 35.45 | 0.74 | 36.93 | 0.36 |
| ins | best | vv2 | L1k2-any-amax | True | 34.71 | 0.00 | 36.59 | 0.02 |
| ins | best | vv2 | L1k2-same-nd0.3-amax | True | 34.91 | 0.21 | 36.68 | 0.11 |
| ins | best | vv2 | L1k2-same-nd0.5-amax | True | 35.06 | 0.35 | 36.68 | 0.11 |
| ins | best | vv2 | L1k4-same-amax | True | 35.43 | 0.72 | 36.90 | 0.33 |
| ins | best | vv2 | L1k4-any-amax | True | 34.71 | -0.00 | 36.59 | 0.01 |
| ins | best | vv2 | L1k4-same-nd0.3-amax | True | 34.90 | 0.19 | 36.67 | 0.10 |
| ins | best | vv2 | L1k4-same-nd0.5-amax | True | 35.05 | 0.34 | 36.67 | 0.10 |
| ins | best | vv2 | L2k2-same-amax | True | 35.12 | 0.41 | 36.81 | 0.24 |
| ins | best | vv2 | L2k2-any-amax | True | 34.69 | -0.02 | 36.57 | 0.00 |
| ins | best | vv2 | L2k2-same-nd0.3-amax | True | 34.72 | 0.01 | 36.60 | 0.02 |
| ins | best | vv2 | L2k2-same-nd0.5-amax | True | 34.87 | 0.16 | 36.60 | 0.02 |
| ins | best | vv2 | L2k4-same-amax | True | 35.12 | 0.41 | 36.81 | 0.24 |
| ins | best | vv2 | L2k4-any-amax | True | 34.69 | -0.02 | 36.57 | 0.00 |
| ins | best | vv2 | L2k4-same-nd0.3-amax | True | 34.72 | 0.01 | 36.60 | 0.02 |
| ins | best | vv2 | L2k4-same-nd0.5-amax | True | 34.87 | 0.16 | 36.60 | 0.02 |
| reasg | best | vv2 | none | False | 49.02 | 14.31 | 42.69 | 6.12 |
| reasg | best | vv2 | emb0 | False | 35.00 | 0.30 | 37.45 | 0.88 |
| reasg | best | vv2 | emb05 | False | 35.06 | 0.35 | 37.74 | 1.16 |
| ins | best | ss2s1 | L0.5k2-same | False | 41.55 | 6.84 | 39.74 | 3.17 |
| ins | best | ss2s1 | L0.5k2-any | False | 34.73 | 0.03 | 36.59 | 0.01 |
| ins | best | ss2s1 | L0.5k2-same-nd0.3 | False | 35.16 | 0.45 | 36.81 | 0.23 |
| ins | best | ss2s1 | L0.5k2-same-nd0.5 | False | 35.32 | 0.61 | 36.93 | 0.36 |
| ins | best | ss2s1 | L0.5k4-same | False | 40.41 | 5.70 | 39.24 | 2.66 |
| ins | best | ss2s1 | L0.5k4-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L0.5k4-same-nd0.3 | False | 34.83 | 0.12 | 36.69 | 0.12 |
| ins | best | ss2s1 | L0.5k4-same-nd0.5 | False | 34.91 | 0.20 | 36.75 | 0.18 |
| ins | best | ss2s1 | L1k2-same | False | 39.84 | 5.13 | 38.83 | 2.25 |
| ins | best | ss2s1 | L1k2-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k2-same-nd0.3 | False | 34.73 | 0.02 | 36.67 | 0.10 |
| ins | best | ss2s1 | L1k2-same-nd0.5 | False | 34.81 | 0.10 | 36.75 | 0.17 |
| ins | best | ss2s1 | L1k4-same | False | 39.73 | 5.02 | 38.81 | 2.23 |
| ins | best | ss2s1 | L1k4-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k4-same-nd0.3 | False | 34.73 | 0.02 | 36.67 | 0.10 |
| ins | best | ss2s1 | L1k4-same-nd0.5 | False | 34.81 | 0.10 | 36.73 | 0.16 |
| ins | best | ss2s1 | L2k2-same | False | 37.16 | 2.45 | 37.17 | 0.60 |
| ins | best | ss2s1 | L2k2-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k2-same-nd0.3 | False | 34.64 | -0.07 | 36.60 | 0.02 |
| ins | best | ss2s1 | L2k2-same-nd0.5 | False | 34.66 | -0.04 | 36.64 | 0.07 |
| ins | best | ss2s1 | L2k4-same | False | 37.16 | 2.45 | 37.17 | 0.60 |
| ins | best | ss2s1 | L2k4-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k4-same-nd0.3 | False | 34.64 | -0.07 | 36.60 | 0.02 |
| ins | best | ss2s1 | L2k4-same-nd0.5 | False | 34.66 | -0.04 | 36.64 | 0.07 |
| ins | best | ss2s1 | L0.5k2-same-new | False | 41.74 | 7.03 | 40.01 | 3.43 |
| ins | best | ss2s1 | L0.5k2-same-amax | False | 40.48 | 5.78 | 39.70 | 3.13 |
| ins | best | ss2s1 | L0.5k2-any-new | False | 34.73 | 0.03 | 36.59 | 0.01 |
| ins | best | ss2s1 | L0.5k2-any-amax | False | 34.72 | 0.01 | 36.59 | 0.01 |
| ins | best | ss2s1 | L0.5k2-same-nd0.3-new | False | 35.15 | 0.45 | 36.82 | 0.25 |
| ins | best | ss2s1 | L0.5k2-same-nd0.3-amax | False | 35.29 | 0.58 | 36.81 | 0.24 |
| ins | best | ss2s1 | L0.5k2-same-nd0.5-new | False | 35.31 | 0.60 | 36.99 | 0.42 |
| ins | best | ss2s1 | L0.5k2-same-nd0.5-amax | False | 35.43 | 0.73 | 36.94 | 0.37 |
| ins | best | ss2s1 | L0.5k4-same-new | False | 40.54 | 5.83 | 39.49 | 2.92 |
| ins | best | ss2s1 | L0.5k4-same-amax | False | 39.20 | 4.49 | 39.17 | 2.60 |
| ins | best | ss2s1 | L0.5k4-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L0.5k4-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L0.5k4-same-nd0.3-new | False | 34.83 | 0.12 | 36.71 | 0.13 |
| ins | best | ss2s1 | L0.5k4-same-nd0.3-amax | False | 34.97 | 0.26 | 36.68 | 0.11 |
| ins | best | ss2s1 | L0.5k4-same-nd0.5-new | False | 34.90 | 0.20 | 36.81 | 0.24 |
| ins | best | ss2s1 | L0.5k4-same-nd0.5-amax | False | 35.04 | 0.33 | 36.76 | 0.18 |
| ins | best | ss2s1 | L1k2-same-new | False | 39.92 | 5.21 | 38.99 | 2.41 |
| ins | best | ss2s1 | L1k2-same-amax | False | 38.72 | 4.01 | 38.77 | 2.20 |
| ins | best | ss2s1 | L1k2-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k2-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k2-same-nd0.3-new | False | 34.73 | 0.02 | 36.67 | 0.10 |
| ins | best | ss2s1 | L1k2-same-nd0.3-amax | False | 34.84 | 0.13 | 36.68 | 0.11 |
| ins | best | ss2s1 | L1k2-same-nd0.5-new | False | 34.80 | 0.10 | 36.77 | 0.20 |
| ins | best | ss2s1 | L1k2-same-nd0.5-amax | False | 34.91 | 0.20 | 36.75 | 0.18 |
| ins | best | ss2s1 | L1k4-same-new | False | 39.81 | 5.10 | 38.96 | 2.39 |
| ins | best | ss2s1 | L1k4-same-amax | False | 38.65 | 3.94 | 38.75 | 2.17 |
| ins | best | ss2s1 | L1k4-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k4-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k4-same-nd0.3-new | False | 34.73 | 0.02 | 36.67 | 0.10 |
| ins | best | ss2s1 | L1k4-same-nd0.3-amax | False | 34.84 | 0.13 | 36.68 | 0.11 |
| ins | best | ss2s1 | L1k4-same-nd0.5-new | False | 34.80 | 0.10 | 36.76 | 0.18 |
| ins | best | ss2s1 | L1k4-same-nd0.5-amax | False | 34.91 | 0.20 | 36.75 | 0.18 |
| ins | best | ss2s1 | L2k2-same-new | False | 37.15 | 2.44 | 37.24 | 0.67 |
| ins | best | ss2s1 | L2k2-same-amax | False | 36.04 | 1.34 | 37.21 | 0.63 |
| ins | best | ss2s1 | L2k2-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k2-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k2-same-nd0.3-new | False | 34.63 | -0.07 | 36.60 | 0.02 |
| ins | best | ss2s1 | L2k2-same-nd0.3-amax | False | 34.64 | -0.07 | 36.60 | 0.02 |
| ins | best | ss2s1 | L2k2-same-nd0.5-new | False | 34.66 | -0.05 | 36.64 | 0.07 |
| ins | best | ss2s1 | L2k2-same-nd0.5-amax | False | 34.66 | -0.04 | 36.63 | 0.06 |
| ins | best | ss2s1 | L2k4-same-new | False | 37.15 | 2.44 | 37.24 | 0.67 |
| ins | best | ss2s1 | L2k4-same-amax | False | 36.04 | 1.34 | 37.21 | 0.63 |
| ins | best | ss2s1 | L2k4-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k4-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k4-same-nd0.3-new | False | 34.63 | -0.07 | 36.60 | 0.02 |
| ins | best | ss2s1 | L2k4-same-nd0.3-amax | False | 34.64 | -0.07 | 36.60 | 0.02 |
| ins | best | ss2s1 | L2k4-same-nd0.5-new | False | 34.66 | -0.05 | 36.64 | 0.07 |
| ins | best | ss2s1 | L2k4-same-nd0.5-amax | False | 34.66 | -0.04 | 36.63 | 0.06 |
| ins | best | ss2s1 | L0.5k2-same | True | 34.82 | 0.11 | 36.57 | 0.00 |
| ins | best | ss2s1 | L0.5k2-any | True | 34.71 | 0.01 | 36.57 | 0.00 |
| ins | best | ss2s1 | L0.5k2-same-nd0.3 | True | 34.73 | 0.03 | 36.60 | 0.02 |
| ins | best | ss2s1 | L0.5k2-same-nd0.5 | True | 34.73 | 0.03 | 36.59 | 0.01 |
| ins | best | ss2s1 | L0.5k4-same | True | 34.68 | -0.02 | 36.52 | -0.05 |
| ins | best | ss2s1 | L0.5k4-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L0.5k4-same-nd0.3 | True | 34.65 | -0.05 | 36.55 | -0.02 |
| ins | best | ss2s1 | L0.5k4-same-nd0.5 | True | 34.65 | -0.06 | 36.55 | -0.03 |
| ins | best | ss2s1 | L1k2-same | True | 34.66 | -0.05 | 36.54 | -0.03 |
| ins | best | ss2s1 | L1k2-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k2-same-nd0.3 | True | 34.64 | -0.07 | 36.57 | -0.00 |
| ins | best | ss2s1 | L1k2-same-nd0.5 | True | 34.64 | -0.07 | 36.56 | -0.01 |
| ins | best | ss2s1 | L1k4-same | True | 34.67 | -0.04 | 36.54 | -0.03 |
| ins | best | ss2s1 | L1k4-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k4-same-nd0.3 | True | 34.64 | -0.07 | 36.57 | -0.00 |
| ins | best | ss2s1 | L1k4-same-nd0.5 | True | 34.64 | -0.07 | 36.56 | -0.01 |
| ins | best | ss2s1 | L2k2-same | True | 34.56 | -0.15 | 36.51 | -0.07 |
| ins | best | ss2s1 | L2k2-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k2-same-nd0.3 | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k2-same-nd0.5 | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k4-same | True | 34.56 | -0.15 | 36.51 | -0.07 |
| ins | best | ss2s1 | L2k4-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k4-same-nd0.3 | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k4-same-nd0.5 | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2s1 | L0.5k2-same-amax | True | 34.82 | 0.11 | 36.60 | 0.02 |
| ins | best | ss2s1 | L0.5k2-any-amax | True | 34.70 | -0.01 | 36.57 | 0.00 |
| ins | best | ss2s1 | L0.5k2-same-nd0.3-amax | True | 34.73 | 0.03 | 36.58 | 0.01 |
| ins | best | ss2s1 | L0.5k2-same-nd0.5-amax | True | 34.73 | 0.02 | 36.59 | 0.02 |
| ins | best | ss2s1 | L0.5k4-same-amax | True | 34.67 | -0.04 | 36.54 | -0.03 |
| ins | best | ss2s1 | L0.5k4-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L0.5k4-same-nd0.3-amax | True | 34.66 | -0.04 | 36.55 | -0.02 |
| ins | best | ss2s1 | L0.5k4-same-nd0.5-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k2-same-amax | True | 34.62 | -0.09 | 36.51 | -0.06 |
| ins | best | ss2s1 | L1k2-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k2-same-nd0.3-amax | True | 34.64 | -0.07 | 36.57 | -0.00 |
| ins | best | ss2s1 | L1k2-same-nd0.5-amax | True | 34.64 | -0.07 | 36.59 | 0.01 |
| ins | best | ss2s1 | L1k4-same-amax | True | 34.62 | -0.09 | 36.51 | -0.06 |
| ins | best | ss2s1 | L1k4-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L1k4-same-nd0.3-amax | True | 34.64 | -0.07 | 36.57 | -0.00 |
| ins | best | ss2s1 | L1k4-same-nd0.5-amax | True | 34.64 | -0.07 | 36.59 | 0.01 |
| ins | best | ss2s1 | L2k2-same-amax | True | 34.59 | -0.12 | 36.49 | -0.08 |
| ins | best | ss2s1 | L2k2-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k2-same-nd0.3-amax | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k2-same-nd0.5-amax | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k4-same-amax | True | 34.59 | -0.12 | 36.49 | -0.08 |
| ins | best | ss2s1 | L2k4-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k4-same-nd0.3-amax | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2s1 | L2k4-same-nd0.5-amax | True | 34.64 | -0.07 | 36.57 | 0.00 |
| reasg | best | ss2s1 | none | False | 42.47 | 7.76 | 38.29 | 1.72 |
| reasg | best | ss2s1 | emb0 | False | 34.83 | 0.12 | 37.04 | 0.47 |
| reasg | best | ss2s1 | emb05 | False | 34.95 | 0.24 | 36.93 | 0.36 |
| ins | best | ss2s2 | L0.5k2-same | False | 40.65 | 5.94 | 40.61 | 4.04 |
| ins | best | ss2s2 | L0.5k2-any | False | 34.91 | 0.21 | 36.61 | 0.04 |
| ins | best | ss2s2 | L0.5k2-same-nd0.3 | False | 35.37 | 0.66 | 36.89 | 0.32 |
| ins | best | ss2s2 | L0.5k2-same-nd0.5 | False | 35.67 | 0.97 | 37.02 | 0.45 |
| ins | best | ss2s2 | L0.5k4-same | False | 39.41 | 4.70 | 39.90 | 3.32 |
| ins | best | ss2s2 | L0.5k4-any | False | 34.79 | 0.08 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k4-same-nd0.3 | False | 35.04 | 0.33 | 36.74 | 0.17 |
| ins | best | ss2s2 | L0.5k4-same-nd0.5 | False | 35.23 | 0.52 | 36.87 | 0.30 |
| ins | best | ss2s2 | L1k2-same | False | 38.74 | 4.03 | 39.71 | 3.13 |
| ins | best | ss2s2 | L1k2-any | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k2-same-nd0.3 | False | 34.90 | 0.19 | 36.73 | 0.16 |
| ins | best | ss2s2 | L1k2-same-nd0.5 | False | 35.07 | 0.36 | 36.85 | 0.27 |
| ins | best | ss2s2 | L1k4-same | False | 38.68 | 3.97 | 39.56 | 2.99 |
| ins | best | ss2s2 | L1k4-any | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k4-same-nd0.3 | False | 34.88 | 0.17 | 36.70 | 0.13 |
| ins | best | ss2s2 | L1k4-same-nd0.5 | False | 35.04 | 0.34 | 36.81 | 0.24 |
| ins | best | ss2s2 | L2k2-same | False | 36.25 | 1.54 | 37.83 | 1.26 |
| ins | best | ss2s2 | L2k2-any | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.3 | False | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.5 | False | 34.82 | 0.11 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same | False | 36.25 | 1.54 | 37.82 | 1.25 |
| ins | best | ss2s2 | L2k4-any | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.3 | False | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.5 | False | 34.82 | 0.11 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k2-same-new | False | 40.65 | 5.94 | 40.93 | 4.35 |
| ins | best | ss2s2 | L0.5k2-same-amax | False | 40.64 | 5.93 | 41.11 | 4.54 |
| ins | best | ss2s2 | L0.5k2-any-new | False | 34.91 | 0.21 | 36.61 | 0.04 |
| ins | best | ss2s2 | L0.5k2-any-amax | False | 34.91 | 0.21 | 36.60 | 0.03 |
| ins | best | ss2s2 | L0.5k2-same-nd0.3-new | False | 35.37 | 0.66 | 36.89 | 0.32 |
| ins | best | ss2s2 | L0.5k2-same-nd0.3-amax | False | 35.48 | 0.78 | 36.91 | 0.34 |
| ins | best | ss2s2 | L0.5k2-same-nd0.5-new | False | 35.67 | 0.97 | 37.02 | 0.45 |
| ins | best | ss2s2 | L0.5k2-same-nd0.5-amax | False | 35.85 | 1.14 | 37.11 | 0.54 |
| ins | best | ss2s2 | L0.5k4-same-new | False | 39.41 | 4.70 | 40.21 | 3.64 |
| ins | best | ss2s2 | L0.5k4-same-amax | False | 39.31 | 4.61 | 40.33 | 3.76 |
| ins | best | ss2s2 | L0.5k4-any-new | False | 34.79 | 0.08 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k4-any-amax | False | 34.79 | 0.08 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k4-same-nd0.3-new | False | 35.04 | 0.33 | 36.74 | 0.17 |
| ins | best | ss2s2 | L0.5k4-same-nd0.3-amax | False | 35.10 | 0.40 | 36.80 | 0.23 |
| ins | best | ss2s2 | L0.5k4-same-nd0.5-new | False | 35.23 | 0.52 | 36.87 | 0.30 |
| ins | best | ss2s2 | L0.5k4-same-nd0.5-amax | False | 35.36 | 0.65 | 37.00 | 0.43 |
| ins | best | ss2s2 | L1k2-same-new | False | 38.74 | 4.03 | 39.98 | 3.41 |
| ins | best | ss2s2 | L1k2-same-amax | False | 38.61 | 3.90 | 39.90 | 3.33 |
| ins | best | ss2s2 | L1k2-any-new | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k2-any-amax | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k2-same-nd0.3-new | False | 34.90 | 0.19 | 36.73 | 0.16 |
| ins | best | ss2s2 | L1k2-same-nd0.3-amax | False | 34.99 | 0.28 | 36.76 | 0.19 |
| ins | best | ss2s2 | L1k2-same-nd0.5-new | False | 35.07 | 0.36 | 36.85 | 0.27 |
| ins | best | ss2s2 | L1k2-same-nd0.5-amax | False | 35.20 | 0.49 | 36.95 | 0.37 |
| ins | best | ss2s2 | L1k4-same-new | False | 38.68 | 3.97 | 39.84 | 3.27 |
| ins | best | ss2s2 | L1k4-same-amax | False | 38.52 | 3.81 | 39.79 | 3.22 |
| ins | best | ss2s2 | L1k4-any-new | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k4-any-amax | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k4-same-nd0.3-new | False | 34.88 | 0.17 | 36.70 | 0.13 |
| ins | best | ss2s2 | L1k4-same-nd0.3-amax | False | 34.96 | 0.26 | 36.74 | 0.17 |
| ins | best | ss2s2 | L1k4-same-nd0.5-new | False | 35.04 | 0.34 | 36.81 | 0.24 |
| ins | best | ss2s2 | L1k4-same-nd0.5-amax | False | 35.18 | 0.47 | 36.93 | 0.35 |
| ins | best | ss2s2 | L2k2-same-new | False | 36.25 | 1.54 | 38.11 | 1.54 |
| ins | best | ss2s2 | L2k2-same-amax | False | 36.19 | 1.49 | 37.72 | 1.15 |
| ins | best | ss2s2 | L2k2-any-new | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-any-amax | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.3-new | False | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.3-amax | False | 34.78 | 0.07 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.5-new | False | 34.82 | 0.11 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.5-amax | False | 34.93 | 0.22 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-new | False | 36.25 | 1.54 | 38.10 | 1.53 |
| ins | best | ss2s2 | L2k4-same-amax | False | 36.19 | 1.49 | 37.71 | 1.14 |
| ins | best | ss2s2 | L2k4-any-new | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-any-amax | False | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.3-new | False | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.3-amax | False | 34.78 | 0.07 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.5-new | False | 34.82 | 0.11 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.5-amax | False | 34.93 | 0.22 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k2-same | True | 34.94 | 0.23 | 36.53 | -0.04 |
| ins | best | ss2s2 | L0.5k2-any | True | 34.76 | 0.06 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k2-same-nd0.3 | True | 34.85 | 0.14 | 36.62 | 0.05 |
| ins | best | ss2s2 | L0.5k2-same-nd0.5 | True | 34.86 | 0.15 | 36.64 | 0.07 |
| ins | best | ss2s2 | L0.5k4-same | True | 34.83 | 0.12 | 36.43 | -0.14 |
| ins | best | ss2s2 | L0.5k4-any | True | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k4-same-nd0.3 | True | 34.78 | 0.07 | 36.58 | 0.01 |
| ins | best | ss2s2 | L0.5k4-same-nd0.5 | True | 34.78 | 0.07 | 36.59 | 0.02 |
| ins | best | ss2s2 | L1k2-same | True | 34.80 | 0.09 | 36.48 | -0.09 |
| ins | best | ss2s2 | L1k2-any | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k2-same-nd0.3 | True | 34.78 | 0.07 | 36.60 | 0.03 |
| ins | best | ss2s2 | L1k2-same-nd0.5 | True | 34.78 | 0.07 | 36.61 | 0.04 |
| ins | best | ss2s2 | L1k4-same | True | 34.77 | 0.06 | 36.46 | -0.12 |
| ins | best | ss2s2 | L1k4-any | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k4-same-nd0.3 | True | 34.77 | 0.06 | 36.58 | 0.01 |
| ins | best | ss2s2 | L1k4-same-nd0.5 | True | 34.77 | 0.06 | 36.60 | 0.02 |
| ins | best | ss2s2 | L2k2-same | True | 34.72 | 0.01 | 36.57 | -0.01 |
| ins | best | ss2s2 | L2k2-any | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.3 | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.5 | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same | True | 34.72 | 0.01 | 36.57 | -0.01 |
| ins | best | ss2s2 | L2k4-any | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.3 | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.5 | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k2-same-amax | True | 35.13 | 0.42 | 36.63 | 0.06 |
| ins | best | ss2s2 | L0.5k2-any-amax | True | 34.76 | 0.06 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k2-same-nd0.3-amax | True | 34.85 | 0.14 | 36.61 | 0.04 |
| ins | best | ss2s2 | L0.5k2-same-nd0.5-amax | True | 34.91 | 0.20 | 36.65 | 0.07 |
| ins | best | ss2s2 | L0.5k4-same-amax | True | 35.02 | 0.31 | 36.58 | 0.00 |
| ins | best | ss2s2 | L0.5k4-any-amax | True | 34.73 | 0.02 | 36.57 | 0.00 |
| ins | best | ss2s2 | L0.5k4-same-nd0.3-amax | True | 34.80 | 0.09 | 36.60 | 0.03 |
| ins | best | ss2s2 | L0.5k4-same-nd0.5-amax | True | 34.84 | 0.13 | 36.63 | 0.06 |
| ins | best | ss2s2 | L1k2-same-amax | True | 34.93 | 0.22 | 36.56 | -0.01 |
| ins | best | ss2s2 | L1k2-any-amax | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k2-same-nd0.3-amax | True | 34.79 | 0.08 | 36.61 | 0.04 |
| ins | best | ss2s2 | L1k2-same-nd0.5-amax | True | 34.82 | 0.12 | 36.62 | 0.05 |
| ins | best | ss2s2 | L1k4-same-amax | True | 34.93 | 0.22 | 36.56 | -0.01 |
| ins | best | ss2s2 | L1k4-any-amax | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L1k4-same-nd0.3-amax | True | 34.79 | 0.08 | 36.60 | 0.03 |
| ins | best | ss2s2 | L1k4-same-nd0.5-amax | True | 34.82 | 0.12 | 36.62 | 0.05 |
| ins | best | ss2s2 | L2k2-same-amax | True | 34.75 | 0.05 | 36.57 | -0.01 |
| ins | best | ss2s2 | L2k2-any-amax | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.3-amax | True | 34.72 | 0.01 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k2-same-nd0.5-amax | True | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-amax | True | 34.75 | 0.05 | 36.57 | -0.01 |
| ins | best | ss2s2 | L2k4-any-amax | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.3-amax | True | 34.72 | 0.01 | 36.57 | 0.00 |
| ins | best | ss2s2 | L2k4-same-nd0.5-amax | True | 34.76 | 0.05 | 36.57 | 0.00 |
| reasg | best | ss2s2 | none | False | 39.91 | 5.20 | 40.22 | 3.65 |
| reasg | best | ss2s2 | emb0 | False | 34.88 | 0.17 | 37.07 | 0.50 |
| reasg | best | ss2s2 | emb05 | False | 34.73 | 0.02 | 37.20 | 0.62 |
| ins | best | ss2u | L0.5k2-same | False | 47.09 | 12.38 | 44.36 | 7.79 |
| ins | best | ss2u | L0.5k2-any | False | 34.88 | 0.17 | 36.61 | 0.04 |
| ins | best | ss2u | L0.5k2-same-nd0.3 | False | 35.42 | 0.71 | 36.97 | 0.40 |
| ins | best | ss2u | L0.5k2-same-nd0.5 | False | 35.78 | 1.07 | 37.10 | 0.52 |
| ins | best | ss2u | L0.5k4-same | False | 45.02 | 10.31 | 43.28 | 6.70 |
| ins | best | ss2u | L0.5k4-any | False | 34.77 | 0.07 | 36.57 | 0.00 |
| ins | best | ss2u | L0.5k4-same-nd0.3 | False | 35.06 | 0.35 | 36.81 | 0.24 |
| ins | best | ss2u | L0.5k4-same-nd0.5 | False | 35.26 | 0.56 | 36.90 | 0.32 |
| ins | best | ss2u | L1k2-same | False | 44.38 | 9.67 | 42.68 | 6.11 |
| ins | best | ss2u | L1k2-any | False | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L1k2-same-nd0.3 | False | 34.94 | 0.24 | 36.80 | 0.23 |
| ins | best | ss2u | L1k2-same-nd0.5 | False | 35.15 | 0.45 | 36.88 | 0.31 |
| ins | best | ss2u | L1k4-same | False | 44.20 | 9.49 | 42.60 | 6.03 |
| ins | best | ss2u | L1k4-any | False | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L1k4-same-nd0.3 | False | 34.93 | 0.23 | 36.78 | 0.21 |
| ins | best | ss2u | L1k4-same-nd0.5 | False | 35.15 | 0.44 | 36.87 | 0.29 |
| ins | best | ss2u | L2k2-same | False | 40.71 | 6.00 | 39.39 | 2.82 |
| ins | best | ss2u | L2k2-any | False | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L2k2-same-nd0.3 | False | 34.71 | 0.00 | 36.60 | 0.02 |
| ins | best | ss2u | L2k2-same-nd0.5 | False | 34.82 | 0.12 | 36.61 | 0.04 |
| ins | best | ss2u | L2k4-same | False | 40.71 | 6.00 | 39.37 | 2.80 |
| ins | best | ss2u | L2k4-any | False | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L2k4-same-nd0.3 | False | 34.71 | 0.00 | 36.60 | 0.02 |
| ins | best | ss2u | L2k4-same-nd0.5 | False | 34.82 | 0.12 | 36.61 | 0.04 |
| ins | best | ss2u | L0.5k2-same-new | False | 77.53 | 42.82 | 73.57 | 37.00 |
| ins | best | ss2u | L0.5k2-same-amax | False | 47.35 | 12.64 | 45.24 | 8.67 |
| ins | best | ss2u | L0.5k2-any-new | False | 35.07 | 0.37 | 36.62 | 0.05 |
| ins | best | ss2u | L0.5k2-any-amax | False | 34.93 | 0.22 | 36.61 | 0.04 |
| ins | best | ss2u | L0.5k2-same-nd0.3-new | False | 36.35 | 1.64 | 37.86 | 1.29 |
| ins | best | ss2u | L0.5k2-same-nd0.3-amax | False | 36.13 | 1.42 | 37.15 | 0.58 |
| ins | best | ss2u | L0.5k2-same-nd0.5-new | False | 37.72 | 3.01 | 38.95 | 2.38 |
| ins | best | ss2u | L0.5k2-same-nd0.5-amax | False | 36.67 | 1.96 | 37.50 | 0.93 |
| ins | best | ss2u | L0.5k4-same-new | False | 73.61 | 38.90 | 70.32 | 33.75 |
| ins | best | ss2u | L0.5k4-same-amax | False | 44.48 | 9.78 | 43.66 | 7.09 |
| ins | best | ss2u | L0.5k4-any-new | False | 34.86 | 0.16 | 36.57 | 0.00 |
| ins | best | ss2u | L0.5k4-any-amax | False | 34.74 | 0.03 | 36.57 | 0.00 |
| ins | best | ss2u | L0.5k4-same-nd0.3-new | False | 35.69 | 0.98 | 37.37 | 0.80 |
| ins | best | ss2u | L0.5k4-same-nd0.3-amax | False | 35.41 | 0.70 | 36.91 | 0.34 |
| ins | best | ss2u | L0.5k4-same-nd0.5-new | False | 36.73 | 2.02 | 38.28 | 1.71 |
| ins | best | ss2u | L0.5k4-same-nd0.5-amax | False | 35.74 | 1.03 | 37.19 | 0.61 |
| ins | best | ss2u | L1k2-same-new | False | 71.67 | 36.96 | 68.51 | 31.94 |
| ins | best | ss2u | L1k2-same-amax | False | 43.14 | 8.43 | 42.80 | 6.23 |
| ins | best | ss2u | L1k2-any-new | False | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L1k2-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L1k2-same-nd0.3-new | False | 35.42 | 0.71 | 37.26 | 0.69 |
| ins | best | ss2u | L1k2-same-nd0.3-amax | False | 35.14 | 0.44 | 36.87 | 0.30 |
| ins | best | ss2u | L1k2-same-nd0.5-new | False | 36.34 | 1.63 | 38.13 | 1.56 |
| ins | best | ss2u | L1k2-same-nd0.5-amax | False | 35.43 | 0.72 | 37.13 | 0.56 |
| ins | best | ss2u | L1k4-same-new | False | 71.33 | 36.62 | 68.16 | 31.58 |
| ins | best | ss2u | L1k4-same-amax | False | 42.99 | 8.28 | 42.63 | 6.05 |
| ins | best | ss2u | L1k4-any-new | False | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L1k4-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L1k4-same-nd0.3-new | False | 35.39 | 0.68 | 37.23 | 0.66 |
| ins | best | ss2u | L1k4-same-nd0.3-amax | False | 35.12 | 0.41 | 36.85 | 0.28 |
| ins | best | ss2u | L1k4-same-nd0.5-new | False | 36.30 | 1.60 | 38.04 | 1.47 |
| ins | best | ss2u | L1k4-same-nd0.5-amax | False | 35.41 | 0.70 | 37.11 | 0.54 |
| ins | best | ss2u | L2k2-same-new | False | 62.10 | 27.39 | 56.96 | 20.39 |
| ins | best | ss2u | L2k2-same-amax | False | 37.67 | 2.96 | 38.41 | 1.84 |
| ins | best | ss2u | L2k2-any-new | False | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L2k2-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L2k2-same-nd0.3-new | False | 34.80 | 0.09 | 36.60 | 0.02 |
| ins | best | ss2u | L2k2-same-nd0.3-amax | False | 34.70 | -0.00 | 36.60 | 0.02 |
| ins | best | ss2u | L2k2-same-nd0.5-new | False | 35.16 | 0.45 | 36.69 | 0.12 |
| ins | best | ss2u | L2k2-same-nd0.5-amax | False | 34.89 | 0.18 | 36.63 | 0.06 |
| ins | best | ss2u | L2k4-same-new | False | 62.10 | 27.39 | 56.95 | 20.38 |
| ins | best | ss2u | L2k4-same-amax | False | 37.67 | 2.96 | 38.40 | 1.83 |
| ins | best | ss2u | L2k4-any-new | False | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L2k4-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L2k4-same-nd0.3-new | False | 34.80 | 0.09 | 36.60 | 0.02 |
| ins | best | ss2u | L2k4-same-nd0.3-amax | False | 34.70 | -0.00 | 36.60 | 0.02 |
| ins | best | ss2u | L2k4-same-nd0.5-new | False | 35.16 | 0.45 | 36.69 | 0.12 |
| ins | best | ss2u | L2k4-same-nd0.5-amax | False | 34.89 | 0.18 | 36.63 | 0.06 |
| ins | best | ss2u | L0.5k2-same | True | 34.73 | 0.03 | 36.37 | -0.21 |
| ins | best | ss2u | L0.5k2-any | True | 34.77 | 0.06 | 36.57 | 0.00 |
| ins | best | ss2u | L0.5k2-same-nd0.3 | True | 34.85 | 0.14 | 36.60 | 0.02 |
| ins | best | ss2u | L0.5k2-same-nd0.5 | True | 34.85 | 0.14 | 36.62 | 0.05 |
| ins | best | ss2u | L0.5k4-same | True | 34.66 | -0.05 | 36.28 | -0.29 |
| ins | best | ss2u | L0.5k4-any | True | 34.72 | 0.01 | 36.57 | 0.00 |
| ins | best | ss2u | L0.5k4-same-nd0.3 | True | 34.77 | 0.06 | 36.58 | 0.01 |
| ins | best | ss2u | L0.5k4-same-nd0.5 | True | 34.75 | 0.04 | 36.59 | 0.02 |
| ins | best | ss2u | L1k2-same | True | 34.64 | -0.07 | 36.23 | -0.34 |
| ins | best | ss2u | L1k2-any | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2u | L1k2-same-nd0.3 | True | 34.73 | 0.02 | 36.59 | 0.02 |
| ins | best | ss2u | L1k2-same-nd0.5 | True | 34.72 | 0.02 | 36.61 | 0.03 |
| ins | best | ss2u | L1k4-same | True | 34.67 | -0.04 | 36.23 | -0.35 |
| ins | best | ss2u | L1k4-any | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2u | L1k4-same-nd0.3 | True | 34.73 | 0.02 | 36.59 | 0.02 |
| ins | best | ss2u | L1k4-same-nd0.5 | True | 34.72 | 0.02 | 36.60 | 0.03 |
| ins | best | ss2u | L2k2-same | True | 34.63 | -0.07 | 36.41 | -0.16 |
| ins | best | ss2u | L2k2-any | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2u | L2k2-same-nd0.3 | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2u | L2k2-same-nd0.5 | True | 34.71 | 0.00 | 36.59 | 0.02 |
| ins | best | ss2u | L2k4-same | True | 34.63 | -0.07 | 36.41 | -0.16 |
| ins | best | ss2u | L2k4-any | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2u | L2k4-same-nd0.3 | True | 34.71 | 0.00 | 36.57 | 0.00 |
| ins | best | ss2u | L2k4-same-nd0.5 | True | 34.71 | 0.00 | 36.59 | 0.02 |
| ins | best | ss2u | L0.5k2-same-amax | True | 35.65 | 0.95 | 37.00 | 0.43 |
| ins | best | ss2u | L0.5k2-any-amax | True | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L0.5k2-same-nd0.3-amax | True | 34.87 | 0.17 | 36.62 | 0.05 |
| ins | best | ss2u | L0.5k2-same-nd0.5-amax | True | 34.93 | 0.22 | 36.68 | 0.10 |
| ins | best | ss2u | L0.5k4-same-amax | True | 35.24 | 0.54 | 36.78 | 0.21 |
| ins | best | ss2u | L0.5k4-any-amax | True | 34.68 | -0.03 | 36.57 | 0.00 |
| ins | best | ss2u | L0.5k4-same-nd0.3-amax | True | 34.76 | 0.05 | 36.58 | 0.01 |
| ins | best | ss2u | L0.5k4-same-nd0.5-amax | True | 34.79 | 0.08 | 36.64 | 0.07 |
| ins | best | ss2u | L1k2-same-amax | True | 35.02 | 0.31 | 36.67 | 0.09 |
| ins | best | ss2u | L1k2-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L1k2-same-nd0.3-amax | True | 34.72 | 0.01 | 36.60 | 0.03 |
| ins | best | ss2u | L1k2-same-nd0.5-amax | True | 34.75 | 0.04 | 36.64 | 0.07 |
| ins | best | ss2u | L1k4-same-amax | True | 35.02 | 0.31 | 36.65 | 0.08 |
| ins | best | ss2u | L1k4-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L1k4-same-nd0.3-amax | True | 34.72 | 0.01 | 36.60 | 0.03 |
| ins | best | ss2u | L1k4-same-nd0.5-amax | True | 34.75 | 0.04 | 36.64 | 0.07 |
| ins | best | ss2u | L2k2-same-amax | True | 34.62 | -0.08 | 36.49 | -0.09 |
| ins | best | ss2u | L2k2-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L2k2-same-nd0.3-amax | True | 34.65 | -0.06 | 36.57 | 0.00 |
| ins | best | ss2u | L2k2-same-nd0.5-amax | True | 34.69 | -0.02 | 36.57 | 0.00 |
| ins | best | ss2u | L2k4-same-amax | True | 34.62 | -0.08 | 36.49 | -0.09 |
| ins | best | ss2u | L2k4-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2u | L2k4-same-nd0.3-amax | True | 34.65 | -0.06 | 36.57 | 0.00 |
| ins | best | ss2u | L2k4-same-nd0.5-amax | True | 34.69 | -0.02 | 36.57 | 0.00 |
| reasg | best | ss2u | none | False | 46.90 | 12.19 | 42.88 | 6.31 |
| reasg | best | ss2u | emb0 | False | 34.94 | 0.23 | 36.81 | 0.23 |
| reasg | best | ss2u | emb05 | False | 34.66 | -0.05 | 36.86 | 0.28 |
| ins | best | ss2l | L0.5k2-same | False | 48.90 | 14.19 | 44.35 | 7.77 |
| ins | best | ss2l | L0.5k2-any | False | 34.92 | 0.22 | 36.62 | 0.05 |
| ins | best | ss2l | L0.5k2-same-nd0.3 | False | 35.84 | 1.14 | 37.07 | 0.50 |
| ins | best | ss2l | L0.5k2-same-nd0.5 | False | 36.33 | 1.62 | 37.33 | 0.76 |
| ins | best | ss2l | L0.5k4-same | False | 46.25 | 11.54 | 42.60 | 6.03 |
| ins | best | ss2l | L0.5k4-any | False | 34.74 | 0.03 | 36.57 | 0.00 |
| ins | best | ss2l | L0.5k4-same-nd0.3 | False | 35.19 | 0.48 | 36.82 | 0.25 |
| ins | best | ss2l | L0.5k4-same-nd0.5 | False | 35.45 | 0.74 | 37.00 | 0.43 |
| ins | best | ss2l | L1k2-same | False | 44.76 | 10.05 | 41.80 | 5.23 |
| ins | best | ss2l | L1k2-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k2-same-nd0.3 | False | 34.95 | 0.24 | 36.79 | 0.22 |
| ins | best | ss2l | L1k2-same-nd0.5 | False | 35.19 | 0.49 | 36.98 | 0.40 |
| ins | best | ss2l | L1k4-same | False | 44.59 | 9.88 | 41.60 | 5.03 |
| ins | best | ss2l | L1k4-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k4-same-nd0.3 | False | 34.93 | 0.22 | 36.76 | 0.19 |
| ins | best | ss2l | L1k4-same-nd0.5 | False | 35.17 | 0.46 | 36.95 | 0.37 |
| ins | best | ss2l | L2k2-same | False | 38.88 | 4.17 | 37.52 | 0.95 |
| ins | best | ss2l | L2k2-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k2-same-nd0.3 | False | 34.66 | -0.05 | 36.60 | 0.02 |
| ins | best | ss2l | L2k2-same-nd0.5 | False | 34.77 | 0.07 | 36.64 | 0.07 |
| ins | best | ss2l | L2k4-same | False | 38.88 | 4.17 | 37.51 | 0.93 |
| ins | best | ss2l | L2k4-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k4-same-nd0.3 | False | 34.66 | -0.05 | 36.60 | 0.02 |
| ins | best | ss2l | L2k4-same-nd0.5 | False | 34.77 | 0.07 | 36.64 | 0.07 |
| ins | best | ss2l | L0.5k2-same-new | False | 49.49 | 14.78 | 44.93 | 8.35 |
| ins | best | ss2l | L0.5k2-same-amax | False | 48.56 | 13.85 | 45.07 | 8.50 |
| ins | best | ss2l | L0.5k2-any-new | False | 34.92 | 0.21 | 36.62 | 0.05 |
| ins | best | ss2l | L0.5k2-any-amax | False | 34.93 | 0.22 | 36.61 | 0.04 |
| ins | best | ss2l | L0.5k2-same-nd0.3-new | False | 35.84 | 1.14 | 37.09 | 0.52 |
| ins | best | ss2l | L0.5k2-same-nd0.3-amax | False | 36.10 | 1.39 | 37.21 | 0.63 |
| ins | best | ss2l | L0.5k2-same-nd0.5-new | False | 36.33 | 1.62 | 37.39 | 0.82 |
| ins | best | ss2l | L0.5k2-same-nd0.5-amax | False | 36.67 | 1.96 | 37.69 | 1.12 |
| ins | best | ss2l | L0.5k4-same-new | False | 46.85 | 12.14 | 43.17 | 6.60 |
| ins | best | ss2l | L0.5k4-same-amax | False | 45.71 | 11.01 | 43.42 | 6.84 |
| ins | best | ss2l | L0.5k4-any-new | False | 34.74 | 0.03 | 36.57 | 0.00 |
| ins | best | ss2l | L0.5k4-any-amax | False | 34.74 | 0.03 | 36.57 | 0.00 |
| ins | best | ss2l | L0.5k4-same-nd0.3-new | False | 35.19 | 0.48 | 36.84 | 0.26 |
| ins | best | ss2l | L0.5k4-same-nd0.3-amax | False | 35.42 | 0.71 | 36.94 | 0.37 |
| ins | best | ss2l | L0.5k4-same-nd0.5-new | False | 35.45 | 0.74 | 37.07 | 0.49 |
| ins | best | ss2l | L0.5k4-same-nd0.5-amax | False | 35.77 | 1.07 | 37.37 | 0.79 |
| ins | best | ss2l | L1k2-same-new | False | 45.34 | 10.63 | 42.24 | 5.67 |
| ins | best | ss2l | L1k2-same-amax | False | 44.37 | 9.66 | 42.49 | 5.92 |
| ins | best | ss2l | L1k2-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k2-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k2-same-nd0.3-new | False | 34.95 | 0.24 | 36.79 | 0.22 |
| ins | best | ss2l | L1k2-same-nd0.3-amax | False | 35.17 | 0.46 | 36.86 | 0.29 |
| ins | best | ss2l | L1k2-same-nd0.5-new | False | 35.19 | 0.48 | 37.00 | 0.43 |
| ins | best | ss2l | L1k2-same-nd0.5-amax | False | 35.49 | 0.79 | 37.26 | 0.69 |
| ins | best | ss2l | L1k4-same-new | False | 45.17 | 10.46 | 42.04 | 5.46 |
| ins | best | ss2l | L1k4-same-amax | False | 44.28 | 9.58 | 42.31 | 5.74 |
| ins | best | ss2l | L1k4-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k4-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k4-same-nd0.3-new | False | 34.93 | 0.22 | 36.76 | 0.19 |
| ins | best | ss2l | L1k4-same-nd0.3-amax | False | 35.15 | 0.44 | 36.84 | 0.27 |
| ins | best | ss2l | L1k4-same-nd0.5-new | False | 35.17 | 0.46 | 36.97 | 0.40 |
| ins | best | ss2l | L1k4-same-nd0.5-amax | False | 35.48 | 0.77 | 37.24 | 0.67 |
| ins | best | ss2l | L2k2-same-new | False | 39.45 | 4.74 | 37.86 | 1.29 |
| ins | best | ss2l | L2k2-same-amax | False | 38.39 | 3.68 | 37.84 | 1.27 |
| ins | best | ss2l | L2k2-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k2-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k2-same-nd0.3-new | False | 34.66 | -0.05 | 36.60 | 0.02 |
| ins | best | ss2l | L2k2-same-nd0.3-amax | False | 34.67 | -0.04 | 36.60 | 0.02 |
| ins | best | ss2l | L2k2-same-nd0.5-new | False | 34.77 | 0.06 | 36.64 | 0.07 |
| ins | best | ss2l | L2k2-same-nd0.5-amax | False | 34.81 | 0.11 | 36.66 | 0.09 |
| ins | best | ss2l | L2k4-same-new | False | 39.45 | 4.74 | 37.85 | 1.28 |
| ins | best | ss2l | L2k4-same-amax | False | 38.39 | 3.68 | 37.83 | 1.26 |
| ins | best | ss2l | L2k4-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k4-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k4-same-nd0.3-new | False | 34.66 | -0.05 | 36.60 | 0.02 |
| ins | best | ss2l | L2k4-same-nd0.3-amax | False | 34.67 | -0.04 | 36.60 | 0.02 |
| ins | best | ss2l | L2k4-same-nd0.5-new | False | 34.77 | 0.06 | 36.64 | 0.07 |
| ins | best | ss2l | L2k4-same-nd0.5-amax | False | 34.81 | 0.11 | 36.66 | 0.09 |
| ins | best | ss2l | L0.5k2-same | True | 35.38 | 0.67 | 35.68 | -0.89 |
| ins | best | ss2l | L0.5k2-any | True | 34.75 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L0.5k2-same-nd0.3 | True | 34.85 | 0.15 | 36.63 | 0.05 |
| ins | best | ss2l | L0.5k2-same-nd0.5 | True | 34.87 | 0.16 | 36.64 | 0.07 |
| ins | best | ss2l | L0.5k4-same | True | 35.07 | 0.37 | 35.47 | -1.11 |
| ins | best | ss2l | L0.5k4-any | True | 34.68 | -0.03 | 36.57 | 0.00 |
| ins | best | ss2l | L0.5k4-same-nd0.3 | True | 34.73 | 0.02 | 36.55 | -0.03 |
| ins | best | ss2l | L0.5k4-same-nd0.5 | True | 34.73 | 0.02 | 36.55 | -0.02 |
| ins | best | ss2l | L1k2-same | True | 34.94 | 0.24 | 35.42 | -1.15 |
| ins | best | ss2l | L1k2-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k2-same-nd0.3 | True | 34.71 | 0.01 | 36.58 | 0.01 |
| ins | best | ss2l | L1k2-same-nd0.5 | True | 34.71 | 0.00 | 36.59 | 0.01 |
| ins | best | ss2l | L1k4-same | True | 34.92 | 0.21 | 35.40 | -1.17 |
| ins | best | ss2l | L1k4-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k4-same-nd0.3 | True | 34.70 | -0.01 | 36.56 | -0.01 |
| ins | best | ss2l | L1k4-same-nd0.5 | True | 34.70 | -0.01 | 36.57 | -0.00 |
| ins | best | ss2l | L2k2-same | True | 34.57 | -0.13 | 35.40 | -1.17 |
| ins | best | ss2l | L2k2-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k2-same-nd0.3 | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2l | L2k2-same-nd0.5 | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2l | L2k4-same | True | 34.57 | -0.13 | 35.40 | -1.17 |
| ins | best | ss2l | L2k4-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k4-same-nd0.3 | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2l | L2k4-same-nd0.5 | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2l | L0.5k2-same-amax | True | 35.70 | 0.99 | 36.02 | -0.55 |
| ins | best | ss2l | L0.5k2-any-amax | True | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L0.5k2-same-nd0.3-amax | True | 34.85 | 0.15 | 36.63 | 0.05 |
| ins | best | ss2l | L0.5k2-same-nd0.5-amax | True | 34.88 | 0.18 | 36.72 | 0.14 |
| ins | best | ss2l | L0.5k4-same-amax | True | 35.24 | 0.54 | 35.79 | -0.78 |
| ins | best | ss2l | L0.5k4-any-amax | True | 34.68 | -0.03 | 36.57 | 0.00 |
| ins | best | ss2l | L0.5k4-same-nd0.3-amax | True | 34.73 | 0.03 | 36.58 | 0.01 |
| ins | best | ss2l | L0.5k4-same-nd0.5-amax | True | 34.73 | 0.02 | 36.67 | 0.09 |
| ins | best | ss2l | L1k2-same-amax | True | 35.02 | 0.31 | 35.67 | -0.91 |
| ins | best | ss2l | L1k2-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k2-same-nd0.3-amax | True | 34.70 | -0.01 | 36.60 | 0.03 |
| ins | best | ss2l | L1k2-same-nd0.5-amax | True | 34.69 | -0.01 | 36.67 | 0.10 |
| ins | best | ss2l | L1k4-same-amax | True | 35.02 | 0.31 | 35.66 | -0.91 |
| ins | best | ss2l | L1k4-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L1k4-same-nd0.3-amax | True | 34.70 | -0.01 | 36.60 | 0.03 |
| ins | best | ss2l | L1k4-same-nd0.5-amax | True | 34.69 | -0.01 | 36.67 | 0.09 |
| ins | best | ss2l | L2k2-same-amax | True | 34.62 | -0.09 | 35.45 | -1.13 |
| ins | best | ss2l | L2k2-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k2-same-nd0.3-amax | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2l | L2k2-same-nd0.5-amax | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2l | L2k4-same-amax | True | 34.62 | -0.09 | 35.45 | -1.13 |
| ins | best | ss2l | L2k4-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2l | L2k4-same-nd0.3-amax | True | 34.64 | -0.07 | 36.57 | 0.00 |
| ins | best | ss2l | L2k4-same-nd0.5-amax | True | 34.64 | -0.07 | 36.57 | 0.00 |
| reasg | best | ss2l | none | False | 44.11 | 9.40 | 39.09 | 2.52 |
| reasg | best | ss2l | emb0 | False | 34.87 | 0.16 | 37.05 | 0.47 |
| reasg | best | ss2l | emb05 | False | 35.03 | 0.32 | 36.91 | 0.34 |
| ins | best | ss2ml | L0.5k2-same | False | 47.35 | 12.64 | 45.41 | 8.84 |
| ins | best | ss2ml | L0.5k2-any | False | 34.93 | 0.22 | 36.61 | 0.04 |
| ins | best | ss2ml | L0.5k2-same-nd0.3 | False | 36.13 | 1.42 | 37.17 | 0.60 |
| ins | best | ss2ml | L0.5k2-same-nd0.5 | False | 36.67 | 1.96 | 37.54 | 0.97 |
| ins | best | ss2ml | L0.5k4-same | False | 44.48 | 9.78 | 43.84 | 7.26 |
| ins | best | ss2ml | L0.5k4-any | False | 34.74 | 0.03 | 36.57 | 0.00 |
| ins | best | ss2ml | L0.5k4-same-nd0.3 | False | 35.41 | 0.70 | 36.93 | 0.36 |
| ins | best | ss2ml | L0.5k4-same-nd0.5 | False | 35.74 | 1.03 | 37.23 | 0.66 |
| ins | best | ss2ml | L1k2-same | False | 43.14 | 8.43 | 42.96 | 6.39 |
| ins | best | ss2ml | L1k2-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k2-same-nd0.3 | False | 35.14 | 0.44 | 36.87 | 0.30 |
| ins | best | ss2ml | L1k2-same-nd0.5 | False | 35.43 | 0.72 | 37.15 | 0.58 |
| ins | best | ss2ml | L1k4-same | False | 42.99 | 8.28 | 42.78 | 6.21 |
| ins | best | ss2ml | L1k4-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k4-same-nd0.3 | False | 35.12 | 0.41 | 36.85 | 0.28 |
| ins | best | ss2ml | L1k4-same-nd0.5 | False | 35.41 | 0.70 | 37.13 | 0.56 |
| ins | best | ss2ml | L2k2-same | False | 37.67 | 2.96 | 38.48 | 1.90 |
| ins | best | ss2ml | L2k2-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k2-same-nd0.3 | False | 34.70 | -0.00 | 36.60 | 0.02 |
| ins | best | ss2ml | L2k2-same-nd0.5 | False | 34.89 | 0.18 | 36.63 | 0.06 |
| ins | best | ss2ml | L2k4-same | False | 37.67 | 2.96 | 38.46 | 1.89 |
| ins | best | ss2ml | L2k4-any | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k4-same-nd0.3 | False | 34.70 | -0.00 | 36.60 | 0.02 |
| ins | best | ss2ml | L2k4-same-nd0.5 | False | 34.89 | 0.18 | 36.63 | 0.06 |
| ins | best | ss2ml | L0.5k2-same-new | False | 47.35 | 12.64 | 45.41 | 8.84 |
| ins | best | ss2ml | L0.5k2-same-amax | False | 47.35 | 12.64 | 45.41 | 8.84 |
| ins | best | ss2ml | L0.5k2-any-new | False | 34.93 | 0.22 | 36.61 | 0.04 |
| ins | best | ss2ml | L0.5k2-any-amax | False | 34.93 | 0.22 | 36.61 | 0.04 |
| ins | best | ss2ml | L0.5k2-same-nd0.3-new | False | 36.13 | 1.42 | 37.17 | 0.60 |
| ins | best | ss2ml | L0.5k2-same-nd0.3-amax | False | 36.13 | 1.42 | 37.17 | 0.60 |
| ins | best | ss2ml | L0.5k2-same-nd0.5-new | False | 36.67 | 1.96 | 37.54 | 0.97 |
| ins | best | ss2ml | L0.5k2-same-nd0.5-amax | False | 36.67 | 1.96 | 37.54 | 0.97 |
| ins | best | ss2ml | L0.5k4-same-new | False | 44.48 | 9.78 | 43.84 | 7.26 |
| ins | best | ss2ml | L0.5k4-same-amax | False | 44.48 | 9.78 | 43.84 | 7.26 |
| ins | best | ss2ml | L0.5k4-any-new | False | 34.74 | 0.03 | 36.57 | 0.00 |
| ins | best | ss2ml | L0.5k4-any-amax | False | 34.74 | 0.03 | 36.57 | 0.00 |
| ins | best | ss2ml | L0.5k4-same-nd0.3-new | False | 35.41 | 0.70 | 36.93 | 0.36 |
| ins | best | ss2ml | L0.5k4-same-nd0.3-amax | False | 35.41 | 0.70 | 36.93 | 0.36 |
| ins | best | ss2ml | L0.5k4-same-nd0.5-new | False | 35.74 | 1.03 | 37.23 | 0.66 |
| ins | best | ss2ml | L0.5k4-same-nd0.5-amax | False | 35.74 | 1.03 | 37.23 | 0.66 |
| ins | best | ss2ml | L1k2-same-new | False | 43.14 | 8.43 | 42.96 | 6.39 |
| ins | best | ss2ml | L1k2-same-amax | False | 43.14 | 8.43 | 42.96 | 6.39 |
| ins | best | ss2ml | L1k2-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k2-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k2-same-nd0.3-new | False | 35.14 | 0.44 | 36.87 | 0.30 |
| ins | best | ss2ml | L1k2-same-nd0.3-amax | False | 35.14 | 0.44 | 36.87 | 0.30 |
| ins | best | ss2ml | L1k2-same-nd0.5-new | False | 35.43 | 0.72 | 37.15 | 0.58 |
| ins | best | ss2ml | L1k2-same-nd0.5-amax | False | 35.43 | 0.72 | 37.15 | 0.58 |
| ins | best | ss2ml | L1k4-same-new | False | 42.99 | 8.28 | 42.78 | 6.21 |
| ins | best | ss2ml | L1k4-same-amax | False | 42.99 | 8.28 | 42.78 | 6.21 |
| ins | best | ss2ml | L1k4-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k4-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k4-same-nd0.3-new | False | 35.12 | 0.41 | 36.85 | 0.28 |
| ins | best | ss2ml | L1k4-same-nd0.3-amax | False | 35.12 | 0.41 | 36.85 | 0.28 |
| ins | best | ss2ml | L1k4-same-nd0.5-new | False | 35.41 | 0.70 | 37.13 | 0.56 |
| ins | best | ss2ml | L1k4-same-nd0.5-amax | False | 35.41 | 0.70 | 37.13 | 0.56 |
| ins | best | ss2ml | L2k2-same-new | False | 37.67 | 2.96 | 38.48 | 1.90 |
| ins | best | ss2ml | L2k2-same-amax | False | 37.67 | 2.96 | 38.48 | 1.90 |
| ins | best | ss2ml | L2k2-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k2-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k2-same-nd0.3-new | False | 34.70 | -0.00 | 36.60 | 0.02 |
| ins | best | ss2ml | L2k2-same-nd0.3-amax | False | 34.70 | -0.00 | 36.60 | 0.02 |
| ins | best | ss2ml | L2k2-same-nd0.5-new | False | 34.89 | 0.18 | 36.63 | 0.06 |
| ins | best | ss2ml | L2k2-same-nd0.5-amax | False | 34.89 | 0.18 | 36.63 | 0.06 |
| ins | best | ss2ml | L2k4-same-new | False | 37.67 | 2.96 | 38.46 | 1.89 |
| ins | best | ss2ml | L2k4-same-amax | False | 37.67 | 2.96 | 38.46 | 1.89 |
| ins | best | ss2ml | L2k4-any-new | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k4-any-amax | False | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k4-same-nd0.3-new | False | 34.70 | -0.00 | 36.60 | 0.02 |
| ins | best | ss2ml | L2k4-same-nd0.3-amax | False | 34.70 | -0.00 | 36.60 | 0.02 |
| ins | best | ss2ml | L2k4-same-nd0.5-new | False | 34.89 | 0.18 | 36.63 | 0.06 |
| ins | best | ss2ml | L2k4-same-nd0.5-amax | False | 34.89 | 0.18 | 36.63 | 0.06 |
| ins | best | ss2ml | L0.5k2-same | True | 35.65 | 0.95 | 37.00 | 0.43 |
| ins | best | ss2ml | L0.5k2-any | True | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L0.5k2-same-nd0.3 | True | 34.87 | 0.17 | 36.62 | 0.05 |
| ins | best | ss2ml | L0.5k2-same-nd0.5 | True | 34.93 | 0.22 | 36.68 | 0.10 |
| ins | best | ss2ml | L0.5k4-same | True | 35.24 | 0.54 | 36.78 | 0.21 |
| ins | best | ss2ml | L0.5k4-any | True | 34.68 | -0.03 | 36.57 | 0.00 |
| ins | best | ss2ml | L0.5k4-same-nd0.3 | True | 34.76 | 0.05 | 36.58 | 0.01 |
| ins | best | ss2ml | L0.5k4-same-nd0.5 | True | 34.79 | 0.08 | 36.64 | 0.07 |
| ins | best | ss2ml | L1k2-same | True | 35.02 | 0.31 | 36.67 | 0.09 |
| ins | best | ss2ml | L1k2-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k2-same-nd0.3 | True | 34.72 | 0.01 | 36.60 | 0.03 |
| ins | best | ss2ml | L1k2-same-nd0.5 | True | 34.75 | 0.04 | 36.64 | 0.07 |
| ins | best | ss2ml | L1k4-same | True | 35.02 | 0.31 | 36.65 | 0.08 |
| ins | best | ss2ml | L1k4-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k4-same-nd0.3 | True | 34.72 | 0.01 | 36.60 | 0.03 |
| ins | best | ss2ml | L1k4-same-nd0.5 | True | 34.75 | 0.04 | 36.64 | 0.07 |
| ins | best | ss2ml | L2k2-same | True | 34.62 | -0.08 | 36.49 | -0.09 |
| ins | best | ss2ml | L2k2-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k2-same-nd0.3 | True | 34.65 | -0.06 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k2-same-nd0.5 | True | 34.69 | -0.02 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k4-same | True | 34.62 | -0.08 | 36.49 | -0.09 |
| ins | best | ss2ml | L2k4-any | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k4-same-nd0.3 | True | 34.65 | -0.06 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k4-same-nd0.5 | True | 34.69 | -0.02 | 36.57 | 0.00 |
| ins | best | ss2ml | L0.5k2-same-amax | True | 35.65 | 0.95 | 37.00 | 0.43 |
| ins | best | ss2ml | L0.5k2-any-amax | True | 34.76 | 0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L0.5k2-same-nd0.3-amax | True | 34.87 | 0.17 | 36.62 | 0.05 |
| ins | best | ss2ml | L0.5k2-same-nd0.5-amax | True | 34.93 | 0.22 | 36.68 | 0.10 |
| ins | best | ss2ml | L0.5k4-same-amax | True | 35.24 | 0.54 | 36.78 | 0.21 |
| ins | best | ss2ml | L0.5k4-any-amax | True | 34.68 | -0.03 | 36.57 | 0.00 |
| ins | best | ss2ml | L0.5k4-same-nd0.3-amax | True | 34.76 | 0.05 | 36.58 | 0.01 |
| ins | best | ss2ml | L0.5k4-same-nd0.5-amax | True | 34.79 | 0.08 | 36.64 | 0.07 |
| ins | best | ss2ml | L1k2-same-amax | True | 35.02 | 0.31 | 36.67 | 0.09 |
| ins | best | ss2ml | L1k2-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k2-same-nd0.3-amax | True | 34.72 | 0.01 | 36.60 | 0.03 |
| ins | best | ss2ml | L1k2-same-nd0.5-amax | True | 34.75 | 0.04 | 36.64 | 0.07 |
| ins | best | ss2ml | L1k4-same-amax | True | 35.02 | 0.31 | 36.65 | 0.08 |
| ins | best | ss2ml | L1k4-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L1k4-same-nd0.3-amax | True | 34.72 | 0.01 | 36.60 | 0.03 |
| ins | best | ss2ml | L1k4-same-nd0.5-amax | True | 34.75 | 0.04 | 36.64 | 0.07 |
| ins | best | ss2ml | L2k2-same-amax | True | 34.62 | -0.08 | 36.49 | -0.09 |
| ins | best | ss2ml | L2k2-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k2-same-nd0.3-amax | True | 34.65 | -0.06 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k2-same-nd0.5-amax | True | 34.69 | -0.02 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k4-same-amax | True | 34.62 | -0.08 | 36.49 | -0.09 |
| ins | best | ss2ml | L2k4-any-amax | True | 34.66 | -0.05 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k4-same-nd0.3-amax | True | 34.65 | -0.06 | 36.57 | 0.00 |
| ins | best | ss2ml | L2k4-same-nd0.5-amax | True | 34.69 | -0.02 | 36.57 | 0.00 |
| reasg | best | ss2ml | none | False | 45.06 | 10.35 | 42.88 | 6.31 |
| reasg | best | ss2ml | emb0 | False | 35.07 | 0.36 | 37.58 | 1.01 |
| reasg | best | ss2ml | emb05 | False | 35.12 | 0.42 | 37.89 | 1.32 |
| reasg | best | casc4 | none | False | 43.40 | 8.69 | 42.52 | 5.94 |
| reasg | best | casc4 | emb0 | False | 35.23 | 0.52 | 37.30 | 0.72 |
| reasg | best | casc4 | emb05 | False | 35.50 | 0.79 | 37.58 | 1.01 |
| dedupe | moss | - | short | False | 38.76 | 0.04 | 37.77 | -0.06 |
| dedupe | moss | - | minor | False | 38.78 | 0.06 | 37.86 | 0.03 |
| ins | moss | dovsv | L0.5k2-same | False | 49.64 | 10.92 | 46.28 | 8.45 |
| ins | moss | dovsv | L0.5k2-any | False | 39.54 | 0.82 | 38.34 | 0.51 |
| ins | moss | dovsv | L0.5k2-same-nd0.3 | False | 41.14 | 2.42 | 39.40 | 1.57 |
| ins | moss | dovsv | L0.5k2-same-nd0.5 | False | 42.67 | 3.94 | 40.56 | 2.72 |
| ins | moss | dovsv | L0.5k4-same | False | 47.32 | 8.60 | 44.79 | 6.96 |
| ins | moss | dovsv | L0.5k4-any | False | 38.94 | 0.22 | 38.03 | 0.20 |
| ins | moss | dovsv | L0.5k4-same-nd0.3 | False | 40.03 | 1.31 | 38.73 | 0.90 |
| ins | moss | dovsv | L0.5k4-same-nd0.5 | False | 41.25 | 2.53 | 39.71 | 1.88 |
| ins | moss | dovsv | L1k2-same | False | 47.46 | 8.74 | 44.77 | 6.94 |
| ins | moss | dovsv | L1k2-any | False | 38.96 | 0.24 | 38.02 | 0.18 |
| ins | moss | dovsv | L1k2-same-nd0.3 | False | 40.07 | 1.35 | 38.67 | 0.83 |
| ins | moss | dovsv | L1k2-same-nd0.5 | False | 41.38 | 2.66 | 39.68 | 1.84 |
| ins | moss | dovsv | L1k4-same | False | 46.97 | 8.24 | 44.40 | 6.57 |
| ins | moss | dovsv | L1k4-any | False | 38.90 | 0.18 | 37.99 | 0.16 |
| ins | moss | dovsv | L1k4-same-nd0.3 | False | 39.90 | 1.18 | 38.53 | 0.70 |
| ins | moss | dovsv | L1k4-same-nd0.5 | False | 41.10 | 2.38 | 39.49 | 1.66 |
| ins | moss | dovsv | L2k2-same | False | 44.00 | 5.28 | 42.07 | 4.24 |
| ins | moss | dovsv | L2k2-any | False | 38.76 | 0.04 | 37.86 | 0.03 |
| ins | moss | dovsv | L2k2-same-nd0.3 | False | 39.14 | 0.42 | 38.10 | 0.27 |
| ins | moss | dovsv | L2k2-same-nd0.5 | False | 39.99 | 1.27 | 38.78 | 0.94 |
| ins | moss | dovsv | L2k4-same | False | 43.93 | 5.21 | 42.05 | 4.22 |
| ins | moss | dovsv | L2k4-any | False | 38.74 | 0.02 | 37.86 | 0.03 |
| ins | moss | dovsv | L2k4-same-nd0.3 | False | 39.12 | 0.40 | 38.08 | 0.25 |
| ins | moss | dovsv | L2k4-same-nd0.5 | False | 39.94 | 1.21 | 38.76 | 0.93 |
| ins | moss | dovsv | L0.5k2-same | True | 39.88 | 1.16 | 38.51 | 0.68 |
| ins | moss | dovsv | L0.5k2-any | True | 38.88 | 0.16 | 37.91 | 0.08 |
| ins | moss | dovsv | L0.5k2-same-nd0.3 | True | 39.13 | 0.41 | 38.20 | 0.37 |
| ins | moss | dovsv | L0.5k2-same-nd0.5 | True | 39.26 | 0.54 | 38.24 | 0.41 |
| ins | moss | dovsv | L0.5k4-same | True | 39.48 | 0.75 | 38.23 | 0.40 |
| ins | moss | dovsv | L0.5k4-any | True | 38.72 | -0.00 | 37.85 | 0.02 |
| ins | moss | dovsv | L0.5k4-same-nd0.3 | True | 38.88 | 0.16 | 38.02 | 0.19 |
| ins | moss | dovsv | L0.5k4-same-nd0.5 | True | 39.01 | 0.29 | 38.04 | 0.21 |
| ins | moss | dovsv | L1k2-same | True | 39.43 | 0.70 | 38.12 | 0.28 |
| ins | moss | dovsv | L1k2-any | True | 38.70 | -0.02 | 37.86 | 0.03 |
| ins | moss | dovsv | L1k2-same-nd0.3 | True | 38.83 | 0.10 | 37.95 | 0.12 |
| ins | moss | dovsv | L1k2-same-nd0.5 | True | 38.93 | 0.21 | 37.97 | 0.14 |
| ins | moss | dovsv | L1k4-same | True | 39.39 | 0.67 | 38.10 | 0.27 |
| ins | moss | dovsv | L1k4-any | True | 38.70 | -0.02 | 37.85 | 0.02 |
| ins | moss | dovsv | L1k4-same-nd0.3 | True | 38.83 | 0.11 | 37.94 | 0.11 |
| ins | moss | dovsv | L1k4-same-nd0.5 | True | 38.93 | 0.21 | 37.96 | 0.12 |
| ins | moss | dovsv | L2k2-same | True | 39.01 | 0.29 | 37.76 | -0.07 |
| ins | moss | dovsv | L2k2-any | True | 38.68 | -0.04 | 37.83 | 0.00 |
| ins | moss | dovsv | L2k2-same-nd0.3 | True | 38.68 | -0.04 | 37.84 | 0.00 |
| ins | moss | dovsv | L2k2-same-nd0.5 | True | 38.73 | 0.01 | 37.84 | 0.00 |
| ins | moss | dovsv | L2k4-same | True | 39.01 | 0.29 | 37.76 | -0.07 |
| ins | moss | dovsv | L2k4-any | True | 38.68 | -0.04 | 37.83 | 0.00 |
| ins | moss | dovsv | L2k4-same-nd0.3 | True | 38.68 | -0.04 | 37.84 | 0.00 |
| ins | moss | dovsv | L2k4-same-nd0.5 | True | 38.73 | 0.01 | 37.84 | 0.00 |
| ins | moss | dovpf | L0.5k2-same | False | 51.56 | 12.84 | 47.83 | 10.00 |
| ins | moss | dovpf | L0.5k2-any | False | 39.84 | 1.12 | 38.53 | 0.70 |
| ins | moss | dovpf | L0.5k2-same-nd0.3 | False | 42.04 | 3.32 | 39.81 | 1.98 |
| ins | moss | dovpf | L0.5k2-same-nd0.5 | False | 44.06 | 5.34 | 41.49 | 3.66 |
| ins | moss | dovpf | L0.5k4-same | False | 49.37 | 10.64 | 46.35 | 8.52 |
| ins | moss | dovpf | L0.5k4-any | False | 39.06 | 0.33 | 38.08 | 0.25 |
| ins | moss | dovpf | L0.5k4-same-nd0.3 | False | 40.87 | 2.15 | 39.12 | 1.29 |
| ins | moss | dovpf | L0.5k4-same-nd0.5 | False | 42.66 | 3.93 | 40.66 | 2.83 |
| ins | moss | dovpf | L1k2-same | False | 48.92 | 10.20 | 45.96 | 8.12 |
| ins | moss | dovpf | L1k2-any | False | 39.02 | 0.29 | 38.05 | 0.22 |
| ins | moss | dovpf | L1k2-same-nd0.3 | False | 40.63 | 1.91 | 38.91 | 1.07 |
| ins | moss | dovpf | L1k2-same-nd0.5 | False | 42.37 | 3.64 | 40.39 | 2.56 |
| ins | moss | dovpf | L1k4-same | False | 48.63 | 9.91 | 45.74 | 7.91 |
| ins | moss | dovpf | L1k4-any | False | 38.97 | 0.24 | 38.03 | 0.20 |
| ins | moss | dovpf | L1k4-same-nd0.3 | False | 40.50 | 1.78 | 38.87 | 1.04 |
| ins | moss | dovpf | L1k4-same-nd0.5 | False | 42.23 | 3.51 | 40.33 | 2.50 |
| ins | moss | dovpf | L2k2-same | False | 44.75 | 6.03 | 42.88 | 5.05 |
| ins | moss | dovpf | L2k2-any | False | 38.81 | 0.09 | 37.89 | 0.06 |
| ins | moss | dovpf | L2k2-same-nd0.3 | False | 39.21 | 0.49 | 38.32 | 0.49 |
| ins | moss | dovpf | L2k2-same-nd0.5 | False | 40.39 | 1.67 | 39.33 | 1.50 |
| ins | moss | dovpf | L2k4-same | False | 44.75 | 6.03 | 42.88 | 5.04 |
| ins | moss | dovpf | L2k4-any | False | 38.81 | 0.09 | 37.89 | 0.05 |
| ins | moss | dovpf | L2k4-same-nd0.3 | False | 39.21 | 0.49 | 38.31 | 0.48 |
| ins | moss | dovpf | L2k4-same-nd0.5 | False | 40.39 | 1.67 | 39.32 | 1.49 |
| ins | moss | dovpf | L0.5k2-same | True | 40.16 | 1.44 | 38.72 | 0.89 |
| ins | moss | dovpf | L0.5k2-any | True | 38.89 | 0.17 | 37.92 | 0.09 |
| ins | moss | dovpf | L0.5k2-same-nd0.3 | True | 39.30 | 0.58 | 38.19 | 0.36 |
| ins | moss | dovpf | L0.5k2-same-nd0.5 | True | 39.46 | 0.74 | 38.36 | 0.53 |
| ins | moss | dovpf | L0.5k4-same | True | 39.71 | 0.99 | 38.42 | 0.59 |
| ins | moss | dovpf | L0.5k4-any | True | 38.70 | -0.02 | 37.86 | 0.03 |
| ins | moss | dovpf | L0.5k4-same-nd0.3 | True | 38.99 | 0.27 | 38.02 | 0.19 |
| ins | moss | dovpf | L0.5k4-same-nd0.5 | True | 39.13 | 0.41 | 38.17 | 0.34 |
| ins | moss | dovpf | L1k2-same | True | 39.60 | 0.88 | 38.25 | 0.42 |
| ins | moss | dovpf | L1k2-any | True | 38.68 | -0.04 | 37.86 | 0.03 |
| ins | moss | dovpf | L1k2-same-nd0.3 | True | 38.92 | 0.20 | 37.90 | 0.07 |
| ins | moss | dovpf | L1k2-same-nd0.5 | True | 39.04 | 0.32 | 38.06 | 0.23 |
| ins | moss | dovpf | L1k4-same | True | 39.60 | 0.88 | 38.21 | 0.38 |
| ins | moss | dovpf | L1k4-any | True | 38.68 | -0.04 | 37.85 | 0.02 |
| ins | moss | dovpf | L1k4-same-nd0.3 | True | 38.93 | 0.20 | 37.89 | 0.06 |
| ins | moss | dovpf | L1k4-same-nd0.5 | True | 39.04 | 0.32 | 38.05 | 0.22 |
| ins | moss | dovpf | L2k2-same | True | 39.04 | 0.32 | 37.85 | 0.02 |
| ins | moss | dovpf | L2k2-any | True | 38.68 | -0.04 | 37.83 | 0.00 |
| ins | moss | dovpf | L2k2-same-nd0.3 | True | 38.71 | -0.01 | 37.83 | 0.00 |
| ins | moss | dovpf | L2k2-same-nd0.5 | True | 38.79 | 0.07 | 37.90 | 0.06 |
| ins | moss | dovpf | L2k4-same | True | 39.04 | 0.32 | 37.85 | 0.02 |
| ins | moss | dovpf | L2k4-any | True | 38.68 | -0.04 | 37.83 | 0.00 |
| ins | moss | dovpf | L2k4-same-nd0.3 | True | 38.71 | -0.01 | 37.83 | 0.00 |
| ins | moss | dovpf | L2k4-same-nd0.5 | True | 38.79 | 0.07 | 37.90 | 0.06 |
| ins | moss | pyc1expf | L0.5k2-same | False | 51.88 | 13.16 | 48.01 | 10.18 |
| ins | moss | pyc1expf | L0.5k2-any | False | 39.93 | 1.21 | 38.48 | 0.65 |
| ins | moss | pyc1expf | L0.5k2-same-nd0.3 | False | 42.34 | 3.62 | 39.86 | 2.03 |
| ins | moss | pyc1expf | L0.5k2-same-nd0.5 | False | 44.40 | 5.68 | 41.40 | 3.57 |
| ins | moss | pyc1expf | L0.5k4-same | False | 49.65 | 10.93 | 46.34 | 8.51 |
| ins | moss | pyc1expf | L0.5k4-any | False | 39.12 | 0.40 | 38.04 | 0.21 |
| ins | moss | pyc1expf | L0.5k4-same-nd0.3 | False | 41.13 | 2.40 | 39.08 | 1.25 |
| ins | moss | pyc1expf | L0.5k4-same-nd0.5 | False | 42.97 | 4.25 | 40.44 | 2.61 |
| ins | moss | pyc1expf | L1k2-same | False | 48.90 | 10.18 | 45.81 | 7.98 |
| ins | moss | pyc1expf | L1k2-any | False | 39.04 | 0.32 | 38.03 | 0.19 |
| ins | moss | pyc1expf | L1k2-same-nd0.3 | False | 40.84 | 2.11 | 38.92 | 1.09 |
| ins | moss | pyc1expf | L1k2-same-nd0.5 | False | 42.59 | 3.87 | 40.17 | 2.34 |
| ins | moss | pyc1expf | L1k4-same | False | 48.67 | 9.95 | 45.57 | 7.74 |
| ins | moss | pyc1expf | L1k4-any | False | 39.01 | 0.28 | 38.00 | 0.17 |
| ins | moss | pyc1expf | L1k4-same-nd0.3 | False | 40.72 | 2.00 | 38.86 | 1.03 |
| ins | moss | pyc1expf | L1k4-same-nd0.5 | False | 42.47 | 3.75 | 40.07 | 2.24 |
| ins | moss | pyc1expf | L2k2-same | False | 44.55 | 5.83 | 42.43 | 4.60 |
| ins | moss | pyc1expf | L2k2-any | False | 38.81 | 0.09 | 37.89 | 0.06 |
| ins | moss | pyc1expf | L2k2-same-nd0.3 | False | 39.34 | 0.61 | 38.21 | 0.37 |
| ins | moss | pyc1expf | L2k2-same-nd0.5 | False | 40.40 | 1.68 | 39.00 | 1.17 |
| ins | moss | pyc1expf | L2k4-same | False | 44.55 | 5.83 | 42.42 | 4.59 |
| ins | moss | pyc1expf | L2k4-any | False | 38.81 | 0.09 | 37.89 | 0.05 |
| ins | moss | pyc1expf | L2k4-same-nd0.3 | False | 39.34 | 0.61 | 38.20 | 0.37 |
| ins | moss | pyc1expf | L2k4-same-nd0.5 | False | 40.40 | 1.68 | 39.00 | 1.17 |
| ins | moss | pyc1expf | L0.5k2-same | True | 40.16 | 1.44 | 38.62 | 0.79 |
| ins | moss | pyc1expf | L0.5k2-any | True | 38.91 | 0.19 | 37.93 | 0.10 |
| ins | moss | pyc1expf | L0.5k2-same-nd0.3 | True | 39.32 | 0.60 | 38.21 | 0.38 |
| ins | moss | pyc1expf | L0.5k2-same-nd0.5 | True | 39.43 | 0.70 | 38.36 | 0.53 |
| ins | moss | pyc1expf | L0.5k4-same | True | 39.72 | 0.99 | 38.33 | 0.50 |
| ins | moss | pyc1expf | L0.5k4-any | True | 38.69 | -0.03 | 37.85 | 0.02 |
| ins | moss | pyc1expf | L0.5k4-same-nd0.3 | True | 38.99 | 0.27 | 37.99 | 0.16 |
| ins | moss | pyc1expf | L0.5k4-same-nd0.5 | True | 39.09 | 0.36 | 38.12 | 0.29 |
| ins | moss | pyc1expf | L1k2-same | True | 39.60 | 0.88 | 38.22 | 0.39 |
| ins | moss | pyc1expf | L1k2-any | True | 38.67 | -0.05 | 37.86 | 0.03 |
| ins | moss | pyc1expf | L1k2-same-nd0.3 | True | 38.95 | 0.23 | 37.95 | 0.12 |
| ins | moss | pyc1expf | L1k2-same-nd0.5 | True | 39.04 | 0.32 | 38.06 | 0.23 |
| ins | moss | pyc1expf | L1k4-same | True | 39.58 | 0.86 | 38.19 | 0.36 |
| ins | moss | pyc1expf | L1k4-any | True | 38.67 | -0.05 | 37.85 | 0.02 |
| ins | moss | pyc1expf | L1k4-same-nd0.3 | True | 38.93 | 0.21 | 37.92 | 0.09 |
| ins | moss | pyc1expf | L1k4-same-nd0.5 | True | 39.02 | 0.30 | 38.02 | 0.19 |
| ins | moss | pyc1expf | L2k2-same | True | 39.02 | 0.30 | 37.83 | 0.00 |
| ins | moss | pyc1expf | L2k2-any | True | 38.68 | -0.04 | 37.83 | 0.00 |
| ins | moss | pyc1expf | L2k2-same-nd0.3 | True | 38.72 | 0.00 | 37.85 | 0.02 |
| ins | moss | pyc1expf | L2k2-same-nd0.5 | True | 38.75 | 0.03 | 37.88 | 0.05 |
| ins | moss | pyc1expf | L2k4-same | True | 39.02 | 0.30 | 37.83 | 0.00 |
| ins | moss | pyc1expf | L2k4-any | True | 38.68 | -0.04 | 37.83 | 0.00 |
| ins | moss | pyc1expf | L2k4-same-nd0.3 | True | 38.72 | 0.00 | 37.85 | 0.02 |
| ins | moss | pyc1expf | L2k4-same-nd0.5 | True | 38.75 | 0.03 | 37.88 | 0.05 |
| ins | moss | py31pf | L0.5k2-same | False | 55.66 | 16.94 | 54.97 | 17.14 |
| ins | moss | py31pf | L0.5k2-any | False | 39.97 | 1.24 | 38.70 | 0.86 |
| ins | moss | py31pf | L0.5k2-same-nd0.3 | False | 42.72 | 4.00 | 40.27 | 2.44 |
| ins | moss | py31pf | L0.5k2-same-nd0.5 | False | 45.02 | 6.29 | 41.99 | 4.16 |
| ins | moss | py31pf | L0.5k4-same | False | 53.27 | 14.55 | 52.95 | 15.11 |
| ins | moss | py31pf | L0.5k4-any | False | 39.18 | 0.46 | 38.16 | 0.33 |
| ins | moss | py31pf | L0.5k4-same-nd0.3 | False | 41.52 | 2.79 | 39.31 | 1.48 |
| ins | moss | py31pf | L0.5k4-same-nd0.5 | False | 43.55 | 4.83 | 40.84 | 3.00 |
| ins | moss | py31pf | L1k2-same | False | 52.31 | 13.59 | 52.30 | 14.47 |
| ins | moss | py31pf | L1k2-any | False | 39.15 | 0.42 | 38.14 | 0.31 |
| ins | moss | py31pf | L1k2-same-nd0.3 | False | 41.15 | 2.43 | 39.15 | 1.32 |
| ins | moss | py31pf | L1k2-same-nd0.5 | False | 43.11 | 4.39 | 40.56 | 2.73 |
| ins | moss | py31pf | L1k4-same | False | 52.07 | 13.34 | 52.14 | 14.31 |
| ins | moss | py31pf | L1k4-any | False | 39.09 | 0.37 | 38.09 | 0.26 |
| ins | moss | py31pf | L1k4-same-nd0.3 | False | 41.03 | 2.31 | 39.08 | 1.24 |
| ins | moss | py31pf | L1k4-same-nd0.5 | False | 42.95 | 4.23 | 40.45 | 2.62 |
| ins | moss | py31pf | L2k2-same | False | 47.09 | 8.37 | 48.15 | 10.32 |
| ins | moss | py31pf | L2k2-any | False | 38.85 | 0.13 | 37.90 | 0.07 |
| ins | moss | py31pf | L2k2-same-nd0.3 | False | 39.63 | 0.91 | 38.25 | 0.42 |
| ins | moss | py31pf | L2k2-same-nd0.5 | False | 40.84 | 2.12 | 39.19 | 1.36 |
| ins | moss | py31pf | L2k4-same | False | 47.09 | 8.37 | 48.14 | 10.31 |
| ins | moss | py31pf | L2k4-any | False | 38.85 | 0.13 | 37.90 | 0.07 |
| ins | moss | py31pf | L2k4-same-nd0.3 | False | 39.63 | 0.91 | 38.25 | 0.41 |
| ins | moss | py31pf | L2k4-same-nd0.5 | False | 40.84 | 2.12 | 39.19 | 1.35 |
| ins | moss | py31pf | L0.5k2-same | True | 41.02 | 2.30 | 39.68 | 1.84 |
| ins | moss | py31pf | L0.5k2-any | True | 38.95 | 0.23 | 37.98 | 0.14 |
| ins | moss | py31pf | L0.5k2-same-nd0.3 | True | 39.69 | 0.97 | 38.35 | 0.52 |
| ins | moss | py31pf | L0.5k2-same-nd0.5 | True | 39.90 | 1.18 | 38.57 | 0.74 |
| ins | moss | py31pf | L0.5k4-same | True | 40.46 | 1.74 | 39.27 | 1.44 |
| ins | moss | py31pf | L0.5k4-any | True | 38.72 | 0.00 | 37.89 | 0.06 |
| ins | moss | py31pf | L0.5k4-same-nd0.3 | True | 39.37 | 0.65 | 38.12 | 0.29 |
| ins | moss | py31pf | L0.5k4-same-nd0.5 | True | 39.54 | 0.82 | 38.34 | 0.51 |
| ins | moss | py31pf | L1k2-same | True | 40.22 | 1.50 | 39.15 | 1.32 |
| ins | moss | py31pf | L1k2-any | True | 38.70 | -0.02 | 37.89 | 0.06 |
| ins | moss | py31pf | L1k2-same-nd0.3 | True | 39.27 | 0.54 | 38.06 | 0.22 |
| ins | moss | py31pf | L1k2-same-nd0.5 | True | 39.43 | 0.71 | 38.25 | 0.42 |
| ins | moss | py31pf | L1k4-same | True | 40.21 | 1.48 | 39.11 | 1.28 |
| ins | moss | py31pf | L1k4-any | True | 38.70 | -0.02 | 37.88 | 0.04 |
| ins | moss | py31pf | L1k4-same-nd0.3 | True | 39.26 | 0.54 | 38.04 | 0.21 |
| ins | moss | py31pf | L1k4-same-nd0.5 | True | 39.41 | 0.69 | 38.23 | 0.40 |
| ins | moss | py31pf | L2k2-same | True | 39.26 | 0.54 | 38.55 | 0.72 |
| ins | moss | py31pf | L2k2-any | True | 38.69 | -0.04 | 37.83 | 0.00 |
| ins | moss | py31pf | L2k2-same-nd0.3 | True | 38.93 | 0.21 | 37.82 | -0.01 |
| ins | moss | py31pf | L2k2-same-nd0.5 | True | 39.05 | 0.33 | 37.96 | 0.13 |
| ins | moss | py31pf | L2k4-same | True | 39.26 | 0.54 | 38.55 | 0.72 |
| ins | moss | py31pf | L2k4-any | True | 38.69 | -0.04 | 37.83 | 0.00 |
| ins | moss | py31pf | L2k4-same-nd0.3 | True | 38.93 | 0.21 | 37.82 | -0.01 |
| ins | moss | py31pf | L2k4-same-nd0.5 | True | 39.05 | 0.33 | 37.96 | 0.13 |
| ins | moss | vv1trunc | L0.5k2-same | False | 39.13 | 0.41 | 44.26 | 6.43 |
| ins | moss | vv1trunc | L0.5k2-any | False | 38.89 | 0.17 | 38.94 | 1.11 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.3 | False | 38.97 | 0.25 | 39.58 | 1.75 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.5 | False | 38.97 | 0.25 | 40.32 | 2.49 |
| ins | moss | vv1trunc | L0.5k4-same | False | 39.04 | 0.31 | 43.32 | 5.49 |
| ins | moss | vv1trunc | L0.5k4-any | False | 38.80 | 0.08 | 38.33 | 0.50 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.3 | False | 38.89 | 0.17 | 38.93 | 1.09 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.5 | False | 38.89 | 0.17 | 39.58 | 1.75 |
| ins | moss | vv1trunc | L1k2-same | False | 39.00 | 0.27 | 42.99 | 5.16 |
| ins | moss | vv1trunc | L1k2-any | False | 38.78 | 0.06 | 38.08 | 0.25 |
| ins | moss | vv1trunc | L1k2-same-nd0.3 | False | 38.86 | 0.14 | 38.62 | 0.79 |
| ins | moss | vv1trunc | L1k2-same-nd0.5 | False | 38.86 | 0.14 | 39.28 | 1.45 |
| ins | moss | vv1trunc | L1k4-same | False | 39.00 | 0.27 | 42.94 | 5.11 |
| ins | moss | vv1trunc | L1k4-any | False | 38.78 | 0.06 | 38.05 | 0.22 |
| ins | moss | vv1trunc | L1k4-same-nd0.3 | False | 38.86 | 0.14 | 38.60 | 0.77 |
| ins | moss | vv1trunc | L1k4-same-nd0.5 | False | 38.86 | 0.14 | 39.25 | 1.42 |
| ins | moss | vv1trunc | L2k2-same | False | 38.89 | 0.17 | 41.79 | 3.96 |
| ins | moss | vv1trunc | L2k2-any | False | 38.74 | 0.02 | 37.86 | 0.03 |
| ins | moss | vv1trunc | L2k2-same-nd0.3 | False | 38.78 | 0.06 | 38.14 | 0.30 |
| ins | moss | vv1trunc | L2k2-same-nd0.5 | False | 38.78 | 0.06 | 38.68 | 0.85 |
| ins | moss | vv1trunc | L2k4-same | False | 38.89 | 0.17 | 41.79 | 3.96 |
| ins | moss | vv1trunc | L2k4-any | False | 38.74 | 0.02 | 37.86 | 0.03 |
| ins | moss | vv1trunc | L2k4-same-nd0.3 | False | 38.78 | 0.06 | 38.14 | 0.30 |
| ins | moss | vv1trunc | L2k4-same-nd0.5 | False | 38.78 | 0.06 | 38.68 | 0.85 |
| ins | moss | vv1trunc | L0.5k2-same-new | False | 39.20 | 0.48 | 44.26 | 6.43 |
| ins | moss | vv1trunc | L0.5k2-same-amax | False | 39.13 | 0.41 | 44.30 | 6.47 |
| ins | moss | vv1trunc | L0.5k2-any-new | False | 38.89 | 0.17 | 38.94 | 1.11 |
| ins | moss | vv1trunc | L0.5k2-any-amax | False | 38.89 | 0.17 | 38.94 | 1.11 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.3-new | False | 38.97 | 0.25 | 39.58 | 1.75 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.3-amax | False | 38.97 | 0.25 | 39.58 | 1.75 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.5-new | False | 38.99 | 0.26 | 40.32 | 2.49 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.5-amax | False | 38.97 | 0.25 | 40.31 | 2.48 |
| ins | moss | vv1trunc | L0.5k4-same-new | False | 39.08 | 0.36 | 43.32 | 5.49 |
| ins | moss | vv1trunc | L0.5k4-same-amax | False | 39.04 | 0.31 | 43.36 | 5.53 |
| ins | moss | vv1trunc | L0.5k4-any-new | False | 38.80 | 0.08 | 38.33 | 0.50 |
| ins | moss | vv1trunc | L0.5k4-any-amax | False | 38.80 | 0.08 | 38.33 | 0.50 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.3-new | False | 38.89 | 0.17 | 38.93 | 1.09 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.3-amax | False | 38.89 | 0.17 | 38.93 | 1.09 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.5-new | False | 38.89 | 0.17 | 39.58 | 1.75 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.5-amax | False | 38.89 | 0.17 | 39.57 | 1.74 |
| ins | moss | vv1trunc | L1k2-same-new | False | 39.04 | 0.31 | 42.99 | 5.16 |
| ins | moss | vv1trunc | L1k2-same-amax | False | 39.00 | 0.27 | 43.02 | 5.19 |
| ins | moss | vv1trunc | L1k2-any-new | False | 38.78 | 0.06 | 38.08 | 0.25 |
| ins | moss | vv1trunc | L1k2-any-amax | False | 38.78 | 0.06 | 38.08 | 0.25 |
| ins | moss | vv1trunc | L1k2-same-nd0.3-new | False | 38.86 | 0.14 | 38.62 | 0.79 |
| ins | moss | vv1trunc | L1k2-same-nd0.3-amax | False | 38.86 | 0.14 | 38.62 | 0.79 |
| ins | moss | vv1trunc | L1k2-same-nd0.5-new | False | 38.86 | 0.14 | 39.28 | 1.45 |
| ins | moss | vv1trunc | L1k2-same-nd0.5-amax | False | 38.86 | 0.14 | 39.27 | 1.44 |
| ins | moss | vv1trunc | L1k4-same-new | False | 39.02 | 0.30 | 42.94 | 5.11 |
| ins | moss | vv1trunc | L1k4-same-amax | False | 39.00 | 0.27 | 42.97 | 5.14 |
| ins | moss | vv1trunc | L1k4-any-new | False | 38.78 | 0.06 | 38.05 | 0.22 |
| ins | moss | vv1trunc | L1k4-any-amax | False | 38.78 | 0.06 | 38.05 | 0.22 |
| ins | moss | vv1trunc | L1k4-same-nd0.3-new | False | 38.86 | 0.14 | 38.60 | 0.77 |
| ins | moss | vv1trunc | L1k4-same-nd0.3-amax | False | 38.86 | 0.14 | 38.60 | 0.77 |
| ins | moss | vv1trunc | L1k4-same-nd0.5-new | False | 38.86 | 0.14 | 39.25 | 1.42 |
| ins | moss | vv1trunc | L1k4-same-nd0.5-amax | False | 38.86 | 0.14 | 39.24 | 1.41 |
| ins | moss | vv1trunc | L2k2-same-new | False | 38.89 | 0.17 | 41.79 | 3.96 |
| ins | moss | vv1trunc | L2k2-same-amax | False | 38.89 | 0.17 | 41.79 | 3.95 |
| ins | moss | vv1trunc | L2k2-any-new | False | 38.74 | 0.02 | 37.86 | 0.03 |
| ins | moss | vv1trunc | L2k2-any-amax | False | 38.74 | 0.02 | 37.86 | 0.03 |
| ins | moss | vv1trunc | L2k2-same-nd0.3-new | False | 38.78 | 0.06 | 38.14 | 0.30 |
| ins | moss | vv1trunc | L2k2-same-nd0.3-amax | False | 38.78 | 0.06 | 38.14 | 0.30 |
| ins | moss | vv1trunc | L2k2-same-nd0.5-new | False | 38.78 | 0.06 | 38.68 | 0.85 |
| ins | moss | vv1trunc | L2k2-same-nd0.5-amax | False | 38.78 | 0.06 | 38.67 | 0.84 |
| ins | moss | vv1trunc | L2k4-same-new | False | 38.89 | 0.17 | 41.79 | 3.96 |
| ins | moss | vv1trunc | L2k4-same-amax | False | 38.89 | 0.17 | 41.79 | 3.95 |
| ins | moss | vv1trunc | L2k4-any-new | False | 38.74 | 0.02 | 37.86 | 0.03 |
| ins | moss | vv1trunc | L2k4-any-amax | False | 38.74 | 0.02 | 37.86 | 0.03 |
| ins | moss | vv1trunc | L2k4-same-nd0.3-new | False | 38.78 | 0.06 | 38.14 | 0.30 |
| ins | moss | vv1trunc | L2k4-same-nd0.3-amax | False | 38.78 | 0.06 | 38.14 | 0.30 |
| ins | moss | vv1trunc | L2k4-same-nd0.5-new | False | 38.78 | 0.06 | 38.68 | 0.85 |
| ins | moss | vv1trunc | L2k4-same-nd0.5-amax | False | 38.78 | 0.06 | 38.67 | 0.84 |
| ins | moss | vv1trunc | L0.5k2-same | True | 38.87 | 0.14 | 38.91 | 1.08 |
| ins | moss | vv1trunc | L0.5k2-any | True | 38.82 | 0.10 | 38.07 | 0.23 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.3 | True | 38.86 | 0.14 | 38.26 | 0.43 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.5 | True | 38.86 | 0.14 | 38.42 | 0.59 |
| ins | moss | vv1trunc | L0.5k4-same | True | 38.81 | 0.09 | 38.69 | 0.86 |
| ins | moss | vv1trunc | L0.5k4-any | True | 38.77 | 0.04 | 37.97 | 0.14 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.3 | True | 38.81 | 0.08 | 38.14 | 0.31 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.5 | True | 38.81 | 0.08 | 38.29 | 0.46 |
| ins | moss | vv1trunc | L1k2-same | True | 38.79 | 0.07 | 38.55 | 0.72 |
| ins | moss | vv1trunc | L1k2-any | True | 38.74 | 0.02 | 37.90 | 0.07 |
| ins | moss | vv1trunc | L1k2-same-nd0.3 | True | 38.79 | 0.07 | 38.03 | 0.20 |
| ins | moss | vv1trunc | L1k2-same-nd0.5 | True | 38.79 | 0.07 | 38.17 | 0.34 |
| ins | moss | vv1trunc | L1k4-same | True | 38.79 | 0.07 | 38.55 | 0.72 |
| ins | moss | vv1trunc | L1k4-any | True | 38.74 | 0.02 | 37.90 | 0.07 |
| ins | moss | vv1trunc | L1k4-same-nd0.3 | True | 38.79 | 0.07 | 38.03 | 0.20 |
| ins | moss | vv1trunc | L1k4-same-nd0.5 | True | 38.79 | 0.07 | 38.17 | 0.34 |
| ins | moss | vv1trunc | L2k2-same | True | 38.74 | 0.02 | 38.32 | 0.48 |
| ins | moss | vv1trunc | L2k2-any | True | 38.74 | 0.02 | 37.83 | 0.00 |
| ins | moss | vv1trunc | L2k2-same-nd0.3 | True | 38.74 | 0.02 | 37.91 | 0.08 |
| ins | moss | vv1trunc | L2k2-same-nd0.5 | True | 38.74 | 0.02 | 38.01 | 0.18 |
| ins | moss | vv1trunc | L2k4-same | True | 38.74 | 0.02 | 38.32 | 0.48 |
| ins | moss | vv1trunc | L2k4-any | True | 38.74 | 0.02 | 37.83 | 0.00 |
| ins | moss | vv1trunc | L2k4-same-nd0.3 | True | 38.74 | 0.02 | 37.91 | 0.08 |
| ins | moss | vv1trunc | L2k4-same-nd0.5 | True | 38.74 | 0.02 | 38.01 | 0.18 |
| ins | moss | vv1trunc | L0.5k2-same-amax | True | 38.87 | 0.14 | 38.91 | 1.08 |
| ins | moss | vv1trunc | L0.5k2-any-amax | True | 38.82 | 0.10 | 38.07 | 0.23 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.3-amax | True | 38.86 | 0.14 | 38.26 | 0.43 |
| ins | moss | vv1trunc | L0.5k2-same-nd0.5-amax | True | 38.86 | 0.14 | 38.42 | 0.59 |
| ins | moss | vv1trunc | L0.5k4-same-amax | True | 38.81 | 0.09 | 38.69 | 0.86 |
| ins | moss | vv1trunc | L0.5k4-any-amax | True | 38.77 | 0.04 | 37.97 | 0.14 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.3-amax | True | 38.81 | 0.08 | 38.14 | 0.31 |
| ins | moss | vv1trunc | L0.5k4-same-nd0.5-amax | True | 38.81 | 0.08 | 38.29 | 0.46 |
| ins | moss | vv1trunc | L1k2-same-amax | True | 38.79 | 0.07 | 38.55 | 0.72 |
| ins | moss | vv1trunc | L1k2-any-amax | True | 38.74 | 0.02 | 37.90 | 0.07 |
| ins | moss | vv1trunc | L1k2-same-nd0.3-amax | True | 38.79 | 0.07 | 38.03 | 0.20 |
| ins | moss | vv1trunc | L1k2-same-nd0.5-amax | True | 38.79 | 0.07 | 38.17 | 0.34 |
| ins | moss | vv1trunc | L1k4-same-amax | True | 38.79 | 0.07 | 38.55 | 0.72 |
| ins | moss | vv1trunc | L1k4-any-amax | True | 38.74 | 0.02 | 37.90 | 0.07 |
| ins | moss | vv1trunc | L1k4-same-nd0.3-amax | True | 38.79 | 0.07 | 38.03 | 0.20 |
| ins | moss | vv1trunc | L1k4-same-nd0.5-amax | True | 38.79 | 0.07 | 38.17 | 0.34 |
| ins | moss | vv1trunc | L2k2-same-amax | True | 38.74 | 0.02 | 38.32 | 0.48 |
| ins | moss | vv1trunc | L2k2-any-amax | True | 38.74 | 0.02 | 37.83 | 0.00 |
| ins | moss | vv1trunc | L2k2-same-nd0.3-amax | True | 38.74 | 0.02 | 37.91 | 0.08 |
| ins | moss | vv1trunc | L2k2-same-nd0.5-amax | True | 38.74 | 0.02 | 38.01 | 0.18 |
| ins | moss | vv1trunc | L2k4-same-amax | True | 38.74 | 0.02 | 38.32 | 0.48 |
| ins | moss | vv1trunc | L2k4-any-amax | True | 38.74 | 0.02 | 37.83 | 0.00 |
| ins | moss | vv1trunc | L2k4-same-nd0.3-amax | True | 38.74 | 0.02 | 37.91 | 0.08 |
| ins | moss | vv1trunc | L2k4-same-nd0.5-amax | True | 38.74 | 0.02 | 38.01 | 0.18 |
| reasg | moss | vv1trunc | none | False | 39.00 | 0.28 | 45.68 | 7.85 |
| reasg | moss | vv1trunc | emb0 | False | 38.73 | 0.00 | 38.21 | 0.38 |
| reasg | moss | vv1trunc | emb05 | False | 38.73 | 0.00 | 38.36 | 0.53 |
| ins | moss | vv2 | L0.5k2-same | False | 51.61 | 12.89 | 45.26 | 7.43 |
| ins | moss | vv2 | L0.5k2-any | False | 40.61 | 1.89 | 38.93 | 1.09 |
| ins | moss | vv2 | L0.5k2-same-nd0.3 | False | 41.69 | 2.97 | 39.86 | 2.03 |
| ins | moss | vv2 | L0.5k2-same-nd0.5 | False | 43.71 | 4.98 | 40.59 | 2.76 |
| ins | moss | vv2 | L0.5k4-same | False | 50.32 | 11.60 | 43.99 | 6.16 |
| ins | moss | vv2 | L0.5k4-any | False | 39.50 | 0.77 | 38.31 | 0.48 |
| ins | moss | vv2 | L0.5k4-same-nd0.3 | False | 40.86 | 2.14 | 39.07 | 1.24 |
| ins | moss | vv2 | L0.5k4-same-nd0.5 | False | 42.84 | 4.11 | 39.75 | 1.92 |
| ins | moss | vv2 | L1k2-same | False | 50.27 | 11.54 | 43.66 | 5.83 |
| ins | moss | vv2 | L1k2-any | False | 39.33 | 0.60 | 38.09 | 0.25 |
| ins | moss | vv2 | L1k2-same-nd0.3 | False | 40.78 | 2.06 | 38.88 | 1.04 |
| ins | moss | vv2 | L1k2-same-nd0.5 | False | 42.76 | 4.03 | 39.54 | 1.71 |
| ins | moss | vv2 | L1k4-same | False | 50.05 | 11.33 | 43.49 | 5.66 |
| ins | moss | vv2 | L1k4-any | False | 39.23 | 0.51 | 38.05 | 0.22 |
| ins | moss | vv2 | L1k4-same-nd0.3 | False | 40.65 | 1.92 | 38.80 | 0.97 |
| ins | moss | vv2 | L1k4-same-nd0.5 | False | 42.62 | 3.90 | 39.46 | 1.63 |
| ins | moss | vv2 | L2k2-same | False | 48.30 | 9.58 | 41.53 | 3.70 |
| ins | moss | vv2 | L2k2-any | False | 38.74 | 0.01 | 37.86 | 0.03 |
| ins | moss | vv2 | L2k2-same-nd0.3 | False | 39.83 | 1.11 | 38.14 | 0.30 |
| ins | moss | vv2 | L2k2-same-nd0.5 | False | 41.54 | 2.82 | 38.58 | 0.75 |
| ins | moss | vv2 | L2k4-same | False | 48.27 | 9.55 | 41.52 | 3.68 |
| ins | moss | vv2 | L2k4-any | False | 38.72 | -0.01 | 37.85 | 0.02 |
| ins | moss | vv2 | L2k4-same-nd0.3 | False | 39.81 | 1.09 | 38.12 | 0.29 |
| ins | moss | vv2 | L2k4-same-nd0.5 | False | 41.53 | 2.81 | 38.57 | 0.74 |
| ins | moss | vv2 | L0.5k2-same-new | False | 51.82 | 13.09 | 45.26 | 7.43 |
| ins | moss | vv2 | L0.5k2-same-amax | False | 51.72 | 13.00 | 45.26 | 7.43 |
| ins | moss | vv2 | L0.5k2-any-new | False | 40.62 | 1.90 | 38.93 | 1.09 |
| ins | moss | vv2 | L0.5k2-any-amax | False | 40.62 | 1.90 | 38.93 | 1.09 |
| ins | moss | vv2 | L0.5k2-same-nd0.3-new | False | 41.80 | 3.07 | 39.86 | 2.03 |
| ins | moss | vv2 | L0.5k2-same-nd0.3-amax | False | 41.80 | 3.07 | 39.86 | 2.03 |
| ins | moss | vv2 | L0.5k2-same-nd0.5-new | False | 43.81 | 5.09 | 40.59 | 2.76 |
| ins | moss | vv2 | L0.5k2-same-nd0.5-amax | False | 43.81 | 5.09 | 40.59 | 2.76 |
| ins | moss | vv2 | L0.5k4-same-new | False | 50.50 | 11.78 | 43.99 | 6.16 |
| ins | moss | vv2 | L0.5k4-same-amax | False | 50.42 | 11.69 | 43.99 | 6.16 |
| ins | moss | vv2 | L0.5k4-any-new | False | 39.50 | 0.77 | 38.31 | 0.48 |
| ins | moss | vv2 | L0.5k4-any-amax | False | 39.50 | 0.77 | 38.31 | 0.48 |
| ins | moss | vv2 | L0.5k4-same-nd0.3-new | False | 40.96 | 2.24 | 39.07 | 1.24 |
| ins | moss | vv2 | L0.5k4-same-nd0.3-amax | False | 40.96 | 2.24 | 39.07 | 1.24 |
| ins | moss | vv2 | L0.5k4-same-nd0.5-new | False | 42.93 | 4.21 | 39.75 | 1.92 |
| ins | moss | vv2 | L0.5k4-same-nd0.5-amax | False | 42.93 | 4.21 | 39.75 | 1.92 |
| ins | moss | vv2 | L1k2-same-new | False | 50.44 | 11.71 | 43.66 | 5.83 |
| ins | moss | vv2 | L1k2-same-amax | False | 50.36 | 11.64 | 43.66 | 5.83 |
| ins | moss | vv2 | L1k2-any-new | False | 39.33 | 0.60 | 38.09 | 0.25 |
| ins | moss | vv2 | L1k2-any-amax | False | 39.33 | 0.60 | 38.09 | 0.25 |
| ins | moss | vv2 | L1k2-same-nd0.3-new | False | 40.88 | 2.15 | 38.88 | 1.04 |
| ins | moss | vv2 | L1k2-same-nd0.3-amax | False | 40.88 | 2.15 | 38.88 | 1.04 |
| ins | moss | vv2 | L1k2-same-nd0.5-new | False | 42.85 | 4.13 | 39.54 | 1.71 |
| ins | moss | vv2 | L1k2-same-nd0.5-amax | False | 42.85 | 4.13 | 39.54 | 1.71 |
| ins | moss | vv2 | L1k4-same-new | False | 50.22 | 11.50 | 43.49 | 5.66 |
| ins | moss | vv2 | L1k4-same-amax | False | 50.15 | 11.43 | 43.49 | 5.66 |
| ins | moss | vv2 | L1k4-any-new | False | 39.23 | 0.51 | 38.05 | 0.22 |
| ins | moss | vv2 | L1k4-any-amax | False | 39.23 | 0.51 | 38.05 | 0.22 |
| ins | moss | vv2 | L1k4-same-nd0.3-new | False | 40.74 | 2.02 | 38.80 | 0.97 |
| ins | moss | vv2 | L1k4-same-nd0.3-amax | False | 40.74 | 2.02 | 38.80 | 0.97 |
| ins | moss | vv2 | L1k4-same-nd0.5-new | False | 42.72 | 4.00 | 39.46 | 1.63 |
| ins | moss | vv2 | L1k4-same-nd0.5-amax | False | 42.72 | 4.00 | 39.46 | 1.63 |
| ins | moss | vv2 | L2k2-same-new | False | 48.44 | 9.72 | 41.53 | 3.70 |
| ins | moss | vv2 | L2k2-same-amax | False | 48.37 | 9.64 | 41.53 | 3.70 |
| ins | moss | vv2 | L2k2-any-new | False | 38.74 | 0.01 | 37.86 | 0.03 |
| ins | moss | vv2 | L2k2-any-amax | False | 38.74 | 0.01 | 37.86 | 0.03 |
| ins | moss | vv2 | L2k2-same-nd0.3-new | False | 39.89 | 1.17 | 38.14 | 0.30 |
| ins | moss | vv2 | L2k2-same-nd0.3-amax | False | 39.89 | 1.17 | 38.14 | 0.30 |
| ins | moss | vv2 | L2k2-same-nd0.5-new | False | 41.61 | 2.88 | 38.58 | 0.75 |
| ins | moss | vv2 | L2k2-same-nd0.5-amax | False | 41.61 | 2.88 | 38.58 | 0.75 |
| ins | moss | vv2 | L2k4-same-new | False | 48.41 | 9.68 | 41.52 | 3.68 |
| ins | moss | vv2 | L2k4-same-amax | False | 48.33 | 9.61 | 41.52 | 3.68 |
| ins | moss | vv2 | L2k4-any-new | False | 38.72 | -0.01 | 37.85 | 0.02 |
| ins | moss | vv2 | L2k4-any-amax | False | 38.72 | -0.01 | 37.85 | 0.02 |
| ins | moss | vv2 | L2k4-same-nd0.3-new | False | 39.88 | 1.15 | 38.12 | 0.29 |
| ins | moss | vv2 | L2k4-same-nd0.3-amax | False | 39.88 | 1.15 | 38.12 | 0.29 |
| ins | moss | vv2 | L2k4-same-nd0.5-new | False | 41.59 | 2.87 | 38.57 | 0.74 |
| ins | moss | vv2 | L2k4-same-nd0.5-amax | False | 41.59 | 2.87 | 38.57 | 0.74 |
| ins | moss | vv2 | L0.5k2-same | True | 39.50 | 0.77 | 38.37 | 0.53 |
| ins | moss | vv2 | L0.5k2-any | True | 38.98 | 0.26 | 38.02 | 0.19 |
| ins | moss | vv2 | L0.5k2-same-nd0.3 | True | 39.16 | 0.44 | 38.22 | 0.38 |
| ins | moss | vv2 | L0.5k2-same-nd0.5 | True | 39.26 | 0.54 | 38.25 | 0.42 |
| ins | moss | vv2 | L0.5k4-same | True | 39.24 | 0.52 | 38.09 | 0.26 |
| ins | moss | vv2 | L0.5k4-any | True | 38.79 | 0.07 | 37.92 | 0.09 |
| ins | moss | vv2 | L0.5k4-same-nd0.3 | True | 38.99 | 0.27 | 38.05 | 0.22 |
| ins | moss | vv2 | L0.5k4-same-nd0.5 | True | 39.08 | 0.36 | 38.08 | 0.25 |
| ins | moss | vv2 | L1k2-same | True | 39.22 | 0.50 | 37.99 | 0.16 |
| ins | moss | vv2 | L1k2-any | True | 38.74 | 0.02 | 37.85 | 0.02 |
| ins | moss | vv2 | L1k2-same-nd0.3 | True | 38.96 | 0.23 | 37.95 | 0.12 |
| ins | moss | vv2 | L1k2-same-nd0.5 | True | 39.05 | 0.33 | 37.97 | 0.14 |
| ins | moss | vv2 | L1k4-same | True | 39.21 | 0.49 | 37.96 | 0.13 |
| ins | moss | vv2 | L1k4-any | True | 38.72 | -0.00 | 37.84 | 0.01 |
| ins | moss | vv2 | L1k4-same-nd0.3 | True | 38.94 | 0.22 | 37.94 | 0.11 |
| ins | moss | vv2 | L1k4-same-nd0.5 | True | 39.04 | 0.32 | 37.96 | 0.13 |
| ins | moss | vv2 | L2k2-same | True | 38.88 | 0.16 | 37.77 | -0.06 |
| ins | moss | vv2 | L2k2-any | True | 38.70 | -0.02 | 37.83 | 0.00 |
| ins | moss | vv2 | L2k2-same-nd0.3 | True | 38.76 | 0.04 | 37.84 | 0.01 |
| ins | moss | vv2 | L2k2-same-nd0.5 | True | 38.82 | 0.10 | 37.84 | 0.01 |
| ins | moss | vv2 | L2k4-same | True | 38.88 | 0.16 | 37.77 | -0.06 |
| ins | moss | vv2 | L2k4-any | True | 38.70 | -0.02 | 37.83 | 0.00 |
| ins | moss | vv2 | L2k4-same-nd0.3 | True | 38.76 | 0.04 | 37.84 | 0.01 |
| ins | moss | vv2 | L2k4-same-nd0.5 | True | 38.82 | 0.10 | 37.84 | 0.01 |
| ins | moss | vv2 | L0.5k2-same-amax | True | 39.50 | 0.77 | 38.37 | 0.53 |
| ins | moss | vv2 | L0.5k2-any-amax | True | 38.98 | 0.26 | 38.02 | 0.19 |
| ins | moss | vv2 | L0.5k2-same-nd0.3-amax | True | 39.16 | 0.44 | 38.22 | 0.38 |
| ins | moss | vv2 | L0.5k2-same-nd0.5-amax | True | 39.26 | 0.54 | 38.25 | 0.42 |
| ins | moss | vv2 | L0.5k4-same-amax | True | 39.24 | 0.52 | 38.09 | 0.26 |
| ins | moss | vv2 | L0.5k4-any-amax | True | 38.79 | 0.07 | 37.92 | 0.09 |
| ins | moss | vv2 | L0.5k4-same-nd0.3-amax | True | 38.99 | 0.27 | 38.05 | 0.22 |
| ins | moss | vv2 | L0.5k4-same-nd0.5-amax | True | 39.08 | 0.36 | 38.08 | 0.25 |
| ins | moss | vv2 | L1k2-same-amax | True | 39.22 | 0.50 | 37.99 | 0.16 |
| ins | moss | vv2 | L1k2-any-amax | True | 38.74 | 0.02 | 37.85 | 0.02 |
| ins | moss | vv2 | L1k2-same-nd0.3-amax | True | 38.96 | 0.23 | 37.95 | 0.12 |
| ins | moss | vv2 | L1k2-same-nd0.5-amax | True | 39.05 | 0.33 | 37.97 | 0.14 |
| ins | moss | vv2 | L1k4-same-amax | True | 39.21 | 0.49 | 37.96 | 0.13 |
| ins | moss | vv2 | L1k4-any-amax | True | 38.72 | -0.00 | 37.84 | 0.01 |
| ins | moss | vv2 | L1k4-same-nd0.3-amax | True | 38.94 | 0.22 | 37.94 | 0.11 |
| ins | moss | vv2 | L1k4-same-nd0.5-amax | True | 39.04 | 0.32 | 37.96 | 0.13 |
| ins | moss | vv2 | L2k2-same-amax | True | 38.88 | 0.16 | 37.77 | -0.06 |
| ins | moss | vv2 | L2k2-any-amax | True | 38.70 | -0.02 | 37.83 | 0.00 |
| ins | moss | vv2 | L2k2-same-nd0.3-amax | True | 38.76 | 0.04 | 37.84 | 0.01 |
| ins | moss | vv2 | L2k2-same-nd0.5-amax | True | 38.82 | 0.10 | 37.84 | 0.01 |
| ins | moss | vv2 | L2k4-same-amax | True | 38.88 | 0.16 | 37.77 | -0.06 |
| ins | moss | vv2 | L2k4-any-amax | True | 38.70 | -0.02 | 37.83 | 0.00 |
| ins | moss | vv2 | L2k4-same-nd0.3-amax | True | 38.76 | 0.04 | 37.84 | 0.01 |
| ins | moss | vv2 | L2k4-same-nd0.5-amax | True | 38.82 | 0.10 | 37.84 | 0.01 |
| reasg | moss | vv2 | none | False | 49.41 | 10.69 | 42.76 | 4.93 |
| reasg | moss | vv2 | emb0 | False | 37.89 | -0.83 | 38.18 | 0.34 |
| reasg | moss | vv2 | emb05 | False | 38.21 | -0.51 | 38.59 | 0.76 |
| ins | moss | ss2s1 | L0.5k2-same | False | 44.73 | 6.01 | 40.34 | 2.51 |
| ins | moss | ss2s1 | L0.5k2-any | False | 38.77 | 0.04 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.3 | False | 39.16 | 0.43 | 38.03 | 0.20 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.5 | False | 39.39 | 0.67 | 38.11 | 0.28 |
| ins | moss | ss2s1 | L0.5k4-same | False | 43.70 | 4.98 | 39.87 | 2.04 |
| ins | moss | ss2s1 | L0.5k4-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.3 | False | 38.82 | 0.09 | 37.93 | 0.10 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.5 | False | 38.99 | 0.26 | 37.96 | 0.13 |
| ins | moss | ss2s1 | L1k2-same | False | 43.09 | 4.37 | 39.57 | 1.74 |
| ins | moss | ss2s1 | L1k2-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k2-same-nd0.3 | False | 38.72 | -0.00 | 37.93 | 0.10 |
| ins | moss | ss2s1 | L1k2-same-nd0.5 | False | 38.87 | 0.15 | 37.96 | 0.13 |
| ins | moss | ss2s1 | L1k4-same | False | 43.01 | 4.28 | 39.57 | 1.73 |
| ins | moss | ss2s1 | L1k4-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k4-same-nd0.3 | False | 38.72 | -0.00 | 37.93 | 0.10 |
| ins | moss | ss2s1 | L1k4-same-nd0.5 | False | 38.87 | 0.15 | 37.96 | 0.13 |
| ins | moss | ss2s1 | L2k2-same | False | 40.70 | 1.98 | 38.24 | 0.41 |
| ins | moss | ss2s1 | L2k2-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k2-same-nd0.3 | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k2-same-nd0.5 | False | 38.69 | -0.03 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k4-same | False | 40.70 | 1.98 | 38.24 | 0.41 |
| ins | moss | ss2s1 | L2k4-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k4-same-nd0.3 | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k4-same-nd0.5 | False | 38.69 | -0.03 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L0.5k2-same-new | False | 44.84 | 6.12 | 40.61 | 2.78 |
| ins | moss | ss2s1 | L0.5k2-same-amax | False | 43.65 | 4.93 | 40.52 | 2.69 |
| ins | moss | ss2s1 | L0.5k2-any-new | False | 38.77 | 0.04 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k2-any-amax | False | 38.76 | 0.04 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.3-new | False | 39.15 | 0.43 | 38.05 | 0.22 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.3-amax | False | 39.33 | 0.61 | 38.06 | 0.23 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.5-new | False | 39.39 | 0.66 | 38.17 | 0.34 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.5-amax | False | 39.55 | 0.83 | 38.19 | 0.35 |
| ins | moss | ss2s1 | L0.5k4-same-new | False | 43.75 | 5.03 | 40.13 | 2.30 |
| ins | moss | ss2s1 | L0.5k4-same-amax | False | 42.37 | 3.65 | 40.05 | 2.22 |
| ins | moss | ss2s1 | L0.5k4-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k4-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.3-new | False | 38.81 | 0.09 | 37.95 | 0.12 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.3-amax | False | 39.00 | 0.28 | 37.96 | 0.13 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.5-new | False | 38.98 | 0.26 | 38.03 | 0.20 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.5-amax | False | 39.13 | 0.41 | 38.05 | 0.22 |
| ins | moss | ss2s1 | L1k2-same-new | False | 43.12 | 4.40 | 39.73 | 1.90 |
| ins | moss | ss2s1 | L1k2-same-amax | False | 41.90 | 3.18 | 39.75 | 1.92 |
| ins | moss | ss2s1 | L1k2-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k2-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k2-same-nd0.3-new | False | 38.72 | -0.00 | 37.93 | 0.10 |
| ins | moss | ss2s1 | L1k2-same-nd0.3-amax | False | 38.88 | 0.15 | 37.95 | 0.12 |
| ins | moss | ss2s1 | L1k2-same-nd0.5-new | False | 38.86 | 0.14 | 37.98 | 0.15 |
| ins | moss | ss2s1 | L1k2-same-nd0.5-amax | False | 38.99 | 0.27 | 38.03 | 0.20 |
| ins | moss | ss2s1 | L1k4-same-new | False | 43.03 | 4.31 | 39.72 | 1.89 |
| ins | moss | ss2s1 | L1k4-same-amax | False | 41.84 | 3.12 | 39.72 | 1.89 |
| ins | moss | ss2s1 | L1k4-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k4-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k4-same-nd0.3-new | False | 38.72 | -0.00 | 37.93 | 0.10 |
| ins | moss | ss2s1 | L1k4-same-nd0.3-amax | False | 38.88 | 0.15 | 37.95 | 0.12 |
| ins | moss | ss2s1 | L1k4-same-nd0.5-new | False | 38.86 | 0.14 | 37.98 | 0.15 |
| ins | moss | ss2s1 | L1k4-same-nd0.5-amax | False | 38.99 | 0.27 | 38.03 | 0.20 |
| ins | moss | ss2s1 | L2k2-same-new | False | 40.64 | 1.92 | 38.30 | 0.47 |
| ins | moss | ss2s1 | L2k2-same-amax | False | 39.66 | 0.94 | 38.31 | 0.48 |
| ins | moss | ss2s1 | L2k2-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k2-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k2-same-nd0.3-new | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k2-same-nd0.3-amax | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k2-same-nd0.5-new | False | 38.69 | -0.03 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k2-same-nd0.5-amax | False | 38.69 | -0.03 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k4-same-new | False | 40.64 | 1.92 | 38.30 | 0.47 |
| ins | moss | ss2s1 | L2k4-same-amax | False | 39.66 | 0.94 | 38.31 | 0.48 |
| ins | moss | ss2s1 | L2k4-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k4-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k4-same-nd0.3-new | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k4-same-nd0.3-amax | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k4-same-nd0.5-new | False | 38.69 | -0.03 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L2k4-same-nd0.5-amax | False | 38.69 | -0.03 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L0.5k2-same | True | 39.06 | 0.34 | 37.75 | -0.08 |
| ins | moss | ss2s1 | L0.5k2-any | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.3 | True | 38.76 | 0.04 | 37.85 | 0.02 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.5 | True | 38.78 | 0.06 | 37.85 | 0.02 |
| ins | moss | ss2s1 | L0.5k4-same | True | 38.88 | 0.16 | 37.72 | -0.11 |
| ins | moss | ss2s1 | L0.5k4-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.3 | True | 38.66 | -0.06 | 37.81 | -0.02 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.5 | True | 38.69 | -0.03 | 37.81 | -0.02 |
| ins | moss | ss2s1 | L1k2-same | True | 38.79 | 0.07 | 37.73 | -0.10 |
| ins | moss | ss2s1 | L1k2-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k2-same-nd0.3 | True | 38.65 | -0.07 | 37.82 | -0.01 |
| ins | moss | ss2s1 | L1k2-same-nd0.5 | True | 38.68 | -0.04 | 37.83 | -0.00 |
| ins | moss | ss2s1 | L1k4-same | True | 38.79 | 0.07 | 37.72 | -0.11 |
| ins | moss | ss2s1 | L1k4-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k4-same-nd0.3 | True | 38.65 | -0.07 | 37.82 | -0.01 |
| ins | moss | ss2s1 | L1k4-same-nd0.5 | True | 38.68 | -0.04 | 37.83 | -0.00 |
| ins | moss | ss2s1 | L2k2-same | True | 38.61 | -0.12 | 37.66 | -0.17 |
| ins | moss | ss2s1 | L2k2-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k2-same-nd0.3 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k2-same-nd0.5 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k4-same | True | 38.61 | -0.12 | 37.66 | -0.17 |
| ins | moss | ss2s1 | L2k4-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k4-same-nd0.3 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k4-same-nd0.5 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k2-same-amax | True | 38.82 | 0.10 | 37.91 | 0.08 |
| ins | moss | ss2s1 | L0.5k2-any-amax | True | 38.72 | -0.01 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.3-amax | True | 38.76 | 0.04 | 37.84 | 0.01 |
| ins | moss | ss2s1 | L0.5k2-same-nd0.5-amax | True | 38.79 | 0.06 | 37.89 | 0.05 |
| ins | moss | ss2s1 | L0.5k4-same-amax | True | 38.63 | -0.09 | 37.84 | 0.01 |
| ins | moss | ss2s1 | L0.5k4-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.3-amax | True | 38.67 | -0.05 | 37.82 | -0.01 |
| ins | moss | ss2s1 | L0.5k4-same-nd0.5-amax | True | 38.70 | -0.03 | 37.87 | 0.04 |
| ins | moss | ss2s1 | L1k2-same-amax | True | 38.57 | -0.16 | 37.82 | -0.01 |
| ins | moss | ss2s1 | L1k2-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k2-same-nd0.3-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k2-same-nd0.5-amax | True | 38.68 | -0.04 | 37.89 | 0.05 |
| ins | moss | ss2s1 | L1k4-same-amax | True | 38.57 | -0.16 | 37.82 | -0.01 |
| ins | moss | ss2s1 | L1k4-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k4-same-nd0.3-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L1k4-same-nd0.5-amax | True | 38.68 | -0.04 | 37.89 | 0.05 |
| ins | moss | ss2s1 | L2k2-same-amax | True | 38.54 | -0.18 | 37.73 | -0.10 |
| ins | moss | ss2s1 | L2k2-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k2-same-nd0.3-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k2-same-nd0.5-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k4-same-amax | True | 38.54 | -0.18 | 37.73 | -0.10 |
| ins | moss | ss2s1 | L2k4-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k4-same-nd0.3-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2s1 | L2k4-same-nd0.5-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| reasg | moss | ss2s1 | none | False | 43.82 | 5.09 | 38.87 | 1.04 |
| reasg | moss | ss2s1 | emb0 | False | 38.81 | 0.09 | 38.09 | 0.26 |
| reasg | moss | ss2s1 | emb05 | False | 38.88 | 0.15 | 37.99 | 0.16 |
| ins | moss | ss2s2 | L0.5k2-same | False | 44.16 | 5.44 | 41.41 | 3.58 |
| ins | moss | ss2s2 | L0.5k2-any | False | 38.92 | 0.20 | 37.85 | 0.02 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.3 | False | 39.47 | 0.75 | 38.09 | 0.26 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.5 | False | 39.81 | 1.08 | 38.22 | 0.39 |
| ins | moss | ss2s2 | L0.5k4-same | False | 43.04 | 4.31 | 40.75 | 2.92 |
| ins | moss | ss2s2 | L0.5k4-any | False | 38.80 | 0.08 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.3 | False | 39.16 | 0.44 | 37.97 | 0.14 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.5 | False | 39.41 | 0.69 | 38.08 | 0.25 |
| ins | moss | ss2s2 | L1k2-same | False | 42.42 | 3.70 | 40.57 | 2.74 |
| ins | moss | ss2s2 | L1k2-any | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k2-same-nd0.3 | False | 38.99 | 0.26 | 37.97 | 0.13 |
| ins | moss | ss2s2 | L1k2-same-nd0.5 | False | 39.20 | 0.48 | 38.10 | 0.26 |
| ins | moss | ss2s2 | L1k4-same | False | 42.35 | 3.63 | 40.46 | 2.63 |
| ins | moss | ss2s2 | L1k4-any | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k4-same-nd0.3 | False | 38.98 | 0.26 | 37.94 | 0.11 |
| ins | moss | ss2s2 | L1k4-same-nd0.5 | False | 39.19 | 0.47 | 38.06 | 0.23 |
| ins | moss | ss2s2 | L2k2-same | False | 40.05 | 1.33 | 38.74 | 0.91 |
| ins | moss | ss2s2 | L2k2-any | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.3 | False | 38.80 | 0.08 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.5 | False | 38.89 | 0.16 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same | False | 40.05 | 1.33 | 38.73 | 0.90 |
| ins | moss | ss2s2 | L2k4-any | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.3 | False | 38.80 | 0.08 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.5 | False | 38.89 | 0.16 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k2-same-new | False | 44.16 | 5.44 | 41.73 | 3.90 |
| ins | moss | ss2s2 | L0.5k2-same-amax | False | 43.87 | 5.15 | 41.84 | 4.01 |
| ins | moss | ss2s2 | L0.5k2-any-new | False | 38.92 | 0.20 | 37.85 | 0.02 |
| ins | moss | ss2s2 | L0.5k2-any-amax | False | 38.92 | 0.20 | 37.87 | 0.04 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.3-new | False | 39.47 | 0.75 | 38.09 | 0.26 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.3-amax | False | 39.46 | 0.73 | 38.14 | 0.31 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.5-new | False | 39.81 | 1.08 | 38.22 | 0.39 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.5-amax | False | 39.82 | 1.10 | 38.34 | 0.51 |
| ins | moss | ss2s2 | L0.5k4-same-new | False | 43.04 | 4.31 | 41.07 | 3.24 |
| ins | moss | ss2s2 | L0.5k4-same-amax | False | 42.61 | 3.89 | 41.03 | 3.20 |
| ins | moss | ss2s2 | L0.5k4-any-new | False | 38.80 | 0.08 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k4-any-amax | False | 38.80 | 0.08 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.3-new | False | 39.16 | 0.44 | 37.97 | 0.14 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.3-amax | False | 39.10 | 0.38 | 38.03 | 0.20 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.5-new | False | 39.41 | 0.69 | 38.08 | 0.25 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.5-amax | False | 39.39 | 0.67 | 38.20 | 0.37 |
| ins | moss | ss2s2 | L1k2-same-new | False | 42.42 | 3.70 | 40.85 | 3.02 |
| ins | moss | ss2s2 | L1k2-same-amax | False | 42.08 | 3.35 | 40.71 | 2.88 |
| ins | moss | ss2s2 | L1k2-any-new | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k2-any-amax | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k2-same-nd0.3-new | False | 38.99 | 0.26 | 37.97 | 0.13 |
| ins | moss | ss2s2 | L1k2-same-nd0.3-amax | False | 38.98 | 0.26 | 38.00 | 0.17 |
| ins | moss | ss2s2 | L1k2-same-nd0.5-new | False | 39.20 | 0.48 | 38.10 | 0.26 |
| ins | moss | ss2s2 | L1k2-same-nd0.5-amax | False | 39.23 | 0.51 | 38.17 | 0.34 |
| ins | moss | ss2s2 | L1k4-same-new | False | 42.35 | 3.63 | 40.74 | 2.90 |
| ins | moss | ss2s2 | L1k4-same-amax | False | 41.97 | 3.25 | 40.59 | 2.76 |
| ins | moss | ss2s2 | L1k4-any-new | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k4-any-amax | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k4-same-nd0.3-new | False | 38.98 | 0.26 | 37.94 | 0.11 |
| ins | moss | ss2s2 | L1k4-same-nd0.3-amax | False | 38.96 | 0.24 | 37.98 | 0.15 |
| ins | moss | ss2s2 | L1k4-same-nd0.5-new | False | 39.19 | 0.47 | 38.06 | 0.23 |
| ins | moss | ss2s2 | L1k4-same-nd0.5-amax | False | 39.21 | 0.49 | 38.14 | 0.31 |
| ins | moss | ss2s2 | L2k2-same-new | False | 40.05 | 1.33 | 39.02 | 1.19 |
| ins | moss | ss2s2 | L2k2-same-amax | False | 39.85 | 1.12 | 38.62 | 0.79 |
| ins | moss | ss2s2 | L2k2-any-new | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-any-amax | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.3-new | False | 38.80 | 0.08 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.3-amax | False | 38.79 | 0.07 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.5-new | False | 38.89 | 0.16 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.5-amax | False | 38.94 | 0.22 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-new | False | 40.05 | 1.33 | 39.01 | 1.18 |
| ins | moss | ss2s2 | L2k4-same-amax | False | 39.85 | 1.12 | 38.61 | 0.78 |
| ins | moss | ss2s2 | L2k4-any-new | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-any-amax | False | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.3-new | False | 38.80 | 0.08 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.3-amax | False | 38.79 | 0.07 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.5-new | False | 38.89 | 0.16 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.5-amax | False | 38.94 | 0.22 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k2-same | True | 39.07 | 0.34 | 37.56 | -0.27 |
| ins | moss | ss2s2 | L0.5k2-any | True | 38.77 | 0.05 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.3 | True | 38.84 | 0.12 | 37.86 | 0.03 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.5 | True | 38.84 | 0.12 | 37.88 | 0.05 |
| ins | moss | ss2s2 | L0.5k4-same | True | 38.91 | 0.19 | 37.48 | -0.36 |
| ins | moss | ss2s2 | L0.5k4-any | True | 38.75 | 0.02 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.3 | True | 38.79 | 0.07 | 37.84 | 0.01 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.5 | True | 38.79 | 0.07 | 37.85 | 0.02 |
| ins | moss | ss2s2 | L1k2-same | True | 38.79 | 0.07 | 37.54 | -0.29 |
| ins | moss | ss2s2 | L1k2-any | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k2-same-nd0.3 | True | 38.75 | 0.03 | 37.86 | 0.03 |
| ins | moss | ss2s2 | L1k2-same-nd0.5 | True | 38.75 | 0.03 | 37.88 | 0.05 |
| ins | moss | ss2s2 | L1k4-same | True | 38.78 | 0.06 | 37.52 | -0.31 |
| ins | moss | ss2s2 | L1k4-any | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k4-same-nd0.3 | True | 38.75 | 0.03 | 37.85 | 0.01 |
| ins | moss | ss2s2 | L1k4-same-nd0.5 | True | 38.75 | 0.03 | 37.87 | 0.03 |
| ins | moss | ss2s2 | L2k2-same | True | 38.70 | -0.02 | 37.63 | -0.20 |
| ins | moss | ss2s2 | L2k2-any | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.3 | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.5 | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same | True | 38.70 | -0.02 | 37.63 | -0.20 |
| ins | moss | ss2s2 | L2k4-any | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.3 | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.5 | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k2-same-amax | True | 39.07 | 0.35 | 37.73 | -0.10 |
| ins | moss | ss2s2 | L0.5k2-any-amax | True | 38.77 | 0.05 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.3-amax | True | 38.82 | 0.10 | 37.88 | 0.05 |
| ins | moss | ss2s2 | L0.5k2-same-nd0.5-amax | True | 38.87 | 0.15 | 37.93 | 0.10 |
| ins | moss | ss2s2 | L0.5k4-same-amax | True | 38.95 | 0.23 | 37.61 | -0.22 |
| ins | moss | ss2s2 | L0.5k4-any-amax | True | 38.75 | 0.02 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.3-amax | True | 38.78 | 0.06 | 37.86 | 0.03 |
| ins | moss | ss2s2 | L0.5k4-same-nd0.5-amax | True | 38.82 | 0.10 | 37.91 | 0.08 |
| ins | moss | ss2s2 | L1k2-same-amax | True | 38.87 | 0.15 | 37.64 | -0.19 |
| ins | moss | ss2s2 | L1k2-any-amax | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k2-same-nd0.3-amax | True | 38.77 | 0.05 | 37.87 | 0.04 |
| ins | moss | ss2s2 | L1k2-same-nd0.5-amax | True | 38.81 | 0.08 | 37.91 | 0.07 |
| ins | moss | ss2s2 | L1k4-same-amax | True | 38.87 | 0.15 | 37.62 | -0.21 |
| ins | moss | ss2s2 | L1k4-any-amax | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L1k4-same-nd0.3-amax | True | 38.77 | 0.05 | 37.87 | 0.04 |
| ins | moss | ss2s2 | L1k4-same-nd0.5-amax | True | 38.81 | 0.08 | 37.90 | 0.07 |
| ins | moss | ss2s2 | L2k2-same-amax | True | 38.73 | 0.01 | 37.60 | -0.23 |
| ins | moss | ss2s2 | L2k2-any-amax | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.3-amax | True | 38.74 | 0.01 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k2-same-nd0.5-amax | True | 38.77 | 0.05 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-amax | True | 38.73 | 0.01 | 37.60 | -0.23 |
| ins | moss | ss2s2 | L2k4-any-amax | True | 38.72 | 0.00 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.3-amax | True | 38.74 | 0.01 | 37.83 | 0.00 |
| ins | moss | ss2s2 | L2k4-same-nd0.5-amax | True | 38.77 | 0.05 | 37.83 | 0.00 |
| reasg | moss | ss2s2 | none | False | 41.27 | 2.55 | 40.60 | 2.77 |
| reasg | moss | ss2s2 | emb0 | False | 38.33 | -0.39 | 37.65 | -0.18 |
| reasg | moss | ss2s2 | emb05 | False | 38.40 | -0.32 | 37.74 | -0.09 |
| ins | moss | ss2u | L0.5k2-same | False | 47.81 | 9.09 | 44.85 | 7.02 |
| ins | moss | ss2u | L0.5k2-any | False | 38.78 | 0.06 | 37.85 | 0.02 |
| ins | moss | ss2u | L0.5k2-same-nd0.3 | False | 39.38 | 0.66 | 38.14 | 0.30 |
| ins | moss | ss2u | L0.5k2-same-nd0.5 | False | 39.55 | 0.83 | 38.27 | 0.44 |
| ins | moss | ss2u | L0.5k4-same | False | 46.61 | 7.88 | 43.72 | 5.89 |
| ins | moss | ss2u | L0.5k4-any | False | 38.69 | -0.03 | 37.83 | 0.00 |
| ins | moss | ss2u | L0.5k4-same-nd0.3 | False | 39.02 | 0.30 | 38.03 | 0.20 |
| ins | moss | ss2u | L0.5k4-same-nd0.5 | False | 39.10 | 0.37 | 38.13 | 0.30 |
| ins | moss | ss2u | L1k2-same | False | 46.08 | 7.36 | 43.24 | 5.41 |
| ins | moss | ss2u | L1k2-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k2-same-nd0.3 | False | 38.86 | 0.14 | 38.02 | 0.19 |
| ins | moss | ss2u | L1k2-same-nd0.5 | False | 38.94 | 0.22 | 38.13 | 0.30 |
| ins | moss | ss2u | L1k4-same | False | 46.02 | 7.29 | 43.14 | 5.31 |
| ins | moss | ss2u | L1k4-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k4-same-nd0.3 | False | 38.86 | 0.14 | 38.00 | 0.17 |
| ins | moss | ss2u | L1k4-same-nd0.5 | False | 38.94 | 0.22 | 38.12 | 0.28 |
| ins | moss | ss2u | L2k2-same | False | 43.63 | 4.90 | 40.23 | 2.39 |
| ins | moss | ss2u | L2k2-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k2-same-nd0.3 | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2u | L2k2-same-nd0.5 | False | 38.65 | -0.07 | 37.89 | 0.05 |
| ins | moss | ss2u | L2k4-same | False | 43.63 | 4.90 | 40.21 | 2.38 |
| ins | moss | ss2u | L2k4-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k4-same-nd0.3 | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2u | L2k4-same-nd0.5 | False | 38.65 | -0.07 | 37.89 | 0.05 |
| ins | moss | ss2u | L0.5k2-same-new | False | 78.06 | 39.34 | 73.99 | 36.16 |
| ins | moss | ss2u | L0.5k2-same-amax | False | 49.61 | 10.89 | 45.59 | 7.75 |
| ins | moss | ss2u | L0.5k2-any-new | False | 38.99 | 0.26 | 37.87 | 0.04 |
| ins | moss | ss2u | L0.5k2-any-amax | False | 38.96 | 0.23 | 37.87 | 0.04 |
| ins | moss | ss2u | L0.5k2-same-nd0.3-new | False | 39.96 | 1.24 | 38.97 | 1.14 |
| ins | moss | ss2u | L0.5k2-same-nd0.3-amax | False | 40.10 | 1.38 | 38.39 | 0.55 |
| ins | moss | ss2u | L0.5k2-same-nd0.5-new | False | 41.21 | 2.49 | 39.99 | 2.15 |
| ins | moss | ss2u | L0.5k2-same-nd0.5-amax | False | 40.69 | 1.97 | 38.75 | 0.92 |
| ins | moss | ss2u | L0.5k4-same-new | False | 74.57 | 35.85 | 70.70 | 32.87 |
| ins | moss | ss2u | L0.5k4-same-amax | False | 46.88 | 8.16 | 44.08 | 6.25 |
| ins | moss | ss2u | L0.5k4-any-new | False | 38.78 | 0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L0.5k4-any-amax | False | 38.75 | 0.03 | 37.83 | 0.00 |
| ins | moss | ss2u | L0.5k4-same-nd0.3-new | False | 39.33 | 0.60 | 38.57 | 0.73 |
| ins | moss | ss2u | L0.5k4-same-nd0.3-amax | False | 39.39 | 0.67 | 38.17 | 0.34 |
| ins | moss | ss2u | L0.5k4-same-nd0.5-new | False | 40.27 | 1.54 | 39.41 | 1.58 |
| ins | moss | ss2u | L0.5k4-same-nd0.5-amax | False | 39.83 | 1.11 | 38.45 | 0.62 |
| ins | moss | ss2u | L1k2-same-new | False | 72.71 | 33.99 | 69.01 | 31.18 |
| ins | moss | ss2u | L1k2-same-amax | False | 45.73 | 7.01 | 43.37 | 5.54 |
| ins | moss | ss2u | L1k2-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k2-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k2-same-nd0.3-new | False | 39.10 | 0.38 | 38.45 | 0.62 |
| ins | moss | ss2u | L1k2-same-nd0.3-amax | False | 39.15 | 0.43 | 38.11 | 0.28 |
| ins | moss | ss2u | L1k2-same-nd0.5-new | False | 39.84 | 1.12 | 39.30 | 1.47 |
| ins | moss | ss2u | L1k2-same-nd0.5-amax | False | 39.52 | 0.80 | 38.39 | 0.56 |
| ins | moss | ss2u | L1k4-same-new | False | 72.46 | 33.74 | 68.63 | 30.80 |
| ins | moss | ss2u | L1k4-same-amax | False | 45.57 | 6.85 | 43.21 | 5.38 |
| ins | moss | ss2u | L1k4-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k4-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k4-same-nd0.3-new | False | 39.09 | 0.37 | 38.42 | 0.59 |
| ins | moss | ss2u | L1k4-same-nd0.3-amax | False | 39.13 | 0.41 | 38.10 | 0.26 |
| ins | moss | ss2u | L1k4-same-nd0.5-new | False | 39.82 | 1.10 | 39.22 | 1.39 |
| ins | moss | ss2u | L1k4-same-nd0.5-amax | False | 39.50 | 0.78 | 38.36 | 0.52 |
| ins | moss | ss2u | L2k2-same-new | False | 64.45 | 25.73 | 57.77 | 19.94 |
| ins | moss | ss2u | L2k2-same-amax | False | 40.98 | 2.25 | 39.29 | 1.46 |
| ins | moss | ss2u | L2k2-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k2-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k2-same-nd0.3-new | False | 38.62 | -0.11 | 37.87 | 0.04 |
| ins | moss | ss2u | L2k2-same-nd0.3-amax | False | 38.72 | -0.00 | 37.87 | 0.04 |
| ins | moss | ss2u | L2k2-same-nd0.5-new | False | 38.82 | 0.10 | 37.96 | 0.13 |
| ins | moss | ss2u | L2k2-same-nd0.5-amax | False | 38.91 | 0.19 | 37.87 | 0.04 |
| ins | moss | ss2u | L2k4-same-new | False | 64.45 | 25.73 | 57.76 | 19.93 |
| ins | moss | ss2u | L2k4-same-amax | False | 40.98 | 2.25 | 39.28 | 1.44 |
| ins | moss | ss2u | L2k4-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k4-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k4-same-nd0.3-new | False | 38.62 | -0.11 | 37.87 | 0.04 |
| ins | moss | ss2u | L2k4-same-nd0.3-amax | False | 38.72 | -0.00 | 37.87 | 0.04 |
| ins | moss | ss2u | L2k4-same-nd0.5-new | False | 38.82 | 0.10 | 37.96 | 0.13 |
| ins | moss | ss2u | L2k4-same-nd0.5-amax | False | 38.91 | 0.19 | 37.87 | 0.04 |
| ins | moss | ss2u | L0.5k2-same | True | 38.92 | 0.19 | 37.33 | -0.50 |
| ins | moss | ss2u | L0.5k2-any | True | 38.72 | -0.00 | 37.83 | 0.00 |
| ins | moss | ss2u | L0.5k2-same-nd0.3 | True | 38.81 | 0.09 | 37.85 | 0.02 |
| ins | moss | ss2u | L0.5k2-same-nd0.5 | True | 38.81 | 0.09 | 37.86 | 0.03 |
| ins | moss | ss2u | L0.5k4-same | True | 38.77 | 0.05 | 37.20 | -0.63 |
| ins | moss | ss2u | L0.5k4-any | True | 38.69 | -0.03 | 37.83 | 0.00 |
| ins | moss | ss2u | L0.5k4-same-nd0.3 | True | 38.72 | -0.00 | 37.85 | 0.01 |
| ins | moss | ss2u | L0.5k4-same-nd0.5 | True | 38.72 | -0.00 | 37.85 | 0.02 |
| ins | moss | ss2u | L1k2-same | True | 38.67 | -0.06 | 37.25 | -0.58 |
| ins | moss | ss2u | L1k2-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k2-same-nd0.3 | True | 38.67 | -0.05 | 37.85 | 0.02 |
| ins | moss | ss2u | L1k2-same-nd0.5 | True | 38.67 | -0.06 | 37.86 | 0.03 |
| ins | moss | ss2u | L1k4-same | True | 38.67 | -0.06 | 37.23 | -0.60 |
| ins | moss | ss2u | L1k4-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k4-same-nd0.3 | True | 38.67 | -0.05 | 37.85 | 0.02 |
| ins | moss | ss2u | L1k4-same-nd0.5 | True | 38.67 | -0.06 | 37.86 | 0.03 |
| ins | moss | ss2u | L2k2-same | True | 38.58 | -0.15 | 37.46 | -0.37 |
| ins | moss | ss2u | L2k2-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k2-same-nd0.3 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k2-same-nd0.5 | True | 38.65 | -0.07 | 37.85 | 0.02 |
| ins | moss | ss2u | L2k4-same | True | 38.58 | -0.15 | 37.46 | -0.37 |
| ins | moss | ss2u | L2k4-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k4-same-nd0.3 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k4-same-nd0.5 | True | 38.65 | -0.07 | 37.85 | 0.02 |
| ins | moss | ss2u | L0.5k2-same-amax | True | 39.59 | 0.87 | 38.28 | 0.45 |
| ins | moss | ss2u | L0.5k2-any-amax | True | 38.77 | 0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L0.5k2-same-nd0.3-amax | True | 38.86 | 0.14 | 37.89 | 0.05 |
| ins | moss | ss2u | L0.5k2-same-nd0.5-amax | True | 38.93 | 0.21 | 38.02 | 0.19 |
| ins | moss | ss2u | L0.5k4-same-amax | True | 39.09 | 0.37 | 37.99 | 0.16 |
| ins | moss | ss2u | L0.5k4-any-amax | True | 38.70 | -0.03 | 37.83 | 0.00 |
| ins | moss | ss2u | L0.5k4-same-nd0.3-amax | True | 38.73 | 0.01 | 37.85 | 0.02 |
| ins | moss | ss2u | L0.5k4-same-nd0.5-amax | True | 38.79 | 0.07 | 37.97 | 0.14 |
| ins | moss | ss2u | L1k2-same-amax | True | 38.86 | 0.14 | 37.91 | 0.08 |
| ins | moss | ss2u | L1k2-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k2-same-nd0.3-amax | True | 38.70 | -0.02 | 37.87 | 0.04 |
| ins | moss | ss2u | L1k2-same-nd0.5-amax | True | 38.76 | 0.04 | 37.97 | 0.14 |
| ins | moss | ss2u | L1k4-same-amax | True | 38.86 | 0.14 | 37.89 | 0.06 |
| ins | moss | ss2u | L1k4-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L1k4-same-nd0.3-amax | True | 38.70 | -0.02 | 37.87 | 0.04 |
| ins | moss | ss2u | L1k4-same-nd0.5-amax | True | 38.76 | 0.04 | 37.97 | 0.14 |
| ins | moss | ss2u | L2k2-same-amax | True | 38.54 | -0.18 | 37.59 | -0.24 |
| ins | moss | ss2u | L2k2-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k2-same-nd0.3-amax | True | 38.67 | -0.06 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k2-same-nd0.5-amax | True | 38.70 | -0.02 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k4-same-amax | True | 38.54 | -0.18 | 37.59 | -0.24 |
| ins | moss | ss2u | L2k4-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k4-same-nd0.3-amax | True | 38.67 | -0.06 | 37.83 | 0.00 |
| ins | moss | ss2u | L2k4-same-nd0.5-amax | True | 38.70 | -0.02 | 37.83 | 0.00 |
| reasg | moss | ss2u | none | False | 47.32 | 8.60 | 43.09 | 5.26 |
| reasg | moss | ss2u | emb0 | False | 38.77 | 0.04 | 37.42 | -0.41 |
| reasg | moss | ss2u | emb05 | False | 38.76 | 0.04 | 37.38 | -0.45 |
| ins | moss | ss2l | L0.5k2-same | False | 50.93 | 12.20 | 44.49 | 6.66 |
| ins | moss | ss2l | L0.5k2-any | False | 38.95 | 0.22 | 37.85 | 0.02 |
| ins | moss | ss2l | L0.5k2-same-nd0.3 | False | 39.91 | 1.19 | 38.26 | 0.43 |
| ins | moss | ss2l | L0.5k2-same-nd0.5 | False | 40.49 | 1.77 | 38.48 | 0.65 |
| ins | moss | ss2l | L0.5k4-same | False | 48.59 | 9.87 | 42.89 | 5.06 |
| ins | moss | ss2l | L0.5k4-any | False | 38.75 | 0.03 | 37.83 | 0.00 |
| ins | moss | ss2l | L0.5k4-same-nd0.3 | False | 39.27 | 0.55 | 38.03 | 0.20 |
| ins | moss | ss2l | L0.5k4-same-nd0.5 | False | 39.69 | 0.97 | 38.20 | 0.37 |
| ins | moss | ss2l | L1k2-same | False | 47.26 | 8.54 | 42.20 | 4.37 |
| ins | moss | ss2l | L1k2-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k2-same-nd0.3 | False | 39.00 | 0.28 | 38.02 | 0.19 |
| ins | moss | ss2l | L1k2-same-nd0.5 | False | 39.36 | 0.64 | 38.19 | 0.35 |
| ins | moss | ss2l | L1k4-same | False | 47.10 | 8.37 | 42.07 | 4.24 |
| ins | moss | ss2l | L1k4-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k4-same-nd0.3 | False | 39.00 | 0.27 | 38.00 | 0.17 |
| ins | moss | ss2l | L1k4-same-nd0.5 | False | 39.35 | 0.63 | 38.15 | 0.32 |
| ins | moss | ss2l | L2k2-same | False | 42.22 | 3.50 | 38.20 | 0.37 |
| ins | moss | ss2l | L2k2-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k2-same-nd0.3 | False | 38.73 | 0.01 | 37.87 | 0.04 |
| ins | moss | ss2l | L2k2-same-nd0.5 | False | 38.86 | 0.13 | 37.87 | 0.04 |
| ins | moss | ss2l | L2k4-same | False | 42.22 | 3.50 | 38.18 | 0.35 |
| ins | moss | ss2l | L2k4-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k4-same-nd0.3 | False | 38.73 | 0.01 | 37.87 | 0.04 |
| ins | moss | ss2l | L2k4-same-nd0.5 | False | 38.86 | 0.13 | 37.87 | 0.04 |
| ins | moss | ss2l | L0.5k2-same-new | False | 51.44 | 12.72 | 45.07 | 7.24 |
| ins | moss | ss2l | L0.5k2-same-amax | False | 51.01 | 12.29 | 45.28 | 7.45 |
| ins | moss | ss2l | L0.5k2-any-new | False | 38.94 | 0.22 | 37.85 | 0.02 |
| ins | moss | ss2l | L0.5k2-any-amax | False | 38.96 | 0.23 | 37.87 | 0.04 |
| ins | moss | ss2l | L0.5k2-same-nd0.3-new | False | 39.91 | 1.19 | 38.28 | 0.45 |
| ins | moss | ss2l | L0.5k2-same-nd0.3-amax | False | 40.06 | 1.34 | 38.44 | 0.61 |
| ins | moss | ss2l | L0.5k2-same-nd0.5-new | False | 40.49 | 1.77 | 38.54 | 0.71 |
| ins | moss | ss2l | L0.5k2-same-nd0.5-amax | False | 40.69 | 1.96 | 38.93 | 1.10 |
| ins | moss | ss2l | L0.5k4-same-new | False | 49.11 | 10.39 | 43.47 | 5.63 |
| ins | moss | ss2l | L0.5k4-same-amax | False | 48.22 | 9.50 | 43.69 | 5.86 |
| ins | moss | ss2l | L0.5k4-any-new | False | 38.75 | 0.03 | 37.83 | 0.00 |
| ins | moss | ss2l | L0.5k4-any-amax | False | 38.75 | 0.03 | 37.83 | 0.00 |
| ins | moss | ss2l | L0.5k4-same-nd0.3-new | False | 39.27 | 0.55 | 38.05 | 0.22 |
| ins | moss | ss2l | L0.5k4-same-nd0.3-amax | False | 39.39 | 0.67 | 38.20 | 0.36 |
| ins | moss | ss2l | L0.5k4-same-nd0.5-new | False | 39.69 | 0.97 | 38.27 | 0.43 |
| ins | moss | ss2l | L0.5k4-same-nd0.5-amax | False | 39.86 | 1.13 | 38.62 | 0.79 |
| ins | moss | ss2l | L1k2-same-new | False | 47.79 | 9.07 | 42.64 | 4.81 |
| ins | moss | ss2l | L1k2-same-amax | False | 47.03 | 8.31 | 42.93 | 5.09 |
| ins | moss | ss2l | L1k2-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k2-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k2-same-nd0.3-new | False | 39.00 | 0.28 | 38.02 | 0.19 |
| ins | moss | ss2l | L1k2-same-nd0.3-amax | False | 39.16 | 0.44 | 38.11 | 0.27 |
| ins | moss | ss2l | L1k2-same-nd0.5-new | False | 39.36 | 0.64 | 38.21 | 0.38 |
| ins | moss | ss2l | L1k2-same-nd0.5-amax | False | 39.58 | 0.85 | 38.52 | 0.69 |
| ins | moss | ss2l | L1k4-same-new | False | 47.63 | 8.90 | 42.51 | 4.68 |
| ins | moss | ss2l | L1k4-same-amax | False | 46.92 | 8.20 | 42.76 | 4.92 |
| ins | moss | ss2l | L1k4-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k4-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k4-same-nd0.3-new | False | 39.00 | 0.27 | 38.00 | 0.17 |
| ins | moss | ss2l | L1k4-same-nd0.3-amax | False | 39.14 | 0.42 | 38.09 | 0.26 |
| ins | moss | ss2l | L1k4-same-nd0.5-new | False | 39.35 | 0.63 | 38.18 | 0.35 |
| ins | moss | ss2l | L1k4-same-nd0.5-amax | False | 39.55 | 0.83 | 38.49 | 0.66 |
| ins | moss | ss2l | L2k2-same-new | False | 42.73 | 4.01 | 38.54 | 0.71 |
| ins | moss | ss2l | L2k2-same-amax | False | 41.66 | 2.94 | 38.62 | 0.79 |
| ins | moss | ss2l | L2k2-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k2-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k2-same-nd0.3-new | False | 38.73 | 0.01 | 37.87 | 0.04 |
| ins | moss | ss2l | L2k2-same-nd0.3-amax | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2l | L2k2-same-nd0.5-new | False | 38.85 | 0.13 | 37.87 | 0.04 |
| ins | moss | ss2l | L2k2-same-nd0.5-amax | False | 38.85 | 0.12 | 37.90 | 0.06 |
| ins | moss | ss2l | L2k4-same-new | False | 42.73 | 4.01 | 38.52 | 0.69 |
| ins | moss | ss2l | L2k4-same-amax | False | 41.66 | 2.94 | 38.61 | 0.78 |
| ins | moss | ss2l | L2k4-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k4-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k4-same-nd0.3-new | False | 38.73 | 0.01 | 37.87 | 0.04 |
| ins | moss | ss2l | L2k4-same-nd0.3-amax | False | 38.65 | -0.07 | 37.87 | 0.04 |
| ins | moss | ss2l | L2k4-same-nd0.5-new | False | 38.85 | 0.13 | 37.87 | 0.04 |
| ins | moss | ss2l | L2k4-same-nd0.5-amax | False | 38.85 | 0.12 | 37.90 | 0.06 |
| ins | moss | ss2l | L0.5k2-same | True | 39.64 | 0.92 | 36.75 | -1.08 |
| ins | moss | ss2l | L0.5k2-any | True | 38.76 | 0.04 | 37.83 | 0.00 |
| ins | moss | ss2l | L0.5k2-same-nd0.3 | True | 38.86 | 0.14 | 37.87 | 0.04 |
| ins | moss | ss2l | L0.5k2-same-nd0.5 | True | 38.88 | 0.16 | 37.89 | 0.06 |
| ins | moss | ss2l | L0.5k4-same | True | 39.23 | 0.51 | 36.43 | -1.40 |
| ins | moss | ss2l | L0.5k4-any | True | 38.70 | -0.03 | 37.83 | 0.00 |
| ins | moss | ss2l | L0.5k4-same-nd0.3 | True | 38.73 | 0.01 | 37.80 | -0.03 |
| ins | moss | ss2l | L0.5k4-same-nd0.5 | True | 38.75 | 0.03 | 37.82 | -0.01 |
| ins | moss | ss2l | L1k2-same | True | 38.95 | 0.23 | 36.39 | -1.44 |
| ins | moss | ss2l | L1k2-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k2-same-nd0.3 | True | 38.68 | -0.04 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k2-same-nd0.5 | True | 38.71 | -0.01 | 37.86 | 0.03 |
| ins | moss | ss2l | L1k4-same | True | 38.94 | 0.21 | 36.38 | -1.45 |
| ins | moss | ss2l | L1k4-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k4-same-nd0.3 | True | 38.68 | -0.04 | 37.82 | -0.01 |
| ins | moss | ss2l | L1k4-same-nd0.5 | True | 38.71 | -0.01 | 37.85 | 0.02 |
| ins | moss | ss2l | L2k2-same | True | 38.59 | -0.13 | 36.41 | -1.43 |
| ins | moss | ss2l | L2k2-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k2-same-nd0.3 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k2-same-nd0.5 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k4-same | True | 38.59 | -0.13 | 36.41 | -1.43 |
| ins | moss | ss2l | L2k4-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k4-same-nd0.3 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k4-same-nd0.5 | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2l | L0.5k2-same-amax | True | 39.80 | 1.08 | 37.34 | -0.49 |
| ins | moss | ss2l | L0.5k2-any-amax | True | 38.77 | 0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L0.5k2-same-nd0.3-amax | True | 38.86 | 0.13 | 37.90 | 0.07 |
| ins | moss | ss2l | L0.5k2-same-nd0.5-amax | True | 38.90 | 0.18 | 38.05 | 0.22 |
| ins | moss | ss2l | L0.5k4-same-amax | True | 39.24 | 0.51 | 37.02 | -0.81 |
| ins | moss | ss2l | L0.5k4-any-amax | True | 38.70 | -0.03 | 37.83 | 0.00 |
| ins | moss | ss2l | L0.5k4-same-nd0.3-amax | True | 38.73 | 0.00 | 37.85 | 0.02 |
| ins | moss | ss2l | L0.5k4-same-nd0.5-amax | True | 38.75 | 0.03 | 37.99 | 0.16 |
| ins | moss | ss2l | L1k2-same-amax | True | 38.98 | 0.26 | 36.93 | -0.90 |
| ins | moss | ss2l | L1k2-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k2-same-nd0.3-amax | True | 38.69 | -0.03 | 37.87 | 0.04 |
| ins | moss | ss2l | L1k2-same-nd0.5-amax | True | 38.72 | -0.01 | 38.00 | 0.16 |
| ins | moss | ss2l | L1k4-same-amax | True | 38.98 | 0.26 | 36.92 | -0.91 |
| ins | moss | ss2l | L1k4-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L1k4-same-nd0.3-amax | True | 38.69 | -0.03 | 37.87 | 0.04 |
| ins | moss | ss2l | L1k4-same-nd0.5-amax | True | 38.72 | -0.01 | 37.99 | 0.16 |
| ins | moss | ss2l | L2k2-same-amax | True | 38.55 | -0.17 | 36.60 | -1.24 |
| ins | moss | ss2l | L2k2-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k2-same-nd0.3-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k2-same-nd0.5-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k4-same-amax | True | 38.55 | -0.17 | 36.60 | -1.24 |
| ins | moss | ss2l | L2k4-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k4-same-nd0.3-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| ins | moss | ss2l | L2k4-same-nd0.5-amax | True | 38.65 | -0.07 | 37.83 | 0.00 |
| reasg | moss | ss2l | none | False | 44.55 | 5.83 | 39.10 | 1.27 |
| reasg | moss | ss2l | emb0 | False | 38.57 | -0.15 | 37.61 | -0.23 |
| reasg | moss | ss2l | emb05 | False | 38.70 | -0.02 | 37.57 | -0.26 |
| ins | moss | ss2ml | L0.5k2-same | False | 49.61 | 10.89 | 45.59 | 7.75 |
| ins | moss | ss2ml | L0.5k2-any | False | 38.96 | 0.23 | 37.87 | 0.04 |
| ins | moss | ss2ml | L0.5k2-same-nd0.3 | False | 40.10 | 1.38 | 38.39 | 0.55 |
| ins | moss | ss2ml | L0.5k2-same-nd0.5 | False | 40.69 | 1.97 | 38.75 | 0.92 |
| ins | moss | ss2ml | L0.5k4-same | False | 46.88 | 8.16 | 44.08 | 6.25 |
| ins | moss | ss2ml | L0.5k4-any | False | 38.75 | 0.03 | 37.83 | 0.00 |
| ins | moss | ss2ml | L0.5k4-same-nd0.3 | False | 39.39 | 0.67 | 38.17 | 0.34 |
| ins | moss | ss2ml | L0.5k4-same-nd0.5 | False | 39.83 | 1.11 | 38.45 | 0.62 |
| ins | moss | ss2ml | L1k2-same | False | 45.73 | 7.01 | 43.37 | 5.54 |
| ins | moss | ss2ml | L1k2-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k2-same-nd0.3 | False | 39.15 | 0.43 | 38.11 | 0.28 |
| ins | moss | ss2ml | L1k2-same-nd0.5 | False | 39.52 | 0.80 | 38.39 | 0.56 |
| ins | moss | ss2ml | L1k4-same | False | 45.57 | 6.85 | 43.21 | 5.38 |
| ins | moss | ss2ml | L1k4-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k4-same-nd0.3 | False | 39.13 | 0.41 | 38.10 | 0.26 |
| ins | moss | ss2ml | L1k4-same-nd0.5 | False | 39.50 | 0.78 | 38.36 | 0.52 |
| ins | moss | ss2ml | L2k2-same | False | 40.98 | 2.25 | 39.29 | 1.46 |
| ins | moss | ss2ml | L2k2-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k2-same-nd0.3 | False | 38.72 | -0.00 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k2-same-nd0.5 | False | 38.91 | 0.19 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k4-same | False | 40.98 | 2.25 | 39.28 | 1.44 |
| ins | moss | ss2ml | L2k4-any | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k4-same-nd0.3 | False | 38.72 | -0.00 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k4-same-nd0.5 | False | 38.91 | 0.19 | 37.87 | 0.04 |
| ins | moss | ss2ml | L0.5k2-same-new | False | 49.61 | 10.89 | 45.59 | 7.75 |
| ins | moss | ss2ml | L0.5k2-same-amax | False | 49.61 | 10.89 | 45.59 | 7.75 |
| ins | moss | ss2ml | L0.5k2-any-new | False | 38.96 | 0.23 | 37.87 | 0.04 |
| ins | moss | ss2ml | L0.5k2-any-amax | False | 38.96 | 0.23 | 37.87 | 0.04 |
| ins | moss | ss2ml | L0.5k2-same-nd0.3-new | False | 40.10 | 1.38 | 38.39 | 0.55 |
| ins | moss | ss2ml | L0.5k2-same-nd0.3-amax | False | 40.10 | 1.38 | 38.39 | 0.55 |
| ins | moss | ss2ml | L0.5k2-same-nd0.5-new | False | 40.69 | 1.97 | 38.75 | 0.92 |
| ins | moss | ss2ml | L0.5k2-same-nd0.5-amax | False | 40.69 | 1.97 | 38.75 | 0.92 |
| ins | moss | ss2ml | L0.5k4-same-new | False | 46.88 | 8.16 | 44.08 | 6.25 |
| ins | moss | ss2ml | L0.5k4-same-amax | False | 46.88 | 8.16 | 44.08 | 6.25 |
| ins | moss | ss2ml | L0.5k4-any-new | False | 38.75 | 0.03 | 37.83 | 0.00 |
| ins | moss | ss2ml | L0.5k4-any-amax | False | 38.75 | 0.03 | 37.83 | 0.00 |
| ins | moss | ss2ml | L0.5k4-same-nd0.3-new | False | 39.39 | 0.67 | 38.17 | 0.34 |
| ins | moss | ss2ml | L0.5k4-same-nd0.3-amax | False | 39.39 | 0.67 | 38.17 | 0.34 |
| ins | moss | ss2ml | L0.5k4-same-nd0.5-new | False | 39.83 | 1.11 | 38.45 | 0.62 |
| ins | moss | ss2ml | L0.5k4-same-nd0.5-amax | False | 39.83 | 1.11 | 38.45 | 0.62 |
| ins | moss | ss2ml | L1k2-same-new | False | 45.73 | 7.01 | 43.37 | 5.54 |
| ins | moss | ss2ml | L1k2-same-amax | False | 45.73 | 7.01 | 43.37 | 5.54 |
| ins | moss | ss2ml | L1k2-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k2-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k2-same-nd0.3-new | False | 39.15 | 0.43 | 38.11 | 0.28 |
| ins | moss | ss2ml | L1k2-same-nd0.3-amax | False | 39.15 | 0.43 | 38.11 | 0.28 |
| ins | moss | ss2ml | L1k2-same-nd0.5-new | False | 39.52 | 0.80 | 38.39 | 0.56 |
| ins | moss | ss2ml | L1k2-same-nd0.5-amax | False | 39.52 | 0.80 | 38.39 | 0.56 |
| ins | moss | ss2ml | L1k4-same-new | False | 45.57 | 6.85 | 43.21 | 5.38 |
| ins | moss | ss2ml | L1k4-same-amax | False | 45.57 | 6.85 | 43.21 | 5.38 |
| ins | moss | ss2ml | L1k4-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k4-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k4-same-nd0.3-new | False | 39.13 | 0.41 | 38.10 | 0.26 |
| ins | moss | ss2ml | L1k4-same-nd0.3-amax | False | 39.13 | 0.41 | 38.10 | 0.26 |
| ins | moss | ss2ml | L1k4-same-nd0.5-new | False | 39.50 | 0.78 | 38.36 | 0.52 |
| ins | moss | ss2ml | L1k4-same-nd0.5-amax | False | 39.50 | 0.78 | 38.36 | 0.52 |
| ins | moss | ss2ml | L2k2-same-new | False | 40.98 | 2.25 | 39.29 | 1.46 |
| ins | moss | ss2ml | L2k2-same-amax | False | 40.98 | 2.25 | 39.29 | 1.46 |
| ins | moss | ss2ml | L2k2-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k2-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k2-same-nd0.3-new | False | 38.72 | -0.00 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k2-same-nd0.3-amax | False | 38.72 | -0.00 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k2-same-nd0.5-new | False | 38.91 | 0.19 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k2-same-nd0.5-amax | False | 38.91 | 0.19 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k4-same-new | False | 40.98 | 2.25 | 39.28 | 1.44 |
| ins | moss | ss2ml | L2k4-same-amax | False | 40.98 | 2.25 | 39.28 | 1.44 |
| ins | moss | ss2ml | L2k4-any-new | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k4-any-amax | False | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k4-same-nd0.3-new | False | 38.72 | -0.00 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k4-same-nd0.3-amax | False | 38.72 | -0.00 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k4-same-nd0.5-new | False | 38.91 | 0.19 | 37.87 | 0.04 |
| ins | moss | ss2ml | L2k4-same-nd0.5-amax | False | 38.91 | 0.19 | 37.87 | 0.04 |
| ins | moss | ss2ml | L0.5k2-same | True | 39.59 | 0.87 | 38.28 | 0.45 |
| ins | moss | ss2ml | L0.5k2-any | True | 38.77 | 0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L0.5k2-same-nd0.3 | True | 38.86 | 0.14 | 37.89 | 0.05 |
| ins | moss | ss2ml | L0.5k2-same-nd0.5 | True | 38.93 | 0.21 | 38.02 | 0.19 |
| ins | moss | ss2ml | L0.5k4-same | True | 39.09 | 0.37 | 37.99 | 0.16 |
| ins | moss | ss2ml | L0.5k4-any | True | 38.70 | -0.03 | 37.83 | 0.00 |
| ins | moss | ss2ml | L0.5k4-same-nd0.3 | True | 38.73 | 0.01 | 37.85 | 0.02 |
| ins | moss | ss2ml | L0.5k4-same-nd0.5 | True | 38.79 | 0.07 | 37.97 | 0.14 |
| ins | moss | ss2ml | L1k2-same | True | 38.86 | 0.14 | 37.91 | 0.08 |
| ins | moss | ss2ml | L1k2-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k2-same-nd0.3 | True | 38.70 | -0.02 | 37.87 | 0.04 |
| ins | moss | ss2ml | L1k2-same-nd0.5 | True | 38.76 | 0.04 | 37.97 | 0.14 |
| ins | moss | ss2ml | L1k4-same | True | 38.86 | 0.14 | 37.89 | 0.06 |
| ins | moss | ss2ml | L1k4-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k4-same-nd0.3 | True | 38.70 | -0.02 | 37.87 | 0.04 |
| ins | moss | ss2ml | L1k4-same-nd0.5 | True | 38.76 | 0.04 | 37.97 | 0.14 |
| ins | moss | ss2ml | L2k2-same | True | 38.54 | -0.18 | 37.59 | -0.24 |
| ins | moss | ss2ml | L2k2-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k2-same-nd0.3 | True | 38.67 | -0.06 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k2-same-nd0.5 | True | 38.70 | -0.02 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k4-same | True | 38.54 | -0.18 | 37.59 | -0.24 |
| ins | moss | ss2ml | L2k4-any | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k4-same-nd0.3 | True | 38.67 | -0.06 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k4-same-nd0.5 | True | 38.70 | -0.02 | 37.83 | 0.00 |
| ins | moss | ss2ml | L0.5k2-same-amax | True | 39.59 | 0.87 | 38.28 | 0.45 |
| ins | moss | ss2ml | L0.5k2-any-amax | True | 38.77 | 0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L0.5k2-same-nd0.3-amax | True | 38.86 | 0.14 | 37.89 | 0.05 |
| ins | moss | ss2ml | L0.5k2-same-nd0.5-amax | True | 38.93 | 0.21 | 38.02 | 0.19 |
| ins | moss | ss2ml | L0.5k4-same-amax | True | 39.09 | 0.37 | 37.99 | 0.16 |
| ins | moss | ss2ml | L0.5k4-any-amax | True | 38.70 | -0.03 | 37.83 | 0.00 |
| ins | moss | ss2ml | L0.5k4-same-nd0.3-amax | True | 38.73 | 0.01 | 37.85 | 0.02 |
| ins | moss | ss2ml | L0.5k4-same-nd0.5-amax | True | 38.79 | 0.07 | 37.97 | 0.14 |
| ins | moss | ss2ml | L1k2-same-amax | True | 38.86 | 0.14 | 37.91 | 0.08 |
| ins | moss | ss2ml | L1k2-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k2-same-nd0.3-amax | True | 38.70 | -0.02 | 37.87 | 0.04 |
| ins | moss | ss2ml | L1k2-same-nd0.5-amax | True | 38.76 | 0.04 | 37.97 | 0.14 |
| ins | moss | ss2ml | L1k4-same-amax | True | 38.86 | 0.14 | 37.89 | 0.06 |
| ins | moss | ss2ml | L1k4-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L1k4-same-nd0.3-amax | True | 38.70 | -0.02 | 37.87 | 0.04 |
| ins | moss | ss2ml | L1k4-same-nd0.5-amax | True | 38.76 | 0.04 | 37.97 | 0.14 |
| ins | moss | ss2ml | L2k2-same-amax | True | 38.54 | -0.18 | 37.59 | -0.24 |
| ins | moss | ss2ml | L2k2-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k2-same-nd0.3-amax | True | 38.67 | -0.06 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k2-same-nd0.5-amax | True | 38.70 | -0.02 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k4-same-amax | True | 38.54 | -0.18 | 37.59 | -0.24 |
| ins | moss | ss2ml | L2k4-any-amax | True | 38.67 | -0.05 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k4-same-nd0.3-amax | True | 38.67 | -0.06 | 37.83 | 0.00 |
| ins | moss | ss2ml | L2k4-same-nd0.5-amax | True | 38.70 | -0.02 | 37.83 | 0.00 |
| reasg | moss | ss2ml | none | False | 45.53 | 6.81 | 42.78 | 4.95 |
| reasg | moss | ss2ml | emb0 | False | 38.57 | -0.15 | 38.50 | 0.67 |
| reasg | moss | ss2ml | emb05 | False | 38.74 | 0.02 | 39.09 | 1.26 |
| reasg | moss | casc4 | none | False | 45.31 | 6.59 | 43.00 | 5.17 |
| reasg | moss | casc4 | emb0 | False | 38.83 | 0.10 | 38.61 | 0.78 |
| reasg | moss | casc4 | emb05 | False | 38.99 | 0.27 | 38.95 | 1.11 |

