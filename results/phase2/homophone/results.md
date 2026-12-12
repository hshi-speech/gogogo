# Phase 2 — homophone error budget and homophone-constrained correction

CPU only, cached hypotheses. **Part 1 is a reference-aware dev analysis** (error budget and ORACLE ceilings). Part 2 is reference-free at inference: edits use only the same recording's hypothesis text (one device), pypinyin and jieba's built-in dictionary; references are used only for scoring, LOSO selection and the ORACLE precision columns. Code: `mtasr/ensemble/error_budget.py`, `mtasr/ensemble/homophone_fix.py`.

## Part 1 — error budget of the current best (`moss-reattr__split+centroid-m0.05-nonovlonly`), DEV ANALYSIS WITH REFERENCE

Method: meeteval cpCER speaker assignment (scorer's `compute_cpcer`), then a per-pair Levenshtein character alignment (rapidfuzz editops; total errors = cpCER errors exactly, `sum_check`; the S/I/D split can differ from meeteval's by tie-breaking). All numbers in percentage points of reference chars. `sub_hom` = same toneless pinyin (pypinyin default single-char reading), `sub_hom_tone` = the subset that also has the same tone (included in `sub_hom`), `sub_inifin` = same non-empty initial or same final but not same syllable, `sub_other` = rest. `del/ins_paired` = deletion run on reference speaker A matched (rapidfuzz partial-ratio >= 80, >= 2 chars, +-3 s) to an insertion run on a hypothesis speaker other than A's assigned one (= speaker-attribution error); `_unp` = the rest. Overlap: reference chars by their utterance's overlap flag (same definition as CER_ovl); inserted chars by their (uniformly spread) time inside the union of overlapped reference utterances.

### Per recording + MEAN (total = ovl + nonovl)

| recording | cpCER | sub_hom | sub_hom_tone | sub_inifin | sub_other | del_paired | ins_paired | del_unp | ins_unp | sum_check | ORACLE_hom_cpCER | ORACLE_hom_tone_cpCER |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 29.74 | 2.30 | 0.77 | 3.82 | 9.92 | 0.16 | 0.16 | 8.87 | 4.51 | 29.74 | 27.45 | 28.97 |
| 20260909-1_R1 | 32.80 | 2.35 | 0.84 | 3.72 | 9.44 | 1.41 | 1.39 | 9.49 | 4.99 | 32.80 | 30.45 | 31.96 |
| 20260909-6_D1 | 54.15 | 1.03 | 0.53 | 2.96 | 18.82 | 2.12 | 2.15 | 17.54 | 9.52 | 54.15 | 53.11 | 53.62 |
| 20260909-6_R1 | 55.96 | 0.83 | 0.38 | 2.98 | 21.16 | 1.03 | 1.02 | 19.71 | 9.22 | 55.96 | 55.13 | 55.58 |
| 20260915-6_D1 | 20.23 | 0.51 | 0.30 | 1.87 | 5.66 | 0.00 | 0.00 | 10.29 | 1.91 | 20.23 | 19.73 | 19.94 |
| 20260915-6_R1 | 20.96 | 0.53 | 0.33 | 1.12 | 6.67 | 0.39 | 0.39 | 8.82 | 3.04 | 20.96 | 20.43 | 20.63 |
| MEAN D1 | 34.71 | 1.28 | 0.53 | 2.88 | 11.47 | 0.76 | 0.77 | 12.23 | 5.32 | 34.71 | 33.43 | 34.18 |
| MEAN R1 | 36.57 | 1.24 | 0.52 | 2.61 | 12.42 | 0.94 | 0.94 | 12.67 | 5.75 | 36.57 | 35.34 | 36.06 |

### Overlap vs non-overlap split

| recording | region | sub_hom | sub_hom_tone | sub_inifin | sub_other | del_paired | ins_paired | del_unp | ins_unp |
|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | ovl | 1.42 | 0.53 | 2.16 | 6.41 | 0.16 | 0.13 | 6.90 | 2.35 |
| 20260909-1_D1 | nonovl | 0.88 | 0.24 | 1.66 | 3.51 | 0.00 | 0.03 | 1.97 | 2.16 |
| 20260909-1_R1 | ovl | 1.46 | 0.56 | 2.10 | 5.92 | 1.25 | 1.23 | 7.37 | 2.79 |
| 20260909-1_R1 | nonovl | 0.89 | 0.28 | 1.62 | 3.52 | 0.16 | 0.16 | 2.12 | 2.20 |
| 20260909-6_D1 | ovl | 0.76 | 0.41 | 2.48 | 16.93 | 1.93 | 1.97 | 16.10 | 6.70 |
| 20260909-6_D1 | nonovl | 0.27 | 0.12 | 0.48 | 1.89 | 0.19 | 0.18 | 1.44 | 2.82 |
| 20260909-6_R1 | ovl | 0.54 | 0.25 | 2.55 | 19.45 | 1.03 | 0.94 | 17.62 | 6.55 |
| 20260909-6_R1 | nonovl | 0.29 | 0.14 | 0.44 | 1.72 | 0.00 | 0.08 | 2.08 | 2.67 |
| 20260915-6_D1 | ovl | 0.50 | 0.29 | 1.60 | 5.16 | 0.00 | 0.00 | 9.76 | 1.66 |
| 20260915-6_D1 | nonovl | 0.01 | 0.01 | 0.27 | 0.50 | 0.00 | 0.00 | 0.53 | 0.25 |
| 20260915-6_R1 | ovl | 0.48 | 0.31 | 1.01 | 6.43 | 0.39 | 0.39 | 7.67 | 2.74 |
| 20260915-6_R1 | nonovl | 0.05 | 0.02 | 0.11 | 0.24 | 0.00 | 0.00 | 1.14 | 0.31 |
| MEAN D1 | ovl | 0.89 | 0.41 | 2.08 | 9.50 | 0.70 | 0.70 | 10.92 | 3.57 |
| MEAN D1 | nonovl | 0.39 | 0.12 | 0.80 | 1.97 | 0.06 | 0.07 | 1.31 | 1.75 |
| MEAN R1 | ovl | 0.83 | 0.37 | 1.89 | 10.60 | 0.89 | 0.86 | 10.89 | 4.03 |
| MEAN R1 | nonovl | 0.41 | 0.15 | 0.72 | 1.83 | 0.05 | 0.08 | 1.78 | 1.73 |

### Convention cases (counts per recording; MEAN rows = mean count)

| recording | sub_ta_pp | sub_er_ha | del_er | ins_er | del_ha | ins_ha | sub_hom_anyreading |
|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 0.01 | 66.00 | 0.00 | 126.00 | 51.00 | 0.00 | 2.75 |
| 20260909-1_R1 | 0.00 | 65.00 | 0.00 | 133.00 | 54.00 | 0.00 | 2.83 |
| 20260909-6_D1 | 0.12 | 94.00 | 9.00 | 99.00 | 65.00 | 0.00 | 1.36 |
| 20260909-6_R1 | 0.05 | 105.00 | 9.00 | 95.00 | 54.00 | 0.00 | 1.18 |
| 20260915-6_D1 | 0.12 | 27.00 | 39.00 | 18.00 | 7.00 | 0.00 | 0.81 |
| 20260915-6_R1 | 0.16 | 45.00 | 51.00 | 26.00 | 2.00 | 0.00 | 0.74 |
| MEAN D1 | 0.08 | 62.33 | 16.00 | 81.00 | 41.00 | 0.00 | 1.64 |
| MEAN R1 | 0.07 | 71.67 | 20.00 | 84.67 | 36.67 | 0.00 | 1.58 |

`sub_ta_pp` = 他/她/它 confusions (pp); `sub_er_ha` = substitutions involving 儿 or 哈 (count); `sub_hom_anyreading` = same-pinyin when any heteronym reading counts (pp, upper variant of `sub_hom`).

**ORACLE homophone-only corrector**: `ORACLE_hom_cpCER` = cpCER after replacing every same-pinyin substituted character by the reference character and re-scoring (toneless); `ORACLE_hom_tone_cpCER` the tone-sensitive version. NOT achievable; an upper bound for any homophone corrector.

### Same budget on the MOSS baseline (for reference)

| recording | cpCER | sub_hom | sub_hom_tone | sub_inifin | sub_other | del_paired | ins_paired | del_unp | ins_unp | sum_check | ORACLE_hom_cpCER | ORACLE_hom_tone_cpCER |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 31.68 | 2.24 | 0.76 | 3.74 | 10.42 | 0.60 | 0.61 | 9.22 | 4.85 | 31.68 | 29.44 | 30.93 |
| 20260909-1_R1 | 32.57 | 2.36 | 0.84 | 3.76 | 9.32 | 1.49 | 1.46 | 9.33 | 4.85 | 32.57 | 30.21 | 31.74 |
| 20260909-6_D1 | 64.25 | 0.91 | 0.45 | 2.51 | 19.45 | 4.03 | 4.19 | 20.66 | 12.50 | 64.25 | 63.34 | 63.80 |
| 20260909-6_R1 | 60.00 | 0.74 | 0.33 | 3.06 | 23.12 | 1.78 | 1.82 | 20.01 | 9.46 | 60.00 | 59.27 | 59.68 |
| 20260915-6_D1 | 20.23 | 0.51 | 0.30 | 1.87 | 5.66 | 0.00 | 0.00 | 10.29 | 1.91 | 20.23 | 19.73 | 19.94 |
| 20260915-6_R1 | 20.92 | 0.53 | 0.33 | 1.12 | 6.67 | 0.37 | 0.37 | 8.82 | 3.04 | 20.92 | 20.39 | 20.59 |
| MEAN D1 | 38.72 | 1.22 | 0.50 | 2.71 | 11.84 | 1.54 | 1.60 | 13.39 | 6.42 | 38.72 | 37.50 | 38.22 |
| MEAN R1 | 37.83 | 1.21 | 0.50 | 2.65 | 13.04 | 1.21 | 1.22 | 12.72 | 5.79 | 37.83 | 36.62 | 37.33 |

### Top-30 substitution pairs, D1 (summed over the 3 sessions; ref -> hyp)

| ref | hyp | count | cls | ref_py | hyp_py |
|---|---|---|---|---|---|
| 了 | 的 | 19 | inifin | le5 | de5 |
| 啊 | 呀 | 15 | inifin | a5 | ya5 |
| 了 | 嘞 | 14 | inifin | le5 | lei5 |
| 的 | 那 | 13 | other | de5 | na4 |
| 这 | 那 | 13 | other | zhe4 | na4 |
| 都 | 就 | 11 | other | dou1 | jiu4 |
| 她 | 他 | 11 | hom_sametone | ta1 | ta1 |
| 面 | 儿 | 10 | other | mian4 | er2 |
| 垃 | 拉 | 10 | hom_sametone | la1 | la1 |
| 圾 | 基 | 10 | hom_sametone | ji1 | ji1 |
| 的 | 了 | 10 | inifin | de5 | le5 |
| 就 | 都 | 8 | other | jiu4 | dou1 |
| 是 | 儿 | 8 | other | shi4 | er2 |
| 买 | 卖 | 7 | hom_difftone | mai3 | mai4 |
| 呀 | 啊 | 7 | inifin | ya5 | a5 |
| 踢 | 贴 | 7 | inifin | ti1 | tie1 |
| 哈 | 对 | 7 | other | ha1 | dui4 |
| 啊 | 哦 | 7 | other | a5 | o2 |
| 你 | 那 | 6 | inifin | ni3 | na4 |
| 的 | 是 | 6 | other | de5 | shi4 |
| 这 | 就 | 6 | other | zhe4 | jiu4 |
| 对 | 个 | 5 | other | dui4 | ge4 |
| 有 | 我 | 5 | other | you3 | wo3 |
| 哦 | 啊 | 5 | other | o2 | a5 |
| 了 | 个 | 5 | inifin | le5 | ge4 |
| 呃 | 啊 | 5 | other | e4 | a5 |
| 我 | 啊 | 5 | other | wo3 | a5 |
| 着 | 个 | 5 | inifin | zhe5 | ge4 |
| 我 | 儿 | 5 | other | wo3 | er2 |
| 啊 | 儿 | 5 | other | a5 | er2 |

### Top-30 substitution pairs, R1 (summed over the 3 sessions; ref -> hyp)

| ref | hyp | count | cls | ref_py | hyp_py |
|---|---|---|---|---|---|
| 的 | 那 | 12 | other | de5 | na4 |
| 了 | 嘞 | 11 | inifin | le5 | lei5 |
| 啊 | 呀 | 10 | inifin | a5 | ya5 |
| 垃 | 拉 | 10 | hom_sametone | la1 | la1 |
| 圾 | 机 | 10 | hom_sametone | ji1 | ji1 |
| 了 | 的 | 8 | inifin | le5 | de5 |
| 都 | 就 | 8 | other | dou1 | jiu4 |
| 这 | 那 | 8 | other | zhe4 | na4 |
| 哪 | 那 | 8 | hom_difftone | na3 | na4 |
| 面 | 儿 | 7 | other | mian4 | er2 |
| 爆 | 包 | 7 | hom_difftone | bao4 | bao1 |
| 踢 | 贴 | 7 | inifin | ti1 | tie1 |
| 她 | 他 | 7 | hom_sametone | ta1 | ta1 |
| 他 | 她 | 7 | hom_sametone | ta1 | ta1 |
| 就 | 都 | 6 | other | jiu4 | dou1 |
| 了 | 儿 | 6 | other | le5 | er2 |
| 买 | 卖 | 6 | hom_difftone | mai3 | mai4 |
| 林 | 灵 | 6 | inifin | lin2 | ling2 |
| 吗 | 嘛 | 6 | hom_sametone | ma5 | ma5 |
| 这 | 就 | 6 | other | zhe4 | jiu4 |
| 不 | 这 | 5 | other | bu4 | zhe4 |
| 哦 | 啊 | 5 | other | o2 | a5 |
| 嗯 | 啊 | 5 | other | n2 | a5 |
| 哈 | 啊 | 5 | inifin | ha1 | a5 |
| 的 | 都 | 5 | inifin | de5 | dou1 |
| 的 | 了 | 5 | inifin | de5 | le5 |
| 哈 | 儿 | 5 | other | ha1 | er2 |
| 去 | 儿 | 5 | other | qu4 | er2 |
| 啊 | 个 | 5 | other | a5 | ge4 |
| 啊 | 哦 | 5 | other | a5 | o2 |

## Part 2 — reference-free homophone-constrained correction

Configs: `lex-{tl|t}-f{F}-n{N}-r{zero|R}` = mechanism (a), toneless (tl) or tone-sensitive (t) pinyin, candidate dictionary frequency > F, spans of whole jieba tokens of 2..N chars, n-gram frequency must be 0 (`rzero` = as specified) or < candidate/R (`r100`, `r10` = extension). `cons-{tl|t}-k{K}-{token|ngram}` = mechanism (b): a 2-3-char jieba token is replaced by a same-pinyin spelling occurring >= K times as often in the same recording's transcript. Single-character segments are never edited. Grid: F in {1e5,3e4,1e4,3e3,1e3,300,100,30}, N in {2,3,4}, K in {10,6,4,3,2}.

LOSO: for each held-out session the config with the lowest mean cpCER over the other two sessions (both devices, parameters shared across D1/R1) is applied to both devices of the held-out session; the no-op is in every grid and wins ties (conservative). In-sample = best config on all 6 recordings.

### In-sample / LOSO per family (cpCER MEAN, %)

| system | family | insample_cfg | best_active_cfg | noop_D1 | insample_D1 | best_active_D1 | LOSO_D1 | noop_R1 | insample_R1 | best_active_R1 | LOSO_R1 | best_active_edits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-rzero | noop | lex-tl-f30000-n2-rzero | 34.71 | 34.71 | 34.71 | 34.71 | 36.57 | 36.57 | 36.58 | 36.57 | 3 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-rzero | noop | lex-t-f10000-n2-rzero | 34.71 | 34.71 | 34.71 | 34.71 | 36.57 | 36.57 | 36.58 | 36.57 | 4 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-token | noop | cons-tl-k10-token | 34.71 | 34.71 | 34.72 | 34.71 | 36.57 | 36.57 | 36.61 | 36.57 | 15 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-token | noop | cons-t-k4-token | 34.71 | 34.71 | 34.71 | 34.71 | 36.57 | 36.57 | 36.58 | 36.58 | 2 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-ngram | noop | cons-tl-k10-ngram | 34.71 | 34.71 | 34.72 | 34.71 | 36.57 | 36.57 | 36.61 | 36.57 | 17 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-ngram | noop | cons-t-k10-ngram | 34.71 | 34.71 | 34.71 | 34.73 | 36.57 | 36.57 | 36.57 | 36.59 | 2 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-r100 | noop | lex-tl-f30000-n2-r100 | 34.71 | 34.71 | 34.71 | 34.71 | 36.57 | 36.57 | 36.57 | 36.57 | 4 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-r100 | noop | lex-t-f10000-n2-r100 | 34.71 | 34.71 | 34.71 | 34.71 | 36.57 | 36.57 | 36.58 | 36.57 | 4 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-r10 | noop | lex-tl-f30000-n2-r10 | 34.71 | 34.71 | 34.71 | 34.71 | 36.57 | 36.57 | 36.57 | 36.57 | 8 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-r10 | noop | lex-t-f10000-n2-r10 | 34.71 | 34.71 | 34.71 | 34.71 | 36.57 | 36.57 | 36.58 | 36.57 | 4 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-ANY (all lex configs incl. extensions) | noop | lex-t-f10000-n2-rzero | 34.71 | 34.71 | 34.71 | 34.71 | 36.57 | 36.57 | 36.58 | 36.57 | 4 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-ANY | noop | cons-t-k10-ngram | 34.71 | 34.71 | 34.71 | 34.71 | 36.57 | 36.57 | 36.57 | 36.58 | 2 |
| moss_transcribe_diarize | lex-tl-rzero | noop | lex-tl-f30000-n2-rzero | 38.72 | 38.72 | 38.73 | 38.72 | 37.83 | 37.83 | 37.83 | 37.83 | 3 |
| moss_transcribe_diarize | lex-t-rzero | noop | lex-t-f10000-n2-rzero | 38.72 | 38.72 | 38.72 | 38.72 | 37.83 | 37.83 | 37.83 | 37.83 | 4 |
| moss_transcribe_diarize | cons-tl-token | noop | cons-tl-k10-token | 38.72 | 38.72 | 38.73 | 38.72 | 37.83 | 37.83 | 37.86 | 37.83 | 15 |
| moss_transcribe_diarize | cons-t-token | noop | cons-t-k4-token | 38.72 | 38.72 | 38.73 | 38.73 | 37.83 | 37.83 | 37.83 | 37.84 | 2 |
| moss_transcribe_diarize | cons-tl-ngram | noop | cons-tl-k10-ngram | 38.72 | 38.72 | 38.74 | 38.72 | 37.83 | 37.83 | 37.87 | 37.83 | 17 |
| moss_transcribe_diarize | cons-t-ngram | noop | cons-t-k10-ngram | 38.72 | 38.72 | 38.72 | 38.72 | 37.83 | 37.83 | 37.83 | 37.83 | 2 |
| moss_transcribe_diarize | lex-tl-r100 | noop | lex-tl-f30000-n2-r100 | 38.72 | 38.72 | 38.73 | 38.72 | 37.83 | 37.83 | 37.83 | 37.83 | 4 |
| moss_transcribe_diarize | lex-t-r100 | noop | lex-t-f10000-n2-r100 | 38.72 | 38.72 | 38.72 | 38.72 | 37.83 | 37.83 | 37.83 | 37.83 | 4 |
| moss_transcribe_diarize | lex-tl-r10 | noop | lex-tl-f30000-n2-r10 | 38.72 | 38.72 | 38.73 | 38.72 | 37.83 | 37.83 | 37.83 | 37.83 | 8 |
| moss_transcribe_diarize | lex-t-r10 | noop | lex-t-f10000-n2-r10 | 38.72 | 38.72 | 38.72 | 38.72 | 37.83 | 37.83 | 37.83 | 37.83 | 4 |
| moss_transcribe_diarize | lex-ANY (all lex configs incl. extensions) | noop | lex-t-f10000-n2-rzero | 38.72 | 38.72 | 38.72 | 38.72 | 37.83 | 37.83 | 37.83 | 37.83 | 4 |
| moss_transcribe_diarize | cons-ANY | noop | cons-t-k10-ngram | 38.72 | 38.72 | 38.72 | 38.73 | 37.83 | 37.83 | 37.83 | 37.84 | 2 |

LOSO selections: `moss-reattr/lex-tl-rzero`: 20260909-1:noop; 20260909-6:noop; 20260915-6:noop; `moss-reattr/lex-t-rzero`: 20260909-1:noop; 20260909-6:noop; 20260915-6:noop; `moss-reattr/cons-tl-token`: 20260909-1:noop; 20260909-6:noop; 20260915-6:noop; `moss-reattr/cons-t-token`: 20260909-1:noop; 20260909-6:noop; 20260915-6:cons-t-k2-token; `moss-reattr/cons-tl-ngram`: 20260909-1:noop; 20260909-6:noop; 20260915-6:noop; `moss-reattr/cons-t-ngram`: 20260909-1:noop; 20260909-6:noop; 20260915-6:cons-t-k2-ngram; `moss_transcr/lex-tl-rzero`: 20260909-1:noop; 20260909-6:noop; 20260915-6:noop; `moss_transcr/lex-t-rzero`: 20260909-1:noop; 20260909-6:noop; 20260915-6:noop; `moss_transcr/cons-tl-token`: 20260909-1:noop; 20260909-6:noop; 20260915-6:noop; `moss_transcr/cons-t-token`: 20260909-1:noop; 20260909-6:noop; 20260915-6:cons-t-k2-token; `moss_transcr/cons-tl-ngram`: 20260909-1:noop; 20260909-6:noop; 20260915-6:noop; `moss_transcr/cons-t-ngram`: 20260909-1:noop; 20260909-6:noop; 20260915-6:noop

### Edits and ORACLE precision per config (both devices, all 3 sessions summed; d_cpCER = mean over 6 recordings vs no-op)

`or_fixed` = edited char now equals the reference char; `or_broke` = edited char was correct before; `or_wrong2wrong` = was a substitution and is still wrong; `or_on_ins` = edited char was an insertion. precision_ORACLE = fixed / edits.

| system | config | n_edits | or_fixed | or_broke | or_wrong2wrong | or_on_ins | or_unaligned | cpCER | d_cpCER_mean6 | precision_ORACLE | net_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-k10-ngram | 2 | 0 | 0 | 2 | 0 | 0 | 35.640 | -0.000 | 0.000 | 0 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-k2-ngram | 18 | 1 | 12 | 5 | 0 | 0 | 35.659 | 0.019 | 0.056 | -11 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-k2-token | 5 | 1 | 4 | 0 | 0 | 0 | 35.645 | 0.005 | 0.200 | -3 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-k3-ngram | 8 | 0 | 6 | 2 | 0 | 0 | 35.651 | 0.011 | 0.000 | -6 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-k3-token | 2 | 0 | 2 | 0 | 0 | 0 | 35.644 | 0.004 | 0.000 | -2 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-k4-ngram | 8 | 0 | 6 | 2 | 0 | 0 | 35.651 | 0.011 | 0.000 | -6 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-k4-token | 2 | 0 | 2 | 0 | 0 | 0 | 35.644 | 0.004 | 0.000 | -2 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-t-k6-ngram | 2 | 0 | 0 | 2 | 0 | 0 | 35.640 | -0.000 | 0.000 | 0 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k10-ngram | 17 | 0 | 12 | 3 | 2 | 0 | 35.666 | 0.026 | 0.000 | -12 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k10-token | 15 | 0 | 11 | 2 | 2 | 0 | 35.663 | 0.023 | 0.000 | -11 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k2-ngram | 158 | 11 | 105 | 30 | 12 | 0 | 35.815 | 0.175 | 0.070 | -94 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k2-token | 92 | 6 | 57 | 15 | 14 | 0 | 35.739 | 0.098 | 0.065 | -51 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k3-ngram | 81 | 8 | 49 | 16 | 8 | 0 | 35.714 | 0.074 | 0.099 | -41 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k3-token | 43 | 1 | 23 | 11 | 8 | 0 | 35.686 | 0.046 | 0.023 | -22 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k4-ngram | 56 | 2 | 40 | 12 | 2 | 0 | 35.713 | 0.073 | 0.036 | -38 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k4-token | 30 | 1 | 21 | 5 | 3 | 0 | 35.681 | 0.041 | 0.033 | -20 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k6-ngram | 40 | 0 | 29 | 9 | 2 | 0 | 35.697 | 0.057 | 0.000 | -29 |
| moss-reattr__split+centroid-m0.05-nonovlonly | cons-tl-k6-token | 27 | 1 | 19 | 5 | 2 | 0 | 35.678 | 0.038 | 0.037 | -18 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f100-n2-r10 | 552 | 13 | 392 | 112 | 35 | 0 | 36.404 | 0.764 | 0.024 | -379 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f100-n2-r100 | 500 | 11 | 353 | 104 | 32 | 0 | 36.333 | 0.693 | 0.022 | -342 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f100-n2-rzero | 468 | 8 | 329 | 99 | 32 | 0 | 36.293 | 0.653 | 0.017 | -321 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f100-n3-r10 | 554 | 13 | 392 | 114 | 35 | 0 | 36.404 | 0.764 | 0.023 | -379 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f100-n3-r100 | 502 | 11 | 353 | 106 | 32 | 0 | 36.333 | 0.693 | 0.022 | -342 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f100-n3-rzero | 470 | 8 | 329 | 101 | 32 | 0 | 36.293 | 0.653 | 0.017 | -321 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f100-n4-r10 | 554 | 13 | 392 | 114 | 35 | 0 | 36.404 | 0.764 | 0.023 | -379 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f100-n4-r100 | 502 | 11 | 353 | 106 | 32 | 0 | 36.333 | 0.693 | 0.022 | -342 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f100-n4-rzero | 470 | 8 | 329 | 101 | 32 | 0 | 36.293 | 0.653 | 0.017 | -321 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f1000-n2-r10 | 165 | 3 | 116 | 33 | 13 | 0 | 35.864 | 0.224 | 0.018 | -113 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f1000-n2-r100 | 149 | 3 | 104 | 31 | 11 | 0 | 35.843 | 0.203 | 0.020 | -101 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f1000-n2-rzero | 124 | 2 | 84 | 27 | 11 | 0 | 35.807 | 0.167 | 0.016 | -82 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f1000-n3-r10 | 165 | 3 | 116 | 33 | 13 | 0 | 35.864 | 0.224 | 0.018 | -113 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f1000-n3-r100 | 149 | 3 | 104 | 31 | 11 | 0 | 35.843 | 0.203 | 0.020 | -101 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f1000-n3-rzero | 124 | 2 | 84 | 27 | 11 | 0 | 35.807 | 0.167 | 0.016 | -82 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f1000-n4-r10 | 165 | 3 | 116 | 33 | 13 | 0 | 35.864 | 0.224 | 0.018 | -113 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f1000-n4-r100 | 149 | 3 | 104 | 31 | 11 | 0 | 35.843 | 0.203 | 0.020 | -101 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f1000-n4-rzero | 124 | 2 | 84 | 27 | 11 | 0 | 35.807 | 0.167 | 0.016 | -82 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f10000-n2-r10 | 4 | 0 | 1 | 2 | 1 | 0 | 35.642 | 0.002 | 0.000 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f10000-n2-r100 | 4 | 0 | 1 | 2 | 1 | 0 | 35.642 | 0.002 | 0.000 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f10000-n2-rzero | 4 | 0 | 1 | 2 | 1 | 0 | 35.642 | 0.002 | 0.000 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f10000-n3-r10 | 4 | 0 | 1 | 2 | 1 | 0 | 35.642 | 0.002 | 0.000 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f10000-n3-r100 | 4 | 0 | 1 | 2 | 1 | 0 | 35.642 | 0.002 | 0.000 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f10000-n3-rzero | 4 | 0 | 1 | 2 | 1 | 0 | 35.642 | 0.002 | 0.000 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f10000-n4-r10 | 4 | 0 | 1 | 2 | 1 | 0 | 35.642 | 0.002 | 0.000 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f10000-n4-r100 | 4 | 0 | 1 | 2 | 1 | 0 | 35.642 | 0.002 | 0.000 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f10000-n4-rzero | 4 | 0 | 1 | 2 | 1 | 0 | 35.642 | 0.002 | 0.000 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f30-n2-r10 | 711 | 14 | 512 | 143 | 42 | 0 | 36.652 | 1.012 | 0.020 | -498 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f30-n2-r100 | 643 | 12 | 460 | 132 | 39 | 0 | 36.556 | 0.915 | 0.019 | -448 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f30-n2-rzero | 611 | 9 | 436 | 127 | 39 | 0 | 36.515 | 0.875 | 0.015 | -427 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f30-n3-r10 | 713 | 14 | 514 | 143 | 42 | 0 | 36.656 | 1.016 | 0.020 | -500 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f30-n3-r100 | 645 | 12 | 462 | 132 | 39 | 0 | 36.560 | 0.919 | 0.019 | -450 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f30-n3-rzero | 613 | 9 | 438 | 127 | 39 | 0 | 36.519 | 0.879 | 0.015 | -429 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f30-n4-r10 | 713 | 14 | 514 | 143 | 42 | 0 | 36.656 | 1.016 | 0.020 | -500 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f30-n4-r100 | 645 | 12 | 462 | 132 | 39 | 0 | 36.560 | 0.919 | 0.019 | -450 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f30-n4-rzero | 613 | 9 | 438 | 127 | 39 | 0 | 36.519 | 0.879 | 0.015 | -429 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f300-n2-r10 | 314 | 9 | 229 | 57 | 19 | 0 | 36.080 | 0.440 | 0.029 | -220 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f300-n2-r100 | 296 | 9 | 215 | 55 | 17 | 0 | 36.055 | 0.415 | 0.030 | -206 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f300-n2-rzero | 264 | 6 | 191 | 50 | 17 | 0 | 36.015 | 0.375 | 0.023 | -185 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f300-n3-r10 | 314 | 9 | 229 | 57 | 19 | 0 | 36.080 | 0.440 | 0.029 | -220 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f300-n3-r100 | 296 | 9 | 215 | 55 | 17 | 0 | 36.055 | 0.415 | 0.030 | -206 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f300-n3-rzero | 264 | 6 | 191 | 50 | 17 | 0 | 36.015 | 0.375 | 0.023 | -185 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f300-n4-r10 | 314 | 9 | 229 | 57 | 19 | 0 | 36.080 | 0.440 | 0.029 | -220 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f300-n4-r100 | 296 | 9 | 215 | 55 | 17 | 0 | 36.055 | 0.415 | 0.030 | -206 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f300-n4-rzero | 264 | 6 | 191 | 50 | 17 | 0 | 36.015 | 0.375 | 0.023 | -185 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f3000-n2-r10 | 58 | 0 | 40 | 10 | 8 | 0 | 35.719 | 0.079 | 0.000 | -40 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f3000-n2-r100 | 50 | 0 | 36 | 8 | 6 | 0 | 35.712 | 0.072 | 0.000 | -36 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f3000-n2-rzero | 36 | 0 | 24 | 6 | 6 | 0 | 35.690 | 0.050 | 0.000 | -24 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f3000-n3-r10 | 58 | 0 | 40 | 10 | 8 | 0 | 35.719 | 0.079 | 0.000 | -40 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f3000-n3-r100 | 50 | 0 | 36 | 8 | 6 | 0 | 35.712 | 0.072 | 0.000 | -36 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f3000-n3-rzero | 36 | 0 | 24 | 6 | 6 | 0 | 35.690 | 0.050 | 0.000 | -24 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f3000-n4-r10 | 58 | 0 | 40 | 10 | 8 | 0 | 35.719 | 0.079 | 0.000 | -40 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f3000-n4-r100 | 50 | 0 | 36 | 8 | 6 | 0 | 35.712 | 0.072 | 0.000 | -36 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-t-f3000-n4-rzero | 36 | 0 | 24 | 6 | 6 | 0 | 35.690 | 0.050 | 0.000 | -24 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f100-n2-r10 | 3292 | 39 | 2365 | 700 | 188 | 0 | 40.312 | 4.672 | 0.012 | -2326 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f100-n2-r100 | 2914 | 35 | 2089 | 616 | 174 | 0 | 39.778 | 4.137 | 0.012 | -2054 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f100-n2-rzero | 2723 | 31 | 1945 | 582 | 165 | 0 | 39.498 | 3.858 | 0.011 | -1914 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f100-n3-r10 | 3309 | 39 | 2375 | 705 | 190 | 0 | 40.333 | 4.693 | 0.012 | -2336 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f100-n3-r100 | 2930 | 35 | 2099 | 620 | 176 | 0 | 39.799 | 4.158 | 0.012 | -2064 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f100-n3-rzero | 2741 | 31 | 1955 | 588 | 167 | 0 | 39.519 | 3.878 | 0.011 | -1924 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f100-n4-r10 | 3309 | 39 | 2375 | 705 | 190 | 0 | 40.333 | 4.693 | 0.012 | -2336 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f100-n4-r100 | 2930 | 35 | 2099 | 620 | 176 | 0 | 39.799 | 4.158 | 0.012 | -2064 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f100-n4-rzero | 2741 | 31 | 1955 | 588 | 167 | 0 | 39.519 | 3.878 | 0.011 | -1924 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f1000-n2-r10 | 1117 | 7 | 819 | 235 | 56 | 0 | 37.269 | 1.629 | 0.006 | -812 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f1000-n2-r100 | 963 | 7 | 685 | 221 | 50 | 0 | 37.006 | 1.365 | 0.007 | -678 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f1000-n2-rzero | 827 | 5 | 588 | 189 | 45 | 0 | 36.816 | 1.175 | 0.006 | -583 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f1000-n3-r10 | 1117 | 7 | 819 | 235 | 56 | 0 | 37.269 | 1.629 | 0.006 | -812 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f1000-n3-r100 | 963 | 7 | 685 | 221 | 50 | 0 | 37.006 | 1.365 | 0.007 | -678 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f1000-n3-rzero | 827 | 5 | 588 | 189 | 45 | 0 | 36.816 | 1.175 | 0.006 | -583 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f1000-n4-r10 | 1117 | 7 | 819 | 235 | 56 | 0 | 37.269 | 1.629 | 0.006 | -812 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f1000-n4-r100 | 963 | 7 | 685 | 221 | 50 | 0 | 37.006 | 1.365 | 0.007 | -678 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f1000-n4-rzero | 827 | 5 | 588 | 189 | 45 | 0 | 36.816 | 1.175 | 0.006 | -583 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f10000-n2-r10 | 211 | 1 | 160 | 44 | 6 | 0 | 35.963 | 0.323 | 0.005 | -159 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f10000-n2-r100 | 148 | 1 | 105 | 36 | 6 | 0 | 35.847 | 0.207 | 0.007 | -104 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f10000-n2-rzero | 122 | 0 | 85 | 31 | 6 | 0 | 35.804 | 0.164 | 0.000 | -85 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f10000-n3-r10 | 211 | 1 | 160 | 44 | 6 | 0 | 35.963 | 0.323 | 0.005 | -159 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f10000-n3-r100 | 148 | 1 | 105 | 36 | 6 | 0 | 35.847 | 0.207 | 0.007 | -104 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f10000-n3-rzero | 122 | 0 | 85 | 31 | 6 | 0 | 35.804 | 0.164 | 0.000 | -85 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f10000-n4-r10 | 211 | 1 | 160 | 44 | 6 | 0 | 35.963 | 0.323 | 0.005 | -159 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f10000-n4-r100 | 148 | 1 | 105 | 36 | 6 | 0 | 35.847 | 0.207 | 0.007 | -104 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f10000-n4-rzero | 122 | 0 | 85 | 31 | 6 | 0 | 35.804 | 0.164 | 0.000 | -85 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30-n2-r10 | 4810 | 52 | 3530 | 951 | 277 | 0 | 42.542 | 6.902 | 0.011 | -3478 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30-n2-r100 | 4331 | 47 | 3192 | 839 | 253 | 0 | 41.889 | 6.248 | 0.011 | -3145 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30-n2-rzero | 4162 | 43 | 3070 | 805 | 244 | 0 | 41.656 | 6.016 | 0.010 | -3027 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30-n3-r10 | 4832 | 52 | 3547 | 954 | 279 | 0 | 42.577 | 6.937 | 0.011 | -3495 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30-n3-r100 | 4352 | 47 | 3209 | 841 | 255 | 0 | 41.924 | 6.283 | 0.011 | -3162 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30-n3-rzero | 4185 | 43 | 3087 | 809 | 246 | 0 | 41.691 | 6.051 | 0.010 | -3044 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30-n4-r10 | 4832 | 52 | 3547 | 954 | 279 | 0 | 42.577 | 6.937 | 0.011 | -3495 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30-n4-r100 | 4352 | 47 | 3209 | 841 | 255 | 0 | 41.924 | 6.283 | 0.011 | -3162 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30-n4-rzero | 4185 | 43 | 3087 | 809 | 246 | 0 | 41.691 | 6.051 | 0.010 | -3044 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f300-n2-r10 | 2096 | 25 | 1518 | 440 | 113 | 0 | 38.625 | 2.985 | 0.012 | -1493 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f300-n2-r100 | 1879 | 23 | 1357 | 397 | 102 | 0 | 38.319 | 2.679 | 0.012 | -1334 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f300-n2-rzero | 1681 | 19 | 1207 | 362 | 93 | 0 | 38.026 | 2.386 | 0.011 | -1188 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f300-n3-r10 | 2101 | 25 | 1522 | 441 | 113 | 0 | 38.634 | 2.994 | 0.012 | -1497 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f300-n3-r100 | 1883 | 23 | 1361 | 397 | 102 | 0 | 38.328 | 2.688 | 0.012 | -1338 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f300-n3-rzero | 1685 | 19 | 1211 | 362 | 93 | 0 | 38.035 | 2.395 | 0.011 | -1192 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f300-n4-r10 | 2101 | 25 | 1522 | 441 | 113 | 0 | 38.634 | 2.994 | 0.012 | -1497 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f300-n4-r100 | 1883 | 23 | 1361 | 397 | 102 | 0 | 38.328 | 2.688 | 0.012 | -1338 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f300-n4-rzero | 1685 | 19 | 1211 | 362 | 93 | 0 | 38.035 | 2.395 | 0.011 | -1192 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f3000-n2-r10 | 552 | 2 | 408 | 113 | 29 | 0 | 36.455 | 0.815 | 0.004 | -406 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f3000-n2-r100 | 448 | 2 | 319 | 101 | 26 | 0 | 36.276 | 0.635 | 0.004 | -317 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f3000-n2-rzero | 369 | 1 | 256 | 91 | 21 | 0 | 36.150 | 0.510 | 0.003 | -255 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f3000-n3-r10 | 552 | 2 | 408 | 113 | 29 | 0 | 36.455 | 0.815 | 0.004 | -406 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f3000-n3-r100 | 448 | 2 | 319 | 101 | 26 | 0 | 36.276 | 0.635 | 0.004 | -317 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f3000-n3-rzero | 369 | 1 | 256 | 91 | 21 | 0 | 36.150 | 0.510 | 0.003 | -255 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f3000-n4-r10 | 552 | 2 | 408 | 113 | 29 | 0 | 36.455 | 0.815 | 0.004 | -406 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f3000-n4-r100 | 448 | 2 | 319 | 101 | 26 | 0 | 36.276 | 0.635 | 0.004 | -317 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f3000-n4-rzero | 369 | 1 | 256 | 91 | 21 | 0 | 36.150 | 0.510 | 0.003 | -255 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30000-n2-r10 | 8 | 1 | 2 | 5 | 0 | 0 | 35.642 | 0.002 | 0.125 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30000-n2-r100 | 4 | 1 | 2 | 1 | 0 | 0 | 35.642 | 0.002 | 0.250 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30000-n2-rzero | 3 | 0 | 2 | 1 | 0 | 0 | 35.645 | 0.004 | 0.000 | -2 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30000-n3-r10 | 8 | 1 | 2 | 5 | 0 | 0 | 35.642 | 0.002 | 0.125 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30000-n3-r100 | 4 | 1 | 2 | 1 | 0 | 0 | 35.642 | 0.002 | 0.250 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30000-n3-rzero | 3 | 0 | 2 | 1 | 0 | 0 | 35.645 | 0.004 | 0.000 | -2 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30000-n4-r10 | 8 | 1 | 2 | 5 | 0 | 0 | 35.642 | 0.002 | 0.125 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30000-n4-r100 | 4 | 1 | 2 | 1 | 0 | 0 | 35.642 | 0.002 | 0.250 | -1 |
| moss-reattr__split+centroid-m0.05-nonovlonly | lex-tl-f30000-n4-rzero | 3 | 0 | 2 | 1 | 0 | 0 | 35.645 | 0.004 | 0.000 | -2 |
| moss_transcribe_diarize | cons-t-k10-ngram | 2 | 0 | 0 | 2 | 0 | 0 | 38.277 | 0.000 | 0.000 | 0 |
| moss_transcribe_diarize | cons-t-k2-ngram | 18 | 1 | 13 | 4 | 0 | 0 | 38.298 | 0.021 | 0.056 | -12 |
| moss_transcribe_diarize | cons-t-k2-token | 5 | 1 | 4 | 0 | 0 | 0 | 38.282 | 0.005 | 0.200 | -3 |
| moss_transcribe_diarize | cons-t-k3-ngram | 8 | 0 | 6 | 2 | 0 | 0 | 38.287 | 0.011 | 0.000 | -6 |
| moss_transcribe_diarize | cons-t-k3-token | 2 | 0 | 2 | 0 | 0 | 0 | 38.280 | 0.004 | 0.000 | -2 |
| moss_transcribe_diarize | cons-t-k4-ngram | 8 | 0 | 6 | 2 | 0 | 0 | 38.287 | 0.011 | 0.000 | -6 |
| moss_transcribe_diarize | cons-t-k4-token | 2 | 0 | 2 | 0 | 0 | 0 | 38.280 | 0.004 | 0.000 | -2 |
| moss_transcribe_diarize | cons-t-k6-ngram | 2 | 0 | 0 | 2 | 0 | 0 | 38.277 | 0.000 | 0.000 | 0 |
| moss_transcribe_diarize | cons-tl-k10-ngram | 17 | 0 | 12 | 3 | 2 | 0 | 38.302 | 0.026 | 0.000 | -12 |
| moss_transcribe_diarize | cons-tl-k10-token | 15 | 0 | 11 | 2 | 2 | 0 | 38.300 | 0.023 | 0.000 | -11 |
| moss_transcribe_diarize | cons-tl-k2-ngram | 158 | 10 | 104 | 32 | 12 | 0 | 38.447 | 0.170 | 0.063 | -94 |
| moss_transcribe_diarize | cons-tl-k2-token | 92 | 6 | 55 | 17 | 14 | 0 | 38.371 | 0.094 | 0.065 | -49 |
| moss_transcribe_diarize | cons-tl-k3-ngram | 81 | 8 | 48 | 17 | 8 | 0 | 38.349 | 0.072 | 0.099 | -40 |
| moss_transcribe_diarize | cons-tl-k3-token | 43 | 1 | 22 | 12 | 8 | 0 | 38.320 | 0.043 | 0.023 | -21 |
| moss_transcribe_diarize | cons-tl-k4-ngram | 56 | 2 | 39 | 13 | 2 | 0 | 38.347 | 0.070 | 0.036 | -37 |
| moss_transcribe_diarize | cons-tl-k4-token | 30 | 1 | 20 | 6 | 3 | 0 | 38.316 | 0.039 | 0.033 | -19 |
| moss_transcribe_diarize | cons-tl-k6-ngram | 40 | 0 | 28 | 10 | 2 | 0 | 38.331 | 0.054 | 0.000 | -28 |
| moss_transcribe_diarize | cons-tl-k6-token | 27 | 1 | 18 | 6 | 2 | 0 | 38.312 | 0.035 | 0.037 | -17 |
| moss_transcribe_diarize | lex-t-f100-n2-r10 | 552 | 12 | 392 | 106 | 42 | 0 | 39.032 | 0.755 | 0.022 | -380 |
| moss_transcribe_diarize | lex-t-f100-n2-r100 | 500 | 10 | 351 | 102 | 37 | 0 | 38.959 | 0.682 | 0.020 | -341 |
| moss_transcribe_diarize | lex-t-f100-n2-rzero | 468 | 8 | 329 | 95 | 36 | 0 | 38.923 | 0.646 | 0.017 | -321 |
| moss_transcribe_diarize | lex-t-f100-n3-r10 | 554 | 12 | 392 | 108 | 42 | 0 | 39.032 | 0.755 | 0.022 | -380 |
| moss_transcribe_diarize | lex-t-f100-n3-r100 | 502 | 10 | 351 | 104 | 37 | 0 | 38.959 | 0.682 | 0.020 | -341 |
| moss_transcribe_diarize | lex-t-f100-n3-rzero | 470 | 8 | 329 | 97 | 36 | 0 | 38.923 | 0.646 | 0.017 | -321 |
| moss_transcribe_diarize | lex-t-f100-n4-r10 | 554 | 12 | 392 | 108 | 42 | 0 | 39.032 | 0.755 | 0.022 | -380 |
| moss_transcribe_diarize | lex-t-f100-n4-r100 | 502 | 10 | 351 | 104 | 37 | 0 | 38.959 | 0.682 | 0.020 | -341 |
| moss_transcribe_diarize | lex-t-f100-n4-rzero | 470 | 8 | 329 | 97 | 36 | 0 | 38.923 | 0.646 | 0.017 | -321 |
| moss_transcribe_diarize | lex-t-f1000-n2-r10 | 165 | 3 | 113 | 33 | 16 | 0 | 38.494 | 0.218 | 0.018 | -110 |
| moss_transcribe_diarize | lex-t-f1000-n2-r100 | 149 | 3 | 101 | 33 | 12 | 0 | 38.473 | 0.196 | 0.020 | -98 |
| moss_transcribe_diarize | lex-t-f1000-n2-rzero | 124 | 2 | 83 | 27 | 12 | 0 | 38.442 | 0.165 | 0.016 | -81 |
| moss_transcribe_diarize | lex-t-f1000-n3-r10 | 165 | 3 | 113 | 33 | 16 | 0 | 38.494 | 0.218 | 0.018 | -110 |
| moss_transcribe_diarize | lex-t-f1000-n3-r100 | 149 | 3 | 101 | 33 | 12 | 0 | 38.473 | 0.196 | 0.020 | -98 |
| moss_transcribe_diarize | lex-t-f1000-n3-rzero | 124 | 2 | 83 | 27 | 12 | 0 | 38.442 | 0.165 | 0.016 | -81 |
| moss_transcribe_diarize | lex-t-f1000-n4-r10 | 165 | 3 | 113 | 33 | 16 | 0 | 38.494 | 0.218 | 0.018 | -110 |
| moss_transcribe_diarize | lex-t-f1000-n4-r100 | 149 | 3 | 101 | 33 | 12 | 0 | 38.473 | 0.196 | 0.020 | -98 |
| moss_transcribe_diarize | lex-t-f1000-n4-rzero | 124 | 2 | 83 | 27 | 12 | 0 | 38.442 | 0.165 | 0.016 | -81 |
| moss_transcribe_diarize | lex-t-f10000-n2-r10 | 4 | 0 | 1 | 2 | 1 | 0 | 38.279 | 0.002 | 0.000 | -1 |
| moss_transcribe_diarize | lex-t-f10000-n2-r100 | 4 | 0 | 1 | 2 | 1 | 0 | 38.279 | 0.002 | 0.000 | -1 |
| moss_transcribe_diarize | lex-t-f10000-n2-rzero | 4 | 0 | 1 | 2 | 1 | 0 | 38.279 | 0.002 | 0.000 | -1 |
| moss_transcribe_diarize | lex-t-f10000-n3-r10 | 4 | 0 | 1 | 2 | 1 | 0 | 38.279 | 0.002 | 0.000 | -1 |
| moss_transcribe_diarize | lex-t-f10000-n3-r100 | 4 | 0 | 1 | 2 | 1 | 0 | 38.279 | 0.002 | 0.000 | -1 |
| moss_transcribe_diarize | lex-t-f10000-n3-rzero | 4 | 0 | 1 | 2 | 1 | 0 | 38.279 | 0.002 | 0.000 | -1 |
| moss_transcribe_diarize | lex-t-f10000-n4-r10 | 4 | 0 | 1 | 2 | 1 | 0 | 38.279 | 0.002 | 0.000 | -1 |
| moss_transcribe_diarize | lex-t-f10000-n4-r100 | 4 | 0 | 1 | 2 | 1 | 0 | 38.279 | 0.002 | 0.000 | -1 |
| moss_transcribe_diarize | lex-t-f10000-n4-rzero | 4 | 0 | 1 | 2 | 1 | 0 | 38.279 | 0.002 | 0.000 | -1 |
| moss_transcribe_diarize | lex-t-f30-n2-r10 | 711 | 13 | 510 | 138 | 50 | 0 | 39.273 | 0.997 | 0.018 | -497 |
| moss_transcribe_diarize | lex-t-f30-n2-r100 | 643 | 11 | 456 | 131 | 45 | 0 | 39.174 | 0.897 | 0.017 | -445 |
| moss_transcribe_diarize | lex-t-f30-n2-rzero | 611 | 9 | 434 | 124 | 44 | 0 | 39.138 | 0.862 | 0.015 | -425 |
| moss_transcribe_diarize | lex-t-f30-n3-r10 | 713 | 13 | 512 | 138 | 50 | 0 | 39.277 | 1.001 | 0.018 | -499 |
| moss_transcribe_diarize | lex-t-f30-n3-r100 | 645 | 11 | 458 | 131 | 45 | 0 | 39.178 | 0.901 | 0.017 | -447 |
| moss_transcribe_diarize | lex-t-f30-n3-rzero | 613 | 9 | 436 | 124 | 44 | 0 | 39.142 | 0.866 | 0.015 | -427 |
| moss_transcribe_diarize | lex-t-f30-n4-r10 | 713 | 13 | 512 | 138 | 50 | 0 | 39.277 | 1.001 | 0.018 | -499 |
| moss_transcribe_diarize | lex-t-f30-n4-r100 | 645 | 11 | 458 | 131 | 45 | 0 | 39.178 | 0.901 | 0.017 | -447 |
| moss_transcribe_diarize | lex-t-f30-n4-rzero | 613 | 9 | 436 | 124 | 44 | 0 | 39.142 | 0.866 | 0.015 | -427 |
| moss_transcribe_diarize | lex-t-f300-n2-r10 | 314 | 8 | 225 | 59 | 22 | 0 | 38.708 | 0.431 | 0.025 | -217 |
| moss_transcribe_diarize | lex-t-f300-n2-r100 | 296 | 8 | 211 | 59 | 18 | 0 | 38.683 | 0.406 | 0.027 | -203 |
| moss_transcribe_diarize | lex-t-f300-n2-rzero | 264 | 6 | 189 | 52 | 17 | 0 | 38.647 | 0.371 | 0.023 | -183 |
| moss_transcribe_diarize | lex-t-f300-n3-r10 | 314 | 8 | 225 | 59 | 22 | 0 | 38.708 | 0.431 | 0.025 | -217 |
| moss_transcribe_diarize | lex-t-f300-n3-r100 | 296 | 8 | 211 | 59 | 18 | 0 | 38.683 | 0.406 | 0.027 | -203 |
| moss_transcribe_diarize | lex-t-f300-n3-rzero | 264 | 6 | 189 | 52 | 17 | 0 | 38.647 | 0.371 | 0.023 | -183 |
| moss_transcribe_diarize | lex-t-f300-n4-r10 | 314 | 8 | 225 | 59 | 22 | 0 | 38.708 | 0.431 | 0.025 | -217 |
| moss_transcribe_diarize | lex-t-f300-n4-r100 | 296 | 8 | 211 | 59 | 18 | 0 | 38.683 | 0.406 | 0.027 | -203 |
| moss_transcribe_diarize | lex-t-f300-n4-rzero | 264 | 6 | 189 | 52 | 17 | 0 | 38.647 | 0.371 | 0.023 | -183 |
| moss_transcribe_diarize | lex-t-f3000-n2-r10 | 58 | 0 | 37 | 11 | 10 | 0 | 38.349 | 0.073 | 0.000 | -37 |
| moss_transcribe_diarize | lex-t-f3000-n2-r100 | 50 | 0 | 33 | 11 | 6 | 0 | 38.342 | 0.066 | 0.000 | -33 |
| moss_transcribe_diarize | lex-t-f3000-n2-rzero | 36 | 0 | 23 | 7 | 6 | 0 | 38.325 | 0.048 | 0.000 | -23 |
| moss_transcribe_diarize | lex-t-f3000-n3-r10 | 58 | 0 | 37 | 11 | 10 | 0 | 38.349 | 0.073 | 0.000 | -37 |
| moss_transcribe_diarize | lex-t-f3000-n3-r100 | 50 | 0 | 33 | 11 | 6 | 0 | 38.342 | 0.066 | 0.000 | -33 |
| moss_transcribe_diarize | lex-t-f3000-n3-rzero | 36 | 0 | 23 | 7 | 6 | 0 | 38.325 | 0.048 | 0.000 | -23 |
| moss_transcribe_diarize | lex-t-f3000-n4-r10 | 58 | 0 | 37 | 11 | 10 | 0 | 38.349 | 0.073 | 0.000 | -37 |
| moss_transcribe_diarize | lex-t-f3000-n4-r100 | 50 | 0 | 33 | 11 | 6 | 0 | 38.342 | 0.066 | 0.000 | -33 |
| moss_transcribe_diarize | lex-t-f3000-n4-rzero | 36 | 0 | 23 | 7 | 6 | 0 | 38.325 | 0.048 | 0.000 | -23 |
| moss_transcribe_diarize | lex-tl-f100-n2-r10 | 3292 | 38 | 2324 | 705 | 225 | 0 | 42.835 | 4.558 | 0.012 | -2286 |
| moss_transcribe_diarize | lex-tl-f100-n2-r100 | 2914 | 34 | 2052 | 618 | 210 | 0 | 42.310 | 4.033 | 0.012 | -2018 |
| moss_transcribe_diarize | lex-tl-f100-n2-rzero | 2723 | 31 | 1910 | 583 | 199 | 0 | 42.039 | 3.762 | 0.011 | -1879 |
| moss_transcribe_diarize | lex-tl-f100-n3-r10 | 3309 | 38 | 2334 | 710 | 227 | 0 | 42.856 | 4.579 | 0.011 | -2296 |
| moss_transcribe_diarize | lex-tl-f100-n3-r100 | 2930 | 34 | 2062 | 622 | 212 | 0 | 42.331 | 4.054 | 0.012 | -2028 |
| moss_transcribe_diarize | lex-tl-f100-n3-rzero | 2741 | 31 | 1920 | 589 | 201 | 0 | 42.060 | 3.783 | 0.011 | -1889 |
| moss_transcribe_diarize | lex-tl-f100-n4-r10 | 3309 | 38 | 2334 | 710 | 227 | 0 | 42.856 | 4.579 | 0.011 | -2296 |
| moss_transcribe_diarize | lex-tl-f100-n4-r100 | 2930 | 34 | 2062 | 622 | 212 | 0 | 42.331 | 4.054 | 0.012 | -2028 |
| moss_transcribe_diarize | lex-tl-f100-n4-rzero | 2741 | 31 | 1920 | 589 | 201 | 0 | 42.060 | 3.783 | 0.011 | -1889 |
| moss_transcribe_diarize | lex-tl-f1000-n2-r10 | 1117 | 7 | 806 | 232 | 72 | 0 | 39.863 | 1.586 | 0.006 | -799 |
| moss_transcribe_diarize | lex-tl-f1000-n2-r100 | 963 | 7 | 674 | 216 | 66 | 0 | 39.604 | 1.327 | 0.007 | -667 |
| moss_transcribe_diarize | lex-tl-f1000-n2-rzero | 827 | 5 | 581 | 181 | 60 | 0 | 39.425 | 1.148 | 0.006 | -576 |
| moss_transcribe_diarize | lex-tl-f1000-n3-r10 | 1117 | 7 | 806 | 232 | 72 | 0 | 39.863 | 1.586 | 0.006 | -799 |
| moss_transcribe_diarize | lex-tl-f1000-n3-r100 | 963 | 7 | 674 | 216 | 66 | 0 | 39.604 | 1.327 | 0.007 | -667 |
| moss_transcribe_diarize | lex-tl-f1000-n3-rzero | 827 | 5 | 581 | 181 | 60 | 0 | 39.425 | 1.148 | 0.006 | -576 |
| moss_transcribe_diarize | lex-tl-f1000-n4-r10 | 1117 | 7 | 806 | 232 | 72 | 0 | 39.863 | 1.586 | 0.006 | -799 |
| moss_transcribe_diarize | lex-tl-f1000-n4-r100 | 963 | 7 | 674 | 216 | 66 | 0 | 39.604 | 1.327 | 0.007 | -667 |
| moss_transcribe_diarize | lex-tl-f1000-n4-rzero | 827 | 5 | 581 | 181 | 60 | 0 | 39.425 | 1.148 | 0.006 | -576 |
| moss_transcribe_diarize | lex-tl-f10000-n2-r10 | 211 | 1 | 156 | 45 | 9 | 0 | 38.591 | 0.314 | 0.005 | -155 |
| moss_transcribe_diarize | lex-tl-f10000-n2-r100 | 148 | 1 | 103 | 35 | 9 | 0 | 38.479 | 0.202 | 0.007 | -102 |
| moss_transcribe_diarize | lex-tl-f10000-n2-rzero | 122 | 0 | 85 | 28 | 9 | 0 | 38.441 | 0.164 | 0.000 | -85 |
| moss_transcribe_diarize | lex-tl-f10000-n3-r10 | 211 | 1 | 156 | 45 | 9 | 0 | 38.591 | 0.314 | 0.005 | -155 |
| moss_transcribe_diarize | lex-tl-f10000-n3-r100 | 148 | 1 | 103 | 35 | 9 | 0 | 38.479 | 0.202 | 0.007 | -102 |
| moss_transcribe_diarize | lex-tl-f10000-n3-rzero | 122 | 0 | 85 | 28 | 9 | 0 | 38.441 | 0.164 | 0.000 | -85 |
| moss_transcribe_diarize | lex-tl-f10000-n4-r10 | 211 | 1 | 156 | 45 | 9 | 0 | 38.591 | 0.314 | 0.005 | -155 |
| moss_transcribe_diarize | lex-tl-f10000-n4-r100 | 148 | 1 | 103 | 35 | 9 | 0 | 38.479 | 0.202 | 0.007 | -102 |
| moss_transcribe_diarize | lex-tl-f10000-n4-rzero | 122 | 0 | 85 | 28 | 9 | 0 | 38.441 | 0.164 | 0.000 | -85 |
| moss_transcribe_diarize | lex-tl-f30-n2-r10 | 4810 | 51 | 3455 | 966 | 338 | 0 | 44.990 | 6.713 | 0.011 | -3404 |
| moss_transcribe_diarize | lex-tl-f30-n2-r100 | 4331 | 46 | 3123 | 849 | 313 | 0 | 44.351 | 6.074 | 0.011 | -3077 |
| moss_transcribe_diarize | lex-tl-f30-n2-rzero | 4162 | 43 | 3003 | 814 | 302 | 0 | 44.128 | 5.851 | 0.010 | -2960 |
| moss_transcribe_diarize | lex-tl-f30-n3-r10 | 4832 | 51 | 3472 | 970 | 339 | 0 | 45.025 | 6.749 | 0.011 | -3421 |
| moss_transcribe_diarize | lex-tl-f30-n3-r100 | 4352 | 46 | 3140 | 852 | 314 | 0 | 44.386 | 6.109 | 0.011 | -3094 |
| moss_transcribe_diarize | lex-tl-f30-n3-rzero | 4185 | 43 | 3020 | 819 | 303 | 0 | 44.163 | 5.886 | 0.010 | -2977 |
| moss_transcribe_diarize | lex-tl-f30-n4-r10 | 4832 | 51 | 3472 | 970 | 339 | 0 | 45.025 | 6.749 | 0.011 | -3421 |
| moss_transcribe_diarize | lex-tl-f30-n4-r100 | 4352 | 46 | 3140 | 852 | 314 | 0 | 44.386 | 6.109 | 0.011 | -3094 |
| moss_transcribe_diarize | lex-tl-f30-n4-rzero | 4185 | 43 | 3020 | 819 | 303 | 0 | 44.163 | 5.886 | 0.010 | -2977 |
| moss_transcribe_diarize | lex-tl-f300-n2-r10 | 2096 | 24 | 1501 | 430 | 141 | 0 | 41.203 | 2.926 | 0.011 | -1477 |
| moss_transcribe_diarize | lex-tl-f300-n2-r100 | 1879 | 22 | 1340 | 390 | 127 | 0 | 40.897 | 2.620 | 0.012 | -1318 |
| moss_transcribe_diarize | lex-tl-f300-n2-rzero | 1681 | 19 | 1192 | 354 | 116 | 0 | 40.613 | 2.336 | 0.011 | -1173 |
| moss_transcribe_diarize | lex-tl-f300-n3-r10 | 2101 | 24 | 1505 | 431 | 141 | 0 | 41.212 | 2.935 | 0.011 | -1481 |
| moss_transcribe_diarize | lex-tl-f300-n3-r100 | 1883 | 22 | 1344 | 390 | 127 | 0 | 40.906 | 2.629 | 0.012 | -1322 |
| moss_transcribe_diarize | lex-tl-f300-n3-rzero | 1685 | 19 | 1196 | 354 | 116 | 0 | 40.622 | 2.345 | 0.011 | -1177 |
| moss_transcribe_diarize | lex-tl-f300-n4-r10 | 2101 | 24 | 1505 | 431 | 141 | 0 | 41.212 | 2.935 | 0.011 | -1481 |
| moss_transcribe_diarize | lex-tl-f300-n4-r100 | 1883 | 22 | 1344 | 390 | 127 | 0 | 40.906 | 2.629 | 0.012 | -1322 |
| moss_transcribe_diarize | lex-tl-f300-n4-rzero | 1685 | 19 | 1196 | 354 | 116 | 0 | 40.622 | 2.345 | 0.011 | -1177 |
| moss_transcribe_diarize | lex-tl-f3000-n2-r10 | 552 | 2 | 400 | 112 | 38 | 0 | 39.071 | 0.794 | 0.004 | -398 |
| moss_transcribe_diarize | lex-tl-f3000-n2-r100 | 448 | 2 | 313 | 100 | 33 | 0 | 38.896 | 0.620 | 0.004 | -311 |
| moss_transcribe_diarize | lex-tl-f3000-n2-rzero | 369 | 1 | 255 | 86 | 27 | 0 | 38.782 | 0.506 | 0.003 | -254 |
| moss_transcribe_diarize | lex-tl-f3000-n3-r10 | 552 | 2 | 400 | 112 | 38 | 0 | 39.071 | 0.794 | 0.004 | -398 |
| moss_transcribe_diarize | lex-tl-f3000-n3-r100 | 448 | 2 | 313 | 100 | 33 | 0 | 38.896 | 0.620 | 0.004 | -311 |
| moss_transcribe_diarize | lex-tl-f3000-n3-rzero | 369 | 1 | 255 | 86 | 27 | 0 | 38.782 | 0.506 | 0.003 | -254 |
| moss_transcribe_diarize | lex-tl-f3000-n4-r10 | 552 | 2 | 400 | 112 | 38 | 0 | 39.071 | 0.794 | 0.004 | -398 |
| moss_transcribe_diarize | lex-tl-f3000-n4-r100 | 448 | 2 | 313 | 100 | 33 | 0 | 38.896 | 0.620 | 0.004 | -311 |
| moss_transcribe_diarize | lex-tl-f3000-n4-rzero | 369 | 1 | 255 | 86 | 27 | 0 | 38.782 | 0.506 | 0.003 | -254 |
| moss_transcribe_diarize | lex-tl-f30000-n2-r10 | 8 | 1 | 2 | 5 | 0 | 0 | 38.279 | 0.002 | 0.125 | -1 |
| moss_transcribe_diarize | lex-tl-f30000-n2-r100 | 4 | 1 | 2 | 1 | 0 | 0 | 38.279 | 0.002 | 0.250 | -1 |
| moss_transcribe_diarize | lex-tl-f30000-n2-rzero | 3 | 0 | 2 | 1 | 0 | 0 | 38.281 | 0.004 | 0.000 | -2 |
| moss_transcribe_diarize | lex-tl-f30000-n3-r10 | 8 | 1 | 2 | 5 | 0 | 0 | 38.279 | 0.002 | 0.125 | -1 |
| moss_transcribe_diarize | lex-tl-f30000-n3-r100 | 4 | 1 | 2 | 1 | 0 | 0 | 38.279 | 0.002 | 0.250 | -1 |
| moss_transcribe_diarize | lex-tl-f30000-n3-rzero | 3 | 0 | 2 | 1 | 0 | 0 | 38.281 | 0.004 | 0.000 | -2 |
| moss_transcribe_diarize | lex-tl-f30000-n4-r10 | 8 | 1 | 2 | 5 | 0 | 0 | 38.279 | 0.002 | 0.125 | -1 |
| moss_transcribe_diarize | lex-tl-f30000-n4-r100 | 4 | 1 | 2 | 1 | 0 | 0 | 38.279 | 0.002 | 0.250 | -1 |
| moss_transcribe_diarize | lex-tl-f30000-n4-rzero | 3 | 0 | 2 | 1 | 0 | 0 | 38.281 | 0.004 | 0.000 | -2 |

### Written systems: cpCER, CER, CER_nonovl, S/I/D per recording + MEAN

`*-loso` = LOSO composite (config per held-out session); the four fixed representative configs (`lex-tl-f10000-n2-rzero`, `lex-t-f1000-n2-rzero`, `cons-tl-k3-token`, `cons-t-k2-token`) are written so their edits can be inspected (per-segment `provenance.orig_text`); they were picked as illustrative operating points, not as results. MEAN rows: n_edits and or_* are SUMS over the 3 sessions of that device.

#### anchor `moss-reattr__split+centroid-m0.05-nonovlonly`, D1

| system | session | cpCER | d_cpCER_vs_anchor | CER | CER_nonovl | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | n_edits | or_fixed | or_broke | or_wrong2wrong | or_on_ins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260909-1 | 29.74 | 0.00 | 30.29 | 29.98 | 15.77 | 4.81 | 9.16 | - | - | - | - | - |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260909-6 | 54.15 | 0.00 | 48.45 | 33.98 | 22.48 | 11.83 | 19.83 | - | - | - | - | - |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260915-6 | 20.23 | 0.00 | 23.35 | 16.74 | 7.91 | 1.98 | 10.35 | - | - | - | - | - |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 34.71 | 0.00 | 34.03 | 26.90 | 15.39 | 6.21 | 13.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-k2-token | 20260909-1 | 29.74 | 0.00 | 30.29 | 29.98 | 15.77 | 4.81 | 9.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-k2-token | 20260909-6 | 54.15 | 0.00 | 48.45 | 33.98 | 22.48 | 11.83 | 19.83 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-k2-token | 20260915-6 | 20.25 | 0.02 | 23.37 | 16.83 | 7.93 | 1.98 | 10.35 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf__cons-t-k2-token | MEAN | 34.71 | 0.01 | 34.04 | 26.93 | 15.40 | 6.21 | 13.11 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf__cons-t-token-loso | 20260909-1 | 29.74 | 0.00 | 30.29 | 29.98 | 15.77 | 4.81 | 9.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-token-loso | 20260909-6 | 54.15 | 0.00 | 48.45 | 33.98 | 22.48 | 11.83 | 19.83 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-token-loso | 20260915-6 | 20.25 | 0.02 | 23.37 | 16.83 | 7.93 | 1.98 | 10.35 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf__cons-t-token-loso | MEAN | 34.71 | 0.01 | 34.04 | 26.93 | 15.40 | 6.21 | 13.11 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf__cons-tl-k3-token | 20260909-1 | 29.77 | 0.03 | 30.31 | 30.01 | 15.80 | 4.81 | 9.16 | 5.00 | 0.00 | 2.00 | 1.00 | 2.00 |
| moss-hf__cons-tl-k3-token | 20260909-6 | 54.24 | 0.10 | 48.58 | 34.15 | 22.58 | 11.83 | 19.83 | 16.00 | 0.00 | 7.00 | 4.00 | 5.00 |
| moss-hf__cons-tl-k3-token | 20260915-6 | 20.25 | 0.02 | 23.37 | 16.83 | 7.93 | 1.98 | 10.35 | 6.00 | 0.00 | 2.00 | 4.00 | 0.00 |
| moss-hf__cons-tl-k3-token | MEAN | 34.76 | 0.05 | 34.09 | 27.00 | 15.44 | 6.21 | 13.11 | 27.00 | 0.00 | 11.00 | 9.00 | 7.00 |
| moss-hf__cons-tl-token-loso | 20260909-1 | 29.74 | 0.00 | 30.29 | 29.98 | 15.77 | 4.81 | 9.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-tl-token-loso | 20260909-6 | 54.15 | 0.00 | 48.45 | 33.98 | 22.48 | 11.83 | 19.83 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-tl-token-loso | 20260915-6 | 20.23 | 0.00 | 23.35 | 16.74 | 7.91 | 1.98 | 10.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-tl-token-loso | MEAN | 34.71 | 0.00 | 34.03 | 26.90 | 15.39 | 6.21 | 13.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-t-f1000-n2-rzero | 20260909-1 | 29.94 | 0.20 | 30.49 | 30.22 | 15.97 | 4.81 | 9.16 | 22.00 | 0.00 | 16.00 | 5.00 | 1.00 |
| moss-hf__lex-t-f1000-n2-rzero | 20260909-6 | 54.26 | 0.11 | 48.56 | 34.07 | 22.59 | 11.83 | 19.83 | 22.00 | 1.00 | 9.00 | 7.00 | 5.00 |
| moss-hf__lex-t-f1000-n2-rzero | 20260915-6 | 20.38 | 0.15 | 23.50 | 16.92 | 8.05 | 1.98 | 10.35 | 19.00 | 1.00 | 15.00 | 3.00 | 0.00 |
| moss-hf__lex-t-f1000-n2-rzero | MEAN | 34.86 | 0.15 | 34.18 | 27.07 | 15.54 | 6.21 | 13.11 | 63.00 | 2.00 | 40.00 | 15.00 | 6.00 |
| moss-hf__lex-t-rzero-loso | 20260909-1 | 29.74 | 0.00 | 30.29 | 29.98 | 15.77 | 4.81 | 9.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-t-rzero-loso | 20260909-6 | 54.15 | 0.00 | 48.45 | 33.98 | 22.48 | 11.83 | 19.83 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-t-rzero-loso | 20260915-6 | 20.23 | 0.00 | 23.35 | 16.74 | 7.91 | 1.98 | 10.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-t-rzero-loso | MEAN | 34.71 | 0.00 | 34.03 | 26.90 | 15.39 | 6.21 | 13.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260909-1 | 29.93 | 0.19 | 30.47 | 30.19 | 15.96 | 4.81 | 9.16 | 22.00 | 0.00 | 15.00 | 7.00 | 0.00 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260909-6 | 54.30 | 0.15 | 48.63 | 34.07 | 22.63 | 11.83 | 19.83 | 22.00 | 0.00 | 11.00 | 8.00 | 3.00 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260915-6 | 20.41 | 0.18 | 23.53 | 17.01 | 8.09 | 1.98 | 10.35 | 17.00 | 0.00 | 17.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-f10000-n2-rzero | MEAN | 34.88 | 0.17 | 34.21 | 27.09 | 15.56 | 6.21 | 13.11 | 61.00 | 0.00 | 43.00 | 15.00 | 3.00 |
| moss-hf__lex-tl-rzero-loso | 20260909-1 | 29.74 | 0.00 | 30.29 | 29.98 | 15.77 | 4.81 | 9.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-rzero-loso | 20260909-6 | 54.15 | 0.00 | 48.45 | 33.98 | 22.48 | 11.83 | 19.83 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-rzero-loso | 20260915-6 | 20.23 | 0.00 | 23.35 | 16.74 | 7.91 | 1.98 | 10.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-rzero-loso | MEAN | 34.71 | 0.00 | 34.03 | 26.90 | 15.39 | 6.21 | 13.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

#### anchor `moss-reattr__split+centroid-m0.05-nonovlonly`, R1

| system | session | cpCER | d_cpCER_vs_anchor | CER | CER_nonovl | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | n_edits | or_fixed | or_broke | or_wrong2wrong | or_on_ins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260909-1 | 32.80 | 0.00 | 29.20 | 30.63 | 15.08 | 6.60 | 11.11 | - | - | - | - | - |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260909-6 | 55.96 | 0.00 | 47.22 | 36.45 | 24.73 | 10.36 | 20.86 | - | - | - | - | - |
| moss-reattr__split+centroid-m0.05-nonovlonly | 20260915-6 | 20.96 | 0.00 | 18.59 | 12.22 | 8.19 | 3.50 | 9.27 | - | - | - | - | - |
| moss-reattr__split+centroid-m0.05-nonovlonly | MEAN | 36.57 | 0.00 | 31.67 | 26.43 | 16.00 | 6.82 | 13.75 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-k2-token | 20260909-1 | 32.80 | 0.00 | 29.20 | 30.63 | 15.08 | 6.60 | 11.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-k2-token | 20260909-6 | 55.94 | -0.01 | 47.20 | 36.45 | 24.72 | 10.36 | 20.86 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-k2-token | 20260915-6 | 20.98 | 0.02 | 18.62 | 12.31 | 8.21 | 3.50 | 9.27 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf__cons-t-k2-token | MEAN | 36.58 | 0.00 | 31.67 | 26.46 | 16.01 | 6.82 | 13.75 | 3.00 | 1.00 | 2.00 | 0.00 | 0.00 |
| moss-hf__cons-t-token-loso | 20260909-1 | 32.80 | 0.00 | 29.20 | 30.63 | 15.08 | 6.60 | 11.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-token-loso | 20260909-6 | 55.96 | 0.00 | 47.22 | 36.45 | 24.73 | 10.36 | 20.86 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-t-token-loso | 20260915-6 | 20.98 | 0.02 | 18.62 | 12.31 | 8.21 | 3.50 | 9.27 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf__cons-t-token-loso | MEAN | 36.58 | 0.01 | 31.68 | 26.46 | 16.01 | 6.82 | 13.75 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf__cons-tl-k3-token | 20260909-1 | 32.81 | 0.01 | 29.23 | 30.63 | 15.10 | 6.60 | 11.11 | 5.00 | 1.00 | 2.00 | 1.00 | 1.00 |
| moss-hf__cons-tl-k3-token | 20260909-6 | 56.01 | 0.05 | 47.24 | 36.53 | 24.79 | 10.36 | 20.86 | 4.00 | 0.00 | 4.00 | 0.00 | 0.00 |
| moss-hf__cons-tl-k3-token | 20260915-6 | 21.03 | 0.06 | 18.66 | 12.49 | 8.26 | 3.50 | 9.27 | 7.00 | 0.00 | 6.00 | 1.00 | 0.00 |
| moss-hf__cons-tl-k3-token | MEAN | 36.62 | 0.04 | 31.71 | 26.55 | 16.05 | 6.82 | 13.75 | 16.00 | 1.00 | 12.00 | 2.00 | 1.00 |
| moss-hf__cons-tl-token-loso | 20260909-1 | 32.80 | 0.00 | 29.20 | 30.63 | 15.08 | 6.60 | 11.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-tl-token-loso | 20260909-6 | 55.96 | 0.00 | 47.22 | 36.45 | 24.73 | 10.36 | 20.86 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-tl-token-loso | 20260915-6 | 20.96 | 0.00 | 18.59 | 12.22 | 8.19 | 3.50 | 9.27 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__cons-tl-token-loso | MEAN | 36.57 | 0.00 | 31.67 | 26.43 | 16.00 | 6.82 | 13.75 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-t-f1000-n2-rzero | 20260909-1 | 33.05 | 0.25 | 29.45 | 30.90 | 15.34 | 6.60 | 11.11 | 26.00 | 0.00 | 19.00 | 7.00 | 0.00 |
| moss-hf__lex-t-f1000-n2-rzero | 20260909-6 | 56.09 | 0.14 | 47.36 | 36.62 | 24.87 | 10.36 | 20.86 | 17.00 | 0.00 | 10.00 | 3.00 | 4.00 |
| moss-hf__lex-t-f1000-n2-rzero | 20260915-6 | 21.12 | 0.16 | 18.75 | 12.31 | 8.35 | 3.50 | 9.27 | 18.00 | 0.00 | 15.00 | 2.00 | 1.00 |
| moss-hf__lex-t-f1000-n2-rzero | MEAN | 36.75 | 0.18 | 31.86 | 26.61 | 16.18 | 6.82 | 13.75 | 61.00 | 0.00 | 44.00 | 12.00 | 5.00 |
| moss-hf__lex-t-rzero-loso | 20260909-1 | 32.80 | 0.00 | 29.20 | 30.63 | 15.08 | 6.60 | 11.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-t-rzero-loso | 20260909-6 | 55.96 | 0.00 | 47.22 | 36.45 | 24.73 | 10.36 | 20.86 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-t-rzero-loso | 20260915-6 | 20.96 | 0.00 | 18.59 | 12.22 | 8.19 | 3.50 | 9.27 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-t-rzero-loso | MEAN | 36.57 | 0.00 | 31.67 | 26.43 | 16.00 | 6.82 | 13.75 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260909-1 | 32.97 | 0.17 | 29.37 | 30.81 | 15.28 | 6.59 | 11.10 | 20.00 | 0.00 | 15.00 | 5.00 | 0.00 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260909-6 | 56.05 | 0.10 | 47.35 | 36.62 | 24.85 | 10.35 | 20.85 | 22.00 | 0.00 | 8.00 | 11.00 | 3.00 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260915-6 | 21.16 | 0.20 | 18.79 | 12.58 | 8.39 | 3.50 | 9.27 | 19.00 | 0.00 | 19.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-f10000-n2-rzero | MEAN | 36.73 | 0.16 | 31.84 | 26.67 | 16.18 | 6.81 | 13.74 | 61.00 | 0.00 | 42.00 | 16.00 | 3.00 |
| moss-hf__lex-tl-rzero-loso | 20260909-1 | 32.80 | 0.00 | 29.20 | 30.63 | 15.08 | 6.60 | 11.11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-rzero-loso | 20260909-6 | 55.96 | 0.00 | 47.22 | 36.45 | 24.73 | 10.36 | 20.86 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-rzero-loso | 20260915-6 | 20.96 | 0.00 | 18.59 | 12.22 | 8.19 | 3.50 | 9.27 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf__lex-tl-rzero-loso | MEAN | 36.57 | 0.00 | 31.67 | 26.43 | 16.00 | 6.82 | 13.75 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

#### anchor `moss_transcribe_diarize`, D1

| system | session | cpCER | d_cpCER_vs_anchor | CER | CER_nonovl | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | n_edits | or_fixed | or_broke | or_wrong2wrong | or_on_ins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | 20260909-1 | 31.68 | 0.00 | 30.29 | 29.98 | 16.25 | 5.54 | 9.89 | - | - | - | - | - |
| moss_transcribe_diarize | 20260909-6 | 64.25 | 0.00 | 48.45 | 33.98 | 22.73 | 16.76 | 24.76 | - | - | - | - | - |
| moss_transcribe_diarize | 20260915-6 | 20.23 | 0.00 | 23.35 | 16.74 | 7.91 | 1.98 | 10.35 | - | - | - | - | - |
| moss_transcribe_diarize | MEAN | 38.72 | 0.00 | 34.03 | 26.90 | 15.63 | 8.09 | 15.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-k2-token | 20260909-1 | 31.68 | 0.00 | 30.29 | 29.98 | 16.25 | 5.54 | 9.89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-k2-token | 20260909-6 | 64.25 | 0.00 | 48.45 | 33.98 | 22.73 | 16.76 | 24.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-k2-token | 20260915-6 | 20.25 | 0.02 | 23.37 | 16.83 | 7.93 | 1.98 | 10.35 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-k2-token | MEAN | 38.73 | 0.01 | 34.04 | 26.93 | 15.64 | 8.09 | 15.00 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-token-loso | 20260909-1 | 31.68 | 0.00 | 30.29 | 29.98 | 16.25 | 5.54 | 9.89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-token-loso | 20260909-6 | 64.25 | 0.00 | 48.45 | 33.98 | 22.73 | 16.76 | 24.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-token-loso | 20260915-6 | 20.25 | 0.02 | 23.37 | 16.83 | 7.93 | 1.98 | 10.35 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-token-loso | MEAN | 38.73 | 0.01 | 34.04 | 26.93 | 15.64 | 8.09 | 15.00 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf-base__cons-tl-k3-token | 20260909-1 | 31.71 | 0.03 | 30.31 | 30.01 | 16.28 | 5.54 | 9.89 | 5.00 | 0.00 | 2.00 | 1.00 | 2.00 |
| moss-hf-base__cons-tl-k3-token | 20260909-6 | 64.35 | 0.10 | 48.58 | 34.15 | 22.82 | 16.76 | 24.76 | 16.00 | 0.00 | 7.00 | 4.00 | 5.00 |
| moss-hf-base__cons-tl-k3-token | 20260915-6 | 20.25 | 0.02 | 23.37 | 16.83 | 7.93 | 1.98 | 10.35 | 6.00 | 0.00 | 2.00 | 4.00 | 0.00 |
| moss-hf-base__cons-tl-k3-token | MEAN | 38.77 | 0.05 | 34.09 | 27.00 | 15.68 | 8.09 | 15.00 | 27.00 | 0.00 | 11.00 | 9.00 | 7.00 |
| moss-hf-base__cons-tl-token-loso | 20260909-1 | 31.68 | 0.00 | 30.29 | 29.98 | 16.25 | 5.54 | 9.89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-tl-token-loso | 20260909-6 | 64.25 | 0.00 | 48.45 | 33.98 | 22.73 | 16.76 | 24.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-tl-token-loso | 20260915-6 | 20.23 | 0.00 | 23.35 | 16.74 | 7.91 | 1.98 | 10.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-tl-token-loso | MEAN | 38.72 | 0.00 | 34.03 | 26.90 | 15.63 | 8.09 | 15.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-t-f1000-n2-rzero | 20260909-1 | 31.88 | 0.20 | 30.49 | 30.22 | 16.45 | 5.54 | 9.89 | 22.00 | 0.00 | 16.00 | 5.00 | 1.00 |
| moss-hf-base__lex-t-f1000-n2-rzero | 20260909-6 | 64.36 | 0.11 | 48.56 | 34.07 | 22.84 | 16.76 | 24.76 | 22.00 | 1.00 | 9.00 | 6.00 | 6.00 |
| moss-hf-base__lex-t-f1000-n2-rzero | 20260915-6 | 20.38 | 0.15 | 23.50 | 16.92 | 8.05 | 1.98 | 10.35 | 19.00 | 1.00 | 15.00 | 3.00 | 0.00 |
| moss-hf-base__lex-t-f1000-n2-rzero | MEAN | 38.87 | 0.15 | 34.18 | 27.07 | 15.78 | 8.09 | 15.00 | 63.00 | 2.00 | 40.00 | 14.00 | 7.00 |
| moss-hf-base__lex-t-rzero-loso | 20260909-1 | 31.68 | 0.00 | 30.29 | 29.98 | 16.25 | 5.54 | 9.89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-t-rzero-loso | 20260909-6 | 64.25 | 0.00 | 48.45 | 33.98 | 22.73 | 16.76 | 24.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-t-rzero-loso | 20260915-6 | 20.23 | 0.00 | 23.35 | 16.74 | 7.91 | 1.98 | 10.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-t-rzero-loso | MEAN | 38.72 | 0.00 | 34.03 | 26.90 | 15.63 | 8.09 | 15.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-f10000-n2-rzero | 20260909-1 | 31.87 | 0.19 | 30.47 | 30.19 | 16.44 | 5.54 | 9.89 | 22.00 | 0.00 | 15.00 | 7.00 | 0.00 |
| moss-hf-base__lex-tl-f10000-n2-rzero | 20260909-6 | 64.40 | 0.15 | 48.63 | 34.07 | 22.88 | 16.76 | 24.76 | 22.00 | 0.00 | 11.00 | 5.00 | 6.00 |
| moss-hf-base__lex-tl-f10000-n2-rzero | 20260915-6 | 20.41 | 0.18 | 23.53 | 17.01 | 8.09 | 1.98 | 10.35 | 17.00 | 0.00 | 17.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-f10000-n2-rzero | MEAN | 38.89 | 0.17 | 34.21 | 27.09 | 15.80 | 8.09 | 15.00 | 61.00 | 0.00 | 43.00 | 12.00 | 6.00 |
| moss-hf-base__lex-tl-rzero-loso | 20260909-1 | 31.68 | 0.00 | 30.29 | 29.98 | 16.25 | 5.54 | 9.89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-rzero-loso | 20260909-6 | 64.25 | 0.00 | 48.45 | 33.98 | 22.73 | 16.76 | 24.76 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-rzero-loso | 20260915-6 | 20.23 | 0.00 | 23.35 | 16.74 | 7.91 | 1.98 | 10.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-rzero-loso | MEAN | 38.72 | 0.00 | 34.03 | 26.90 | 15.63 | 8.09 | 15.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

#### anchor `moss_transcribe_diarize`, R1

| system | session | cpCER | d_cpCER_vs_anchor | CER | CER_nonovl | cpCER_sub_rate | cpCER_ins_rate | cpCER_del_rate | n_edits | or_fixed | or_broke | or_wrong2wrong | or_on_ins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moss_transcribe_diarize | 20260909-1 | 32.57 | 0.00 | 29.20 | 30.63 | 15.02 | 6.52 | 11.03 | - | - | - | - | - |
| moss_transcribe_diarize | 20260909-6 | 60.00 | 0.00 | 47.22 | 36.45 | 26.71 | 11.40 | 21.90 | - | - | - | - | - |
| moss_transcribe_diarize | 20260915-6 | 20.92 | 0.00 | 18.59 | 12.22 | 8.19 | 3.48 | 9.25 | - | - | - | - | - |
| moss_transcribe_diarize | MEAN | 37.83 | 0.00 | 31.67 | 26.43 | 16.64 | 7.13 | 14.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-k2-token | 20260909-1 | 32.57 | 0.00 | 29.20 | 30.63 | 15.02 | 6.52 | 11.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-k2-token | 20260909-6 | 59.99 | -0.01 | 47.20 | 36.45 | 26.69 | 11.40 | 21.90 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-k2-token | 20260915-6 | 20.94 | 0.02 | 18.62 | 12.31 | 8.21 | 3.48 | 9.25 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-k2-token | MEAN | 37.83 | 0.00 | 31.67 | 26.46 | 16.64 | 7.13 | 14.06 | 3.00 | 1.00 | 2.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-token-loso | 20260909-1 | 32.57 | 0.00 | 29.20 | 30.63 | 15.02 | 6.52 | 11.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-token-loso | 20260909-6 | 60.00 | 0.00 | 47.22 | 36.45 | 26.71 | 11.40 | 21.90 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-token-loso | 20260915-6 | 20.94 | 0.02 | 18.62 | 12.31 | 8.21 | 3.48 | 9.25 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf-base__cons-t-token-loso | MEAN | 37.84 | 0.01 | 31.68 | 26.46 | 16.65 | 7.13 | 14.06 | 2.00 | 0.00 | 2.00 | 0.00 | 0.00 |
| moss-hf-base__cons-tl-k3-token | 20260909-1 | 32.59 | 0.01 | 29.23 | 30.63 | 15.03 | 6.52 | 11.03 | 5.00 | 1.00 | 2.00 | 1.00 | 1.00 |
| moss-hf-base__cons-tl-k3-token | 20260909-6 | 60.04 | 0.04 | 47.24 | 36.53 | 26.75 | 11.40 | 21.90 | 4.00 | 0.00 | 3.00 | 1.00 | 0.00 |
| moss-hf-base__cons-tl-k3-token | 20260915-6 | 20.98 | 0.06 | 18.66 | 12.49 | 8.26 | 3.48 | 9.25 | 7.00 | 0.00 | 6.00 | 1.00 | 0.00 |
| moss-hf-base__cons-tl-k3-token | MEAN | 37.87 | 0.04 | 31.71 | 26.55 | 16.68 | 7.13 | 14.06 | 16.00 | 1.00 | 11.00 | 3.00 | 1.00 |
| moss-hf-base__cons-tl-token-loso | 20260909-1 | 32.57 | 0.00 | 29.20 | 30.63 | 15.02 | 6.52 | 11.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-tl-token-loso | 20260909-6 | 60.00 | 0.00 | 47.22 | 36.45 | 26.71 | 11.40 | 21.90 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-tl-token-loso | 20260915-6 | 20.92 | 0.00 | 18.59 | 12.22 | 8.19 | 3.48 | 9.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__cons-tl-token-loso | MEAN | 37.83 | 0.00 | 31.67 | 26.43 | 16.64 | 7.13 | 14.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-t-f1000-n2-rzero | 20260909-1 | 32.82 | 0.25 | 29.45 | 30.90 | 15.27 | 6.52 | 11.03 | 26.00 | 0.00 | 19.00 | 7.00 | 0.00 |
| moss-hf-base__lex-t-f1000-n2-rzero | 20260909-6 | 60.13 | 0.12 | 47.36 | 36.62 | 26.83 | 11.40 | 21.90 | 17.00 | 0.00 | 9.00 | 4.00 | 4.00 |
| moss-hf-base__lex-t-f1000-n2-rzero | 20260915-6 | 21.08 | 0.16 | 18.75 | 12.31 | 8.35 | 3.48 | 9.25 | 18.00 | 0.00 | 15.00 | 2.00 | 1.00 |
| moss-hf-base__lex-t-f1000-n2-rzero | MEAN | 38.01 | 0.18 | 31.86 | 26.61 | 16.82 | 7.13 | 14.06 | 61.00 | 0.00 | 43.00 | 13.00 | 5.00 |
| moss-hf-base__lex-t-rzero-loso | 20260909-1 | 32.57 | 0.00 | 29.20 | 30.63 | 15.02 | 6.52 | 11.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-t-rzero-loso | 20260909-6 | 60.00 | 0.00 | 47.22 | 36.45 | 26.71 | 11.40 | 21.90 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-t-rzero-loso | 20260915-6 | 20.92 | 0.00 | 18.59 | 12.22 | 8.19 | 3.48 | 9.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-t-rzero-loso | MEAN | 37.83 | 0.00 | 31.67 | 26.43 | 16.64 | 7.13 | 14.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-f10000-n2-rzero | 20260909-1 | 32.74 | 0.17 | 29.37 | 30.81 | 15.22 | 6.51 | 11.02 | 20.00 | 0.00 | 15.00 | 5.00 | 0.00 |
| moss-hf-base__lex-tl-f10000-n2-rzero | 20260909-6 | 60.10 | 0.10 | 47.35 | 36.62 | 26.83 | 11.38 | 21.88 | 22.00 | 0.00 | 8.00 | 11.00 | 3.00 |
| moss-hf-base__lex-tl-f10000-n2-rzero | 20260915-6 | 21.12 | 0.20 | 18.79 | 12.58 | 8.39 | 3.48 | 9.25 | 19.00 | 0.00 | 19.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-f10000-n2-rzero | MEAN | 37.99 | 0.16 | 31.84 | 26.67 | 16.81 | 7.12 | 14.05 | 61.00 | 0.00 | 42.00 | 16.00 | 3.00 |
| moss-hf-base__lex-tl-rzero-loso | 20260909-1 | 32.57 | 0.00 | 29.20 | 30.63 | 15.02 | 6.52 | 11.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-rzero-loso | 20260909-6 | 60.00 | 0.00 | 47.22 | 36.45 | 26.71 | 11.40 | 21.90 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-rzero-loso | 20260915-6 | 20.92 | 0.00 | 18.59 | 12.22 | 8.19 | 3.48 | 9.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| moss-hf-base__lex-tl-rzero-loso | MEAN | 37.83 | 0.00 | 31.67 | 26.43 | 16.64 | 7.13 | 14.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Example edits (first 15 per recording, fixed representative configs, best anchor)

| system | recording | n_edits | or_fixed | or_broke | examples |
|---|---|---|---|---|---|
| moss-hf__lex-tl-f10000-n2-rzero | 20260909-1_D1 | 22 | 0 | 15 | 加->价; 个->格; 加->价; 个->格; 是->始; 是->时; 拿->那; 架->加; 枪->强; 架->加; 枪->强; 个->各; 中->种; 是->时; 是->时 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260909-1_R1 | 20 | 0 | 15 | 是->时; 架->加; 枪->强; 架->加; 枪->强; 是->时; 是->时; 是->时; 是->时; 是->实; 先->现; 干->敢; 是->实; 先->现; 弹->但 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260909-6_D1 | 22 | 0 | 11 | 是->十; 去->取; 德->得; 去->取; 德->得; 哥->个; 是->实; 是->施; 是->实; 时->施; 是->时; 是->时; 去->取; 的->得; 是->时 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260909-6_R1 | 22 | 0 | 8 | 是->十; 儿->而; 是->时; 哥->个; 是->实; 是->施; 去->取; 的->得; 是->时; 是->时; 是->时; 火->获; 的->得; 是->时; 去->取 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260915-6_D1 | 17 | 0 | 17 | 是->时; 去->取; 的->得; 住->主; 人->任; 住->主; 人->任; 回->会; 一->议; 是->时; 拿->那; 是->时; 是->时; 是->使; 是->使 |
| moss-hf__lex-tl-f10000-n2-rzero | 20260915-6_R1 | 19 | 0 | 19 | 是->时; 去->取; 的->得; 住->主; 人->任; 住->主; 人->任; 回->会; 一->议; 是->时; 是->时; 七->期; 拿->那; 是->时; 是->时 |
| moss-hf__lex-t-f1000-n2-rzero | 20260909-1_D1 | 22 | 0 | 16 | 夹->家; 个->各; 加->家; 出->初; 小->晓; 的->得; 小->晓; 的->得; 封->锋; 颗->科; 个->各; 没->枚; 加->家; 小->晓; 的->得 |
| moss-hf__lex-t-f1000-n2-rzero | 20260909-1_R1 | 26 | 0 | 19 | 跟->根; 跟->根; 夹->家; 个->各; 夹->家; 是->市; 出->初; 小->晓; 的->得; 小->晓; 的->得; 颗->科; 没->枚; 是->事; 小->晓 |
| moss-hf__lex-t-f1000-n2-rzero | 20260909-6_D1 | 22 | 1 | 9 | 杀->沙; 是->市; 是->士; 不->步; 是->市; 是->逝; 是->世; 小->晓; 的->得; 是->事; 时->实; 代->带; 小->晓; 的->得; 不->部 |
| moss-hf__lex-t-f1000-n2-rzero | 20260909-6_R1 | 17 | 0 | 10 | 是->士; 不->步; 儿->而; 是->市; 是->市; 是->逝; 是->世; 不->部; 代->带; 世->市; 不->部; 食->时; 不->部; 不->部; 是->逝 |
| moss-hf__lex-t-f1000-n2-rzero | 20260915-6_D1 | 19 | 1 | 15 | 的->得; 里->礼; 不->部; 锁->所; 的->得; 锁->所; 的->得; 到->道; 到->道; 不->部; 是->似; 是->世; 小->晓; 的->得; 不->部 |
| moss-hf__lex-t-f1000-n2-rzero | 20260915-6_R1 | 18 | 0 | 15 | 是->市; 里->礼; 不->部; 不->部; 锁->所; 的->得; 到->道; 到->道; 是->似; 是->世; 小->晓; 的->得; 小->晓; 的->得; 是->适 |
| moss-hf__cons-tl-k3-token | 20260909-1_D1 | 5 | 0 | 2 | 是->始; 那->哪; 拿->那; 那->哪; 六->留 |
| moss-hf__cons-tl-k3-token | 20260909-1_R1 | 5 | 1 | 2 | 哪->那; 那->哪; 哪->那; 可->颗; 时->始 |
| moss-hf__cons-tl-k3-token | 20260909-6_D1 | 16 | 0 | 7 | 统->同; 一->意; 哥->个; 哪->那; 哪->那; 哪->那; 哪->那; 哪->那; 第->地; 二->儿; 哪->那; 卧->我; 底->弟; 卧->我; 底->弟 |
| moss-hf__cons-tl-k3-token | 20260909-6_R1 | 4 | 0 | 4 | 哥->个; 哪->那; 哪->那; 哪->那 |
| moss-hf__cons-tl-k3-token | 20260915-6_D1 | 6 | 0 | 2 | 部->不; 降->讲; 降->讲; 降->讲; 降->讲; 以->一 |
| moss-hf__cons-tl-k3-token | 20260915-6_R1 | 7 | 0 | 6 | 部->不; 哪->那; 以->一; 十->事; 二->儿; 一->衣; 斧->服 |
| moss-hf__cons-t-k2-token | 20260909-1_D1 | 0 | 0 | 0 |  |
| moss-hf__cons-t-k2-token | 20260909-1_R1 | 0 | 0 | 0 |  |
| moss-hf__cons-t-k2-token | 20260909-6_D1 | 0 | 0 | 0 |  |
| moss-hf__cons-t-k2-token | 20260909-6_R1 | 1 | 1 | 0 | 世->是 |
| moss-hf__cons-t-k2-token | 20260915-6_D1 | 2 | 0 | 2 | 部->不; 道->到 |
| moss-hf__cons-t-k2-token | 20260915-6_R1 | 2 | 0 | 2 | 部->不; 道->到 |

## Diagnosis (ORACLE, reference-aware)

Of the 585 same-pinyin substitutions of the best anchor (6 recordings), 184 (31%) sit inside a multi-char jieba dictionary word in the hypothesis (e.g. 拉基 for 垃圾, freq 4 in jieba; invisible to an OOV test) and 401 (69%) are single-char tokens (他/她, 那/哪, 的/得, 吗/嘛, 包/爆, 买/卖: the wrong character is itself a valid word, so only syntax/semantics can decide). Conversely, OOV 2-char spans in casual speech are mostly word-boundary bigrams (小的, 个加, 是先) that are correct text: the lexicon rule turns them into frequent dictionary words (晓得, 各家, 事先) and its ORACLE precision is 0-2%.

