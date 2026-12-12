# Audit checks A / B / C — results

Pre-registration: `PREREG.md` (written before scoring, unchanged). Code `mtasr/ensemble/audit_checks.py`; logs `logs/phase2/audit_{terms,a,b_gpu,b,c_gpu,c}.log`.
Machine-readable: `results.csv` (all rows), `a_*.csv`, `b_segcer.csv`, `b_segcer_rows.csv`, `b_family.csv`, `b.json`, `c.json`, `terms.json`.
**No adopted system was changed. Nothing is adopted.** References are used only in the rows and columns marked dev / ORACLE.

## A. M3 small-speaker threshold (stage 3, `M3-diar+c0.05`, beam2 anchor; CPU)

`diar_guided.m3(..., min_share=thr)` is called through the wrapper. The module default (0.03, line 425) is not edited. At thr 3 % the output reproduces `hyps/moss-diarg__nemotron3__beam2__M3-diar+c0.05` exactly on all 6 recordings (labels per segment).

**Means, in-sample.** M3 has no tuned parameter and this is a sensitivity probe, so there is no LOSO.

| thr % | D1 | R1 | segments relabelled vs thr 3 % |
|---|---|---|---|
| 1 | 32.44 | 32.33 | 0 |
| 1.5 | 32.44 | 32.33 | 0 |
| 2 | 32.44 | 32.33 | 0 |
| 3 (current) | 32.44 | 32.33 | 0 |
| 5 | **34.62** | **34.54** | 101 |

**Per recording.** "dropped" lists the Nemotron speakers below the threshold. Vestigial = anchor speakers below 1 % of chars, which are dissolved before M3; that is a separate hard-coded rule, VEST.

| recording | thr_pct | nemo_kept | nemo_dropped | dropped | action | vestigial | final_spk | n_ref_spk | labels_diff_vs_thr3 | cpCER | DER |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 1.00 | 4 | 0 | - | none | - | 4 | 4 | 0 | 29.40 | 10.56 |
| 20260909-1_D1 | 1.50 | 4 | 0 | - | none | - | 4 | 4 | 0 | 29.40 | 10.56 |
| 20260909-1_D1 | 2.00 | 4 | 0 | - | none | - | 4 | 4 | 0 | 29.40 | 10.56 |
| 20260909-1_D1 | 3.00 | 4 | 0 | - | none | - | 4 | 4 | 0 | 29.40 | 10.56 |
| 20260909-1_D1 | 5.00 | 3 | 1 | spk3 | merge ['S04'] | - | 3 | 4 | 20 | 33.37 | 12.92 |
| 20260909-1_R1 | 1.00 | 4 | 0 | - | split x1 (diar) | S04 | 4 | 4 | 0 | 28.24 | 10.32 |
| 20260909-1_R1 | 1.50 | 4 | 0 | - | split x1 (diar) | S04 | 4 | 4 | 0 | 28.24 | 10.32 |
| 20260909-1_R1 | 2.00 | 4 | 0 | - | split x1 (diar) | S04 | 4 | 4 | 0 | 28.24 | 10.32 |
| 20260909-1_R1 | 3.00 | 4 | 0 | - | split x1 (diar) | S04 | 4 | 4 | 0 | 28.24 | 10.32 |
| 20260909-1_R1 | 5.00 | 3 | 1 | spk3 | none | S04 | 3 | 4 | 21 | 32.59 | 12.88 |
| 20260909-6_D1 | 1.00 | 4 | 0 | - | split x1 (diar) | S01 | 4 | 4 | 0 | 48.00 | 40.80 |
| 20260909-6_D1 | 1.50 | 4 | 0 | - | split x1 (diar) | S01 | 4 | 4 | 0 | 48.00 | 40.80 |
| 20260909-6_D1 | 2.00 | 4 | 0 | - | split x1 (diar) | S01 | 4 | 4 | 0 | 48.00 | 40.80 |
| 20260909-6_D1 | 3.00 | 4 | 0 | - | split x1 (diar) | S01 | 4 | 4 | 0 | 48.00 | 40.80 |
| 20260909-6_D1 | 5.00 | 4 | 0 | - | split x1 (diar) | S01 | 4 | 4 | 0 | 48.00 | 40.80 |
| 20260909-6_R1 | 1.00 | 4 | 0 | - | none | - | 4 | 4 | 0 | 53.82 | 47.88 |
| 20260909-6_R1 | 1.50 | 4 | 0 | - | none | - | 4 | 4 | 0 | 53.82 | 47.88 |
| 20260909-6_R1 | 2.00 | 4 | 0 | - | none | - | 4 | 4 | 0 | 53.82 | 47.88 |
| 20260909-6_R1 | 3.00 | 4 | 0 | - | none | - | 4 | 4 | 0 | 53.82 | 47.88 |
| 20260909-6_R1 | 5.00 | 4 | 0 | - | none | - | 4 | 4 | 0 | 53.82 | 47.88 |
| 20260915-6_D1 | 1.00 | 4 | 0 | - | none | - | 4 | 5 | 0 | 19.92 | 18.32 |
| 20260915-6_D1 | 1.50 | 4 | 0 | - | none | - | 4 | 5 | 0 | 19.92 | 18.32 |
| 20260915-6_D1 | 2.00 | 4 | 0 | - | none | - | 4 | 5 | 0 | 19.92 | 18.32 |
| 20260915-6_D1 | 3.00 | 4 | 0 | - | none | - | 4 | 5 | 0 | 19.92 | 18.32 |
| 20260915-6_D1 | 5.00 | 3 | 1 | spk3 | merge ['S04'] | - | 3 | 5 | 28 | 22.47 | 19.64 |
| 20260915-6_R1 | 1.00 | 4 | 0 | - | merge ['S05'] | - | 4 | 5 | 0 | 14.92 | 18.66 |
| 20260915-6_R1 | 1.50 | 4 | 0 | - | merge ['S05'] | - | 4 | 5 | 0 | 14.92 | 18.66 |
| 20260915-6_R1 | 2.00 | 4 | 0 | - | merge ['S05'] | - | 4 | 5 | 0 | 14.92 | 18.66 |
| 20260915-6_R1 | 3.00 | 4 | 0 | - | merge ['S05'] | - | 4 | 5 | 0 | 14.92 | 18.66 |
| 20260915-6_R1 | 5.00 | 3 | 1 | spk3 | merge ['S04', 'S05'] | - | 3 | 5 | 32 | 17.22 | 20.06 |

**Nemotron speakers (dev / ORACLE).** Each speaker's share of Nemotron speech, its dominant reference speaker, purity and coverage are in `a_nemotron_speakers.csv`. The smallest Nemotron speaker in every recording is a real reference speaker, with high purity:

| recording | smallest Nemotron spk | speech share | dominant ref | purity | ref char share |
|---|---|---|---|---|---|
| 20260909-1_D1 | spk3 | 3.4 % | P012 | 98.5 % | 3.7 % (278 chars) |
| 20260909-1_R1 | spk3 | 3.3 % | P012 | 91.0 % | 3.7 % |
| 20260915-6_D1 | spk3 | 4.0 % | P015 | 88.9 % | 3.3 % (313 chars) |
| 20260915-6_R1 | spk3 | 3.8 % | P015 | 87.2 % | 3.3 % |
| 20260909-6_D1/R1 | spk0 / spk3 | 12.7 % / 10.0 % | P015 | 75 / 72 % | 16.7 % |

The 71-char P016 in 20260915-6 (0.8 % of chars, 2.3 % of reference speech time) never gets its own Nemotron channel, so no threshold affects it. Every Nemotron channel is above 3 % on dev.

**Finding.** The dev outputs are identical for every threshold ≤ 3 %, because no Nemotron speaker on dev falls below 3.3 %. The margin is thin, though. Two real speakers (P012 at 3.3–3.4 %, P015 at 3.8–4.0 %) sit only 0.3–1 pp above the cut. At 5 % both are merged away, which costs +2.2 pp on both tracks and up to +4.0 pp on one recording (20260909-1_D1: 29.40 → 33.37). That is exactly the failure mode the audit flagged.

**Recommendation (not applied).** Lower the default to 1–1.5 %. It costs nothing on dev and gives a real 1–3 % speaker a chance on unseen data. The opposite risk, a spurious tiny Nemotron cluster triggering a wrong split, is untested here because Nemotron produced no channel below 3.3 % on dev. So the change is a robustness default, not an observed gain.

## B. Context biasing for the voters (GPU, peak 5.95–6.12 GB per process, ≈ 1.5 min of GPU in total)

**Interface.**
- **Qwen3-ASR:** `qwen_asr.Qwen3ASRModel.transcribe(audio, context=str|list[str], language=...)` puts the context into the chat **system message** (`_build_messages`), and the per-item list form is supported. The local model card (`envs/models/Qwen3-ASR-1.7B/README.md`) does not document it. Our worker already exposed `--context`, previously always "".
- **FireRedASR2-AED:** **no hotword or context option.** `FireRedAsr2Config` only has beam / length / penalty settings and an external LM (`elm_dir`, `elm_weight`, none shipped). `transcribe(uttids, wavs)` takes no text input.

**Term lists.** These are reference-free, built from MOSS beam2 text with jieba and the frozen rule in `terms.json`. They are domain-looking for session 0909-1 (米拉, 身位, 沙地, 闪光, 赏金, 拱门, 爆弹, 狙击手 …) and lifestyle / anecdote vocabulary for the other two sessions. They also contain MOSS's own errors and erhua forms (玩儿, 忽认, 豆儿 …).

**Speaker-agnostic segment CER (dev, R6-B window definition).**

| set | group | n_seg | MOSS | FR | QW (no ctx) | QW + ctx |
|---|---|---|---|---|---|---|
| clean | 20260909-1 | 251 | 23.91 | 30.85 | 32.68 | 36.85 |
| clean | 20260909-6 | 233 | 42.71 | 41.76 | 44.33 | **62.98** |
| clean | 20260915-6 | 100 | 17.98 | 18.58 | 18.88 | 18.58 |
| clean | **all pooled** | 584 | 25.53 | 28.46 | **29.86** | **35.32** |
| ovl80 | all pooled | 477 | 30.81 | 32.60 | 33.50 | 36.39 |

Context makes Qwen3 **worse** (+5.5 pp pooled on the clean set). The main cause is **prompt leakage**: on 20 of 1,061 segments (1.9 %, mostly short ones in 20260909-6) Qwen3 outputs the whole term list verbatim instead of the transcript. A post-hoc diagnostic (not a config) excludes those 20 segments: the effect is then mixed, with clean 29.39 → 28.83 (−0.56) and ovl80 33.16 → 33.89 (+0.73; 20260909-1 ovl80 +4.0).

**ORACLE agreement precision (dev).** Edit accuracy is (chars − net window error) / (2·chars):

| voters | segment set | chars changed | improved / worse segs | net window err | O_acc |
|---|---|---|---|---|---|
| FR + QW (adopted round-6) | clean | 836 | 155 / 112 | −103 | **0.56** |
| FR + QW+ctx (C1) | clean | 793 | 149 / 107 | −102 | **0.56** (0.564) |
| FR + QW (round-7 addition) | dom80 | 710 | 151 / 82 | −141 | 0.60 |
| FR + QW+ctx (C2 − C1) | dom80 | 675 | 148 / 77 | −125 | 0.59 |

The agreement rule removes the leaked outputs, because FireRed never agrees with them. Precision is therefore unchanged and the number of changes drops slightly.

**Pre-registered family.** This is the text step only. It compares stage-4 outputs with the round-7 system `moss-asrens2__ovldom__B-dom80`. A sanity rebuild without context reproduces round-6 and round-7 exactly: 0 mismatching segments.

| system | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ vs r7 |
|---|---|---|---|---|---|---|---|---|---|
| C1 ctx, clean (in-sample) | 32.18 | 32.13 | 29.24 | 28.08 | 47.65 | 53.38 | 19.65 | 14.93 | +0.60 |
| C2 ctx, clean+dom80 (in-sample) | 31.88 | 32.00 | 29.17 | 28.07 | 47.38 | 53.10 | 19.09 | 14.83 | +0.29 |
| **LOSO** (C2 chosen in all 3 folds) | **31.88** | **32.00** | 29.17 | 28.07 | 47.38 | 53.10 | 19.09 | 14.83 | +0.29 |
| round-7 (no context) | 31.81 | 31.99 | 28.88 | 27.90 | 47.51 | 53.06 | 19.05 | 15.01 | — |

**Verdict: fails the adoption rule.** LOSO is 31.88 / 32.00, worse than 31.81 / 31.99 on both tracks. No recording is worse by more than 0.3 pp (worst +0.29, 20260909-1_D1), but the mean criterion fails. Context-biased Qwen3 is not a better voter here, and its hallucinated term-list outputs are a deployment hazard if Qwen3 is ever used without an agreement filter.

## C. MOSS prompt / hotword check (one recording, 20260909-6_R1, beam 2)

**Interface.** It exists. The official README ("Custom Prompt and Hotwords" in `envs/moss/src/README.md`) says to append `热词提示：w1, w2, …` to the default prompt. `mtasr/e2e/moss_transcribe.py` already implements this as `--hotwords`, and any prompt can be passed with `--prompt`. There is no separate language field.

**Run.** Hotwords = B's 30-term list for 20260909-6_R1. Decoding used `--num-beams 2 --max-new-tokens 40000`, bf16, no `--confidence`. It took 1,040 s wall with a 12.35 GB peak, launched with ≥ 12 GB free. Output: `results/phase2/audit/moss_hw/`.

| 20260909-6_R1 (dev) | segments | speakers | cpCER | speaker-agnostic CER | DER |
|---|---|---|---|---|---|
| `moss__beam2` (default prompt) | 899 | 4 | 59.09 | 46.89 | 51.72 |
| beam2 + hotwords | 903 | 4 | **61.26** (+2.17) | **46.63** (−0.26) | 52.97 (+1.25) |

**Speaker labels.** The speaker count is unchanged (4 / 4). The Hungarian time map from the new to the beam2 labels is a pure permutation (S01→S02, S02→S03, S03→S04, S04→S01), and under it all 4 cp reference→hyp assignments match. But only **64.6 %** of the pairwise-overlapping segment time has a consistent label. So the hotword prompt re-draws a large share of the speaker attribution, which is the known MOSS decode-to-decode label lottery (F21), and this draw is worse by +2.2 pp cpCER. Text barely changes: the edit distance to beam2 text is 306 chars over about 6,600. The hotword counts in the output are almost identical to beam2's (`c.json` term_counts), so the prompt does not push MOSS towards the listed terms.

**Finding.** This was a single-decode feasibility probe and nothing is adopted. A first-pass hotword list gives a negligible text gain (−0.26 CER) and perturbs the labels. On this recording the label change dominates (+2.2 cpCER).
