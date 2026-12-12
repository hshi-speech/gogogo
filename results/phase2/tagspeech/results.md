# R2-E — TagSpeech-Alimeeting as a second E2E system (2026-12-12)

System `tagspeech_asr` (run `tagspeech_asr__e2e`): AudenAI/TagSpeech-Alimeeting @ `aec75b40`, Auden code @ `2f78687c`,
LLM bf16 on the GPU and encoders fp32 on the CPU, ~30 s energy-snapped windows, greedy decoding (batch 1) with a loop-ban
logits processor, model timestamps + window offset, and cross-window speaker linking with ERes2NetV2
(average linkage, cannot-link, fixed threshold 0.40). Setup, install issues and design: `docs/tagspeech_asr.md`.
Per-recording numbers: `results.csv`, `p2score/results.md`, `oracle_pairwise*.csv`, `excerpt.csv`.
D1 and R1 are decoded independently. References are used only for scoring.

**Verdict: no gain. TagSpeech is far worse than MOSS on every recording, including on overlapped speech
(speaker-agnostic CER_ovl 64.8 / 60.9 against 37.8 / 35.7). It does not recover the overlapped speech that MOSS misses.
An utterance-window ORACLE best-of-two still gives −2.6 pp against MOSS and −1.0 / −2.2 pp against the anchor, almost all of it
in overlapped windows of the hard session 20260909-6. That is headroom that only a reference can pick out, not an
achievable gain.**

## Excerpt tests (DEV-ONLY, reference clipped to window 300–600 s by segment midpoint)
| system | rec | n_hyp_spk / ref | cpCER | CER | CER_ovl | CER_nonovl |
|---|---|---|---|---|---|---|
| tagspeech v0 (no loop ban; repetition stop 8) | 20260915-6_R1 | 5 / 5 | 36.36 | 36.15 | 38.76 | 22.22 |
| tagspeech v1 (loop ban, batch 1) = full-run config | 20260915-6_R1 | 6 / 5 | 35.25 | 33.77 | 36.14 | 22.22 |
| tagspeech v2 (loop ban, batch 4) | 20260915-6_R1 | 6 / 5 | 35.20 | 31.92 | 34.34 | 18.71 |
| MOSS greedy | 20260915-6_R1 | 5 / 5 | 18.18 | 20.56 | 21.73 | 12.87 |
| anchor | 20260915-6_R1 | 5 / 5 | 18.08 | 20.56 | 21.73 | 12.87 |
| tagspeech v0 | 20260909-6_D1 | 3 / 4 | 95.32 | 85.34 | 86.30 | 88.85 |
| tagspeech v1 = full-run config | 20260909-6_D1 | 6 / 4 | 110.32 | 82.17 | 80.86 | 79.62 |
| tagspeech v2 (batch 4) | 20260909-6_D1 | 5 / 4 | 115.35 | 100.14 | 88.41 | 96.50 |
| MOSS greedy | 20260909-6_D1 | 3 / 4 | 72.33 | 47.90 | 50.75 | 38.54 |
| anchor | 20260909-6_D1 | 4 / 4 | 63.66 | 47.90 | 50.75 | 38.54 |

* v0 problem: greedy hesitation loops (我我我我…) ate 8 of 10 hard-excerpt windows, including the `<speaker>` block, so only
  604 hypothesis characters were output against 1722 in the reference. v1 adds the loop ban, a `</speaker>` stop and a tolerant parser.
* Batched decoding (v2) changed the greedy outputs on the hard excerpt (+300 inserted chars), so the full run uses batch 1.
* Gate (output parses, ≥ 2 speakers, easy-excerpt CER < 60) was passed, so the full run went ahead.
* Qualitatively: the transcripts are fluent Mandarin, and the model emits overlapping lines with their own timestamps.
  However, it inserts many backchannels (嗯/对), repeats a window's content twice (a long line followed by a near-copy),
  merges turns into 10–20 s lines and drops much of the cross-talk.

## Full run (6 recordings, cpCER %, mean over 3 sessions per device)
| system | D1 cpCER | R1 cpCER | D1 CER (spk-agnostic) | R1 CER | D1 CER_ovl | R1 CER_ovl | D1 CER_nonovl | R1 CER_nonovl | D1 n_spk | R1 n_spk |
|---|---|---|---|---|---|---|---|---|---|---|
| MOSS greedy `moss_transcribe_diarize` | 38.72 | 37.83 | 34.03 | 31.67 | 37.84 | 35.66 | 26.90 | 26.43 | 4.0 | 4.3 |
| anchor `moss-reattr__split+centroid-m0.05-nonovlonly` | **34.71** | **36.57** | 34.03 | 31.67 | 37.84 | 35.66 | 26.90 | 26.43 | 4.0 | 4.3 |
| `tagspeech_asr` (link thr 0.40, a priori) | 90.36 | 91.22 | 61.37 | 57.28 | 64.84 | 60.92 | 62.83 | 57.61 | 11.0 | 9.7 |
| `tagspeech_asr__link-thr0.25` (in-sample sensitivity) | 88.83 | 89.69 | 61.37 | 57.28 | 64.84 | 60.92 | 62.83 | 57.61 | 6.3 | 6.3 |

(ref speakers 4.3. Thresholds 0.25 and 0.15 give identical clusterings because the cannot-link constraint blocks
further merges. Speaker linking explains only a small part of the gap: even speaker-agnostic, CER is 57–61 against 32–34.)

Per recording (cpCER / CER / CER_ovl):
| rec | MOSS | anchor | TagSpeech |
|---|---|---|---|
| 20260909-1_D1 | 31.68 / 30.29 / 38.69 | 29.74 | 100.76 / 66.45 / 76.15 |
| 20260909-6_D1 | 64.25 / 48.45 / 49.98 | 54.15 | 109.81 / 76.18 / 75.11 |
| 20260915-6_D1 | 20.23 / 23.35 / 24.86 | 20.23 | 60.52 / 41.47 / 43.26 |
| 20260909-1_R1 | 32.57 / 29.20 / 36.82 | 32.80 | 110.38 / 64.69 / 72.70 |
| 20260909-6_R1 | 60.00 / 47.22 / 49.72 | 55.96 | 112.49 / 74.07 / 73.95 |
| 20260915-6_R1 | 20.92 / 18.59 / 20.44 | 20.96 | 50.80 / 33.08 / 36.11 |

## Complementarity — ORACLE (reference-aware; per reference-utterance window pick the system with fewer errors)
| base | device | base cpCER | ORACLE best-of-2 | ORACLE ovl windows only | ORACLE non-ovl windows only | TagSpeech strictly better in % of ovl / non-ovl windows |
|---|---|---|---|---|---|---|
| MOSS | D1 | 38.72 | 36.10 | 36.05 | 38.60 | 7.9 / 8.9 |
| MOSS | R1 | 37.83 | 35.26 | 35.44 | 37.49 | 9.1 / 5.6 |
| anchor | D1 | 34.71 | 33.74 | 33.53 | 34.90 | 6.1 / 7.9 |
| anchor | R1 | 36.57 | 34.33 | 34.42 | 36.47 | 8.2 / 4.5 |

Almost all of the ORACLE headroom comes from 20260909-6 (MOSS 64.25 → 55.6 on D1, 60.0 → 54.6 on R1). On 20260915-6 and 20260909-1
it is ≤ 1 pp, and on 20260909-1_D1 the window composite is even worse than MOSS (31.68 → 32.47, a windowing artefact).
The selection is reference-picked, and TagSpeech wins only 6–9 % of windows. A reference-free selector would have to find those
windows among 90 %+ where TagSpeech is worse. Given the failures of F1/F14/F15 with better second systems, this is not a promising lever.

## Cost
* Stage A total 3921 s GPU wall for 6 × ~26 min (RTF 0.36–0.50, batch 1, shared GPU). Excerpt tests: about 7 min more.
  Stage B linking: about 25 s (ERes2NetV2, < 1 GB).
* Peak VRAM 15.40 GB (torch max allocated; about 15.45 GB process in nvidia-smi). The bf16 LLM is 15.28 GB and the encoders run on the CPU.
  No quantisation was used.
* Tokens: 148,944 prompt (audio) and 108,663 generated over 314 windows. Loop ban fired 584 times. Repetition-stop backstop: 2 windows.
  max_new_tokens never reached.

## Caveats
* Chunking is ours (upstream provides none). The paper decodes ≤ 80 s utterance groups segmented with the reference, so
  this is not the paper's setting. The model was also trained on AliMeeting far-field meetings, not 26-min casual conversation.
  Longer windows or overlapping windows were not tried (time budget ~2 h).
* The licence is Apache-2.0, but eligibility against the competition's resource list has not been verified.
