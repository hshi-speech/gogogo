# Path B — end-to-end multi-talker ASR: MOSS-Transcribe-Diarize

Phase-1 evaluation of a single end-to-end model that emits speaker-attributed, timestamped
transcripts, on the 6 EAR1 recordings (3 sessions x {D1, R1}, ~26 min each, 16 kHz mono).

## 1. Model facts (from the HF card + GitHub repo, read 2026-12-11)

| item | value |
|---|---|
| HF id | `OpenMOSS-Team/MOSS-Transcribe-Diarize` ("MOSS-Transcribe-Diarize 0.9B") |
| revision used | `10304d926740cf5a5cee05a268086e3265197910` (HF main at run time) |
| GitHub | https://github.com/OpenMOSS/MOSS-Transcribe-Diarize (commit `79c675f0670cc2f824bcbcdd98263704f40f1f7e` installed) |
| paper | arXiv 2601.01554 (MOSS Transcribe Diarize Technical Report) |
| license | Apache-2.0 (weights and code) |
| parameters | 908,513,280 (BF16 safetensors, single 1.8 GB file) |
| architecture | Whisper-Medium-config audio encoder (24 layers, d=1024, 80 mel, 30 s feature chunks) -> 4x temporal merge + MLP adaptor -> Qwen3-0.6B-style causal decoder (28 layers, hidden 1024, GQA 16/8 heads, max_position 131072). Audio embeddings replace `<|audio_pad|>` tokens (`masked_scatter`). Custom remote code (`trust_remote_code=True`). ~12.5 audio tokens / s, so 26 min ~ 19.5k audio tokens. |
| software requirement | `transformers>=5.6.0,<6.0.0` (GitHub `pyproject.toml`), torch>=2.8; optional flash-attn. vLLM: pinned nightly wheel `68b4a1d582818e67adc903bf1b8fc5a5447da2fa` (cu129/cu130); SGLang-Omni recommended for serving (not on CUDA 12). Conflicts with the main `.venv` (transformers 4.57.6 pinned for funasr) -> separate venv. |
| languages | card metadata: en, zh; text says "50+ languages"; evaluated on AISHELL-4, AliMeeting (Mandarin), podcasts, movies; won MLC-SLM 2026 (14 languages). |
| max audio length | "single-pass inference on audio recordings up to **90 minutes** long". For long audio "raise `max_new_tokens`" (default in generation_config 5120; card suggests 65536). No chunking or streaming mode is described; SGLang throughput numbers are given for "aishell4_long". |
| output format | plain text `[start][Sxx]text[end][start][Sxx]text[end]...`, timestamps in seconds (2 decimals) relative to the input audio, anonymous speaker tags `[S01]`, `[S02]`, ... that are consistent within one input. Segments are emitted in start-time order and may overlap in time (overlapped speech is transcribed as separate segments). No confidences. Parsed with the official `moss_transcribe_diarize.parse_transcript`. |
| default prompt | `请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。` (hotwords can be appended as `热词提示：a, b, c`) |
| reported results (card) | AISHELL-4 CER 14.84 / cpCER 15.83; AliMeeting CER 24.86 / cpCER 22.17 (better than Doubao, ElevenLabs, Gemini 2.5/3 Pro, VibeVoice-ASR in their table) |

Official inference snippet (HF card, abbreviated):

```python
model = AutoModelForCausalLM.from_pretrained("OpenMOSS-Team/MOSS-Transcribe-Diarize",
    trust_remote_code=True, dtype="auto", attn_implementation="sdpa").to(torch.bfloat16).to("cuda").eval()
processor = AutoProcessor.from_pretrained("OpenMOSS-Team/MOSS-Transcribe-Diarize", trust_remote_code=True)
messages = build_transcription_messages(audio_path)          # from moss_transcribe_diarize.inference_utils
result = generate_transcription(model, processor, messages, max_new_tokens=2048, do_sample=False,
                                device=device, dtype=torch.bfloat16)
for seg in parse_transcript(result["text"]): print(seg.start, seg.end, seg.speaker, seg.text)
```

## 2. Install and run

```bash
~/.local/bin/uv venv --python 3.11 envs/moss/venv
git clone https://github.com/OpenMOSS/MOSS-Transcribe-Diarize.git envs/moss/src
~/.local/bin/uv pip install --python envs/moss/venv/bin/python --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  torch==2.9.1 torchaudio==2.9.1 -e envs/moss/src        # resolved transformers 5.27.0
# smoke test (60 s excerpt 120-180 s of 20260909-1_D1)
envs/moss/venv/bin/python -m mtasr.e2e.moss_transcribe 20260909-1_D1 --excerpt 120 60
# all 6 files + scoring of this run only
scripts/run_moss.sh
```

Runner: `mtasr/e2e/moss_transcribe.py` (runs in `envs/moss/venv`; imports only stdlib-level
`mtasr.pipeline.write_outputs` / `mtasr.segments.Segment`). It uses the official
`generate_transcription` + `parse_transcript` path, HF Transformers backend, SDPA attention,
bf16, greedy decoding (`do_sample=False`, 1 beam), `max_new_tokens=65536`, default prompt,
no hotwords. Input is the project's 16 kHz wav (`data/ear1_16k/<session>/<mic>.wav`).

## 3. Chunking and speaker linking

**No chunking was used.** The card states single-pass support up to 90 min and our recordings
are 25.8-26.7 min, so each recording is fed whole (one prompt of ~20k audio tokens + ~0.9k text
tokens; the processor internally splits the audio into 30 s Whisper feature windows, but the
decoder sees the whole sequence, so speaker labels S01..Sn are global per recording). Therefore
no cross-chunk speaker linking (CAM++ / Hungarian) was needed or applied. No generation hit the
65536-token limit and every transcript runs to the end of the file (last segment within 3-5 s of
the audio end).

Timestamps are the model's own (`timestamp_source: "model"`), not derived from chunk spans.

Known weaknesses of this single-pass approach:
- The decoder must keep speaker identity over 26 min of context; there is no external
  speaker model, so a speaker who is quiet for long stretches can be relabelled (or merged).
- One decoding error (e.g. a skipped region or a repetition loop) is not bounded by a chunk;
  greedy decoding with no repetition penalty was used, as in the official snippet. No loops
  were observed in these 6 runs.
- HF `generate` decode speed falls as context grows (token rate dropped from ~100 tok/s to
  ~45 tok/s late in the dense files); SGLang/vLLM would be much faster but were not used.
- The number of speakers is whatever the model emits (no oracle count possible). On 20260915-6_D1
  it found 4 of 5 reference speakers.
- Segments with `end <= start` would be kept in `segments.json`/JSONL but left out of the RTTM;
  none occurred (`n_zero_or_negative_dur = 0` in every run_meta).

## 4. Outputs

- `results/moss_transcribe_diarize__e2e/config.json`
- `results/moss_transcribe_diarize__e2e/<session>_<mic>/{segments.json, diarization.rttm,
  transcript_timeline.txt, transcript_by_speaker.md, run_meta.json, raw_output.json, metrics.json}`
  - `raw_output.json` = untouched model text + token counts; `segments.json` = parsed segments
    (raw text, punctuation kept, no normalisation); RTTM = every positive-duration segment,
    overlaps kept, nothing merged or filtered.
- `hyps/moss_transcribe_diarize/<session>_<mic>.jsonl` — keys `session, device, speaker, start,
  end, text, confidence (null), system, provenance{model_id, revision, dtype, chunk_s (0 = whole
  file), decoding, timestamp_source}`.
- `results/moss_transcribe_diarize__e2e/summary.{csv,md}` — eval of this run only.
- smoke test: `results/moss_transcribe_diarize__e2e_smoke/20260909-1_D1_120_60s.json`.

## 5. Results (`.venv/bin/python -m mtasr.cli eval results/moss_transcribe_diarize__e2e --out results/moss_transcribe_diarize__e2e --summary-name summary`)

The project scorer was used unchanged (same DER / CER / cpCER / tcpCER definitions and text
normalisation as the cascade runs in `results/summary.md`).

| file | DER | miss | FA | conf | n_ref_spk | n_hyp_spk | CER | cpCER | tcpCER | CER_ovl | CER_nonovl | wall (s) | RTF | gen tokens | peak VRAM (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 12.38 | 7.46 | 2.88 | 2.04 | 4 | 4 | 30.29 | 31.68 | 32.09 | 38.69 | 29.98 | 181.3 | 0.113 | 15878 | 6.20 |
| 20260909-1_R1 | 12.78 | 6.69 | 2.47 | 3.62 | 4 | 4 | 29.20 | 32.57 | 33.32 | 36.82 | 30.63 | 187.7 | 0.117 | 16414 | 6.27 |
| 20260909-6_D1 | 49.13 | 24.77 | 6.68 | 17.68 | 4 | 4 | 48.45 | 64.25 | 68.95 | 49.98 | 33.98 | 386.0 | 0.249 | 24600 | 7.14 |
| 20260909-6_R1 | 51.52 | 19.09 | 11.84 | 20.59 | 4 | 4 | 47.22 | 60.00 | 67.22 | 49.72 | 36.45 | 531.6 | 0.344 | 23277 | 6.99 |
| 20260915-6_D1 | 18.44 | 17.72 | 0.24 | 0.49 | 5 | 4 | 23.35 | 20.23 | 20.68 | 24.86 | 16.74 | 233.1 | 0.150 | 13901 | 5.91 |
| 20260915-6_R1 | 22.67 | 18.12 | 0.23 | 4.33 | 5 | 5 | 18.59 | 20.92 | 22.75 | 20.44 | 12.22 | 223.1 | 0.143 | 13893 | 5.91 |
| **MEAN** | **27.82** | 15.64 | 4.06 | 8.12 | 4.3 | 4.2 | **32.85** | **38.28** | 40.83 | 36.75 | 26.67 | 290.4 | | | |

All values are percentages except the speaker counts, times and VRAM. Peak VRAM is
`torch.cuda.max_memory_allocated` during generation (weights alone use 1.82 GB in bf16). Total
generation time for the 6 files was 1743 s on a shared RTX 5090 (HF Transformers backend, SDPA).
Model load took 2.2 s, plus a one-time 1.8 GB download.

For reference, the cascade MEAN rows from `results/summary.md`, which the other agents produced
and which were not re-run here:
- `pyannote_community1__paraformer__none`: DER 35.62, CER 44.50, cpCER 61.81.
- `pyannote31__paraformer__none__nspk-oracle`: DER 35.01, cpCER 56.20.
- `oracle__paraformer__none` (oracle diarization): CER 49.87, cpCER 46.49.

On these 6 files, MOSS has the lowest DER and cpCER of every row in that summary, including
the oracle-diarization cascades. The 20260909-6 session, with 35.6 % overlapped speech, is the
weak spot: DER is about 50 %, with high miss and high confusion.
D1 and R1 give similar numbers.

## 6. Survey: other open-weight end-to-end models (not run)

| model | HF id | size | license | speaker labels | timestamps | Mandarin | eligibility note |
|---|---|---|---|---|---|---|---|
| MOSS-Transcribe-Diarize 0.9B (this run) | OpenMOSS-Team/MOSS-Transcribe-Diarize | 0.91B | Apache-2.0 | yes `[Sxx]` | yes, segment level | yes | Eligible; evaluated above. |
| MOSS-Transcribe preview 2B | OpenMOSS-Team/MOSS-Transcribe-preview-2B | 2.42B | Apache-2.0 | no (ASR only) | no | card lists `en` only and warns of weaker non-English and overlapped speech | Not eligible: plain ASR, English-first. |
| VibeVoice-ASR | microsoft/VibeVoice-ASR | 8.67B | MIT | yes ("Who/When/What") | yes | yes (50+ langs incl. zh) | **Eligible.** Single pass up to 60 min within a 64K context; the strongest next candidate. Also comes in a BitNet and an `-Streaming-1.5B` variant (10 langs incl. zh, speaker-attributed streaming). |
| SoulX-Transcriber | Soul-AILab/SoulX-Transcriber | 35.3B (Qwen3-Omni-30B-A3B MoE) | Apache-2.0 (gated, click-through) | yes | yes | reports AISHELL-4 / AliMeeting results | Eligible but heavy: about 70 GB in bf16, so a 32 GB GPU needs 4-bit quantisation or offload. |
| TagSpeech (AliMeeting) | AudenAI/TagSpeech-Alimeeting | ~7B+ (Qwen2.5-7B-Instruct LLM backbone) | Apache-2.0 | yes (+ gender) | yes | yes (trained on AliMeeting) | Eligible research checkpoint; trained on meeting data only, so it may not transfer to casual far-field conversation. |
| Qwen3-ASR 1.7B / 0.6B | Qwen/Qwen3-ASR-1.7B, -0.6B | 2.35B / 0.94B | Apache-2.0 | no | only via the separate Qwen3-ForcedAligner-0.6B (<=5 min) | yes (+22 dialects) | Not eligible as E2E SA-ASR; usable as the ASR stage of a cascade. |
| Qwen3-Omni-30B-A3B-Instruct | Qwen/Qwen3-Omni-30B-A3B-Instruct | 35.3B | Apache-2.0 per Qwen (HF metadata says "other") | no trained diarization output (only by prompting) | no | yes | Not eligible without fine-tuning; SoulX-Transcriber is the diarization fine-tune of it. |
| Voxtral Mini 3B / Small 24B (2507) | mistralai/Voxtral-Mini-3B-2507, -Small-24B-2507 | 4.7B / 24.3B | Apache-2.0 | no | no | not in the card language list (en/fr/de/es/it/pt/nl/hi) | Not eligible. |
| Voxtral Realtime | mistralai/Voxtral-Mini-4B-Realtime-2602 | 4.43B | Apache-2.0 | no | streaming | yes (zh listed) | Not eligible. Diarization exists only in the API-only Voxtral Mini Transcribe V2, which has no open weights. |
| Kimi-Audio-7B-Instruct | moonshotai/Kimi-Audio-7B-Instruct | 9.8B | MIT | no | no | yes | Not eligible: general audio LLM, ASR without speaker attribution. |
| Step-Audio 2 mini | stepfun-ai/Step-Audio-2-mini | 8.3B | Apache-2.0 | no | no | yes | Not eligible: general audio LLM (strong AISHELL ASR). |
| DiCoW v3.2 | BUT-FIT/DiCoW_v3_2 | 0.96B | CC-BY-4.0 | needs external diarization (target-speaker ASR conditioned on diarization masks) | from the diarizer | multilingual Whisper base | Not E2E. Eligible as a "diarization -> DiCoW" back-end that could replace Paraformer on overlapped speech. |
| FireRedASR(2)-LLM | FireRedTeam/FireRedASR2-LLM, FireRedASR-LLM-L | ~8B | Apache-2.0 | no | no | yes (SOTA Mandarin CER) | Not eligible: ASR only; could be a cascade ASR stage. |
| Fun-ASR-Nano-2512 | FunAudioLLM/Fun-ASR-Nano-2512 | ~0.8B | Apache-2.0 | no ("support speaker diarization" is a TODO in the card) | no (TODO) | yes | Not eligible yet. |

Sources: HF model cards and the `api/models` metadata, read 2026-12-11.
Also: https://mistral.ai/news/voxtral-transcribe-2 and
https://docs.mistral.ai/resources/release-notes/2026-02-04-voxtral-mini-transcribe-2-and-realtime

## 7. Not done / caveats
- vLLM and SGLang serving were not tried; only the HF Transformers path was used. The
  project's 5090 + cu128 stack would need the pinned vLLM nightly.
- No chunked variant was run, because none was needed. Speaker-embedding linking was not
  implemented.
- No hotwords and no alternative prompts were tried. Sampling was not used.
- Each configuration was run once, so run-to-run variance is unmeasured; greedy decoding is
  deterministic apart from GPU nondeterminism.
