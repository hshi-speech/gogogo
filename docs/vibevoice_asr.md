# VibeVoice-ASR (Microsoft) — second end-to-end speaker-attributed ASR system

Sources: github.com/microsoft/VibeVoice (docs/vibevoice-asr.md), HF cards `microsoft/VibeVoice-ASR`
(original, official repo code) and `microsoft/VibeVoice-ASR-HF` (native transformers port), plus the
transformers 5.27.1 source (`models/vibevoice_asr/`). Checked 2026-12-12.

## Facts
- **License: MIT** (code and weights, both HF repos).
- **Eligibility for the competition: unverified — open weights.**
- Model: ~8B params (Qwen2.5-7B-class LM decoder + VibeVoice acoustic & semantic tokenizer encoders,
  7.5 Hz audio tokens), BF16 safetensors, **16.7 GB** download.
- Input: mono audio at **24 kHz** (processor default; our 16 kHz files are resampled 16k->24k with
  soxr; `--audio-source orig` uses the 48 kHz originals downsampled to 24k instead).
- **Long audio: up to 60 min in a single pass** within a 64K-token context. The tokenizer encoders
  stream the waveform internally in 60 s pieces with cached conv state (lossless; chunk size
  configurable via `acoustic_tokenizer_chunk_size`, multiple of 3200, to save memory). A 26 min
  recording = ~11.7k audio tokens, so the whole recording fits in one generate call.
- Output: JSON array generated as text, e.g.
  `[{"Start":0,"End":0.55,"Speaker":0,"Content":"嗯。"}, ...]` — integer speaker ids (joint
  diarization), segment-level start/end in seconds, content. Non-speech events appear as
  segments like `{"Start":50.5,"End":52.66,"Content":"[Human Sounds]"}` (no Speaker).
  `processor.decode(..., return_format="parsed")` returns the list of dicts (keeps complete
  segments if truncated by max_new_tokens).
- Hotwords/context: free text passed as `prompt=` to `apply_transcription_request`; the chat
  template inserts it as "with extra info: ..." (names, terms, background).
- Languages: 50+, no language flag, code-switching supported.
- Decoding: no recommendation beyond the shipped generation_config (`do_sample=false`, i.e. greedy,
  `max_new_tokens=32768`). We use greedy with `max_new_tokens = 65536 - prompt_len`.
  Note: the encoder adds sigma-VAE noise to the acoustic latents by default (`sample=True`, as in the
  original model); we keep that and fix `torch.manual_seed(0)` (`--no-latent-noise` disables it).
- VRAM: not stated on the cards. Measured: 16.7 GB after loading (bf16), 17.8 GB peak on a 60 s
  excerpt. Expected ~20–21 GB for a 26 min recording (KV cache ~57 KB/token).
- Reported results (DER / cpWER): AISHELL-4 6.77 / 24.99, AliMeeting 10.92 / 29.33, AMI-SDM 13.43 / 28.82.
- `sdpa` cannot be forced globally (the tokenizer encoders reject it); leave attn on auto.

## Our integration
- Env: `envs/vibevoice/venv` (python 3.11, torch 2.9.1+cu128, transformers 5.27.1, HF-native path,
  no official repo code needed). Weights: `~/.cache/huggingface/hub/models--microsoft--VibeVoice-ASR-HF`,
  revision `f22241c2062b3b25272bf117397e03d73381037a`.
- Runner: `mtasr/e2e/vibevoice_asr.py` (one pass per recording; chunked fallback `--chunk-s` with
  overlap-window speaker linking). Tag-only non-speech segments are dropped and inline `[Tag]`s
  removed from text; speaker ids -> S01.. by first appearance; confidence = exp(mean log-prob) of
  the Content tokens.
- Full run: `bash scripts/run_vibevoice.sh` (the script refuses to start with < 24000 MiB free, the module with < 22 GiB;
  `results/phase2/vibevoice/run_full_wait.sh` polls every 2 min until 24000 MiB are free).
- Smoke test (20260909-1_D1, 0–60 s): 536 tokens, 14 segments, 2 speakers, plausible Chinese
  text, increasing timestamps, 23–29 s wall (RTF ~0.4 at 1 min, GPU shared), peak 17.84 GB.

## Risks observed in testing (2026-12-12)
- **Language drift + repetition loops on short input.** In a chunked test (90 s clip, 50 s windows,
  20 s overlap) the final 30 s window (60–90 s) switched to **Thai** mid-way and then looped
  ("รูปนี้ก็รูปนี้ก็..."). Without a guard it would have generated up to the token limit (an earlier
  attempt ran > 8 min on a 90 s clip before being killed). Guards added in the runner (both logged in
  run_meta): `max_new_tokens = min(65536 - prompt_len, 30 tok/s * audio_s + 1024)` (dense
  speech measured ~9 tok/s), and a stop when the tail is one pattern (period <= 32 tokens) repeated
  >= 8 times and spanning >= 64 tokens (`--repeat-min-reps 0` disables; complete segments before
  the loop are kept). Untested whether full 26 min single-pass runs drift; if they do, try a
  language-anchoring context, e.g. `--hotwords "这是一段中文普通话的多人日常闲聊"` (this changes
  the input, so record it as a separate system).
- The chunked fallback keeps segments by start time relative to the overlap midpoint, so a
  segment that straddles the cut can appear twice (once per window). The default is single pass,
  so this only affects `--chunk-s > 0`.

## v2: loop recovery + repetition penalty (2026-12-12)
v1 (`vibevoice_asr`) was truncated on 4/6 recordings: the model fell into a repetition loop
("过，过，过…", "然后，然后…") and the repetition guard ended generation, losing everything after it.

- **`--resume-on-loop` (default on).** The whole-file single pass is always tried first. When a pass ends with
  the repetition guard, at max_new_tokens, or normally but with the last End > `--resume-gap-s 20` before the audio
  end, the looping segment (the incomplete trailing one, plus a trailing complete segment whose text is one
  1–8 char unit repeated >= 6 times) is discarded. A new generate call runs on the audio from
  cut - `--resume-overlap-s 10` to the end; cut = Start of the discarded segment (else the last good End).
  Segments of the resumed pass are kept if start >= cut or midpoint >= cut. Its speakers are linked to the
  accepted ones by greedy co-occurrence in [window start, cut] (`--link-min-overlap-s 1`); unlinked speakers
  become new speakers. No progress (< 2 s) -> the window skips `--resume-stuck-skip-s 5` ahead (any audio
  skipped past the cut is logged as lost_audio_s). Cap `--max-resumes 12`. run_meta / raw_output log
  `n_passes`, `n_resumes`, `resume_events` (trigger, cut, next window start, stuck skip, lost audio),
  `lost_audio_s` and `untranscribed_from_s`. `--no-resume-on-loop` restores v1 behaviour.
- **`--repetition-penalty R`** (HF generate; 1 = off). JSON output parsed fine at 1.05 and 1.1. The confidence
  recorder sees the post-penalty scores.
- **Excerpt A/B (DEV-ONLY, scored against the reference; first 300 s of 20260909-6_D1 and 20260909-1_D1,
  `scripts/score_vibevoice_excerpt.py`, results/phase2/vibevoice/ab/ab.csv).** Mean excerpt cpCER:
  base 61.49 (1_D1 truncated at 198 s), resume 54.45, rp1.05 50.41, rp1.1 57.39 (6_D1 looped at 285.7 s),
  audio orig 60.66 (1_D1 truncated), no latent noise 52.61, resume+rp1.05 50.41 (resume never triggered),
  resume+no noise 52.61, resume+rp1.05+no noise 52.07. Chosen for v2: resume (default) + `--repetition-penalty 1.05`,
  16 kHz audio, latent noise on (seed 0).
- Full run: `SYSTEM=vibevoice_asr-v2 RUN=vibevoice_asr-v2__e2e bash results/phase2/vibevoice/run_full_wait.sh
  --repetition-penalty 1.05`. Results: results/phase2/vibevoice/results.{md,csv}
  (`results/phase2/vibevoice/build_results.py`).
- **v2 full-run result** (`vibevoice_asr-v2`, 2026-12-12; results/phase2/vibevoice/results.md). No recording is truncated:
  every hyp reaches within ~6 s of the audio end. Resumes per recording: 3/0/6/2/1/0; lost audio 5 s in total
  (20260909-6_D1, one stuck skip at 384–389 s). cpCER MEAN D1 63.14 (v1 90.68), R1 51.13 (v1 55.16), vs MOSS
  38.72/37.83 and best moss-reattr 34.71/36.57, so VibeVoice is still far behind MOSS. Per recording:
  20260909-1 D1 52.53 / R1 46.82, 20260909-6 D1 103.94 / R1 85.74, 20260915-6 D1 32.96 / R1 20.84.
  20260909-6 (35.6% overlap) is the failure case: the model finds only 2–3 speakers out of 4
  (high sub/ins/del in the cp assignment); no degenerate repeated text remains. Wall 175–257 s per recording
  (RTF 0.11–0.16), peak 19.45 GB. The chunk600 fallback was not needed (no truncation).
