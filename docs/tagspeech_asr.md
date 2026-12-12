# TagSpeech-Alimeeting (R2-E): second E2E speaker-attributed ASR system

Status: integrated; results in `results/phase2/tagspeech/results.md`.

## Model facts
| item | value |
|---|---|
| HF repo | `AudenAI/TagSpeech-Alimeeting`, revision `aec75b40a0d74a6258fc103524b28dc785bd096c` (2026-01-22), **not gated** |
| licence | Apache-2.0 (HF metadata + Auden GitHub repo). Base LLM is Qwen2.5-7B-Instruct (Qwen licence not re-checked). **Eligibility against the competition's allowed-resource list is unverified.** |
| paper | arXiv 2601.06896 (ACL 2026): TagSpeech, AliMeeting-Far cpCER 33.84 / DER 22.13 (paper Table 2, ≤ 80 s utterance groups) |
| architecture | two Zipformer encoders (semantic, SOT-fine-tuned; voice = Auden-Voice speaker encoder; ~156M each, fp32) → two MLP projectors (ds 4, 47.7M trainable) with numeric time anchors (digit embeddings every 8 projector frames = 1.28 s) → frozen Qwen2.5-7B-Instruct (fp16 checkpoint) |
| weights | 16.7 GB total in HF cache (LLM 15.2 GB in 4 safetensors shards, encoders 2 × 611 MB, `projectors.pt` 191 MB, `digit_embeddings.pt`) |
| training data | AliMeeting far-field (channel 0), ~103 h, utterance groups with no gaps, ≤ 80 s |
| input | 16 kHz mono, 80-d fbank; card recommends ≤ 30 s inputs; **no long-form support / no chunking code upstream** |
| prompt | user turn `<text><|AUDIO|></text>\n<speaker><|AUDIO|></speaker>` in the Qwen2 chat template; the first audio token is expanded with semantic features, the second with voice features |
| output | XML-like: `<text>` lines `start-end>text` (chunk-relative seconds, 2 decimals, overlapping lines allowed), then `<speaker>` with `<spk id="1" g="f" t="s-e,s-e"/>`; text and speaker are joined by identical time strings. Gender tag is experimental. **Timestamps are emitted by the model.** |
| code | GitHub `AudenAI/Auden` commit `2f78687c446a946ff09e2ffd4335125b82baec32`, `examples/tagspeech/model.py` (`TagSpeechModel`; the HF card's `from model import TagSpeech` does not exist) |

## Environment (`envs/tagspeech/venv`)
python 3.11, torch 2.9.1+cu128, torchaudio 2.9.1, transformers 4.57.1, numpy 1.26.4, lhotse 2.0.1, Auden
(editable install of `envs/tagspeech/src` at the pinned commit). Full commands in `scripts/run_tagspeech.sh`.

Install issues and fixes
* The non-editable Auden wheel is broken: `auden/models/zipformer/{modules,utils}` have no `__init__.py`, so
  `find_packages` drops them (`ModuleNotFoundError: auden.models.zipformer.modules`). Fixed with an editable install.
* k2 is required by Zipformer only for the SwooshL/SwooshR activations. No k2 wheel exists for torch 2.9.1
  (latest cu128 wheel is for torch 2.9.0). `mtasr/e2e/tagspeech_asr.py` installs a pure-torch shim module `k2`
  with the identical formulas (`logaddexp(0, x-4) - 0.08x - 0.035`, `logaddexp(0, x-1) - 0.08x - 0.313261687`)
  before importing auden (inference only).
* Upstream `from_pretrained` builds the LLM skeleton and then loads a second full copy of the LLM via
  `AutoModelForCausalLM.from_pretrained` (fp32 by default → ~30 GB RAM) and silently ignores load failures
  (`strict=False` + `except: warning`). The runner instead builds the model from `TagSpeechConfig`, loads the
  projectors/encoders strictly and the LLM shards directly into the skeleton, and fails if any LLM key is missing.
* The upstream code is loaded by file path from `envs/tagspeech/src/examples/tagspeech` (no cwd change).

## Integration
Stage A — `mtasr/e2e/tagspeech_asr.py` (tagspeech venv, GPU):
* recording cut into consecutive non-overlapping ~30 s windows, each cut snapped to the lowest-energy 100 ms
  frame within ±3 s (windows 27–33 s); each window decoded independently, 4 windows per batch (left padding).
* LLM in bf16 on the GPU (the checkpoint is fp16; Qwen2.5 was released in bf16); the Zipformer encoders and
  projectors stay on the CPU in fp32 (≈0.5 s per 30 s window), their fp16 outputs (as upstream) go to the GPU.
  This keeps the GPU footprint at ~15.3 GB for weights.
* greedy decoding, `max_new_tokens` 2048. Greedy decoding falls into hesitation loops (`我我我我…`, `对对对…`),
  which in the first excerpt test ate the rest of the window including the `<speaker>` block (8 of 10 hard-excerpt
  windows). Remedy: a logits processor forbids continuing a token pattern of period ≤ 8 that is already repeated
  4 times (real repetitions are capped at 4 copies); a stop criterion (period ≤ 32 × 12) is a backstop; generation
  also stops at `</speaker>` (the model sometimes skips EOS and starts a second degenerate `<text>` block).
* tolerant parser (accepts stray prefixes like `(0.00-1.0>`, `:` separators, missing closing tags); text lines
  are joined to speaker ranges by exact time string, then ±0.05 s, then max time overlap.
* timestamps: the model's own chunk-relative times + window offset (no forced alignment needed).
* confidence: exp(mean token log-prob) of the whole window (chunk-level).
* writes `results/<run>/<rec>/raw_output.json` (raw XML per window, token counts, wall time, peak VRAM) or
  `results/<run>_smoke/<rec>_<start>_<dur>s.json` in `--excerpt-s START DUR` mode; refuses to start with less
  than `--min-free-gb` (17.6 GiB) free.

Stage B — `mtasr/e2e/tagspeech_link.py` (main venv, reference-free): speaker ids are chunk-local, so each
chunk-local speaker gets one ERes2NetV2 embedding of its non-overlapped speech (≤ 30 s), followed by
average-linkage agglomerative clustering on cosine with a cannot-link constraint inside a window, stopping
below a fixed a-priori threshold 0.40 (midpoint of ERes2NetV2 same/different-speaker cosines measured in
`results/phase2/reattribute`). Speakers with < 1 s of audio are attached to the most similar admissible cluster.
Writes `hyps/tagspeech_asr/<rec>.jsonl` (project schema) and `results/<run>/<rec>/{segments.json,run_meta.json,...}`.

Timestamp strategy options considered: (1) model timestamps + window offset (used; the model is trained to emit
them); (2) window-level times only (segment = whole window; would destroy DER / tcpCER and cpCER speaker
mapping inside windows); (3) forced alignment of each line (CTC aligner) to refine times — not needed since
(1) already gives per-line times.

## Excerpt tests and full run
See `results/phase2/tagspeech/results.md`.

### Outcome (2026-12-12)
Full run: cpCER D1 90.36 / R1 91.22 (MOSS 38.72 / 37.83, anchor 34.71 / 36.57). Speaker-agnostic CER_ovl is 64.8 / 60.9,
against 37.8 / 35.7 for MOSS. TagSpeech does not recover the overlapped speech that MOSS misses. An utterance-window ORACLE
best-of-two gives −2.6 pp against MOSS, almost all of it on session 20260909-6, and it is not reference-free. Peak VRAM 15.4 GB,
3921 s GPU wall. Not recommended as an ensemble member. Details: `results/phase2/tagspeech/results.md`.
