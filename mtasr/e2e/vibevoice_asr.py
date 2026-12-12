"""Microsoft VibeVoice-ASR (microsoft/VibeVoice-ASR-HF, native transformers >= 5.3) end-to-end runner.

Runs in the separate venv envs/vibevoice/venv; only stdlib parts of mtasr
(pipeline.write_outputs, segments.Segment) are imported, so it does not need the main .venv.

    envs/vibevoice/venv/bin/python -m mtasr.e2e.vibevoice_asr 20260909-1_D1 ... \
        --run-name vibevoice_asr__e2e [--system-name vibevoice_asr] [--hotwords "..."] \
        [--chunk-s 0] [--excerpt START DUR] [--audio-source 16k|orig] [--repetition-penalty R] \
        [--resume-on-loop | --no-resume-on-loop]

Defaults
* --chunk-s 0: the whole recording in ONE generate pass (model card: up to 60 min / 64K tokens
  single pass). The acoustic/semantic tokenizer encoders internally stream the waveform in 60 s
  pieces with cached conv states (lossless; --encoder-chunk-samples to shrink).
* greedy decoding (do_sample=False, num_beams=1); max_new_tokens = 65536 - prompt_len.
* the model expects 24 kHz audio: --audio-source 16k (default, the project's 16 kHz files,
  upsampled 16k->24k with soxr) or orig (the 48 kHz originals ear1/<session>/<dev>.wav,
  downsampled 48k->24k).
* acoustic-latent noise: the original model samples sigma-VAE noise on the acoustic latents
  (HF `sample=True`); we keep that by default with a fixed seed (--seed 0). --no-latent-noise
  makes the encoder deterministic.
* confidence = exp(mean log-prob) of the generated tokens inside each segment's "Content"
  string (log-probs recorded per step by a logits processor; under greedy decoding the chosen
  token is the argmax, so its log-prob = max log_softmax). null if alignment fails.

Loop recovery (--resume-on-loop, default on): when a pass ends in a repetition loop (guard fired),
at max_new_tokens, or normally but with the last segment's End > --resume-gap-s before the audio end,
the looping (incomplete or degenerate) segment is discarded and a NEW generate call is made on the
audio from (cut - --resume-overlap-s) to the end, where cut = Start of the discarded segment (else the
last good End). Segments of the resumed pass are kept from the cut on (start >= cut, or midpoint >= cut); its speakers are linked to the
accepted ones by co-occurrence in [window start, cut]. If a resume makes no progress the window skips
--resume-stuck-skip-s ahead (lost audio logged). At most --max-resumes; every resume is logged in
run_meta "resume_events". The whole-file single pass is always tried first.

Chunked mode (--chunk-s > 0, only a fallback): windows of chunk_s with --overlap-s overlap; each
window is transcribed independently; speakers of window k+1 are linked to global speakers by
greedy max temporal co-occurrence with window k's segments in the overlap region (threshold
--link-min-overlap-s, else a new global speaker); segments are cut at the overlap midpoint
(a segment is kept from the window whose half contains its start time).

Non-speech event tags ([Human Sounds], [Music], ...) are stripped from the text and tag-only
segments dropped (counts in run_meta.json "dropped_segments"; raw_output.json keeps everything).
Model speaker ids (0, 1, ...) are mapped to S01, S02, ... in order of first appearance.
Output text is stored raw (no normalisation). References are never read.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from mtasr.pipeline import write_outputs  # noqa: E402
from mtasr.segments import Segment  # noqa: E402

MODEL_ID = "microsoft/VibeVoice-ASR-HF"
DEFAULT_SYSTEM = "vibevoice_asr"
MODEL_SR = 24000
MAX_CONTEXT = 65536
log = logging.getLogger("vibevoice")


# ----------------------------------------------------------------------------- inputs
def resolve_input(key: str):
    """'20260909-1_D1' -> (file_id, session, device, wav16, wav_orig)."""
    p = Path(key)
    if p.suffix.lower() == ".wav":
        return p.stem, p.parent.name, p.stem, p, p
    session, dev = key.rsplit("_", 1)
    wav = PROJECT_ROOT / "data" / "ear1_16k" / session / f"{dev}.wav"
    orig = None
    odir = PROJECT_ROOT / "ear1" / session
    if odir.is_dir():  # originals have inconsistent extension case (D1.WAV / R1.wav)
        for c in odir.iterdir():
            if c.stem == dev and c.suffix.lower() == ".wav":
                orig = c
    return key, session, dev, wav, orig


def load_audio(path: Path, start: float = 0.0, dur: float | None = None):
    import numpy as np
    import soundfile as sf
    import soxr
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    if start or dur:
        audio = audio[int(start * sr): (int((start + dur) * sr) if dur else None)]
    if sr != MODEL_SR:
        audio = soxr.resample(audio, sr, MODEL_SR, quality="HQ").astype(np.float32)
    return audio, sr


def hf_revision(model_id: str) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id).sha
    except Exception as exc:  # offline: fall back to the cached snapshot name
        log.warning("could not resolve HF revision online: %s", exc)
        try:
            from huggingface_hub import scan_cache_dir
            for repo in scan_cache_dir().repos:
                if repo.repo_id == model_id:
                    return sorted(repo.revisions, key=lambda r: r.last_modified)[-1].commit_hash
        except Exception:
            pass
        return None


# ----------------------------------------------------------------------------- model
def load_model(dtype_name: str, attn: str, revision: str | None):
    import torch
    from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    kw = {"attn_implementation": attn} if attn else {}  # default: transformers picks per sub-model
    model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=revision, dtype=dtype, **kw).to("cuda:0").eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=revision)
    return model, processor, dtype


def make_recorder():
    """Logits processor that records, per step, the log-prob of the greedy (argmax) token."""
    import torch
    from transformers import LogitsProcessor

    class Recorder(LogitsProcessor):
        def __init__(self):
            self.logps = []
            self.t_last = time.time()

        def __call__(self, input_ids, scores):
            self.logps.append(torch.log_softmax(scores.float(), dim=-1).max(dim=-1).values[0].item())
            if time.time() - self.t_last > 30:
                self.t_last = time.time()
                log.info("  ... %d tokens generated", len(self.logps))
            return scores

    return Recorder()


def make_repeat_stop(min_reps: int, max_period: int, prompt_len: int):
    """Stop if the generated tail is one token pattern (period <= max_period) repeated >= min_reps times
    (degenerate loop); the stop is recorded so it shows up in run_meta."""
    import torch
    from transformers import StoppingCriteria

    class RepeatStop(StoppingCriteria):
        def __init__(self):
            self.fired = None

        def __call__(self, input_ids, scores, **kw):
            g = input_ids[0, prompt_len:]
            n = g.shape[0]
            if n < 64 or n % 16:  # check every 16 steps
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            tail = g[-max(max_period * min_reps, 64):].tolist()
            for p in range(1, max_period + 1):
                need = max(p * min_reps, -(-64 // p) * p)  # >= min_reps periods AND >= 64 tokens
                if len(tail) >= need:
                    seg = tail[-need:]
                    if all(seg[i] == seg[i % p] for i in range(need)):
                        self.fired = {"period": p, "at_token": n}
                        log.warning("  repetition loop detected (period %d) at %d tokens -> stop", p, n)
                        return torch.ones(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    return RepeatStop()


def transcribe(model, processor, dtype, audio, hotwords, args):
    """One generate pass on a 24 kHz mono array. Returns dict with raw text, ids, logps."""
    import torch
    from transformers import LogitsProcessorList
    inputs = processor.apply_transcription_request(audio=audio, prompt=hotwords or None)
    inputs = inputs.to(model.device, dtype)
    prompt_len = int(inputs["input_ids"].shape[1])
    dur = len(audio) / MODEL_SR
    max_new = args.max_new_tokens or min(MAX_CONTEXT - prompt_len, int(args.tokens_per_s * dur) + 1024)
    rec = make_recorder()
    stop = make_repeat_stop(args.repeat_min_reps, args.repeat_max_period, prompt_len)
    gen_kwargs = dict(do_sample=False, num_beams=1, max_new_tokens=max_new, max_length=None,
                      logits_processor=LogitsProcessorList([rec]), sample=not args.no_latent_noise)
    if args.repetition_penalty and args.repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = args.repetition_penalty
    if args.repeat_min_reps > 0:
        from transformers import StoppingCriteriaList
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList([stop])
    if args.encoder_chunk_samples:
        gen_kwargs["acoustic_tokenizer_chunk_size"] = args.encoder_chunk_samples
    torch.manual_seed(args.seed)
    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kwargs)
    gen = out[0, prompt_len:].tolist()
    eos = {processor.tokenizer.eos_token_id, model.generation_config.pad_token_id}
    hit_limit = len(gen) >= max_new and (not gen or gen[-1] not in eos)
    return {"prompt_len": prompt_len, "max_new_tokens": max_new, "gen_ids": gen,
            "generated_tokens": len(gen), "hit_max_new_tokens": hit_limit, "repetition_stop": stop.fired,
            "logps": rec.logps[:len(gen)],
            "raw_text": processor.decode(gen, skip_special_tokens=False),
            "parsed": processor.decode(gen, return_format="parsed")}


# ----------------------------------------------------------------------------- parsing
def _bytes_to_unicode():
    """GPT-2/Qwen2 byte-level BPE byte <-> printable-unicode table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) \
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def token_byte_spans(tokenizer, ids):
    """Byte text of the generated ids (special tokens as literal strings) + per-token byte spans."""
    u2b = {u: b for b, u in _bytes_to_unicode().items()}
    special = set(tokenizer.all_special_ids) | set(getattr(tokenizer, "added_tokens_decoder", {}).keys())
    toks = tokenizer.convert_ids_to_tokens(ids)
    chunks, spans, pos = [], [], 0
    for i, t in zip(ids, toks):
        if i in special or t is None or any(ch not in u2b for ch in t):
            b = (t or "").encode("utf-8")
        else:
            b = bytes(u2b[ch] for ch in t)
        chunks.append(b)
        spans.append((pos, pos + len(b)))
        pos += len(b)
    return b"".join(chunks), spans


CONTENT_RE = re.compile(rb'"Content"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)


def segment_confidences(tokenizer, ids, logps, n_segments):
    """exp(mean log-prob) over tokens overlapping each segment's Content string (in order)."""
    import math
    if not logps or len(logps) != len(ids):
        return [None] * n_segments
    buf, spans = token_byte_spans(tokenizer, ids)
    matches = list(CONTENT_RE.finditer(buf))
    if len(matches) < n_segments:
        log.warning("confidence alignment failed (%d Content strings, %d segments)", len(matches), n_segments)
        return [None] * n_segments
    out, j = [], 0
    for m in matches[:n_segments]:
        a, b = m.span(1)
        if a == b:
            out.append(None)
            continue
        while j < len(spans) and spans[j][1] <= a:
            j += 1
        k, lp = j, []
        while k < len(spans) and spans[k][0] < b:
            lp.append(logps[k])
            k += 1
        out.append(round(math.exp(sum(lp) / len(lp)), 4) if lp else None)
    return out


NONSPEECH_TAG_RE = re.compile(r"\[[A-Za-z][A-Za-z _-]*\]")  # e.g. [Human Sounds], [Music], [Silence]


def to_segments(parsed, offset: float, confs, stats=None):
    """Model dicts -> list of (Segment, confidence); times shifted by offset.
    Non-speech event tags ([Human Sounds], [Music], ...) are removed from the text; segments that
    are only tags (the model emits them without a Speaker) are dropped (raw text keeps them)."""
    if isinstance(parsed, str):
        log.error("model output could not be parsed as JSON segments; 0 segments")
        return []
    out = []
    stats = stats if stats is not None else {}
    for seg, c in zip(parsed, confs):
        text = NONSPEECH_TAG_RE.sub("", seg.get("Content") or "").strip()
        st, en = seg.get("Start"), seg.get("End")
        if not text:
            stats["dropped_nonspeech"] = stats.get("dropped_nonspeech", 0) + 1
            continue
        if st is None or en is None:
            stats["dropped_no_time"] = stats.get("dropped_no_time", 0) + 1
            continue
        out.append((Segment(round(float(st) + offset, 3), round(float(en) + offset, 3),
                            str(seg.get("Speaker", "?")), text), c))
    return out


def relabel(items):
    """Map speaker labels to S01.. in order of first appearance (by start time)."""
    mapping = {}
    for s, _ in sorted(items, key=lambda x: (x[0].start, x[0].end)):
        if s.speaker not in mapping:
            mapping[s.speaker] = f"S{len(mapping) + 1:02d}"
    for s, _ in items:
        s.speaker = mapping[s.speaker]
    return mapping



# ----------------------------------------------------------------------------- loop recovery
START_RE = re.compile(r'"Start"\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)')
DEGENERATE_RE = re.compile(r"(.{1,8}?)\1{5,}", re.S)  # a unit repeated >= 6 times in a row


def loop_segment_start(raw_text: str, n_parsed: int):
    """Start time of the first incomplete (discarded) segment in the raw output, if any."""
    starts = [float(m.group(1)) for m in START_RE.finditer(raw_text)]
    return starts[n_parsed] if len(starts) > n_parsed else None


def link_labels(new_items, prev_items, ov_a, ov_b, min_ov, n_global):
    """Map new_items' local speaker labels to prev_items' global labels by greedy max temporal
    co-occurrence inside [ov_a, ov_b]; unlinked locals get fresh labels g<n>. Returns (map, n_global)."""
    score = {}
    for s, _ in new_items:
        for p, _ in prev_items:
            a, b = max(s.start, p.start, ov_a), min(s.end, p.end, ov_b)
            if b > a:
                score[(s.speaker, p.speaker)] = score.get((s.speaker, p.speaker), 0.0) + (b - a)
    mapping, used = {}, set()
    for (l, g), v in sorted(score.items(), key=lambda kv: -kv[1]):
        if v >= min_ov and l not in mapping and g not in used:
            mapping[l] = g
            used.add(g)
    for l in sorted({s.speaker for s, _ in new_items}):
        if l not in mapping:
            mapping[l] = f"g{n_global}"
            n_global += 1
    return mapping, n_global


def transcribe_with_resume(model, processor, dtype, audio, base, hotwords, args, drop_stats):
    """Transcribe `audio` (absolute start time `base`) in one pass; if the pass ends in a repetition
    loop / at max_new_tokens / with the last segment End > --resume-gap-s before the audio end, discard
    the looping segment and resume with a new generate call starting --resume-overlap-s before the cut
    (cut = start of the discarded segment, else the last good End). Speakers of a resumed pass are linked
    to the accepted ones by co-occurrence in [window start, cut]. Returns (items, pass_records, events)."""
    dur = len(audio) / MODEL_SR
    accepted, records, events = [], [], []
    ws, cut, n_global, n_resume = 0.0, 0.0, 0, 0
    while True:
        piece = audio[int(ws * MODEL_SR):]
        res = transcribe(model, processor, dtype, piece, hotwords, args)
        parsed = res["parsed"]
        n_parsed = len(parsed) if isinstance(parsed, list) else 0
        confs = segment_confidences(processor.tokenizer, res["gen_ids"], res["logps"], n_parsed)
        items = to_segments(parsed, base + ws, confs, drop_stats)
        loop_start = loop_segment_start(res["raw_text"], n_parsed)
        loop_start = base + ws + loop_start if loop_start is not None else None
        # drop a trailing complete segment that is itself degenerate (loop inside a closed segment)
        dropped_degenerate = None
        if res["repetition_stop"] and items and DEGENERATE_RE.search(items[-1][0].text):
            dropped_degenerate = items[-1][0].text[:80]
            loop_start = items[-1][0].start
            items = items[:-1]
        # link to the accepted speakers via the overlap [ws, cut]
        if accepted:
            mapping, n_global = link_labels(items, accepted, base + ws, base + cut, args.link_min_overlap_s, n_global)
        else:
            mapping, n_global = link_labels(items, [], 0, 0, 0, n_global)
        for s, _ in items:
            s.speaker = mapping[s.speaker]
        # keep segments from the cut on (or straddling it with most of their span after the cut)
        new = ([(s, c) for s, c in items if s.start >= base + cut - 0.25 or (s.start + s.end) / 2 >= base + cut]
               if accepted else items)
        accepted += new
        last_end = max((s.end for s, _ in new), default=None)
        rec = {"window_s": [round(base + ws, 2), round(base + dur, 2)], "accept_from_s": round(base + cut, 2),
               "prompt_len": res["prompt_len"], "max_new_tokens": res["max_new_tokens"],
               "generated_tokens": res["generated_tokens"], "hit_max_new_tokens": res["hit_max_new_tokens"],
               "repetition_stop": res["repetition_stop"],
               "mean_logprob": (sum(res["logps"]) / len(res["logps"])) if res["logps"] else None,
               "parse_ok": isinstance(parsed, list), "n_segments_kept": len(new),
               "speaker_link": mapping, "dropped_degenerate_segment": dropped_degenerate,
               "raw_text": res["raw_text"]}
        records.append(rec)
        log.info("  pass %d window %.0f-%.0fs: %d tokens, %d new segments%s%s", len(records), base + ws, base + dur,
                 res["generated_tokens"], len(new), "  [REPETITION]" if res["repetition_stop"] else "",
                 "  [HIT max_new_tokens]" if res["hit_max_new_tokens"] else "")
        if not args.resume_on_loop:
            break
        last_good_end = max((s.end for s, _ in accepted), default=base) - base
        trigger = ("repetition" if res["repetition_stop"] else "max_new_tokens" if res["hit_max_new_tokens"]
                   else "early_end" if dur - last_good_end > args.resume_gap_s else None)
        if trigger is None:
            break
        if trigger == "early_end" and not new and n_resume > 0:
            log.info("  resumed pass ended early with no new segments -> stop")
            events.append({"trigger": "early_end_no_progress", "window_s": rec["window_s"], "action": "stop"})
            break
        if n_resume >= args.max_resumes:
            log.warning("  resume cap (%d) reached; audio after %.1fs not transcribed", args.max_resumes, base + last_good_end)
            events.append({"trigger": trigger, "window_s": rec["window_s"], "action": "cap_reached",
                           "untranscribed_from_s": round(base + last_good_end, 2)})
            break
        new_cut = (loop_start - base) if (trigger != "early_end" and loop_start is not None) else last_good_end
        new_cut = cut0 = max(new_cut, cut)
        stuck = new_cut < cut + args.resume_min_progress_s
        new_ws = max(new_cut - args.resume_overlap_s, 0.0)
        if stuck or new_ws <= ws:  # no progress: skip ahead (audio [cut, new_ws] is lost)
            new_ws = max(new_ws, ws + args.resume_stuck_skip_s)
            new_cut = max(new_cut, new_ws)
        if dur - new_ws < args.resume_min_window_s:
            events.append({"trigger": trigger, "window_s": rec["window_s"], "action": "stop_tail_too_short",
                           "untranscribed_from_s": round(base + new_cut, 2)})
            break
        n_resume += 1
        ev = {"resume": n_resume, "trigger": trigger, "window_s": rec["window_s"],
              "tokens": res["generated_tokens"], "repetition_stop": res["repetition_stop"],
              "loop_segment_start_s": round(loop_start, 2) if loop_start is not None else None,
              "last_good_end_s": round(base + last_good_end, 2), "cut_s": round(base + new_cut, 2),
              "next_window_start_s": round(base + new_ws, 2), "stuck_skip": bool(stuck),
              "lost_audio_s": round(new_cut - cut0, 2)}
        events.append(ev)
        log.warning("  resume #%d (%s): cut at %.1fs, next window from %.1fs%s", n_resume, trigger, base + new_cut,
                    base + new_ws, " [stuck -> skip]" if stuck else "")
        ws, cut = new_ws, new_cut
    return accepted, records, events

# ----------------------------------------------------------------------------- chunked fallback
def link_chunks(chunks, overlap_s, min_overlap_s):
    """chunks: list of (win_start, win_end, items) with items' speakers chunk-local.
    Returns merged items with global speaker labels 'g0', 'g1', ..."""
    merged, prev, n_global = [], None, 0
    for ci, (ws, we, items) in enumerate(chunks):
        local = sorted({s.speaker for s, _ in items})
        mapping = {}
        if prev is not None:
            pws, pwe, pitems = prev
            ov_a, ov_b = ws, pwe  # overlap region
            score = {}
            for s, _ in items:
                for p, _ in pitems:
                    a, b = max(s.start, p.start, ov_a), min(s.end, p.end, ov_b)
                    if b > a:
                        score[(s.speaker, p.speaker)] = score.get((s.speaker, p.speaker), 0.0) + (b - a)
            used = set()
            for (l, g), v in sorted(score.items(), key=lambda kv: -kv[1]):
                if v >= min_overlap_s and l not in mapping and g not in used:
                    mapping[l] = g
                    used.add(g)
        for l in local:
            if l not in mapping:
                mapping[l] = f"g{n_global}"
                n_global += 1
        for s, _ in items:
            s.speaker = mapping[s.speaker]
        lo = ws + overlap_s / 2 if ci > 0 else float("-inf")
        hi = we - overlap_s / 2 if ci < len(chunks) - 1 else float("inf")
        merged += [(s, c) for s, c in items if lo <= s.start < hi]
        prev = (ws, we, items)
    return merged


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--run-name", default="vibevoice_asr__e2e")
    ap.add_argument("--system-name", default=DEFAULT_SYSTEM)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--hyps", default=None, help="default: hyps/<system-name>")
    ap.add_argument("--hotwords", default=None, help="context/hotword text passed as the model's 'extra info'")
    ap.add_argument("--chunk-s", type=float, default=0.0, help="0 = whole recording in one pass")
    ap.add_argument("--overlap-s", type=float, default=30.0)
    ap.add_argument("--link-min-overlap-s", type=float, default=1.0)
    ap.add_argument("--audio-source", choices=["16k", "orig"], default="16k")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--attn", default=None, help="default: auto (sdpa for the LM; tokenizers do not support sdpa)")
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="0 = min(65536 - prompt_len, tokens_per_s * audio_s + 1024)")
    ap.add_argument("--tokens-per-s", type=float, default=30.0,
                    help="runaway guard for the default max_new_tokens (observed ~9 tok/s on dense speech)")
    ap.add_argument("--repeat-min-reps", type=int, default=8,
                    help="stop on a token pattern repeated this many times at the tail (0 = off)")
    ap.add_argument("--repeat-max-period", type=int, default=32)
    ap.add_argument("--min-free-gb", type=float, default=22.0,
                    help="refuse to start if less GPU memory is free (0 = no check)")
    ap.add_argument("--encoder-chunk-samples", type=int, default=0,
                    help="tokenizer streaming chunk (24 kHz samples, multiple of 3200); 0 = model default 1440000")
    ap.add_argument("--resume-on-loop", action=argparse.BooleanOptionalAction, default=True,
                    help="on a repetition stop / max_new_tokens / early end, discard the looping segment and resume "
                         "with a new generate call from the cut (default on; --no-resume-on-loop = v1 behaviour)")
    ap.add_argument("--max-resumes", type=int, default=12)
    ap.add_argument("--resume-overlap-s", type=float, default=10.0,
                    help="resumed window starts this long before the cut (overlap used for speaker linking)")
    ap.add_argument("--resume-gap-s", type=float, default=20.0,
                    help="resume if a pass ends normally with last End more than this before the audio end")
    ap.add_argument("--resume-min-progress-s", type=float, default=2.0)
    ap.add_argument("--resume-stuck-skip-s", type=float, default=5.0,
                    help="if a resume makes no progress, skip this far ahead (that audio is lost; logged)")
    ap.add_argument("--resume-min-window-s", type=float, default=5.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0, help="HF generate repetition_penalty (1 = off)")
    ap.add_argument("--no-latent-noise", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--excerpt", type=float, nargs=2, default=None, metavar=("START", "DUR"),
                    help="smoke test: only this excerpt (s); output -> results/<run>_smoke/")
    ap.add_argument("--no-hyps", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    system = args.system_name
    hyps_dir = Path(args.hyps) if args.hyps else PROJECT_ROOT / "hyps" / system

    import torch
    import transformers
    if args.min_free_gb > 0:
        free = torch.cuda.mem_get_info(0)[0] / 2**30
        if free < args.min_free_gb:
            sys.exit(f"only {free:.1f} GiB GPU memory free (< --min-free-gb {args.min_free_gb}); not starting")
    revision = hf_revision(MODEL_ID)
    t0 = time.time()
    model, processor, dtype = load_model(args.dtype, args.attn, revision)
    log.info("model loaded in %.1fs (revision %s, VRAM %.2f GB)", time.time() - t0, revision,
             torch.cuda.memory_allocated() / 1e9)

    chunking = ("none (whole recording in one pass)" if args.chunk_s <= 0 else
                f"windows of {args.chunk_s}s, overlap {args.overlap_s}s, greedy speaker linking by "
                f"co-occurrence in overlap (min {args.link_min_overlap_s}s), cut at overlap midpoint")
    decoding = {"do_sample": False, "num_beams": 1,
                "max_new_tokens": args.max_new_tokens or f"min(65536-prompt_len, {args.tokens_per_s}*audio_s+1024)",
                "repetition_stop": (f"pattern period<={args.repeat_max_period} x{args.repeat_min_reps}"
                                    if args.repeat_min_reps > 0 else None),
                "attn_implementation": args.attn or "auto", "hotwords": args.hotwords,
                "latent_noise": not args.no_latent_noise, "seed": args.seed,
                "encoder_chunk_samples": args.encoder_chunk_samples or 1440000,
                "repetition_penalty": args.repetition_penalty,
                "resume_on_loop": ({"max_resumes": args.max_resumes, "overlap_s": args.resume_overlap_s,
                                    "gap_s": args.resume_gap_s, "min_progress_s": args.resume_min_progress_s,
                                    "stuck_skip_s": args.resume_stuck_skip_s,
                                    "min_window_s": args.resume_min_window_s} if args.resume_on_loop else None)}
    cfg = {"system": system, "model_id": MODEL_ID, "revision": revision, "dtype": args.dtype,
           "chunk_s": args.chunk_s, "chunking": chunking, "audio_source": args.audio_source,
           "model_sample_rate": MODEL_SR, "decoding": decoding,
           "transformers": transformers.__version__, "torch": torch.__version__,
           "inference_code": "transformers VibeVoiceAsrForConditionalGeneration.generate"}
    run_dir = Path(args.out) / args.run_name
    if args.excerpt is None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), "utf-8")

    for key in args.inputs:
        fid, session, dev, wav16, worig = resolve_input(key)
        src = wav16 if args.audio_source == "16k" else worig
        if src is None or not Path(src).exists():
            log.error("%s: audio not found (%s)", fid, src)
            continue
        offset = args.excerpt[0] if args.excerpt else 0.0
        audio, src_sr = load_audio(src, offset, args.excerpt[1] if args.excerpt else None)
        dur = len(audio) / MODEL_SR
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()

        if args.chunk_s <= 0:
            windows = [(0.0, dur)]
        else:
            step = args.chunk_s - args.overlap_s
            assert step > 0, "chunk-s must exceed overlap-s"
            windows, ws = [], 0.0
            while True:
                we = min(ws + args.chunk_s, dur)
                windows.append((ws, we))
                if we >= dur:
                    break
                ws += step
        raws, chunk_items, drop_stats, resume_events = [], [], {}, []
        for wi, (ws, we) in enumerate(windows):
            piece = audio[int(ws * MODEL_SR): int(we * MODEL_SR)]
            items, recs, evs = transcribe_with_resume(model, processor, dtype, piece, offset + ws,
                                                      args.hotwords, args, drop_stats)
            chunk_items.append((offset + ws, offset + we, items))
            for r in recs:
                r["chunk_window_s"] = [offset + ws, offset + we]
            raws += recs
            resume_events += [dict(e, chunk=wi) for e in evs]
            log.info("  window %.0f-%.0fs: %d passes, %d segments", offset + ws, offset + we, len(recs), len(items))
        if len(windows) == 1:
            items = chunk_items[0][2]
            linking = ("none needed (single pass)" if len(raws) == 1 else
                       f"resumed passes linked by co-occurrence in the {args.resume_overlap_s}s back-overlap "
                       f"(min {args.link_min_overlap_s}s)")
        else:
            items = link_chunks(chunk_items, args.overlap_s, args.link_min_overlap_s)
            linking = chunking
        spk_map = relabel(items)
        wall = time.time() - t1
        peak = torch.cuda.max_memory_allocated() / 1e9
        segs = [s for s, _ in items]
        n_tok = sum(r["generated_tokens"] for r in raws)
        hit = any(r["hit_max_new_tokens"] for r in raws)
        rep = [r["repetition_stop"] for r in raws if r["repetition_stop"]]
        n_resumes = sum(1 for e in resume_events if "resume" in e)
        lost = round(sum(e.get("lost_audio_s", 0.0) for e in resume_events), 2)
        untrans = [e["untranscribed_from_s"] for e in resume_events if "untranscribed_from_s" in e]
        log.info("%s: %.1fs audio -> %d tokens, %d passes (%d resumes), %d segments, %d speakers, %.1fs wall "
                 "(RTF %.3f), peak %.2f GB%s", fid, dur, n_tok, len(raws), n_resumes, len(segs), len(spk_map), wall,
                 wall / max(dur, 1e-6), peak, "  [HIT max_new_tokens]" if hit else "")
        raw = {"file_id": fid, "audio": str(src), "audio_source_sr": src_sr, "offset_s": offset,
               "audio_dur_s": dur, "generated_tokens": n_tok, "hit_max_new_tokens": hit,
               "wall_s": wall, "peak_vram_gb": peak, "speaker_map": spk_map, "dropped": drop_stats,
               "n_passes": len(raws), "n_resumes": n_resumes, "resume_events": resume_events,
               "lost_audio_s": lost, "untranscribed_from_s": untrans, "windows": raws}
        if args.excerpt:
            outp = run_dir.parent / (args.run_name + "_smoke") / f"{fid}_{int(offset)}_{int(dur)}s.json"
            outp.parent.mkdir(parents=True, exist_ok=True)
            raw["segments"] = [dict(s.to_dict(), confidence=c) for s, c in items]
            outp.write_text(json.dumps(raw, ensure_ascii=False, indent=1), "utf-8")
            log.info("smoke output -> %s", outp)
            continue
        fdir = run_dir / fid
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / "raw_output.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1), "utf-8")
        nonempty = [s for s in segs if s.end > s.start]
        meta = {"diarizer": system, "asr": system, "separator": "none", "num_speakers_mode": "auto",
                "ref": None, "file_id": fid, "audio": str(src), "audio_source": args.audio_source,
                "model_id": MODEL_ID, "revision": revision, "dtype": args.dtype,
                "chunk_s": args.chunk_s, "chunking": chunking, "speaker_linking": linking,
                "decoding": decoding, "timestamp_source": "model", "speaker_map": spk_map,
                "dropped_segments": drop_stats,
                "n_hyp_speakers": len(spk_map), "n_segments_asr": len(segs),
                "n_segments_merged": len(nonempty), "n_zero_or_negative_dur": len(segs) - len(nonempty),
                "generated_tokens": n_tok, "hit_max_new_tokens": hit, "repetition_stops": rep,
                "n_passes": len(raws), "n_resumes": n_resumes, "resume_events": resume_events,
                "lost_audio_s": lost, "untranscribed_from_s": untrans,
                "audio_dur_s": round(dur, 2), "time_separation_s": 0.0,
                "time_diarization_s": 0.0, "time_asr_s": round(wall, 2), "time_total_s": round(wall, 2),
                "wall_time_s": round(wall, 2), "peak_vram_gb": round(peak, 2),
                "transformers": transformers.__version__, "torch": torch.__version__}
        write_outputs(fdir, fid, nonempty, segs, meta)
        if not args.no_hyps:
            hyps_dir.mkdir(parents=True, exist_ok=True)
            prov = {"model_id": MODEL_ID, "revision": revision, "dtype": args.dtype,
                    "chunk_s": args.chunk_s, "audio_source": args.audio_source, "decoding": decoding,
                    "timestamp_source": "model", "run_name": args.run_name,
                    "confidence": "exp(mean token log-prob over Content tokens)"}
            with open(hyps_dir / f"{session}_{dev}.jsonl", "w", encoding="utf-8") as f:
                for s, c in sorted(items, key=lambda x: (x[0].start, x[0].end, x[0].speaker)):
                    f.write(json.dumps({"session": session, "device": dev, "speaker": s.speaker,
                                        "start": s.start, "end": s.end, "text": s.text,
                                        "confidence": c, "system": system, "provenance": prov},
                                       ensure_ascii=False) + "\n")
        log.info("wrote %s", fdir)


if __name__ == "__main__":
    main()
