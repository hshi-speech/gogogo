"""MOSS-Transcribe-Diarize (OpenMOSS-Team/MOSS-Transcribe-Diarize) end-to-end runner.

Runs in the separate venv envs/moss/venv (transformers 5.x, required by the model's
remote code); only stdlib parts of mtasr (pipeline.write_outputs, segments.Segment)
are imported, so it does not need the main .venv.

    envs/moss/venv/bin/python -m mtasr.e2e.moss_transcribe 20260909-1_D1 ... \
        [--max-new-tokens 65536] [--run-name moss_transcribe_diarize__e2e]
        [--system-name NAME] [--confidence]
        [--num-beams N] [--do-sample --temperature T --top-p P --top-k K] [--seed S]
        [--chunk-s SEC --chunk-overlap-s SEC] [--hotwords "w1, w2"]

Default (no new flag) = the Phase-1 baseline: whole recording in one pass, greedy, official
`generate_transcription`, hyps written to hyps/moss_transcribe_diarize with confidence null.
The output text of the default path is unchanged w.r.t. Phase 1.

Phase-2 additions (only active when the corresponding flag is given):
- decoding diversity: --num-beams, --do-sample/--temperature/--top-p/--top-k, --seed (torch seed
  reset before every recording / chunk, so each output is reproducible independently of order).
  Non-default decoding uses `generate_ids` (own generate call, same inputs/autocast as the
  official helper; beam search feeds pre-computed inputs_embeds because HF's beam expansion would
  repeat the audio feature chunks along the wrong axis).
- --confidence: per-token log-probs of the generated sequence are obtained by ONE teacher-forced
  forward pass over prompt+generated tokens (no KV cache; lm_head applied in blocks over the
  generated positions only, log_softmax in fp32). These are the untempered model probabilities,
  identical in definition for greedy, sampling and beam outputs. Tokens are mapped to characters
  through their byte-level BPE bytes; segment confidence = exp(mean log-prob) over the tokens
  that overlap the segment's TEXT span (the timestamp / [Sxx] tokens are outside that span;
  a token that straddles the boundary, e.g. "。[", counts). provenance["char_conf"] = per
  character probability (product of the probabilities of the tokens covering that character;
  multi-char tokens give their probability to every character).
- --chunk-s/--chunk-overlap-s: sequential chunks; speakers of chunk k+1 are linked to the global
  speaker set by Hungarian assignment on same-speaker time overlap inside the overlap window
  (reference-free); unlinked chunk speakers become new global speakers; inside each overlap
  window the segment version from the chunk where it is farther from the chunk edge is kept
  (= segment centre before / after the window midpoint).
- --hotwords: appends the official hint "热词提示：w1, w2" to the prompt.
Raw outputs (token ids, per-token log-probs, raw text; per chunk for chunked runs) are cached in
results/<run>/<id>/raw_output.json and reused (no GPU) when the decoding config matches.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from mtasr.pipeline import write_outputs  # noqa: E402
from mtasr.segments import Segment  # noqa: E402

MODEL_ID = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
SYSTEM = "moss_transcribe_diarize"
log = logging.getLogger("moss")


def resolve_input(key: str):
    """'20260909-1_D1' -> (file_id, session, device, wav16, ref json)."""
    p = Path(key)
    if p.suffix == ".wav":
        return p.stem, p.parent.name, p.stem, p, None
    session, dev = key.rsplit("_", 1)
    wav = PROJECT_ROOT / "data" / "ear1_16k" / session / f"{dev}.wav"
    ref = PROJECT_ROOT / "data" / "refs" / f"{key}.json"
    return key, session, dev, wav, (ref if ref.exists() else None)


def hf_revision(model_id: str) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id).sha
    except Exception as exc:  # offline etc.
        log.warning("could not resolve HF revision: %s", exc)
        return None


def load_model(dtype_name: str, attn: str, revision: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, dtype="auto", attn_implementation=attn,
        revision=revision).to(dtype=dtype).to("cuda:0").eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, revision=revision)
    return model, processor, dtype


def _progress_cb():
    last = [time.time()]

    def cb(n):
        if time.time() - last[0] > 30:
            last[0] = time.time()
            log.info("  ... %d tokens generated", n)
    return cb


def transcribe(model, processor, dtype, wav_or_array, prompt, max_new_tokens):
    import torch
    from moss_transcribe_diarize.inference_utils import build_transcription_messages, generate_transcription
    # official helper expects a path (it tests the audio item for truthiness)
    msgs = build_transcription_messages(str(wav_or_array), prompt=prompt)
    return generate_transcription(model, processor, msgs, max_new_tokens=max_new_tokens,
                                  do_sample=False, device=torch.device("cuda:0"), dtype=dtype,
                                  token_callback=_progress_cb())


def parse(text: str, offset: float = 0.0):
    """Official streaming parser -> list of Segment (times shifted by offset)."""
    from moss_transcribe_diarize import parse_transcript
    return [Segment(round(s.start + offset, 3), round(s.end + offset, 3), s.speaker, s.text)
            for s in parse_transcript(text)]


# ============================================================ Phase-2: own generate + confidence
def _autocast(dtype):
    import torch
    return torch.amp.autocast("cuda", dtype=dtype)


def prepare(model, processor, dtype, wav_path, prompt):
    import torch
    from moss_transcribe_diarize.inference_utils import build_transcription_messages, prepare_inputs
    msgs = build_transcription_messages(str(wav_path), prompt=prompt)
    dev = torch.device("cuda:0")
    with _autocast(dtype):
        inputs = prepare_inputs(processor, msgs, device=dev).to(dev)
    return inputs


def generate_ids(model, processor, dtype, wav_path, prompt, max_new_tokens, *, do_sample=False,
                 temperature=None, top_p=None, top_k=None, num_beams=1, seed=None, inputs=None):
    """Same inputs/autocast as the official generate_transcription, but returns the generated token
    ids and supports beam search / sampling with a seed. Returns dict(text, prompt_len,
    generated_tokens, gen_ids, generation_config, inputs)."""
    import copy
    import torch
    from moss_transcribe_diarize.inference_utils import ProgressStreamer
    if inputs is None:
        inputs = prepare(model, processor, dtype, wav_path, prompt)
    prompt_len = int(inputs["attention_mask"][0].sum().item())
    gc = copy.deepcopy(model.generation_config)
    gc.max_new_tokens = max_new_tokens
    gc.do_sample = bool(do_sample)
    gc.num_beams = int(num_beams)
    if do_sample:
        if temperature is not None:
            gc.temperature = temperature
        if top_p is not None:
            gc.top_p = top_p
        if top_k is not None:
            gc.top_k = top_k
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    kw = {"attention_mask": inputs["attention_mask"], "generation_config": gc}
    if num_beams > 1:
        # pre-compute embeddings with the audio injected (beam expansion would otherwise
        # repeat_interleave the audio feature chunks / chunk mapping along dim 0)
        with torch.inference_mode(), _autocast(dtype):
            emb = model.get_input_embeddings()(inputs["input_ids"])
            emb = model.model.inject_audio_features(
                input_ids=inputs["input_ids"], inputs_embeds=emb,
                input_features=inputs["input_features"],
                audio_feature_lengths=inputs["audio_feature_lengths"],
                audio_chunk_mapping=inputs["audio_chunk_mapping"])
        kw.update(input_ids=inputs["input_ids"], inputs_embeds=emb)
    else:
        kw.update(input_ids=inputs["input_ids"], input_features=inputs["input_features"],
                  audio_feature_lengths=inputs["audio_feature_lengths"],
                  audio_chunk_mapping=inputs["audio_chunk_mapping"])
        kw["streamer"] = ProgressStreamer(_progress_cb())
    with torch.inference_mode(), _autocast(dtype):
        out = model.generate(**kw)
    seq = out[0]
    if seq.shape[0] > prompt_len and torch.equal(seq[:prompt_len].cpu(), inputs["input_ids"][0, :prompt_len].cpu()):
        gen = seq[prompt_len:]
    else:  # generate returned only new tokens (inputs_embeds path)
        gen = seq
    gen_ids = [int(x) for x in gen.tolist()]
    text = processor.tokenizer.decode(gen, skip_special_tokens=True).strip()
    return {"text": text, "prompt_len": prompt_len, "generated_tokens": len(gen_ids),
            "gen_ids": gen_ids, "generation_config": gc.to_diff_dict(), "inputs": inputs}


def token_logprobs(model, inputs, gen_ids, dtype, block=1024):
    """Teacher-forced log-prob of every generated token (one forward pass, no cache)."""
    import torch
    dev = inputs["input_ids"].device
    prompt_len = int(inputs["input_ids"].shape[1])
    if not gen_ids:
        return []
    ids = torch.cat([inputs["input_ids"], torch.tensor([gen_ids], device=dev)], dim=1)
    with torch.inference_mode(), _autocast(dtype):
        h = model.model(input_ids=ids, attention_mask=None, use_cache=False,
                        input_features=inputs["input_features"],
                        audio_feature_lengths=inputs["audio_feature_lengths"],
                        audio_chunk_mapping=inputs["audio_chunk_mapping"]).last_hidden_state
        out = []
        tgt = ids[0, prompt_len:]
        for b in range(0, len(gen_ids), block):
            hs = h[0, prompt_len - 1 + b: prompt_len - 1 + min(b + block, len(gen_ids))]
            lp = torch.log_softmax(model.lm_head(hs).float(), dim=-1)
            out.append(lp.gather(1, tgt[b:b + block].unsqueeze(1)).squeeze(1).cpu())
        del h
    return [float(x) for x in torch.cat(out).tolist()]


_B2U = None


def _byte_decoder():
    global _B2U
    if _B2U is None:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
            list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        _B2U = {chr(c): b for b, c in zip(bs, cs)}
    return _B2U


def token_char_spans(tokenizer, gen_ids):
    """Char span (in the decoded text with skip_special_tokens, before strip) of every token.
    Returns (decoded_text, spans) or (None, None) when the byte reconstruction does not reproduce
    tokenizer.decode exactly."""
    bd = _byte_decoder()
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    toks = tokenizer.convert_ids_to_tokens(gen_ids)
    buf, bspans = bytearray(), []
    for tid, tok in zip(gen_ids, toks):
        b0 = len(buf)
        if tid in special or (tid in added and getattr(added[tid], "special", False)):
            pass
        elif tid in added:
            buf.extend(added[tid].content.encode("utf-8"))
        else:
            try:
                buf.extend(bytes(bd[c] for c in tok))
            except KeyError:
                buf.extend(tok.encode("utf-8"))
        bspans.append((b0, len(buf)))
    try:
        text = bytes(buf).decode("utf-8")
    except UnicodeDecodeError:
        return None, None
    if text != tokenizer.decode(gen_ids, skip_special_tokens=True):
        return None, None
    b2c = []
    for i, ch in enumerate(text):
        b2c.extend([i] * len(ch.encode("utf-8")))
    spans = []
    for b0, b1 in bspans:
        spans.append((b2c[b0], b2c[b1 - 1] + 1) if b1 > b0 else (None, None))
    return text, spans


def segments_with_conf(raw_text, gen_ids, logprobs, tokenizer, offset=0.0):
    """Parse raw_text and attach per-segment confidence + per-char probabilities.
    Returns (list of (Segment, conf | None, char_conf | None), info)."""
    segs = parse(raw_text, offset)
    if not logprobs:
        return [(s, None, None) for s in segs], {"conf_mapping": "none"}
    full, spans = token_char_spans(tokenizer, gen_ids)
    if full is None or full.strip() != raw_text:
        return [(s, None, None) for s in segs], {"conf_mapping": "failed (byte reconstruction mismatch)"}
    lead = len(full) - len(full.lstrip())
    # token index sorted by start char
    tok = [(a - lead, b - lead, lp) for (a, b), lp in zip(spans, logprobs) if a is not None]
    starts = [t[0] for t in tok]
    import bisect
    out, cur, n_notfound = [], 0, 0
    for s in segs:
        if not s.text:
            out.append((s, None, None))
            continue
        i = raw_text.find(s.text, cur)
        if i < 0:
            n_notfound += 1
            out.append((s, None, None))
            continue
        j = i + len(s.text)
        cur = j
        lo = max(0, bisect.bisect_right(starts, i) - 1)
        hi = bisect.bisect_left(starts, j)
        sel = [t for t in tok[lo:hi + 1] if t[0] < j and t[1] > i]
        if not sel:
            out.append((s, None, None))
            continue
        conf = math.exp(sum(t[2] for t in sel) / len(sel))
        cc = [0.0] * (j - i)
        for a, b, lp in sel:
            for c in range(max(a, i), min(b, j)):
                cc[c - i] += lp
        out.append((s, conf, [round(math.exp(x), 4) for x in cc]))
    return out, {"conf_mapping": "byte-level token spans", "n_seg_text_not_found": n_notfound}


# ============================================================ chunk linking (reference-free)
def _union(iv):
    iv = sorted(iv)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _inter(u1, u2):
    i = j = 0
    tot = 0.0
    while i < len(u1) and j < len(u2):
        a, b = max(u1[i][0], u2[j][0]), min(u1[i][1], u2[j][1])
        if b > a:
            tot += b - a
        if u1[i][1] < u2[j][1]:
            i += 1
        else:
            j += 1
    return tot


def chunk_spans(dur, chunk_s, overlap_s):
    spans, s = [], 0.0
    while True:
        e = min(s + chunk_s, dur)
        spans.append((round(s, 3), round(e, 3)))
        if e >= dur:
            break
        s = e - overlap_s
    return spans


def link_chunks(chunks):
    """chunks: list of dict(start, end, items=[(Segment abs times, conf, char_conf)], local labels).
    Returns (merged items with global labels, info)."""
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    n_global = 0
    gmaps, info = [], {"links": []}
    labelled = []  # per chunk: items with global speaker
    for k, ch in enumerate(chunks):
        local = []
        for s, _, _ in ch["items"]:
            if s.speaker not in local:
                local.append(s.speaker)
        mp = {}
        if k == 0:
            for sp in local:
                n_global += 1
                mp[sp] = f"S{n_global:02d}"
            info["links"].append({"chunk": 0, "linked": 0, "created": len(local), "map": dict(mp)})
        else:
            a, b = ch["start"], chunks[k - 1]["end"]
            prev = labelled[k - 1]
            P, Q = {}, {}
            for s, _, _ in prev:
                lo, hi = max(s.start, a), min(s.end, b)
                if hi > lo:
                    P.setdefault(s.speaker, []).append((lo, hi))
            for s, _, _ in ch["items"]:
                lo, hi = max(s.start, a), min(s.end, b)
                if hi > lo:
                    Q.setdefault(s.speaker, []).append((lo, hi))
            ps, qs = sorted(P), sorted(Q)
            ov = np.zeros((len(qs), len(ps)))
            for i, q in enumerate(qs):
                for j, p in enumerate(ps):
                    ov[i, j] = _inter(_union(Q[q]), _union(P[p]))
            if len(qs) and len(ps):
                r, c = linear_sum_assignment(-ov)
                for i, j in zip(r, c):
                    if ov[i, j] > 0:
                        mp[qs[i]] = ps[j]
            n_linked = len(mp)
            for sp in local:
                if sp not in mp:
                    n_global += 1
                    mp[sp] = f"S{n_global:02d}"
            info["links"].append({"chunk": k, "window": [a, b], "linked": n_linked,
                                  "created": len(local) - n_linked, "map": dict(mp),
                                  "overlap_s": {q: {p: round(float(ov[i, j]), 2) for j, p in enumerate(ps)}
                                                for i, q in enumerate(qs)}})
        gmaps.append(mp)
        labelled.append([(Segment(s.start, s.end, mp[s.speaker], s.text), c, cc) for s, c, cc in ch["items"]])
    merged = []
    for k, ch in enumerate(chunks):
        lo = -1e9 if k == 0 else (ch["start"] + chunks[k - 1]["end"]) / 2
        hi = 1e9 if k == len(chunks) - 1 else (chunks[k + 1]["start"] + ch["end"]) / 2
        for it in labelled[k]:
            c = (it[0].start + it[0].end) / 2
            if lo <= c < hi:
                merged.append(it)
    info["n_global_speakers"] = n_global
    info["n_chunk_speakers_linked"] = sum(x["linked"] for x in info["links"])
    info["n_chunk_speakers_created"] = sum(x["created"] for x in info["links"])
    info["n_segments_before_dedup"] = sum(len(c["items"]) for c in chunks)
    info["n_segments_after_dedup"] = len(merged)
    return merged, info


# ============================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--run-name", default="moss_transcribe_diarize__e2e")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--hyps", default=None, help="default: hyps/<system-name>")
    ap.add_argument("--system-name", default=SYSTEM)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max-new-tokens", type=int, default=65536)
    ap.add_argument("--prompt", default=None, help="default: official transcribe+diarize prompt")
    ap.add_argument("--hotwords", default=None, help='appends "热词提示：<hotwords>" to the prompt')
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--chunk-s", type=float, default=0.0, help="0 = whole file in one pass")
    ap.add_argument("--chunk-overlap-s", type=float, default=0.0)
    ap.add_argument("--confidence", action="store_true",
                    help="teacher-forced per-token log-probs -> segment confidence + char_conf")
    ap.add_argument("--excerpt", type=float, nargs=2, default=None, metavar=("START", "DUR"),
                    help="smoke test: only this excerpt (s); writes raw output only")
    ap.add_argument("--no-hyps", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import soundfile as sf
    import torch
    from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT
    prompt = args.prompt or DEFAULT_PROMPT
    if args.hotwords:
        prompt = prompt + "热词提示：" + args.hotwords
    system = args.system_name
    hyps_dir = Path(args.hyps) if args.hyps else PROJECT_ROOT / "hyps" / system
    phase2 = (system != SYSTEM or args.num_beams != 1 or args.do_sample or args.seed is not None
              or args.chunk_s > 0 or args.confidence or args.hotwords)
    use_official = not (args.num_beams != 1 or args.do_sample or args.confidence or args.seed is not None)
    revision = hf_revision(MODEL_ID)
    t0 = time.time()
    model, processor, dtype = load_model(args.dtype, args.attn, revision)
    log.info("model loaded in %.1fs (revision %s, VRAM %.2f GB)", time.time() - t0, revision,
             torch.cuda.memory_allocated() / 1e9)
    import transformers
    run_dir = Path(args.out) / args.run_name
    decoding = {"do_sample": args.do_sample, "num_beams": args.num_beams, "max_new_tokens": args.max_new_tokens,
                "attn_implementation": args.attn, "prompt": prompt}
    if phase2:
        decoding.update(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed,
                        hotwords=args.hotwords, chunk_s=args.chunk_s, chunk_overlap_s=args.chunk_overlap_s,
                        confidence=args.confidence,
                        generate_path="official generate_transcription" if use_official else
                        "mtasr generate_ids" + (" (inputs_embeds)" if args.num_beams > 1 else ""))
    chunking = "none (whole recording in one pass)" if args.chunk_s <= 0 else \
        f"{args.chunk_s:g}s chunks, {args.chunk_overlap_s:g}s overlap; speakers linked by Hungarian on " \
        "same-speaker overlap time inside the overlap window; dedup by segment centre vs window midpoint"
    conf_method = ("teacher-forced single forward pass over prompt+generated tokens (no cache), "
                   "untempered log_softmax; segment conf = exp(mean token log-prob) over text-span tokens"
                   ) if args.confidence else None
    cfg = {"system": system, "model_id": MODEL_ID, "revision": revision, "dtype": args.dtype,
           "chunk_s": args.chunk_s if phase2 else 0, "chunking": chunking, "decoding": decoding,
           "transformers": transformers.__version__, "torch": torch.__version__,
           "inference_code": "github.com/OpenMOSS/MOSS-Transcribe-Diarize "
                             "(moss_transcribe_diarize.inference_utils.generate_transcription)"}
    if phase2:
        cfg.update(confidence_method=conf_method, hyps_dir=str(hyps_dir), cmdline=sys.argv)
    if args.excerpt is None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), "utf-8")
    run_meta_all = {}
    rm_path = run_dir / "run_meta.json"
    if phase2 and rm_path.exists():
        try:
            run_meta_all = json.loads(rm_path.read_text("utf-8")).get("files", {})
        except Exception:
            run_meta_all = {}

    def decode_one(src, seed):
        """One generate (+ confidence) call on one audio file -> raw dict (no segments)."""
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        if use_official:
            res = transcribe(model, processor, dtype, src, prompt, args.max_new_tokens)
            res.update(gen_ids=None, generation_config=None)
        else:
            res = generate_ids(model, processor, dtype, src, prompt, args.max_new_tokens,
                               do_sample=args.do_sample, temperature=args.temperature, top_p=args.top_p,
                               top_k=args.top_k, num_beams=args.num_beams, seed=seed)
        wall_gen = time.time() - t1
        peak_gen = torch.cuda.max_memory_allocated() / 1e9
        lps, wall_conf = None, 0.0
        if args.confidence:
            t2 = time.time()
            try:
                lps = token_logprobs(model, res["inputs"], res["gen_ids"], dtype)
            except torch.cuda.OutOfMemoryError as ex:
                log.warning("confidence pass OOM: %s", ex)
                lps = None
            wall_conf = time.time() - t2
        res.pop("inputs", None)
        torch.cuda.empty_cache()
        peak = torch.cuda.max_memory_allocated() / 1e9
        return {"prompt_len": res["prompt_len"], "generated_tokens": res["generated_tokens"],
                "hit_max_new_tokens": res["generated_tokens"] >= args.max_new_tokens,
                "wall_gen_s": wall_gen, "wall_conf_s": wall_conf, "wall_s": wall_gen + wall_conf,
                "peak_vram_gen_gb": peak_gen, "peak_vram_gb": peak,
                "generation_config": res.get("generation_config"),
                "raw_text": res["text"], "gen_ids": res.get("gen_ids"), "token_logprobs": lps}

    for key in args.inputs:
        fid, session, dev, wav, ref = resolve_input(key)
        audio, sr = sf.read(str(wav), dtype="float32")
        assert sr == 16000 and audio.ndim == 1, (sr, audio.shape)
        offset = 0.0
        if args.excerpt:
            offset = args.excerpt[0]
            audio = audio[int(offset * sr): int((offset + args.excerpt[1]) * sr)]
        dur = len(audio) / sr
        fdir = run_dir / fid
        cache_p = fdir / "raw_output.json"
        cached = None
        if phase2 and args.excerpt is None and cache_p.exists():
            try:
                c = json.loads(cache_p.read_text("utf-8"))
                if c.get("decoding") == decoding:
                    cached = c
                    log.info("%s: reusing cached raw output %s", fid, cache_p)
            except Exception:
                cached = None
        tmpdir = None
        if args.excerpt or args.chunk_s > 0:
            import tempfile
            tmpdir = Path(tempfile.mkdtemp(prefix="moss_"))
        link_info = None
        if cached is not None:
            raw = cached
        elif args.chunk_s > 0:
            chunks_raw = []
            for ci, (cs, ce) in enumerate(chunk_spans(dur, args.chunk_s, args.chunk_overlap_s)):
                src = tmpdir / f"{fid}_chunk{ci:02d}.wav"
                sf.write(str(src), audio[int(cs * sr): int(ce * sr)], sr)
                r = decode_one(src, args.seed)
                r.update(chunk=ci, chunk_start_s=cs, chunk_end_s=ce)
                log.info("  chunk %d [%.1f-%.1f]: %d tokens, %.1fs, peak %.2f GB", ci, cs, ce,
                         r["generated_tokens"], r["wall_s"], r["peak_vram_gb"])
                chunks_raw.append(r)
            raw = {"file_id": fid, "audio": str(wav), "offset_s": offset, "audio_dur_s": dur,
                   "decoding": decoding, "chunks": chunks_raw,
                   "prompt_len": sum(c["prompt_len"] for c in chunks_raw),
                   "generated_tokens": sum(c["generated_tokens"] for c in chunks_raw),
                   "hit_max_new_tokens": any(c["hit_max_new_tokens"] for c in chunks_raw),
                   "wall_s": sum(c["wall_s"] for c in chunks_raw),
                   "wall_gen_s": sum(c["wall_gen_s"] for c in chunks_raw),
                   "wall_conf_s": sum(c["wall_conf_s"] for c in chunks_raw),
                   "peak_vram_gb": max(c["peak_vram_gb"] for c in chunks_raw),
                   "peak_vram_gen_gb": max(c["peak_vram_gen_gb"] for c in chunks_raw)}
        else:
            src = wav
            if args.excerpt:
                src = tmpdir / f"{fid}_excerpt.wav"
                sf.write(str(src), audio, sr)
            r = decode_one(src, args.seed)
            if not phase2:  # Phase-1 raw format
                raw = {"file_id": fid, "audio": str(wav), "offset_s": offset, "audio_dur_s": dur,
                       "prompt_len": r["prompt_len"], "generated_tokens": r["generated_tokens"],
                       "hit_max_new_tokens": r["hit_max_new_tokens"], "wall_s": r["wall_s"],
                       "peak_vram_gb": r["peak_vram_gb"], "raw_text": r["raw_text"]}
            else:
                raw = {"file_id": fid, "audio": str(wav), "offset_s": offset, "audio_dur_s": dur,
                       "decoding": decoding, **r}
        # ---- segments (+ confidence)
        tok = processor.tokenizer
        if args.chunk_s > 0:
            chunks = []
            conf_infos = []
            for c in raw["chunks"]:
                items, ci = segments_with_conf(c["raw_text"], c.get("gen_ids"), c.get("token_logprobs"),
                                               tok, offset + c["chunk_start_s"])
                conf_infos.append(ci)
                chunks.append({"start": offset + c["chunk_start_s"], "end": offset + c["chunk_end_s"],
                               "items": items})
            items, link_info = link_chunks(chunks)
            conf_info = {"per_chunk": conf_infos}
        else:
            items, conf_info = segments_with_conf(raw["raw_text"], raw.get("gen_ids"),
                                                  raw.get("token_logprobs"), tok, offset)
        segs = [it[0] for it in items]
        wall, peak = raw["wall_s"], raw["peak_vram_gb"]
        log.info("%s: %.1fs audio -> %d tokens, %d segments, %d speakers, %.1fs wall (RTF %.3f), "
                 "peak %.2f GB%s", fid, dur, raw["generated_tokens"], len(segs),
                 len({s.speaker for s in segs}), wall, wall / dur, peak,
                 "  [HIT max_new_tokens]" if raw["hit_max_new_tokens"] else "")
        if args.excerpt:
            outp = run_dir.parent / (args.run_name + "_smoke") / f"{fid}_{int(offset)}_{int(dur)}s.json"
            outp.parent.mkdir(parents=True, exist_ok=True)
            raw["segments"] = [dict(s.to_dict(), confidence=c, char_conf=cc) for s, c, cc in items]
            if link_info:
                raw["chunk_linking"] = link_info
            outp.write_text(json.dumps(raw, ensure_ascii=False, indent=1), "utf-8")
            log.info("smoke output -> %s", outp)
            continue
        fdir.mkdir(parents=True, exist_ok=True)
        if cached is None:
            cache_p.write_text(json.dumps(raw, ensure_ascii=False, indent=1), "utf-8")
        nonempty = [s for s in segs if s.end > s.start]
        meta = {"diarizer": system, "asr": system, "separator": "none", "num_speakers_mode": "auto",
                "ref": str(ref) if ref else None, "file_id": fid, "audio": str(wav),
                "model_id": MODEL_ID, "revision": revision, "dtype": args.dtype,
                "chunk_s": args.chunk_s if phase2 else 0, "chunking": chunking,
                "speaker_linking": "none needed (single pass)" if args.chunk_s <= 0 else "hungarian_overlap_window",
                "decoding": decoding, "timestamp_source": "model",
                "n_hyp_speakers": len({s.speaker for s in segs}), "n_segments_asr": len(segs),
                "n_segments_merged": len(nonempty), "n_zero_or_negative_dur": len(segs) - len(nonempty),
                "generated_tokens": raw["generated_tokens"], "hit_max_new_tokens": raw["hit_max_new_tokens"],
                "audio_dur_s": round(dur, 2), "time_separation_s": 0.0,
                "time_diarization_s": 0.0, "time_asr_s": round(wall, 2), "time_total_s": round(wall, 2),
                "wall_time_s": round(wall, 2), "peak_vram_gb": round(peak, 2),
                "transformers": transformers.__version__, "torch": torch.__version__}
        if phase2:
            confs = [c for _, c, _ in items if c is not None]
            meta.update(system=system, prompt_len=raw["prompt_len"], wall_gen_s=round(raw.get("wall_gen_s", wall), 2),
                        wall_conf_s=round(raw.get("wall_conf_s", 0.0), 2),
                        peak_vram_gen_gb=round(raw.get("peak_vram_gen_gb", peak), 2),
                        generation_config=raw.get("generation_config") or
                        [c.get("generation_config") for c in raw.get("chunks", [])],
                        confidence_method=conf_method, confidence_mapping=conf_info,
                        n_segments_with_conf=len(confs),
                        mean_seg_conf=round(sum(confs) / len(confs), 4) if confs else None,
                        reused_cache=cached is not None)
            if link_info:
                meta["chunk_linking"] = link_info
        # RTTM = every model segment with positive duration (overlaps preserved, nothing merged)
        write_outputs(fdir, fid, nonempty, segs, meta)
        if phase2:
            run_meta_all[fid] = {k: meta[k] for k in (
                "generated_tokens", "prompt_len", "hit_max_new_tokens", "wall_time_s", "wall_gen_s",
                "wall_conf_s", "peak_vram_gb", "peak_vram_gen_gb", "n_hyp_speakers", "n_segments_asr",
                "n_segments_with_conf", "mean_seg_conf", "reused_cache")}
            if link_info:
                run_meta_all[fid]["chunk_linking"] = {k: v for k, v in link_info.items() if k != "links"}
            rm_path.write_text(json.dumps({**cfg, "files": run_meta_all}, ensure_ascii=False, indent=1), "utf-8")
        if not args.no_hyps:
            hyps_dir.mkdir(parents=True, exist_ok=True)
            prov = {"model_id": MODEL_ID, "revision": revision, "dtype": args.dtype,
                    "chunk_s": args.chunk_s if phase2 else 0,
                    "decoding": decoding, "timestamp_source": "model"}
            if phase2:
                prov.update(run_name=args.run_name, confidence_method=conf_method,
                            wall_time_s=round(wall, 2), peak_vram_gb=round(peak, 2),
                            generated_tokens=raw["generated_tokens"])
            order = sorted(range(len(items)), key=lambda i: (items[i][0].start, items[i][0].end, items[i][0].speaker))
            with open(hyps_dir / f"{session}_{dev}.jsonl", "w", encoding="utf-8") as f:
                for i in order:
                    s, c, cc = items[i]
                    p = prov if not phase2 else dict(prov, char_conf=cc)
                    f.write(json.dumps({"session": session, "device": dev, "speaker": s.speaker,
                                        "start": s.start, "end": s.end, "text": s.text,
                                        "confidence": None if c is None else round(min(1.0, max(0.0, c)), 6),
                                        "system": system, "provenance": p},
                                       ensure_ascii=False) + "\n")
        log.info("wrote %s", fdir)


if __name__ == "__main__":
    main()
