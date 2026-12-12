"""AudenAI/TagSpeech-Alimeeting end-to-end speaker-attributed ASR runner (stage A: chunked decoding).

Runs in the separate venv envs/tagspeech/venv (Auden repo installed from envs/tagspeech/src at a pinned
commit); only stdlib parts of mtasr are imported. TagSpeech = two Zipformer encoders (semantic + voice,
~156M each) + trained projectors + numeric time anchors, feeding a frozen Qwen2.5-7B-Instruct. It emits

    <text>
    0.00-1.21>文本
    0.96-2.13>文本
    </text>
    <speaker>
    <spk id="1" g="f" t="0.00-1.21"/>
    <spk id="2" g="m" t="0.96-2.13"/>
    </speaker>

i.e. chunk-relative timestamps (model-predicted, 10 ms resolution) and chunk-local speaker ids.

    envs/tagspeech/venv/bin/python -m mtasr.e2e.tagspeech_asr 20260915-6_R1 ... \
        --run-name tagspeech_asr__e2e [--system-name tagspeech_asr] [--chunk-s 30] [--excerpt-s START DUR]

Design
* The model card recommends <= 30 s inputs (training groups <= 80 s); long-form chunking is not provided
  upstream. We cut the recording into consecutive non-overlapping windows of ~--chunk-s seconds; each
  boundary is snapped to the lowest-energy 100 ms frame within +-(--snap-s) of the nominal cut so that
  words are rarely split. Each window is decoded independently (greedy, num_beams=1).
* Speaker ids are chunk-local ("c007_2"). Cross-chunk linking is stage B (mtasr.e2e.tagspeech_link, main
  venv: ERes2NetV2 embeddings of each chunk-local speaker + constrained agglomerative clustering), which
  writes hyps/<system>/<rec>.jsonl. This stage writes results/<run>/<rec>/raw_output.json (or
  results/<run>_smoke/<rec>_<start>_<dur>s.json in excerpt mode).
* Memory: the LLM (fp16 checkpoint) is loaded and cast to bf16 on the GPU (~15.2 GB). The two Zipformer
  encoders, projectors and digit-anchor embeddings stay on the CPU in fp32 (keeps the GPU peak < 17 GB);
  their fp16-cast outputs (as in upstream) are moved to the GPU.
* k2 is only needed by Zipformer for the SwooshL/SwooshR activations; no k2 wheel exists for torch 2.9.1, so
  a pure-torch shim with the exact same formulas (icefall scaling.py reference definitions) is installed as
  sys.modules["k2"] before importing auden (inference only, no backward).
* Greedy decoding loops on hesitations (我我我我..., 对对对...) and, without a remedy, a loop eats the rest
  of the chunk including the <speaker> section. A logits processor forbids continuing a token pattern of
  period <= --loop-ban-max-period that is already repeated --loop-ban-reps times (default 4), so real
  repetitions are capped at 4 copies; a stop criterion (period <= 32 x12) remains as a backstop.
* Chunks are decoded --batch at a time (left-padded batched greedy generation).
* confidence = exp(mean token log-prob) over the whole chunk's generated tokens (chunk-level; every
  segment of the chunk gets the same value).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import re
import sys
import time
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

MODEL_ID = "AudenAI/TagSpeech-Alimeeting"
REVISION = "aec75b40a0d74a6258fc103524b28dc785bd096c"
AUDEN_COMMIT = "2f78687c446a946ff09e2ffd4335125b82baec32"
TAGSPEECH_SRC = PROJECT_ROOT / "envs" / "tagspeech" / "src" / "examples" / "tagspeech"
DEFAULT_SYSTEM = "tagspeech_asr"
SR = 16000
log = logging.getLogger("tagspeech")


# ----------------------------------------------------------------------------- k2 shim / code loading
def install_k2_shim():
    import torch

    def swoosh_l_forward(x):
        return torch.logaddexp(torch.zeros((), dtype=x.dtype, device=x.device), x - 4.0) - 0.08 * x - 0.035

    def swoosh_r_forward(x):
        return torch.logaddexp(torch.zeros((), dtype=x.dtype, device=x.device), x - 1.0) - 0.08 * x - 0.313261687

    def _no_grad(*a, **k):
        raise RuntimeError("k2 shim: backward/derivative ops are not available (inference only)")

    m = types.ModuleType("k2")
    m.swoosh_l_forward = m.swoosh_l = swoosh_l_forward
    m.swoosh_r_forward = m.swoosh_r = swoosh_r_forward
    m.swoosh_l_forward_and_deriv = m.swoosh_r_forward_and_deriv = _no_grad
    m.__mtasr_shim__ = True
    sys.modules.setdefault("k2", m)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_model(model_dir: Path, dtype_name: str):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    install_k2_shim()
    cfg_mod = _load_module("model_config", TAGSPEECH_SRC / "model_config.py")  # model.py imports it by name
    ts = _load_module("tagspeech_model", TAGSPEECH_SRC / "model.py")
    from auden.auto.auto_model import AutoModel

    cfgd = json.loads((model_dir / "config.json").read_text())
    config = cfg_mod.TagSpeechConfig(**cfgd)
    config.use_flash_attn = False
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=False)
    digits = ts.TagSpeechModel.load_digit_embeddings(str(model_dir / "digit_embeddings.pt"))
    model = ts.TagSpeechModel(config, tokenizer, digit_embeddings=digits)  # LLM skeleton (fp16, no init)

    proj = torch.load(str(model_dir / "projectors.pt"), map_location="cpu")
    for name in ("semantic_projector", "voice_projector"):
        sd = {k[len(name) + 1:]: v for k, v in proj.items() if k.startswith(name + ".")}
        getattr(model, name).load_state_dict(sd, strict=True)
    for sub, attr in (("audio_encoder", "audio_encoder"), ("voice_encoder", "voice_encoder")):
        enc = AutoModel.from_pretrained(str(model_dir / sub))
        getattr(model, attr).load_state_dict(enc.state_dict(), strict=True)
        del enc
    llm_keys = set(model.llm.state_dict().keys())
    loaded = set()
    for shard in sorted((model_dir / "llm").glob("model-*.safetensors")):
        sd = load_file(str(shard), device="cpu")
        res = model.llm.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys, res.unexpected_keys[:5]
        loaded |= set(sd)
        del sd
    missing = sorted(llm_keys - loaded)
    if missing:
        raise RuntimeError(f"LLM weights missing for {len(missing)} keys, e.g. {missing[:5]}")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
    model.eval()
    model.llm.to(device="cuda", dtype=dtype)
    model.audio_encoder.float()
    model.voice_encoder.float()
    model.semantic_projector.float()
    model.voice_projector.float()
    return model, tokenizer


# ----------------------------------------------------------------------------- audio / chunking
def resolve_input(key: str):
    session, dev = key.rsplit("_", 1)
    return key, session, dev, PROJECT_ROOT / "data" / "ear1_16k" / session / f"{dev}.wav"


def load_audio(path: Path, start: float = 0.0, dur: float | None = None):
    import numpy as np
    import soundfile as sf
    import soxr
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    if start or dur:
        audio = audio[int(start * sr): (int((start + dur) * sr) if dur else None)]
    if sr != SR:
        audio = soxr.resample(audio, sr, SR, quality="HQ").astype(np.float32)
    return audio


def make_windows(audio, chunk_s: float, snap_s: float, min_last_s: float = 5.0):
    """Consecutive windows [(s,e)] in seconds; each cut snapped to the lowest-energy 100 ms frame."""
    import numpy as np
    dur = len(audio) / SR
    hop = int(0.1 * SR)
    nfr = len(audio) // hop
    rms = np.sqrt(np.mean(audio[: nfr * hop].reshape(nfr, hop) ** 2, axis=1) + 1e-12) if nfr else np.zeros(0)
    wins, ws = [], 0.0
    while dur - ws > chunk_s + min_last_s:
        lo, hi = int((ws + chunk_s - snap_s) * 10), int((ws + chunk_s + snap_s) * 10)
        hi = min(hi, nfr - 1)
        cut = (lo + int(np.argmin(rms[lo:hi + 1]))) / 10.0 + 0.05 if hi > lo else ws + chunk_s
        wins.append((ws, cut))
        ws = cut
    wins.append((ws, dur))
    return wins


# ----------------------------------------------------------------------------- output parsing
TEXT_RE = re.compile(r"^[^\d\w]*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*[>:]\s*(.*?)\"?$")
SPK_RE = re.compile(r"<spk\b([^>]*?)/?>")
ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def parse_output(raw: str):
    """Tolerant parser -> (segments [(start, end, local_spk, gender, text)], stats)."""
    tpart = raw
    if "<text>" in raw:
        tpart = raw.split("<text>", 1)[1]
    tpart = tpart.split("</text>", 1)[0].split("<speaker>", 1)[0]
    lines = []
    for ln in tpart.splitlines():
        m = TEXT_RE.match(ln)
        if m and m.group(3).strip():
            lines.append([float(m.group(1)), float(m.group(2)), m.group(3).strip(), m.group(1), m.group(2)])
    spk_ranges = []  # (start, end, id, gender, s_str, e_str)
    spart = raw.split("<speaker>", 1)[1] if "<speaker>" in raw else ""
    for m in SPK_RE.finditer(spart):
        at = dict(ATTR_RE.findall(m.group(1)))
        sid, g = at.get("id", "?"), at.get("g", "u")
        for tr in at.get("t", "").split(","):
            p = tr.strip().split("-")
            if len(p) == 2:
                try:
                    spk_ranges.append((float(p[0]), float(p[1]), sid, g, p[0].strip(), p[1].strip()))
                except ValueError:
                    pass
    stats = {"n_text_lines": len(lines), "n_spk_ranges": len(spk_ranges), "matched_exact": 0,
             "matched_near": 0, "matched_overlap": 0, "unmatched": 0}
    used = [False] * len(spk_ranges)
    segs = []
    for st, en, txt, ss, es in lines:
        j = next((k for k, r in enumerate(spk_ranges) if not used[k] and r[4] == ss and r[5] == es), None)
        how = "matched_exact"
        if j is None:
            j = next((k for k, r in enumerate(spk_ranges)
                      if not used[k] and abs(r[0] - st) <= 0.05 and abs(r[1] - en) <= 0.05), None)
            how = "matched_near"
        if j is None:  # fall back to best time overlap (may reuse a range)
            best, j = 0.0, None
            for k, r in enumerate(spk_ranges):
                ov = min(r[1], en) - max(r[0], st)
                if ov > best:
                    best, j = ov, k
            how = "matched_overlap"
        if j is None:
            stats["unmatched"] += 1
            segs.append((st, en, "u", "u", txt))
            continue
        if how != "matched_overlap":
            used[j] = True
        stats[how] += 1
        segs.append((st, en, spk_ranges[j][2], spk_ranges[j][3], txt))
    stats["n_speakers"] = len({s[2] for s in segs})
    return segs, stats


# ----------------------------------------------------------------------------- decoding
def make_repeat_stop(min_reps: int, max_period: int):
    """Backstop: stop a row whose tail is a pattern (period <= max_period) repeated min_reps times."""
    import torch
    from transformers import StoppingCriteria

    class RepeatStop(StoppingCriteria):
        def __init__(self):
            self.fired = {}

        def __call__(self, input_ids, scores, **kw):
            done = []
            for b, row in enumerate(input_ids.tolist()):
                hit = False
                for p in range(1, max_period + 1):
                    n = p * min_reps
                    if len(row) >= n and row[-n:] == row[-p:] * min_reps:
                        self.fired.setdefault(b, {"period": p, "at_token": len(row)})
                        hit = True
                        break
                done.append(hit)
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    return RepeatStop()


def make_end_stop(tokenizer):
    """Stop a row once '</speaker>' has been generated (the model sometimes does not emit EOS and starts a
    second, degenerate <text> block)."""
    import torch
    from transformers import StoppingCriteria

    class EndStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            tails = tokenizer.batch_decode(input_ids[:, -6:].tolist(), skip_special_tokens=True)
            return torch.tensor(["</speaker>" in t for t in tails], dtype=torch.bool, device=input_ids.device)

    return EndStop()


def make_loop_ban(reps: int, max_period: int):
    """Logits processor: if a row's generated tail is a pattern of period p (<= max_period tokens) repeated
    `reps` times, forbid the token that would continue it (caps e.g. 我我我我... at `reps` copies; greedy
    decoding then has to leave the loop, usually by ending the line)."""
    from transformers import LogitsProcessor

    class LoopBan(LogitsProcessor):
        def __init__(self):
            self.n_bans = {}

        def __call__(self, input_ids, scores):
            for b, row in enumerate(input_ids.tolist()):
                for p in range(1, max_period + 1):
                    n = p * reps
                    if len(row) >= n and row[-n:] == row[-p:] * reps:
                        scores[b, row[-p]] = -float("inf")
                        self.n_bans[b] = self.n_bans.get(b, 0) + 1
            return scores

    return LoopBan()


def make_recorder():
    """Last logits processor: records, per step and row, max log_softmax of the processed scores (= log-prob of
    the greedy choice). Avoids output_scores (B x steps x 152k floats on the GPU)."""
    import torch
    from transformers import LogitsProcessor

    class Rec(LogitsProcessor):
        def __init__(self):
            self.steps = []

        def __call__(self, input_ids, scores):
            self.steps.append(torch.log_softmax(scores.float(), -1).max(-1).values.cpu())
            return scores

    return Rec()


def decode_chunks(model, tokenizer, pieces, args):
    """Decode a batch of audio pieces (left-padded batched greedy generation). Returns one dict per piece."""
    import torch
    from transformers import LogitsProcessorList, StoppingCriteriaList
    B = len(pieces)
    with torch.inference_mode():
        x, x_lens = model.audio_encoder.extract_feature([torch.from_numpy(p) for p in pieces])
        sem, voi, sl, vl = model.forward_audio_features(x, x_lens)  # CPU fp32 encoders -> fp16 outputs
        dev = model.llm.device
        feats = (sem.to(dev), voi.to(dev), sl.to(dev), vl.to(dev))
        tokenizer.padding_side = "left"
        at = model.config.audio_token
        messages = [[{"role": "user", "content": f"<text>{at}</text>\n<speaker>{at}</speaker>"}]] * B
        _, embeds, attn, _ = model.preprocess_text_and_audio(
            messages, audio_features=feats, audio_feature_lens=None, max_length=None,
            is_training=False, tag_audio_boundary=model.config.tag_audio_boundary)
        stop = make_repeat_stop(args.repeat_min_reps, args.repeat_max_period) if args.repeat_min_reps else None
        ban = make_loop_ban(args.loop_ban_reps, args.loop_ban_max_period) if args.loop_ban_reps else None
        rec = make_recorder()
        out = model.llm.generate(
            inputs_embeds=embeds, attention_mask=attn, bos_token_id=model.llm.config.bos_token_id,
            eos_token_id=model.llm.config.eos_token_id, pad_token_id=model.pad_token_id, use_cache=True,
            max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
            repetition_penalty=args.repetition_penalty, return_dict_in_generate=True,
            stopping_criteria=StoppingCriteriaList([make_end_stop(tokenizer)] + ([stop] if stop else [])),
            logits_processor=LogitsProcessorList(([ban] if ban else []) + [rec]))
        seqs = out.sequences.tolist()
        lps_all = torch.stack(rec.steps, 1) if rec.steps else None  # [B, steps]
        prompt_lens = attn.sum(1).long().tolist()
    eos, pad = model.llm.config.eos_token_id, model.pad_token_id
    res = []
    for b in range(B):
        ids = seqs[b]
        n = len(ids)
        while n > 0 and ids[n - 1] == pad and pad != eos:  # trailing padding of finished rows
            n -= 1
        if eos in ids[:n]:
            n = ids.index(eos) + 1
        lps = lps_all[b, :n].tolist() if lps_all is not None else []
        hit = n >= args.max_new_tokens and (n == 0 or ids[n - 1] != eos)
        res.append({"raw": tokenizer.decode(ids[:n], skip_special_tokens=True), "generated_tokens": n,
                    "prompt_tokens": int(prompt_lens[b]), "batch_size": B,
                    "mean_logprob": (sum(lps) / len(lps)) if lps else None, "hit_max_new_tokens": hit,
                    "repetition_stop": stop.fired.get(b) if stop else None,
                    "loop_bans": ban.n_bans.get(b, 0) if ban else 0})
    return res


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--run-name", default="tagspeech_asr__e2e")
    ap.add_argument("--system-name", default=DEFAULT_SYSTEM)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--model-dir", default=None, help="default: HF cache snapshot of the pinned revision")
    ap.add_argument("--chunk-s", type=float, default=30.0)
    ap.add_argument("--snap-s", type=float, default=3.0)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--repeat-min-reps", type=int, default=12, help="backstop stop criterion (0 = off)")
    ap.add_argument("--loop-ban-reps", type=int, default=4,
                    help="forbid continuing a token pattern already repeated this many times (0 = off)")
    ap.add_argument("--loop-ban-max-period", type=int, default=8)
    ap.add_argument("--repeat-max-period", type=int, default=32)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--min-free-gb", type=float, default=17.6, help="refuse to start below this (0 = off)")
    ap.add_argument("--batch", type=int, default=4, help="chunks decoded together (left-padded batch)")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for the Zipformer encoders")
    ap.add_argument("--excerpt-s", type=float, nargs=2, default=None, metavar=("START", "DUR"),
                    help="only this excerpt; output -> results/<run>_smoke/")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch
    import transformers
    torch.set_num_threads(args.threads)
    if args.min_free_gb > 0:
        free = torch.cuda.mem_get_info(0)[0] / 2**30
        if free < args.min_free_gb:
            sys.exit(f"only {free:.1f} GiB GPU memory free (< --min-free-gb {args.min_free_gb}); not starting")
    if args.model_dir:
        model_dir = Path(args.model_dir)
    else:
        from huggingface_hub import snapshot_download
        model_dir = Path(snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True))
    t0 = time.time()
    model, tokenizer = load_model(model_dir, args.dtype)
    log.info("model loaded in %.1fs, VRAM %.2f GB", time.time() - t0, torch.cuda.memory_allocated() / 1e9)
    cfg = {"system": args.system_name, "model_id": MODEL_ID, "revision": REVISION, "auden_commit": AUDEN_COMMIT,
           "dtype_llm": args.dtype, "encoders": "cpu fp32 (outputs cast to fp16 as upstream)",
           "chunk_s": args.chunk_s, "snap_s": args.snap_s,
           "decoding": {"do_sample": False, "num_beams": 1, "batch": args.batch, "max_new_tokens": args.max_new_tokens,
                        "repetition_penalty": args.repetition_penalty,
                        "loop_ban": f"period<={args.loop_ban_max_period} x{args.loop_ban_reps}"
                        if args.loop_ban_reps else None,
                        "repetition_stop": f"period<={args.repeat_max_period} x{args.repeat_min_reps}"
                        if args.repeat_min_reps else None},
           "prompt": "<text><|AUDIO|></text>\\n<speaker><|AUDIO|></speaker> (Qwen2 chat template)",
           "k2": "pure-torch swoosh shim", "transformers": transformers.__version__, "torch": torch.__version__}
    run_dir = Path(args.out) / args.run_name
    if args.excerpt_s is None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), "utf-8")

    for key in args.inputs:
        fid, session, dev, wav = resolve_input(key)
        offset = args.excerpt_s[0] if args.excerpt_s else 0.0
        audio = load_audio(wav, offset, args.excerpt_s[1] if args.excerpt_s else None)
        dur = len(audio) / SR
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        windows = make_windows(audio, args.chunk_s, args.snap_s)
        chunks, segments = [], []
        for b0 in range(0, len(windows), args.batch):
            tc = time.time()
            batch = list(enumerate(windows))[b0:b0 + args.batch]
            outs = decode_chunks(model, tokenizer, [audio[int(ws * SR): int(we * SR)] for _, (ws, we) in batch], args)
            for (ci, (ws, we)), r in zip(batch, outs):
                segs, st = parse_output(r["raw"])
                conf = round(math.exp(r["mean_logprob"]), 4) if r["mean_logprob"] is not None else None
                for s, e, spk, g, txt in segs:
                    s2, e2 = min(max(s, 0.0), we - ws), min(max(e, 0.0), we - ws)
                    segments.append({"start": round(offset + ws + s2, 3), "end": round(offset + ws + max(e2, s2), 3),
                                     "speaker": f"c{ci:03d}_{spk}", "gender": g, "text": txt, "chunk": ci,
                                     "confidence": conf})
                chunks.append(dict(r, chunk=ci, window_s=[round(offset + ws, 2), round(offset + we, 2)],
                                   parse=st, batch_wall_s=round(time.time() - tc, 2)))
                log.info("  chunk %d %.1f-%.1fs: %d tok, %d segs, %d spk, %d bans%s", ci, offset + ws, offset + we,
                         r["generated_tokens"], len(segs), st["n_speakers"], r["loop_bans"],
                         " [HIT max_new_tokens]" if r["hit_max_new_tokens"] else
                         (" [REPEAT STOP]" if r["repetition_stop"] else ""))
            log.info("  batch of %d in %.1fs, peak %.2f GB", len(batch), time.time() - tc,
                     torch.cuda.max_memory_allocated() / 1e9)
        wall = time.time() - t1
        peak = torch.cuda.max_memory_allocated() / 1e9
        n_tok = sum(c["generated_tokens"] for c in chunks)
        log.info("%s: %.1fs audio, %d chunks -> %d tokens, %d segments, %.1fs wall (RTF %.3f), peak %.2f GB",
                 fid, dur, len(chunks), n_tok, len(segments), wall, wall / max(dur, 1e-6), peak)
        raw = {"file_id": fid, "session": session, "device": dev, "audio": str(wav), "offset_s": offset,
               "audio_dur_s": dur, "generated_tokens": n_tok,
               "prompt_tokens": sum(c["prompt_tokens"] for c in chunks), "n_chunks": len(chunks),
               "n_hit_max_new_tokens": sum(c["hit_max_new_tokens"] for c in chunks),
               "n_repetition_stops": sum(1 for c in chunks if c["repetition_stop"]),
               "wall_s": wall, "peak_vram_gb": peak, "config": cfg, "speaker_ids": "chunk-local",
               "windows": chunks, "segments": segments}
        if args.excerpt_s:
            outp = run_dir.parent / (args.run_name + "_smoke") / f"{fid}_{int(offset)}_{int(dur)}s.json"
        else:
            outp = run_dir / fid / "raw_output.json"
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(raw, ensure_ascii=False, indent=1), "utf-8")
        log.info("wrote %s", outp)


if __name__ == "__main__":
    main()
