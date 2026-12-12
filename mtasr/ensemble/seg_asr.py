"""Phase 2 B1: segment-level cascade ASR on the MOSS anchor's segments.

For every anchor segment (speaker, start, end) the mixture audio is cropped with PAD s padding on
each side (clipped to the file) and transcribed by a cascade ASR. Speaker/start/end are copied
from the anchor. No reference is read here.

    .venv/bin/python -m mtasr.ensemble.seg_asr --asr paraformer sensevoice whisper_large_v3

Outputs: hyps/moss-seg__<asr>/<rec>.jsonl; cache results/phase2/seg_asr/cache/<asr>/<rec>.json;
wall times results/phase2/seg_asr/walltime.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ..asr.base import load_audio, SR
from ..data import WAV16_ROOT
from ..textnorm import tokenize
from .common import char_similarity, write_json
from .schema import HYPS_ROOT, RESULTS_ROOT, Hyp, read_jsonl, recordings, split_recording, write_jsonl

ANCHOR = "moss_transcribe_diarize"
PAD = 0.15
OUT_ROOT = RESULTS_ROOT / "phase2" / "seg_asr"
CACHE = OUT_ROOT / "cache"
MIN_LEN = int(0.1 * SR)


def anchor_hyps(key):
    return read_jsonl(HYPS_ROOT / ANCHOR / f"{key}.jsonl")


def crops(key, hyps, pad=PAD):
    sess, dev = split_recording(key)
    wav = load_audio(str(WAV16_ROOT / sess / f"{dev}.wav"))
    n = len(wav)
    out = []
    for h in hyps:
        a = max(0, int(round((h.start - pad) * SR)))
        b = min(n, int(round((h.end + pad) * SR)))
        out.append(wav[a:b] if b > a else np.zeros(0, np.float32))
    return out


def _funasr_raw(model, arrays, batch_size, **kw):
    order = np.argsort([-len(a) for a in arrays])
    res = [None] * len(arrays)
    for b in range(0, len(order), batch_size):
        ids = order[b:b + batch_size]
        r = model.generate(input=[arrays[i] for i in ids], batch_size=len(ids), disable_pbar=True, **kw)
        for i, x in zip(ids, r):
            res[i] = x
    return res


def _conf_from_funasr(r):
    """Paraformer/SenseVoice: funasr 1.3.1 returns no token posteriors for these models by default;
    use a score if any is present, else None."""
    if not isinstance(r, dict):
        return None
    for k in ("confidence", "score", "scores"):
        if k in r and r[k] is not None:
            v = r[k]
            try:
                v = float(np.mean(v)) if not np.isscalar(v) else float(v)
            except Exception:
                return None
            if v < 0:
                v = math.exp(v)
            return float(min(1.0, max(0.0, v)))
    return None


class Runner:
    def __init__(self, name):
        self.name = name
        from ..registry import build
        kw = {"batch_size": 16} if name in ("paraformer", "sensevoice") else {}
        self.asr = build("asr", name, **kw)
        self.result_keys = set()

    def run(self, arrays):
        """-> list of (text, confidence)"""
        n = self.name
        idx = [i for i, a in enumerate(arrays) if len(a) >= MIN_LEN]
        out = [("", None)] * len(arrays)
        sub = [arrays[i] for i in idx]
        if n == "paraformer":
            from ..asr.paraformer import join_cjk
            raw = _funasr_raw(self.asr.model, sub, self.asr.batch_size)
            for i, r in zip(idx, raw):
                if isinstance(r, dict):
                    self.result_keys |= set(r)
                out[i] = (join_cjk(r.get("text", "") if isinstance(r, dict) else str(r)), _conf_from_funasr(r))
        elif n == "sensevoice":
            from ..textnorm import strip_tags
            raw = _funasr_raw(self.asr.model, sub, self.asr.batch_size,
                              language=self.asr.language, use_itn=self.asr.use_itn)
            for i, r in zip(idx, raw):
                if isinstance(r, dict):
                    self.result_keys |= set(r)
                out[i] = (strip_tags(r.get("text", "") if isinstance(r, dict) else str(r)).strip(),
                          _conf_from_funasr(r))
        elif n == "whisper_large_v3":
            from ..asr.whisper import clean_whisper_text
            for i, a in zip(idx, sub):
                segs, _ = self.asr.model.transcribe(a.astype(np.float32), **self.asr.kw)
                segs = list(segs)
                texts = [clean_whisper_text(s.text) if self.asr.filter else s.text for s in segs]
                text = "".join(texts).strip()
                # confidence: exp(avg_logprob), averaged over decoded segments weighted by #tokens
                ws = [max(1, len(s.tokens)) for s in segs]
                conf = (math.exp(sum(w * s.avg_logprob for w, s in zip(ws, segs)) / sum(ws))
                        if segs else None)
                out[i] = (text, None if conf is None else float(min(1.0, max(0.0, conf))))
            self.result_keys |= {"text", "avg_logprob"}
        else:
            raise KeyError(n)
        return out


def run_system(name, keys):
    t_load = time.time()
    runner = None
    times = {}
    for key in keys:
        hyps = anchor_hyps(key)
        cache = CACHE / name / f"{key}.json"
        sig = [[h.start, h.end, h.speaker] for h in hyps]
        if cache.exists():
            c = json.loads(cache.read_text("utf-8"))
            if c.get("sig") == sig:
                print(f"[seg_asr] {name} {key}: cached")
                continue
        if runner is None:
            runner = Runner(name)
            times["_load_s"] = round(time.time() - t_load, 1)
        arr = crops(key, hyps)
        t0 = time.time()
        res = runner.run(arr)
        dt = time.time() - t0
        audio_s = sum(len(a) for a in arr) / SR
        write_json(cache, {"sig": sig, "items": [{"text": t, "confidence": c} for t, c in res],
                           "wall_s": round(dt, 1), "audio_s": round(audio_s, 1),
                           "result_keys": sorted(runner.result_keys), "pad": PAD})
        times[key] = round(dt, 1)
        print(f"[seg_asr] {name} {key}: {len(hyps)} segs, {dt:.1f}s wall, {audio_s:.0f}s audio", flush=True)
    del runner
    try:
        import torch, gc
        gc.collect(); torch.cuda.empty_cache()
    except Exception:
        pass
    return times


def write_hyps(name, keys):
    sysname = f"moss-seg__{name}"
    for key in keys:
        hyps = anchor_hyps(key)
        c = json.loads((CACHE / name / f"{key}.json").read_text("utf-8"))
        out = []
        for h, it in zip(hyps, c["items"]):
            sim = char_similarity(tokenize(it["text"]), tokenize(h.text or ""))
            out.append(Hyp(h.session, h.device, h.speaker, h.start, h.end, it["text"], it["confidence"],
                           sysname, {"anchor": ANCHOR, "asr": name, "pad_s": PAD, "crop": "mixture",
                                     "sim_to_anchor": round(sim, 4),
                                     "confidence_source": ("exp(avg_logprob)" if name.startswith("whisper")
                                                           else "funasr score" if it["confidence"] is not None
                                                           else "none (funasr returns no score)")}))
        write_jsonl(out, HYPS_ROOT / sysname / f"{key}.jsonl")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", nargs="+", default=["paraformer", "sensevoice", "whisper_large_v3"])
    ap.add_argument("--keys", nargs="*", default=None)
    a = ap.parse_args(argv)
    keys = a.keys or recordings()
    wt_path = OUT_ROOT / "walltime.json"
    wt = json.loads(wt_path.read_text()) if wt_path.exists() else {}
    for name in a.asr:
        t = run_system(name, keys)
        if t:
            wt.setdefault(name, {}).update(t)
            write_json(wt_path, wt)
        write_hyps(name, keys)
        print(f"[seg_asr] wrote hyps/moss-seg__{name}", flush=True)


if __name__ == "__main__":
    main()
