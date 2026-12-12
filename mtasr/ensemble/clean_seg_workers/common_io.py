"""Shared I/O for the standalone clean-segment ASR workers (run inside their own venvs, no mtasr import).

Input JSON: {"pad": float, "items": [{"id": str, "wav": path, "start": s, "end": s}, ...]}
Output JSON: {"items": [{"id", "text", "confidence"}], "meta": {...}}
"""
import json
import time

import numpy as np
import soundfile as sf

SR = 16000


def load_crops(spec):
    pad = float(spec.get("pad", 0.0))
    cache = {}
    out = []
    for it in spec["items"]:
        w = it["wav"]
        if w not in cache:
            x, sr = sf.read(w, dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(axis=1)
            assert sr == SR, (w, sr)
            cache[w] = x
        x = cache[w]
        a = max(0, int(round((it["start"] - pad) * SR)))
        b = min(len(x), int(round((it["end"] + pad) * SR)))
        out.append(x[a:b].copy())
    return out


def write_out(path, ids, texts, confs, meta):
    items = [{"id": i, "text": t, "confidence": c} for i, t, c in zip(ids, texts, confs)]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"items": items, "meta": meta}, f, ensure_ascii=False)


def length_batches(arrays, max_batch, max_audio_s):
    """Indices sorted by length (desc), grouped so that batch size <= max_batch and
    padded audio (len(batch) * longest) <= max_audio_s."""
    order = list(np.argsort([-len(a) for a in arrays]))
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * len(arrays[cur[0]]) / SR > max_audio_s):
            batches.append(cur)
            cur = []
        cur.append(int(i))
    if cur:
        batches.append(cur)
    return batches
