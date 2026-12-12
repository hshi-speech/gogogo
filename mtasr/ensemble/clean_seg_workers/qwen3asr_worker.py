"""Qwen3-ASR-1.7B on 16 kHz crops. Run: envs/qwen3asr/venv/bin/python -I <this> --in X --out Y --model_dir D"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import load_crops, write_out, length_batches, SR  # noqa: E402

import json
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--context", default="")
    ap.add_argument("--max_batch", type=int, default=32)
    ap.add_argument("--max_audio_s", type=float, default=480)
    a = ap.parse_args()
    from qwen_asr import Qwen3ASRModel
    spec = json.load(open(a.inp, encoding="utf-8"))
    crops = load_crops(spec)
    ids = [it["id"] for it in spec["items"]]
    t0 = time.time()
    model = Qwen3ASRModel.from_pretrained(a.model_dir, dtype=torch.bfloat16, device_map="cuda:0",
                                          max_inference_batch_size=a.max_batch, max_new_tokens=256)
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    texts, confs = [""] * len(crops), [None] * len(crops)
    t1 = time.time()
    for b in length_batches(crops, a.max_batch, a.max_audio_s):
        b = [i for i in b if len(crops[i]) >= int(0.1 * SR)]
        if not b:
            continue
        res = model.transcribe(audio=[(crops[i], SR) for i in b], context=a.context, language="Chinese")
        for i, r in zip(b, res):
            texts[i] = getattr(r, "text", "") or ""
    wall = time.time() - t1
    meta = {"model": "Qwen/Qwen3-ASR-1.7B", "dtype": "bf16", "language": "Chinese", "context": a.context, "max_batch": a.max_batch, "max_audio_s": a.max_audio_s,
            "load_s": round(load_s, 1), "wall_s": round(wall, 1),
            "audio_s": round(sum(len(c) for c in crops) / SR, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "pad": spec.get("pad")}
    write_out(a.out, ids, texts, confs, meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
