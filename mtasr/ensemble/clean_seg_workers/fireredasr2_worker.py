"""FireRedASR2-AED on 16 kHz crops. Run: envs/fireredasr2/venv/bin/python -I <this> --in X --out Y --model_dir D"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import load_crops, write_out, length_batches, SR  # noqa: E402

import json
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--max_batch", type=int, default=16)
    ap.add_argument("--max_audio_s", type=float, default=240)
    a = ap.parse_args()
    from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config
    spec = json.load(open(a.inp, encoding="utf-8"))
    crops = load_crops(spec)
    ids = [it["id"] for it in spec["items"]]
    t0 = time.time()
    cfg = FireRedAsr2Config(use_gpu=True, use_half=a.half, beam_size=a.beam, nbest=1, decode_max_len=0,
                            softmax_smoothing=1.25, aed_length_penalty=0.6, eos_penalty=1.0,
                            return_timestamp=False)
    model = FireRedAsr2.from_pretrained("aed", a.model_dir, cfg)
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    texts, confs = [""] * len(crops), [None] * len(crops)
    t1 = time.time()
    for b in length_batches(crops, a.max_batch, a.max_audio_s):
        b = [i for i in b if len(crops[i]) >= int(0.1 * SR)]
        if not b:
            continue
        data = [(SR, np.clip(crops[i] * 32768.0, -32768, 32767).astype(np.int16)) for i in b]
        res = model.transcribe([ids[i] for i in b], data)
        byid = {r["uttid"]: r for r in res}
        for i in b:
            r = byid.get(ids[i], {})
            texts[i] = r.get("text", "") or ""
            c = r.get("confidence")
            confs[i] = None if c is None else float(c)
    wall = time.time() - t1
    meta = {"model": "FireRedTeam/FireRedASR2-AED", "beam": a.beam, "half": a.half, "max_batch": a.max_batch, "max_audio_s": a.max_audio_s, "load_s": round(load_s, 1),
            "wall_s": round(wall, 1), "audio_s": round(sum(len(c) for c in crops) / SR, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "pad": spec.get("pad")}
    write_out(a.out, ids, texts, confs, meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
