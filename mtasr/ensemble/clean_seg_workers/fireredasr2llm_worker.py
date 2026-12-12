"""FireRedASR2-LLM (encoder-adapter-Qwen2-7B-Instruct + LoRA) on 16 kHz crops.
Run: envs/fireredasr2/venv/bin/python -I <this> --in X --out Y --model_dir D

Decoding = the model's documented default (README Python API / examples_infer/asr/inference_asr_llm.sh):
beam 3, repetition_penalty 3.0, llm_length_penalty 1.0, temperature 1.0, decode_max_len 0 (the package then caps
max_new_tokens at the number of adapter frames = the length guard), batch 1.  Weights are cast to bf16
(`use_half`, the package's own option) because fp32 7B (~30 GB) exceeds the GPU cap.  Special tokens are removed by
the tokenizer (skip_special_tokens); any residual <...> tag is stripped.  For every segment the worker records the
number of generated tokens and the cap, so hits of the length guard can be reported.
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import load_crops, write_out, SR  # noqa: E402

import json
import numpy as np
import torch

GPU_CAP_GB = 26.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--max_batch", type=int, default=1)
    ap.add_argument("--max_audio_s", type=float, default=60)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    assert a.max_batch == 1, "batch 1 as in the official LLM example (speech padding is attended otherwise)"
    torch.cuda.set_per_process_memory_fraction(GPU_CAP_GB * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config
    spec = json.load(open(a.inp, encoding="utf-8"))
    if a.limit:
        spec["items"] = spec["items"][:a.limit]
    crops = load_crops(spec)
    ids = [it["id"] for it in spec["items"]]
    t0 = time.time()
    cfg = FireRedAsr2Config(use_gpu=True, use_half=True, beam_size=a.beam, decode_max_len=0, decode_min_len=0,
                            repetition_penalty=3.0, llm_length_penalty=1.0, temperature=1.0)
    model = FireRedAsr2.from_pretrained("llm", a.model_dir, cfg)
    load_s = time.time() - t0
    llm = model.model.llm
    gen0 = llm.generate
    last = {}

    def gen(*args, **kw):
        out = gen0(*args, **kw)
        last["cap"] = int(kw.get("max_new_tokens", 0))
        tok = model.tokenizer
        row = out[0].tolist()
        last["n"] = sum(1 for t in row if t not in (tok.pad_token_id,))
        return out

    llm.generate = gen
    torch.cuda.reset_peak_memory_stats()
    texts, confs = [""] * len(crops), [None] * len(crops)
    n_cap = 0
    t1 = time.time()
    for i in range(len(crops)):
        if len(crops[i]) < int(0.1 * SR):
            continue
        last.clear()
        data = [(SR, np.clip(crops[i] * 32768.0, -32768, 32767).astype(np.int16))]
        res = model.transcribe([ids[i]], data)
        t = (res[0].get("text", "") if res else "") or ""
        texts[i] = re.sub(r"<[^<>]*>", "", t).strip()
        hit = bool(last) and last["n"] >= last["cap"]
        n_cap += hit
        confs[i] = {"n_tok": last.get("n"), "cap": last.get("cap"), "hit_cap": hit}
    wall = time.time() - t1
    meta = {"model": "FireRedTeam/FireRedASR2-LLM", "beam": a.beam, "dtype": "bf16", "repetition_penalty": 3.0,
            "llm_length_penalty": 1.0, "batch": 1, "load_s": round(load_s, 1), "wall_s": round(wall, 1),
            "audio_s": round(sum(len(c) for c in crops) / SR, 1), "n_hit_cap": n_cap,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "pad": spec.get("pad")}
    write_out(a.out, ids, texts, confs, meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
