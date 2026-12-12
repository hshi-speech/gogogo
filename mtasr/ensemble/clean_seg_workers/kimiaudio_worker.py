"""Kimi-Audio-7B-Instruct (moonshotai, MIT) ASR on 16 kHz crops, 1-best greedy text (R20d).
Run: envs/kimiaudio/venv/bin/python -I <this> --in X --out Y --model_dir D --glm_dir G
Official inference package `kimia_infer` (github.com/MoonshotAI/Kimi-Audio @ 349251e, installed -e in envs/kimiaudio),
official ASR prompt "请将音频内容转换为文字。", text_temperature 0 (greedy), repetition penalty 1.0 (= infer.py),
detokenizer not loaded (text output only). The GLM-4-Voice tokenizer is loaded from a local copy (the package hard-codes
the hub id). Each crop is written to a temporary 16 kHz wav (the package tokenizes from a path). The API decodes one
sequence with its own sampling loop (no beam search / n-best). max_new_tokens = 10 * duration_s + 40 (loop guard).
"""
import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import load_crops, write_out, SR  # noqa: E402

import soundfile as sf
import torch

PROMPT = "请将音频内容转换为文字。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--glm_dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import kimia_infer.api.prompt_manager as PM
    orig = PM.Glm4Tokenizer
    PM.Glm4Tokenizer = lambda _p: orig(a.glm_dir)
    from kimia_infer.api.kimia import KimiAudio
    spec = json.load(open(a.inp, encoding="utf-8"))
    if a.limit:
        spec["items"] = spec["items"][:a.limit]
    crops = load_crops(spec)
    ids = [it["id"] for it in spec["items"]]
    t0 = time.time()
    model = KimiAudio(model_path=a.model_dir, load_detokenizer=False)
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    texts, confs, caps = [""] * len(crops), [None] * len(crops), 0
    tmpd = tempfile.mkdtemp(prefix="kimi_")
    t1 = time.time()
    for i, x in enumerate(crops):
        if len(x) < int(0.1 * SR):
            continue
        p = os.path.join(tmpd, "crop.wav")
        sf.write(p, x, SR)
        dur = len(x) / SR
        mnt = int(10 * dur) + 40
        msgs = [{"role": "user", "message_type": "text", "content": PROMPT},
                {"role": "user", "message_type": "audio", "content": p}]
        _, text = model.generate(msgs, output_type="text", audio_temperature=0.8, audio_top_k=10,
                                 text_temperature=0.0, text_top_k=5, audio_repetition_penalty=1.0,
                                 audio_repetition_window_size=64, text_repetition_penalty=1.0,
                                 text_repetition_window_size=16, max_new_tokens=mnt)
        texts[i] = (text or "").strip()
        if len(model.prompt_manager.text_tokenizer.encode(texts[i], bos=False, eos=False)) >= mnt - 2:
            caps += 1
        if i % 100 == 0:
            print(f"[kimi] {i}/{len(crops)} {time.time() - t1:.0f}s", flush=True)
    wall = time.time() - t1
    meta = {"model": "moonshotai/Kimi-Audio-7B-Instruct", "dtype": "bf16", "prompt": PROMPT, "decoding": "greedy text",
            "load_s": round(load_s, 1), "wall_s": round(wall, 1), "n_len_cap": caps,
            "audio_s": round(sum(len(c) for c in crops) / SR, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "pad": spec.get("pad")}
    write_out(a.out, ids, texts, confs, meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
