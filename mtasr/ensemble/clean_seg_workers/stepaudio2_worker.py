"""Step-Audio-2-mini (stepfun-ai, Apache-2.0) as an ASR on 16 kHz crops, via its chat interface with the official ASR
instruction from the Step-Audio2 repo (examples.py `asr_test`: system "请记录下你所听到的语音内容。"), greedy decoding.
Mel front-end / token count / chat template copied from github.com/stepfun-ai/Step-Audio2 (utils.py, stepaudio2.py).
Run: envs/stepaudio2/venv/bin/python -I <this> --in X --out Y --model_dir D
"""
import argparse
import json
import os
import sys
import re
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import load_crops, write_out, SR  # noqa: E402

import librosa
import torch
import torch.nn.functional as F

ASR_PROMPT = "请记录下你所听到的语音内容。"
TAG = re.compile(r"^\s*<([^<>]{1,8})>")   # leading language / dialect tag, e.g. <中文>, <四川>
_FILT = None


def log_mel(audio, n_mels=128, padding=479):
    global _FILT
    if _FILT is None:
        _FILT = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=n_mels))
    audio = F.pad(audio, (0, padding))
    stft = torch.stft(audio, 400, 160, window=torch.hann_window(400), return_complex=True)
    mag = stft[..., :-1].abs() ** 2
    spec = torch.clamp(_FILT @ mag, min=1e-10).log10()
    spec = torch.maximum(spec, spec.max() - 8.0)
    return (spec + 4.0) / 4.0


def token_num(n):
    n = n - 2
    e = (n + 1) // 2 // 2
    return (e + 2 - 3) // 2 + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--max_batch", type=int, default=1)      # batch 1 (generation is sequential); kept for CLI parity
    ap.add_argument("--max_audio_s", type=float, default=25)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    spec = json.load(open(a.inp, encoding="utf-8"))
    if a.limit:
        spec["items"] = spec["items"][:a.limit]
    crops = load_crops(spec)
    ids = [it["id"] for it in spec["items"]]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True, padding_side="right")
    llm = AutoModelForCausalLM.from_pretrained(a.model_dir, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
    eot = tok.convert_tokens_to_ids("<|EOT|>")
    gc = GenerationConfig(max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=eot, do_sample=False)
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    texts, confs = [""] * len(crops), [None] * len(crops)
    t1 = time.time()
    n_trunc = 0
    for i, x in enumerate(crops):
        if len(x) < int(0.1 * SR):
            continue
        audio = torch.from_numpy(x)
        parts, mels = [f"<|BOT|>system\n{ASR_PROMPT}<|EOT|>", "<|BOT|>human\n"], []
        for s in range(0, audio.shape[0], 16000 * 25):
            m = log_mel(audio[s:s + 16000 * 25])
            mels.append(m)
            parts.append("<audio_start>" + "<audio_patch>" * token_num(m.shape[1]) + "<audio_end>")
        parts += ["<|EOT|>", "<|BOT|>assistant\n"]
        ids_t = torch.cat([tok(text=p, return_tensors="pt")["input_ids"] for p in parts], dim=-1).cuda()
        T = max(m.shape[1] for m in mels)
        wav = torch.stack([F.pad(m, (0, T - m.shape[1])) for m in mels]).cuda()
        wl = torch.tensor([m.shape[1] - 2 for m in mels], dtype=torch.int32, device="cuda")
        with torch.inference_mode():
            out = llm.generate(input_ids=ids_t, wavs=wav, wav_lens=wl, attention_mask=torch.ones_like(ids_t),
                               generation_config=gc, tokenizer=tok)
        gen = out[0, ids_t.shape[-1]:].tolist()
        if not gen or gen[-1] != eot:
            n_trunc += 1
        gen = [t for t in gen if t != eot and t < 151688]
        raw = tok.decode(gen, skip_special_tokens=True).strip()
        m = TAG.match(raw)
        texts[i] = raw[m.end():].strip() if m else raw
        confs[i] = m.group(1) if m else None          # the stripped tag (no confidence available)
        if i < 3 or i % 100 == 0:
            print(i, len(x) / SR, texts[i], flush=True)
    wall = time.time() - t1
    meta = {"model": "stepfun-ai/Step-Audio-2-mini", "dtype": "bf16", "prompt": ASR_PROMPT, "decoding": "greedy",
            "max_new_tokens": a.max_new_tokens, "n_truncated": n_trunc, "load_s": round(load_s, 1), "wall_s": round(wall, 1),
            "audio_s": round(sum(len(c) for c in crops) / SR, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "pad": spec.get("pad")}
    write_out(a.out, ids, texts, confs, meta)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
