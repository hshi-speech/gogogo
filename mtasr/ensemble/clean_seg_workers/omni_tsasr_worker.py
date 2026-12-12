"""R20-B: audio-LLM speaker-conditioned transcription of mixture crops (Qwen2.5-Omni-7B thinker, text output only).

Run: envs/omni/venv/bin/python -I <this> --in X --out Y --model_dir D --mode cond|uncond [--max_gb 20]

Input JSON: {"wav": path (16 kHz), "enrol_max_s": float, "items": [{"id", "start", "end", "enrol": [[a, b], ...]}]}
  cond   : prompt = [enrolment clip of the segment's own speaker] + [mixture crop] + target-speaker instruction
  uncond : prompt = [mixture crop] + plain transcription instruction
Greedy decoding (do_sample=False, repetition_penalty 1.0), max_new_tokens 256. Raw output is kept; cleaning is done by
the caller (mtasr/ensemble/r20b.py) so that it is logged and reproducible.
"""
import argparse
import json
import time

import numpy as np
import soundfile as sf
import torch

SR = 16000
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and "
          "visual inputs, as well as generating text and speech.")
INSTR_COND = ("下面第一段音频是目标说话人的声音样本，第二段是多人同时说话的片段。请只转写第二段中目标说话人说的话，逐字输出，"
              "不要翻译、不要解释、不要输出其他说话人的话。")
INSTR_UNCOND = "请逐字转写这段音频中说的话，只输出转写文本，不要翻译、不要解释。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--mode", choices=["cond", "uncond"], required=True)
    ap.add_argument("--max_batch", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--max_gb", type=float, default=20.0)
    a = ap.parse_args()
    spec = json.load(open(a.inp, encoding="utf-8"))
    x, sr = sf.read(spec["wav"], dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == SR
    emax = int(spec.get("enrol_max_s", 10.0) * SR)

    def crop(s, e):
        return x[max(0, int(round(s * SR))):min(len(x), int(round(e * SR)))]
    items = spec["items"]
    mix = [crop(it["start"], it["end"]) for it in items]
    enr = [np.concatenate([crop(s, e) for s, e in it["enrol"]])[:emax] if it.get("enrol") else None for it in items]

    tot = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gb / tot), 0)
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    proc = Qwen2_5OmniProcessor.from_pretrained(a.model_dir)
    proc.tokenizer.padding_side = "left"
    t0 = time.time()
    full = Qwen2_5OmniForConditionalGeneration.from_pretrained(a.model_dir, dtype=torch.bfloat16,
                                                               low_cpu_mem_usage=True, attn_implementation="sdpa")
    model = full.thinker
    model.visual = None            # audio + text only; saves ~1.3 GB
    del full
    model = model.to("cuda:0").eval()
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()

    def conv(k):
        if a.mode == "cond":
            content = [{"type": "audio", "audio": "enrol"}, {"type": "audio", "audio": "mix"},
                       {"type": "text", "text": INSTR_COND}]
            auds = [enr[k], mix[k]]
        else:
            content = [{"type": "audio", "audio": "mix"}, {"type": "text", "text": INSTR_UNCOND}]
            auds = [mix[k]]
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
        return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), auds

    order = sorted(range(len(items)), key=lambda k: -len(mix[k]))
    out = [None] * len(items)
    ntok = [0] * len(items)
    t1 = time.time()
    for b0 in range(0, len(order), a.max_batch):
        b = order[b0:b0 + a.max_batch]
        b = [k for k in b if len(mix[k]) >= int(0.1 * SR) and (a.mode == "uncond" or enr[k] is not None)]
        if not b:
            continue
        texts, auds = [], []
        for k in b:
            t, au = conv(k)
            texts.append(t)
            auds += au
        inp = proc(text=texts, audio=auds, sampling_rate=SR, return_tensors="pt", padding=True)
        inp = inp.to("cuda:0")
        inp["input_features"] = inp["input_features"].to(torch.bfloat16)
        with torch.inference_mode():
            g = model.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=False, repetition_penalty=1.0,
                               temperature=None, top_p=None, top_k=None)
        g = g[:, inp["input_ids"].shape[1]:]
        dec = proc.batch_decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for k, row, d in zip(b, g, dec):
            out[k] = d
            ntok[k] = int((row != proc.tokenizer.pad_token_id).sum())
        print(f"[omni] {b0 + len(b)}/{len(order)} {time.time() - t1:.0f}s", flush=True)
    wall = time.time() - t1
    meta = {"model": "Qwen/Qwen2.5-Omni-7B (thinker)", "mode": a.mode, "dtype": "bf16", "max_batch": a.max_batch,
            "max_new_tokens": a.max_new_tokens, "load_s": round(load_s, 1), "wall_s": round(wall, 1),
            "audio_s": round(sum(len(m) for m in mix) / SR, 1),
            "enrol_s": round(sum(len(e) for e in enr if e is not None) / SR, 1) if a.mode == "cond" else 0.0,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "instruction": INSTR_COND if a.mode == "cond" else INSTR_UNCOND}
    json.dump({"items": [{"id": it["id"], "raw": o, "ntok": n} for it, o, n in zip(items, out, ntok)], "meta": meta},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
