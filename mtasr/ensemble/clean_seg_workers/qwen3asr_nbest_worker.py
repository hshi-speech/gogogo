"""Qwen3-ASR-1.7B on 16 kHz crops: greedy 1-best with per-token log-probs, and beam-search n-best lists
(R18 variant; the default worker is unchanged).

Run: envs/qwen3asr/venv/bin/python -I <this> --in X --out Y --model_dir D --decodes g1,b3n3,b5n5

Pre-processing, prompts (language forced to Chinese, empty context), batching and post-processing
(`parse_asr_output`) are exactly those of qwen3asr_worker.py / `Qwen3ASRModel.transcribe`: the worker calls
`transcribe` and wraps the underlying HF `generate` to add `output_logits` (greedy) or `num_beams` /
`num_return_sequences` / `output_scores` (beam) and to capture its output.  For beam decodes the strings returned by
`transcribe` are discarded (it assumes one sequence per input) and the captured sequences are decoded and parsed with
the same functions.

Per hypothesis: `text` (parsed), `raw` (decoded, before parsing), `sum_logp` (sum of token log-probs incl. eos),
`score` (HF ranking score: sequences_scores for beam = sum_logp / length; sum_logp for greedy), `toks`: [[hex bytes of
the byte-level BPE token, logp]] (eos excluded), `eos_logp`.  Greedy log-probs = log_softmax of the raw logits;
beam log-probs = `compute_transition_scores` (log_softmax of the processed scores as used by the search).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import load_crops, length_batches, SR  # noqa: E402

import json
import torch

EOS = (151645, 151643)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--decodes", default="g1,b3n3,b5n5")
    ap.add_argument("--max_batch", type=int, default=16)
    ap.add_argument("--max_audio_s", type=float, default=240)
    ap.add_argument("--beam_max_batch", type=int, default=2)
    ap.add_argument("--beam_max_audio_s", type=float, default=40)
    a = ap.parse_args()
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.inference.utils import parse_asr_output
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    spec = json.load(open(a.inp, encoding="utf-8"))
    crops = load_crops(spec)
    ids = [it["id"] for it in spec["items"]]
    t0 = time.time()
    qm = Qwen3ASRModel.from_pretrained(a.model_dir, dtype=torch.bfloat16, device_map="cuda:0",
                                       max_inference_batch_size=a.max_batch, max_new_tokens=256)
    load_s = time.time() - t0
    tokz = qm.processor.tokenizer
    bdec = {v: k for k, v in bytes_to_unicode().items()}
    thinker = qm.model.thinker
    orig_generate = qm.model.generate
    extra, captured = {}, []

    def gen(*args, **kw):
        res = orig_generate(*args, **kw, **extra)
        captured.append((kw["input_ids"].shape[1], res))
        return res
    qm.model.generate = gen

    def tok_bytes(t):
        return bytes(bdec[c] for c in tokz.convert_ids_to_tokens(int(t))).hex()

    def hyp_record(gen_ids, logps, score):
        toks, eos_lp = [], None
        n = 0
        for t, lp in zip(gen_ids, logps):
            if int(t) in EOS:
                eos_lp = float(lp)
                break
            toks.append([tok_bytes(t), round(float(lp), 5)])
            n += 1
        raw = tokz.decode([int(x) for x in gen_ids[:n]], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        _, text = parse_asr_output(raw, user_language="Chinese")
        s = sum(x[1] for x in toks) + (eos_lp or 0.0)
        return {"text": text, "raw": raw, "sum_logp": s, "score": s if score is None else float(score),
                "eos_logp": eos_lp, "toks": toks}

    torch.cuda.reset_peak_memory_stats()
    out = {i: {} for i in range(len(crops))}
    walls, greedy_text = {}, {}
    for d in a.decodes.split(","):
        t1 = time.time()
        if d == "g1":
            nb, nr = 1, 1
            extra.clear()
            extra.update(output_logits=True)
            mb, ma = a.max_batch, a.max_audio_s
        else:
            nb, nr = (int(x) for x in d[1:].split("n"))
            extra.clear()
            extra.update(num_beams=nb, num_return_sequences=nr, output_scores=True, do_sample=False,
                         early_stopping=True, length_penalty=1.0)
            mb, ma = a.beam_max_batch, a.beam_max_audio_s
        qm.max_inference_batch_size = mb
        for b in length_batches(crops, mb, ma):
            b = [i for i in b if len(crops[i]) >= int(0.1 * SR)]
            if not b:
                continue
            captured.clear()
            with torch.no_grad():
                res = qm.transcribe(audio=[(crops[i], SR) for i in b], context="", language="Chinese")
            assert len(captured) == 1, len(captured)
            plen, g = captured[0]
            seqs = g.sequences[:, plen:]
            if d == "g1":
                lp = torch.stack([torch.log_softmax(x.float(), dim=-1) for x in g.logits], dim=1)  # (B, T, V)
                tl = torch.gather(lp, 2, seqs[:, :lp.shape[1]].unsqueeze(-1)).squeeze(-1)
                for j, i in enumerate(b):
                    r = hyp_record(seqs[j].tolist(), tl[j].tolist(), None)
                    greedy_text[i] = getattr(res[j], "text", "") or ""
                    assert r["text"] == greedy_text[i], (r["text"], greedy_text[i])
                    out[i][d] = [r]
            else:
                tl = thinker.compute_transition_scores(g.sequences, g.scores, g.beam_indices, normalize_logits=False)
                ss = g.sequences_scores.tolist()
                for j, i in enumerate(b):
                    out[i][d] = [hyp_record(seqs[j * nr + r].tolist(), tl[j * nr + r].tolist(), ss[j * nr + r])
                                 for r in range(nr)]
        walls[d] = round(time.time() - t1, 1)
    meta = {"model": "Qwen/Qwen3-ASR-1.7B", "dtype": "bf16", "language": "Chinese", "context": "",
            "decodes": a.decodes, "max_batch": a.max_batch, "max_audio_s": a.max_audio_s,
            "beam_max_batch": a.beam_max_batch, "beam_max_audio_s": a.beam_max_audio_s,
            "load_s": round(load_s, 1), "wall_s": walls, "audio_s": round(sum(len(c) for c in crops) / SR, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "pad": spec.get("pad")}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"items": [{"id": ids[i], "decodes": out[i]} for i in range(len(crops))], "meta": meta}, f,
                  ensure_ascii=False)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
