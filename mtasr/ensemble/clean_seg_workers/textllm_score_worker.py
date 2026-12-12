"""R20-C text-LLM scorer (selection only, no generation). Runs in envs/textllm/venv.

Input JSON: {"items": [{"id": str, "prompt": str, "cont": str}, ...]}
Output JSON: {"items": [{"id", "ll", "n_tok"}], "meta": {...}}
LL = sum of log-probs of the continuation tokens given the prompt (prompt / continuation tokenised separately).
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--max_gb", type=float, default=18.0)
    ap.add_argument("--batch_tokens", type=int, default=4096)
    a = ap.parse_args()
    t0 = time.time()
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gb / total), 0)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    t_load = time.time() - t0
    items = json.load(open(a.inp, encoding="utf-8"))["items"]
    pcache = {}
    seqs = []
    for it in items:
        p = it["prompt"]
        if p not in pcache:
            pcache[p] = tok(p, add_special_tokens=False)["input_ids"]
        c = tok(it["cont"], add_special_tokens=False)["input_ids"]
        seqs.append((it["id"], pcache[p], c))
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j][1]) + len(seqs[j][2]))
    res = {}
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    W = model.lm_head.weight
    j = 0
    t1 = time.time()
    with torch.inference_mode():
        while j < len(order):
            L = len(seqs[order[j]][1]) + len(seqs[order[j]][2])
            b = []
            while j < len(order):
                ln = len(seqs[order[j]][1]) + len(seqs[order[j]][2])
                if b and (len(b) + 1) * max(ln, L) > a.batch_tokens:
                    break
                L = max(L, ln)
                b.append(order[j])
                j += 1
            ids = torch.full((len(b), L), pad, dtype=torch.long)
            att = torch.zeros((len(b), L), dtype=torch.long)
            for r, q in enumerate(b):
                s = seqs[q][1] + seqs[q][2]
                ids[r, :len(s)] = torch.tensor(s)
                att[r, :len(s)] = 1
            ids, att = ids.cuda(), att.cuda()
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
            for r, q in enumerate(b):
                _, p, c = seqs[q]
                pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=h.device)
                lg = (h[r, pos] @ W.T).float().log_softmax(-1)
                tgt = torch.tensor(c, device=h.device)
                res[seqs[q][0]] = (float(lg[torch.arange(len(c)), tgt].sum()), len(c))
    t_score = time.time() - t1
    out = {"items": [{"id": k, "ll": v[0], "n_tok": v[1]} for k, v in res.items()],
           "meta": {"load_s": round(t_load, 1), "score_s": round(t_score, 1), "n": len(items),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "model_dir": a.model_dir}}
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(out["meta"]), flush=True)


if __name__ == "__main__":
    main()
