"""R2-D: MOSS forced-speaker continuation at every segment start (overlap-recovery probe).

Runs in envs/moss/venv (transformers 5.x). Re-uses the cached greedy token ids of
results/moss__greedy_conf/<rec>/raw_output.json (byte-identical to the Phase-1 run).

Output format of MOSS (verified on the cached ids): every segment is
    "[<start>]" "[S" "0" "<d>" "]" <text tokens> "[<end>]"
i.e. the start timestamp comes BEFORE the speaker tag, and the speaker is decided by a single
digit token after the fixed prefix "[S" "0" (token ids 42474, 15; digit 1..9 = ids 16..24;
"]" = 60). So the forced prefix of segment i = prompt + generated tokens up to and including
"[S0" of segment i; we then force the digit of speaker y, the closing "]" and continue greedily
until the decoded continuation contains an end timestamp "[dd.dd]" (or <|im_end|>, or
--max-new tokens).

KV-cache use: one cache over prompt + generated tokens is built incrementally while walking
through the recording (the prompt with the audio is prefilled once; the original generated
tokens are teacher-forced chunk-wise up to the next decision point). For each alternative speaker
the continuation is appended to the same cache and rolled back afterwards (no copies: the cache
layers write into a pre-allocated buffer and roll back by moving the length pointer).

    envs/moss/venv/bin/python -m mtasr.e2e.moss_forced 20260915-6_D1 [--sanity all|N]
        [--min-share 0.01] [--max-new 80] [--out results/phase2/moss_forced/raw]

Writes <out>/<rec>.jsonl (one row per (segment, forced speaker); resumable) and
<out>/<rec>.meta.json (timing, peak memory, sanity-check summary).
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from mtasr.e2e.moss_transcribe import load_model, prepare, hf_revision, MODEL_ID  # noqa: E402

log = logging.getLogger("moss_forced")
TOK_S, TOK_0, TOK_RB, TOK_EOS = 42474, 15, 60, 151645
DIGIT = {d: 15 + d for d in range(10)}          # "0".."9" -> 15..24
END_RE = re.compile(r"\[(\d+(?:\.\d+)?)\]")
TS_RE = re.compile(r"\[(\d+(?:\.\d+)?)\]$")
GREEDY_RUN = PROJECT_ROOT / "results" / "moss__greedy_conf"


def make_cache(n_layers, capacity, n_kv, head_dim, dtype, device):
    """DynamicCache whose layers write into a pre-allocated buffer; crop = move the pointer."""
    import torch
    from transformers.cache_utils import DynamicCache, DynamicLayer

    class BufLayer(DynamicLayer):
        def __init__(self):
            super().__init__()
            self.kb = torch.empty(1, n_kv, capacity, head_dim, dtype=dtype, device=device)
            self.vb = torch.empty_like(self.kb)
            self.n = 0
            self.keys = self.kb[:, :, :0]
            self.values = self.vb[:, :, :0]
            self.is_initialized = True
            self.device = device

        def lazy_initialization(self, key_states, value_states):
            pass

        def update(self, key_states, value_states, *args, **kwargs):
            m = key_states.shape[-2]
            if self.n + m > capacity:
                raise RuntimeError("cache capacity exceeded")
            self.kb[:, :, self.n:self.n + m] = key_states
            self.vb[:, :, self.n:self.n + m] = value_states
            self.n += m
            self.keys = self.kb[:, :, :self.n]
            self.values = self.vb[:, :, :self.n]
            return self.keys, self.values

        def get_seq_length(self):
            return self.n

        def set_len(self, n):
            self.n = n
            self.keys = self.kb[:, :, :n]
            self.values = self.vb[:, :, :n]

    c = DynamicCache()
    c.layers = [BufLayer() for _ in range(n_layers)]
    c.layer_class_to_replicate = None
    return c


def set_len(cache, n):
    for L in cache.layers:
        L.set_len(n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "phase2" / "moss_forced" / "raw"))
    ap.add_argument("--min-share", type=float, default=0.01,
                    help="alternative speakers = MOSS speakers with >= this share of hyp chars")
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--sanity", default="10",
                    help="'all' = also re-generate with the ORIGINAL speaker at every segment; "
                         "N = at every N-th segment; 0 = never")
    ap.add_argument("--advance-chunk", type=int, default=1,
                    help="teacher-forced advance in chunks of this many tokens (0 = whole span at once)")
    ap.add_argument("--prefill-chunk", type=int, default=0,
                    help="prompt prefill in chunks of this many positions (0 = one shot as in generate)")
    ap.add_argument("--max-segments", type=int, default=0, help="debug: stop after this many segments")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="sdpa")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import torch
    from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT

    revision = hf_revision(MODEL_ID)
    t0 = time.time()
    model, processor, dtype = load_model(args.dtype, args.attn, revision)
    tok = processor.tokenizer
    tcfg = model.config.text_config
    log.info("model loaded in %.1fs, VRAM %.2f GB", time.time() - t0, torch.cuda.memory_allocated() / 1e9)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for key in args.inputs:
        raw = json.loads((GREEDY_RUN / key / "raw_output.json").read_text("utf-8"))
        assert raw["decoding"]["prompt"] == DEFAULT_PROMPT
        gen = raw["gen_ids"]
        session, dev = key.rsplit("_", 1)
        wav = PROJECT_ROOT / "data" / "ear1_16k" / session / f"{dev}.wav"
        # ---- segment decision points
        pos = [k for k in range(len(gen) - 3) if gen[k] == TOK_S and gen[k + 1] == TOK_0
               and gen[k + 3] == TOK_RB and 16 <= gen[k + 2] <= 24]
        n_s = sum(1 for x in gen if x == TOK_S)
        assert len(pos) == n_s, (len(pos), n_s)
        segs = []
        for i, k in enumerate(pos):
            nxt = pos[i + 1] if i + 1 < len(pos) else len(gen)
            pre = tok.decode(gen[max(0, k - 12):k])
            m = TS_RE.search(pre)
            body = tok.decode([t for t in gen[k + 4:nxt] if t != TOK_EOS])
            me = END_RE.search(body)
            segs.append({"seg": i, "k": k, "start": float(m.group(1)) if m else None,
                         "spk_digit": gen[k + 2] - 15,
                         "orig_text": body[:me.start()] if me else body,
                         "orig_end": float(me.group(1)) if me else None})
        chars = {}
        for s in segs:
            chars[s["spk_digit"]] = chars.get(s["spk_digit"], 0) + len(s["orig_text"])
        tot = sum(chars.values())
        spk_set = sorted(d for d, c in chars.items() if c / tot >= args.min_share)
        log.info("%s: %d segments, speakers %s, kept %s", key, len(segs),
                 {f"S0{d}": round(c / tot, 3) for d, c in sorted(chars.items())}, spk_set)
        # ---- resume
        outp = out_dir / f"{key}.jsonl"
        done = set()
        if outp.exists():
            for line in outp.read_text("utf-8").splitlines():
                r = json.loads(line)
                done.add((r["seg"], r["forced_digit"]))
        sanity_every = 1 if args.sanity == "all" else int(args.sanity)
        # ---- inputs + cache
        torch.cuda.reset_peak_memory_stats()
        inputs = prepare(model, processor, dtype, wav, DEFAULT_PROMPT)
        P = int(inputs["input_ids"].shape[1])
        assert P == raw["prompt_len"], (P, raw["prompt_len"])
        t_pref = time.time()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
            emb = model.get_input_embeddings()(inputs["input_ids"])
            emb = model.model.inject_audio_features(
                input_ids=inputs["input_ids"], inputs_embeds=emb, input_features=inputs["input_features"],
                audio_feature_lengths=inputs["audio_feature_lengths"],
                audio_chunk_mapping=inputs["audio_chunk_mapping"])
            dev_ = inputs["input_ids"].device
            del inputs
            torch.cuda.empty_cache()
            log.info("audio injected, peak %.2f GB", torch.cuda.max_memory_allocated() / 1e9)
            cap = P + len(gen) + args.max_new + 8
            cache = make_cache(tcfg.num_hidden_layers, cap, tcfg.num_key_value_heads,
                               getattr(tcfg, "head_dim", tcfg.hidden_size // tcfg.num_attention_heads),
                               dtype, dev_)
            log.info("cache capacity %d tokens = %.2f GB", cap, 2 * tcfg.num_hidden_layers * tcfg.num_key_value_heads
                     * 128 * cap * 2 / 1e9)
            pc = args.prefill_chunk or P
            for a in range(0, P, pc):
                o = model(inputs_embeds=emb[:, a:a + pc], attention_mask=None, past_key_values=cache,
                          use_cache=True, logits_to_keep=1)
        del emb
        torch.cuda.empty_cache()
        t_pref = time.time() - t_pref
        log.info("prompt prefill %.1fs, peak %.2f GB", t_pref, torch.cuda.max_memory_allocated() / 1e9)
        cur = 0          # number of generated tokens in the base cache
        last_logits = o.logits[0, -1].float()

        def fwd(ids):
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
                r = model(input_ids=torch.tensor([ids], device=dev_), attention_mask=None,
                          past_key_values=cache, use_cache=True, logits_to_keep=1)
            return r.logits[0, -1].float()

        def advance(to):
            nonlocal cur, last_logits
            step = args.advance_chunk or (to - cur)
            while cur < to:
                b = min(to, cur + step)
                last_logits = fwd(gen[cur:b])
                cur = b

        def continue_from(digit):
            """cache holds P + cur tokens (through "[S0"); force digit + "]" and decode greedily."""
            base = P + cur
            lp_digits = torch.log_softmax(last_logits, -1)
            ids_out, lps = [], []
            logits = fwd([DIGIT[digit]])
            lp_rb = float(torch.log_softmax(logits, -1)[TOK_RB])
            logits = fwd([TOK_RB])
            text, end, reason = "", None, "max_new"
            for _ in range(args.max_new):
                lp = torch.log_softmax(logits, -1)
                t = int(torch.argmax(lp))
                ids_out.append(t)
                lps.append(float(lp[t]))
                if t == TOK_EOS:
                    reason = "eos"
                    break
                dec = tok.decode(ids_out)
                me = END_RE.search(dec)
                if me:
                    text, end, reason = dec[:me.start()], float(me.group(1)), "end_ts"
                    break
                logits = fwd([t])
            if reason != "end_ts":
                text = tok.decode([x for x in ids_out if x != TOK_EOS])
            set_len(cache, base)
            # text tokens = tokens that start before the end of the text (a boundary token such as
            # "。[" counts, as in moss_transcribe.segments_with_conf)
            n_txt = len(ids_out) if reason != "end_ts" else \
                sum(1 for j in range(len(ids_out)) if len(tok.decode(ids_out[:j])) < len(text))
            txt_lps = lps[:n_txt]
            return {"cont_text": text, "cont_end": end, "stop": reason, "n_new": len(ids_out),
                    "n_text_tok": len(txt_lps),
                    "mean_lp": (sum(txt_lps) / len(txt_lps)) if txt_lps else None,
                    "sum_lp": sum(txt_lps) if txt_lps else 0.0,
                    "mean_lp_all": sum(lps) / len(lps) if lps else None,
                    "lp_rb": lp_rb,
                    "lp_digit": {f"S0{d}": round(float(lp_digits[DIGIT[d]]), 4) for d in range(1, 10)
                                 if float(lp_digits[DIGIT[d]]) > -30}}

        t_run, n_cont, n_tok_new = time.time(), 0, 0
        san_ok = san_n = 0
        with open(outp, "a", encoding="utf-8") as f:
            for s in segs:
                if args.max_segments and s["seg"] >= args.max_segments:
                    break
                advance(s["k"] + 2)
                assert P + cur == cache.get_seq_length()
                todo = [d for d in spk_set if d != s["spk_digit"]]
                if sanity_every and s["seg"] % sanity_every == 0:
                    todo = [s["spk_digit"]] + todo
                for d in todo:
                    if (s["seg"], d) in done:
                        continue
                    t1 = time.time()
                    r = continue_from(d)
                    dt = time.time() - t1
                    n_cont += 1
                    n_tok_new += r["n_new"] + 2
                    row = {"rec": key, **{k: s[k] for k in ("seg", "k", "start", "orig_text", "orig_end")},
                           "orig_spk": f"S0{s['spk_digit']}", "forced_digit": d, "forced_spk": f"S0{d}",
                           "is_orig": d == s["spk_digit"],
                           "lp_forced": r["lp_digit"].get(f"S0{d}", -99.0),
                           "lp_orig": r["lp_digit"].get(f"S0{s['spk_digit']}", -99.0),
                           **r, "ctx_len": P + cur, "wall_s": round(dt, 4)}
                    if d == s["spk_digit"]:
                        row["sanity_match"] = (r["cont_text"] == s["orig_text"] and r["cont_end"] == s["orig_end"])
                        san_n += 1
                        san_ok += row["sanity_match"]
                        if not row["sanity_match"]:
                            log.warning("sanity mismatch seg %d: orig %r [%s] vs %r [%s]", s["seg"], s["orig_text"],
                                        s["orig_end"], r["cont_text"], r["cont_end"])
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if s["seg"] % 50 == 0:
                    el = time.time() - t_run
                    log.info("  seg %d/%d ctx %d: %d continuations, %.1fs (%.3fs/cont), sanity %d/%d, peak %.2f GB",
                             s["seg"], len(segs), P + cur, n_cont, el, el / max(n_cont, 1), san_ok, san_n,
                             torch.cuda.max_memory_allocated() / 1e9)
        el = time.time() - t_run
        meta = {"rec": key, "prompt_len": P, "n_gen": len(gen), "n_segments": len(segs),
                "speakers_kept": [f"S0{d}" for d in spk_set],
                "speaker_char_share": {f"S0{d}": round(c / tot, 4) for d, c in sorted(chars.items())},
                "n_continuations_this_run": n_cont, "n_new_tokens": n_tok_new, "wall_prefill_s": round(t_pref, 1),
                "wall_sweep_s": round(el, 1), "sec_per_continuation": round(el / max(n_cont, 1), 4),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "sanity": {"checked": san_n, "exact_match": san_ok}, "advance_chunk": args.advance_chunk,
                "max_new": args.max_new, "revision": revision}
        (out_dir / f"{key}.meta.json").write_text(json.dumps(meta, indent=1), "utf-8")
        log.info("%s done: %s", key, meta)
        del fwd, advance, continue_from, cache, o, last_logits  # closures hold the cache
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
