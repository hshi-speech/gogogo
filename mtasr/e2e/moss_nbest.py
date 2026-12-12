"""R20d Part 2: MOSS-Transcribe-Diarize beam-5 n-best decode (whole file, one recording per process).

Wrapper around mtasr/e2e/moss_transcribe.py (imported, NOT modified): same model / revision / dtype / default prompt /
audio injection (inputs_embeds path of `generate_ids`) / max_new_tokens as the adopted beam-2 decode (`hyps/moss__beam2`),
but `num_beams = 5`, `num_return_sequences = 5`. Every returned sequence is cut at its first eos, re-scored with the
same teacher-forced forward pass as `--confidence` (`moss_transcribe.token_logprobs`: untempered per-token log-probs)
and parsed with the official parser into timed, speaker-labelled segments.

Memory: HF beam search keeps a separate KV copy of the ~21k-token audio prompt per beam (5 x 21k x 0.115 MB = 12 GB).
`--shared-prefix` (default on) replaces the cache layers by `SharedPrefixLayer`, which stores the prompt KV once and
only the generated part per beam; attention sees exactly the same key / value tensors (prefix expanded + suffix), so
the search is unchanged (checked token for token against the stock cache on an excerpt: `--check-excerpt`).

    envs/moss/venv/bin/python -m mtasr.e2e.moss_nbest 20260909-1_D1 [--num-beams 5] [--num-return 5]
        [--max-new-tokens 40000] [--out results/phase2/r20d/moss_nbest] [--excerpt START DUR] [--no-shared-prefix]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from mtasr.e2e import moss_transcribe as MT  # noqa: E402

REVISION = "10304d926740cf5a5cee05a268086e3265197910"   # = hyps/moss__beam2
EOS, PAD = 151645, 151643
log = logging.getLogger("moss_nbest")


def shared_prefix_layer_cls():
    import torch
    from transformers.cache_utils import DynamicLayer

    class SharedPrefixLayer(DynamicLayer):
        """KV layer: prompt (first update) stored once (batch 1), generated tokens per beam."""

        n_updates = 0

        def update(self, key_states, value_states, *args, **kwargs):
            SharedPrefixLayer.n_updates += 1
            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
                b = key_states.shape[0]
                # all beams share the prompt: keep one copy (checked on the first layer call only, cheap)
                if b > 1 and not torch.equal(key_states[0], key_states[-1]):
                    raise RuntimeError("beams do not share the prompt KV")
                self.pk, self.pv = key_states[:1].contiguous(), value_states[:1].contiguous()
                self.sk, self.sv = key_states[:, :, :0], value_states[:, :, :0]
                self.keys, self.values = self.pk, self.pv     # for dtype/device look-ups only
                return key_states, value_states
            self.sk = torch.cat([self.sk, key_states], dim=-2)
            self.sv = torch.cat([self.sv, value_states], dim=-2)
            b = self.sk.shape[0]
            k = torch.cat([self.pk.expand(b, -1, -1, -1), self.sk], dim=-2)
            v = torch.cat([self.pv.expand(b, -1, -1, -1), self.sv], dim=-2)
            return k, v

        def get_seq_length(self) -> int:
            if not self.is_initialized:
                return 0
            return self.pk.shape[-2] + self.sk.shape[-2]

        def reorder_cache(self, beam_idx):
            if self.is_initialized:
                self.sk = self.sk.index_select(0, beam_idx.to(self.sk.device))
                self.sv = self.sv.index_select(0, beam_idx.to(self.sv.device))

        def batch_repeat_interleave(self, repeats):
            if self.get_seq_length() > 0:
                raise NotImplementedError

        def batch_select_indices(self, indices):
            if self.get_seq_length() > 0:
                raise NotImplementedError

        def crop(self, n):
            if n:
                raise NotImplementedError

    return SharedPrefixLayer


def generate_nbest(model, processor, dtype, wav_path, prompt, max_new_tokens, num_beams, num_return, shared):
    import copy
    import torch
    inputs = MT.prepare(model, processor, dtype, wav_path, prompt)
    prompt_len = int(inputs["attention_mask"][0].sum().item())
    gc = copy.deepcopy(model.generation_config)
    gc.max_new_tokens = max_new_tokens
    gc.do_sample = False
    gc.num_beams = int(num_beams)
    gc.num_return_sequences = int(num_return)
    with torch.inference_mode(), MT._autocast(dtype):
        emb = model.get_input_embeddings()(inputs["input_ids"])
        emb = model.model.inject_audio_features(
            input_ids=inputs["input_ids"], inputs_embeds=emb, input_features=inputs["input_features"],
            audio_feature_lengths=inputs["audio_feature_lengths"], audio_chunk_mapping=inputs["audio_chunk_mapping"])
    kw = dict(attention_mask=inputs["attention_mask"], generation_config=gc, input_ids=inputs["input_ids"],
              inputs_embeds=emb)
    import transformers.generation.utils as GU
    from transformers.cache_utils import DynamicCache
    orig = GU.DynamicCache
    used = {"n": 0}
    if shared:   # the DynamicCache that generate() builds gets SharedPrefixLayer layers (restored afterwards)
        L = shared_prefix_layer_cls()

        class SPCache(DynamicCache):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                used["n"] += 1
                if self.layers:
                    self.layers = [L() for _ in self.layers]
                else:
                    self.layer_class_to_replicate = L
        GU.DynamicCache = SPCache
    try:
        with torch.inference_mode(), MT._autocast(dtype):
            out = model.generate(**kw)
    finally:
        GU.DynamicCache = orig
    if shared:
        assert used["n"] == 1, used
        assert L.n_updates > 0, "SharedPrefixLayer not used"
    seqs = []
    for row in out:
        r = row
        if r.shape[0] > prompt_len and torch.equal(r[:prompt_len].cpu(), inputs["input_ids"][0, :prompt_len].cpu()):
            r = r[prompt_len:]
        ids = [int(x) for x in r.tolist()]
        if EOS in ids:
            ids = ids[:ids.index(EOS) + 1]
        while ids and ids[-1] == PAD:
            ids.pop()
        seqs.append(ids)
    del out, kw, emb
    torch.cuda.empty_cache()
    return inputs, prompt_len, seqs, gc.to_diff_dict()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--num-beams", type=int, default=5)
    ap.add_argument("--num-return", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=40000)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "phase2" / "r20d" / "moss_nbest"))
    ap.add_argument("--excerpt", type=float, nargs=2, default=None, metavar=("START", "DUR"))
    ap.add_argument("--no-shared-prefix", action="store_true")
    ap.add_argument("--check-excerpt", action="store_true",
                    help="with --excerpt: decode with the stock cache too and require identical sequences")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import soundfile as sf
    import torch
    from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT
    fid, session, dev, wav, _ = MT.resolve_input(a.key)
    t0 = time.time()
    model, processor, dtype = MT.load_model("bf16", "sdpa", REVISION)
    log.info("model loaded in %.1fs", time.time() - t0)
    src, offset = wav, 0.0
    if a.excerpt:
        import tempfile
        audio, sr = sf.read(str(wav), dtype="float32")
        offset = a.excerpt[0]
        audio = audio[int(offset * sr): int((offset + a.excerpt[1]) * sr)]
        src = Path(tempfile.mkdtemp(prefix="mossnb_")) / f"{fid}_excerpt.wav"
        sf.write(str(src), audio, sr)
    dur = sf.info(str(src)).duration
    runs = [not a.no_shared_prefix] + ([False] if a.check_excerpt else [])
    results = []
    for shared in runs:
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        inputs, prompt_len, seqs, gcd = generate_nbest(model, processor, dtype, src, DEFAULT_PROMPT, a.max_new_tokens,
                                                       a.num_beams, a.num_return, shared)
        wall_gen = time.time() - t1
        peak_gen = torch.cuda.max_memory_allocated() / 1e9
        t2 = time.time()
        out = []
        for ids in seqs:
            lps = MT.token_logprobs(model, inputs, ids, dtype)
            raw = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            segs = [s.to_dict() for s in MT.parse(raw, offset)]
            out.append({"gen_ids": ids, "token_logprobs": lps, "raw_text": raw, "n_tokens": len(ids),
                        "sum_logp": float(sum(lps)), "mean_logp": float(sum(lps) / max(1, len(lps))),
                        "hit_max_new_tokens": len(ids) >= a.max_new_tokens and (not ids or ids[-1] != EOS),
                        "segments": segs})
        wall_conf = time.time() - t2
        results.append(dict(shared_prefix=shared, prompt_len=prompt_len, wall_gen_s=round(wall_gen, 1),
                            wall_conf_s=round(wall_conf, 1), peak_vram_gen_gb=round(peak_gen, 2),
                            peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), generation_config=gcd,
                            sequences=out))
        log.info("%s shared=%s: %d seqs, tokens %s, gen %.1fs, peak %.2f GB", fid, shared, len(out),
                 [x["n_tokens"] for x in out], wall_gen, peak_gen)
        del inputs
        torch.cuda.empty_cache()
    rec = {"file_id": fid, "audio": str(wav), "offset_s": offset, "audio_dur_s": dur, "model_id": MT.MODEL_ID,
           "revision": REVISION, "dtype": "bf16", "attn": "sdpa", "prompt": DEFAULT_PROMPT,
           "num_beams": a.num_beams, "num_return_sequences": a.num_return, "max_new_tokens": a.max_new_tokens,
           "torch": torch.__version__, **results[0]}
    if a.check_excerpt:
        same = [x["gen_ids"] for x in results[0]["sequences"]] == [x["gen_ids"] for x in results[1]["sequences"]]
        rec["check_vs_stock_cache"] = dict(identical=same, stock_peak_vram_gen_gb=results[1]["peak_vram_gen_gb"],
                                           stock_wall_gen_s=results[1]["wall_gen_s"])
        log.info("check vs stock cache: identical=%s (shared peak %.2f GB / stock %.2f GB)", same,
                 results[0]["peak_vram_gen_gb"], results[1]["peak_vram_gen_gb"])
    od = Path(a.out) if not a.excerpt else Path(a.out) / "_smoke"
    od.mkdir(parents=True, exist_ok=True)
    name = fid if not a.excerpt else f"{fid}_{int(offset)}_{int(dur)}s"
    (od / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False), "utf-8")
    log.info("wrote %s", od / f"{name}.json")


if __name__ == "__main__":
    main()
