"""FireRedASR2-AED on 16 kHz crops, n-best lists + per-token log-probs (R18 variant; the default worker is unchanged).

Run: envs/fireredasr2/venv/bin/python -I <this> --in X --out Y --model_dir D --decodes 3:3,5:5

Same decoding config and batching as fireredasr2_worker.py (beam 3, softmax_smoothing 1.25, aed_length_penalty 0.6,
eos_penalty 1.0, fp32).  `--decodes beam:nbest,...` runs one beam search per entry on the same batches.  The package's
`TransformerDecoder.batch_beam_search` keeps the per-token probabilities but returns only their mean; here a verbatim
copy of it (`_bbs`) additionally returns, per n-best hypothesis, the per-token log-probs (log of the same smoothed,
eos-penalised probabilities the search uses), the eos log-prob, the cumulative score before the length penalty
(= sum of token log-probs incl. eos) and the final ranking score (after the GNMT length penalty).  The 1-best of
beam 3 / nbest 3 is the same hypothesis as beam 3 / nbest 1 (the search does not depend on nbest; nbest only sets k in
the final top-k).

Output JSON: {"items": [{"id", "decodes": {"b3n3": [{"text", "score", "sum_logp", "eos_logp", "toks": [[piece, logp]]}]}}],
"meta": {...}}.  `text` is produced exactly as FireRedAsr2.transcribe does (detokenize, strip <blank>/<sil>, lower).
`piece` = dict entry of the token id with the SPM space mark replaced by " ", stripped of <blank>/<sil>, lower-cased.
"""
import argparse
import os
import re
import sys
import time
import types
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_io import load_crops, length_batches, SR  # noqa: E402

import json
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def _bbs(self, encoder_outputs, src_masks, beam_size=1, nbest=1, decode_max_len=0,
         softmax_smoothing=1.0, length_penalty=0.0, eos_penalty=1.0, elm=None, elm_weight=0.0):
    """Verbatim copy of fireredasr2s TransformerDecoder.batch_beam_search (elm branch kept), plus per-token log-probs,
    cumulative score and final score in the returned hypotheses."""
    B = beam_size
    N, Ti, H = encoder_outputs.size()
    device = encoder_outputs.device
    maxlen = decode_max_len if decode_max_len > 0 else Ti
    assert eos_penalty > 0.0

    encoder_outputs = encoder_outputs.unsqueeze(1).repeat(1, B, 1, 1).view(N*B, Ti, H)
    src_mask = src_masks.unsqueeze(1).repeat(1, B, 1, 1).view(N*B, -1, Ti)
    ys = torch.ones(N*B, 1).fill_(self.sos_id).long().to(device)
    t_ys = ys.clone()
    confidences = torch.zeros(N*B, 1).float().to(device)
    logps = torch.zeros(N*B, 1).float().to(device)
    caches: List[Optional[Tensor]] = []
    for _ in range(self.n_layers):
        caches.append(None)
    scores = torch.tensor([0.0] + [-self.INF]*(B-1)).float().to(device)
    scores = scores.repeat(N).view(N*B, 1)
    is_finished = torch.zeros_like(scores)
    if elm is not None:
        elm_cache = elm.init_hidden(encoder_outputs, N*B)

    for t in range(maxlen):
        tgt_mask = self.ignored_target_position_is_0(ys, self.pad_id)
        dec_output = self.dropout(self.tgt_word_emb(ys) * self.scale + self.positional_encoding(ys))
        i = 0
        for dec_layer in self.layer_stack:
            dec_output = dec_layer.forward(dec_output, encoder_outputs, tgt_mask, src_mask, cache=caches[i])
            caches[i] = dec_output
            i += 1
        dec_output = self.layer_norm_out(dec_output)
        t_logit = self.tgt_word_prj(dec_output[:, -1])
        t_scores = F.log_softmax(t_logit / softmax_smoothing, dim=-1)
        if elm is not None and elm_weight > 0.0:
            elm_logit, elm_cache = elm.forward_model(t_ys, hidden=elm_cache)
            t_lm_scores = torch.log_softmax(elm_logit[:, -1], dim=-1) * (1 - is_finished.float())
            t_lm_scores[:, elm.eos_id] *= 3
            t_scores = t_scores + elm_weight * t_lm_scores
        if eos_penalty != 1.0:
            t_scores[:, self.eos_id] *= eos_penalty
        t_topB_scores, t_topB_ys = torch.topk(t_scores, k=B, dim=1)
        t_topB_scores = self.set_finished_beam_score_to_zero(t_topB_scores, is_finished)
        t_topB_ys = self.set_finished_beam_y_to_eos(t_topB_ys, is_finished)
        scores = scores + t_topB_scores
        scores = scores.view(N, B*B)
        scores, topB_score_ids = torch.topk(scores, k=B, dim=1)
        scores = scores.view(-1, 1)
        topB_row_number_in_each_B_rows_of_ys = torch.div(topB_score_ids, B).view(N*B)
        stride = B * torch.arange(N).view(N, 1).repeat(1, B).view(N*B).to(device)
        topB_row_number_in_ys = topB_row_number_in_each_B_rows_of_ys.long() + stride.long()
        ys = ys[topB_row_number_in_ys]
        t_ys = torch.gather(t_topB_ys.view(N, B*B), dim=1, index=topB_score_ids).view(N*B, 1)
        ys = torch.cat((ys, t_ys), dim=1)
        confidences = confidences[topB_row_number_in_ys]
        logps = logps[topB_row_number_in_ys]
        t_lp = torch.gather(t_topB_scores.view(N, B*B), dim=1, index=topB_score_ids).view(N*B, 1)
        t_confidences = torch.exp(t_lp)
        assert torch.all(t_confidences <= 1.0)
        assert torch.all(t_confidences >= 0.0)
        confidences = torch.cat((confidences, t_confidences), dim=1)
        logps = torch.cat((logps, t_lp), dim=1)
        new_caches: List[Optional[Tensor]] = []
        for cache in caches:
            if cache is not None:
                new_caches.append(cache[topB_row_number_in_ys])
        caches = new_caches
        if elm and elm_weight > 0.0:
            elm_cache = (elm_cache[0][:, topB_row_number_in_ys], elm_cache[1][:, topB_row_number_in_ys])
        is_finished = t_ys.eq(self.eos_id)
        if is_finished.sum().item() == N*B:
            break

    scores = scores.view(N, B)
    raw_scores = scores.clone()
    ys = ys.view(N, B, -1)
    ys_lengths = self.get_ys_lengths(ys)
    if length_penalty > 0.0:
        penalty = torch.pow((5+ys_lengths.float())/(5.0+1), length_penalty)
        scores /= penalty
    nbest_scores, nbest_ids = torch.topk(scores, k=int(nbest), dim=1)
    nbest_raw = torch.gather(raw_scores, 1, nbest_ids)
    nbest_scores = -1.0 * nbest_scores
    index = nbest_ids + B * torch.arange(N).view(N, 1).to(device).long()
    nbest_ys = ys.view(N*B, -1)[index.view(-1)]
    nbest_ys = nbest_ys.view(N, nbest_ids.size(1), -1)
    nbest_ys_lengths = ys_lengths.view(N*B)[index.view(-1)].view(N, -1)
    nbest_confidences = confidences.view(N*B, -1)[index.view(-1)].view(N, nbest_ids.size(1), -1)
    nbest_logps = logps.view(N*B, -1)[index.view(-1)].view(N, nbest_ids.size(1), -1)

    nbest_hyps: List[List[Dict[str, Tensor]]] = []
    for n in range(N):
        n_nbest_hyps = []
        for i, score in enumerate(nbest_scores[n]):
            L = int(nbest_ys_lengths[n, i])
            confidence = nbest_confidences[n, i, 1:L].mean()
            lp = nbest_logps[n, i]
            n_nbest_hyps.append({
                "yseq": nbest_ys[n, i, 1:L],
                "confidence": confidence,
                "tok_logp": lp[1:L].tolist(),
                "eos_logp": float(lp[L]) if L < lp.numel() else None,
                "score": float(-score),
                "sum_logp": float(nbest_raw[n, i]),
            })
        nbest_hyps.append(n_nbest_hyps)
    return nbest_hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--decodes", default="3:3,5:5")
    ap.add_argument("--max_batch", type=int, default=8)
    ap.add_argument("--max_audio_s", type=float, default=120)
    a = ap.parse_args()
    from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config
    spec = json.load(open(a.inp, encoding="utf-8"))
    crops = load_crops(spec)
    ids = [it["id"] for it in spec["items"]]
    decodes = [tuple(int(x) for x in d.split(":")) for d in a.decodes.split(",")]
    t0 = time.time()
    cfg = FireRedAsr2Config(use_gpu=True, use_half=False, beam_size=3, nbest=1, decode_max_len=0,
                            softmax_smoothing=1.25, aed_length_penalty=0.6, eos_penalty=1.0,
                            return_timestamp=False)
    model = FireRedAsr2.from_pretrained("aed", a.model_dir, cfg)
    dec = model.model.decoder
    dec.batch_beam_search = types.MethodType(_bbs, dec)
    tok = model.tokenizer
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    out = {i: {} for i in range(len(crops))}
    walls = {}
    batches = length_batches(crops, a.max_batch, a.max_audio_s)
    for beam, nb in decodes:
        name = f"b{beam}n{nb}"
        t1 = time.time()
        for b in batches:
            b = [i for i in b if len(crops[i]) >= int(0.1 * SR)]
            if not b:
                continue
            data = [(SR, np.clip(crops[i] * 32768.0, -32768, 32767).astype(np.int16)) for i in b]
            with torch.no_grad():
                feats, lengths, durs, _, uttids = model.feat_extractor(data, [ids[i] for i in b])
                assert list(uttids) == [ids[i] for i in b]
                feats, lengths = feats.cuda(), lengths.cuda()
                hyps = model.model.transcribe(feats, lengths, beam, nb, cfg.decode_max_len, cfg.softmax_smoothing,
                                              cfg.aed_length_penalty, cfg.eos_penalty, False, None, 0.0)
            for i, hl in zip(b, hyps):
                lst = []
                for h in hl:
                    hid = [int(x) for x in h["yseq"].cpu()]
                    text = re.sub(r"(<blank>)|(<sil>)", "", tok.detokenize(hid)).lower()
                    pieces = [re.sub(r"(<blank>)|(<sil>)", "", tok.dict[x].replace(tok.SPM_SPACE, " ")).lower()
                              for x in hid]
                    lst.append({"text": text, "score": h["score"], "sum_logp": h["sum_logp"],
                                "eos_logp": h["eos_logp"], "conf": round(float(h["confidence"]), 3),
                                "toks": [[p, round(lp, 5)] for p, lp in zip(pieces, h["tok_logp"])]})
                out[i][name] = lst
        walls[name] = round(time.time() - t1, 1)
    meta = {"model": "FireRedTeam/FireRedASR2-AED", "decodes": a.decodes, "half": False, "max_batch": a.max_batch,
            "max_audio_s": a.max_audio_s, "load_s": round(load_s, 1), "wall_s": walls,
            "audio_s": round(sum(len(c) for c in crops) / SR, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "pad": spec.get("pad")}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"items": [{"id": ids[i], "decodes": out[i]} for i in range(len(crops))], "meta": meta}, f,
                  ensure_ascii=False)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
