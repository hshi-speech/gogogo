"""TagSpeech stage B: link chunk-local speakers across chunks (main venv, reference-free).

Input: raw outputs of mtasr.e2e.tagspeech_asr (results/<run>/<rec>/raw_output.json or excerpt JSONs in
results/<run>_smoke/). Each chunk-local speaker ("c007_2") gets one ERes2NetV2 embedding of its
non-overlapped speech (its segments minus every other segment, concatenated, capped at --max-enroll-s;
falls back to its full segments if < --min-clean-s of clean speech). Speakers with >= --min-embed-s of
audio are clustered by average-linkage agglomerative clustering on cosine similarity with a cannot-link
constraint (two speakers of the same chunk never merge); merging stops when the best admissible pair is
below --threshold (default 0.40, fixed a priori: midpoint of ERes2NetV2 same/different-speaker segment
cosines on this data, results/phase2/reattribute). Speakers with too little audio are attached to the
most similar admissible cluster (or the cluster with highest similarity if none is admissible; without
an embedding: their own singleton). Global labels spk0.. are ordered by total speech.

    .venv/bin/python -m mtasr.e2e.tagspeech_link results/tagspeech_asr__e2e/*/raw_output.json \
        --system-name tagspeech_asr          # writes hyps/<system>/<rec>.jsonl + results/<run>/<rec>/*
    .venv/bin/python -m mtasr.e2e.tagspeech_link results/tagspeech_asr__e2e_smoke/X_300_300s.json
        # excerpt: writes X_300_300s.linked.json next to it
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from mtasr.asr.base import load_audio, SR  # noqa: E402
from mtasr.ensemble.common import union  # noqa: E402


def clean_pieces(seg, others):
    ivs = union([(o["start"], o["end"]) for o in others if o["start"] < seg["end"] and o["end"] > seg["start"]])
    pieces, cur = [], seg["start"]
    for a, b in ivs:
        if a > cur:
            pieces.append((cur, min(a, seg["end"])))
        cur = max(cur, b)
        if cur >= seg["end"]:
            break
    if cur < seg["end"]:
        pieces.append((cur, seg["end"]))
    return [(a, b) for a, b in pieces if b > a]


def enroll_audio(wav, segs, spk, args):
    mine = sorted([s for s in segs if s["speaker"] == spk], key=lambda s: s["start"] - s["end"])
    others = [s for s in segs if s["speaker"] != spk]
    clean = [p for s in mine for p in clean_pieces(s, others)]
    tot_clean = sum(b - a for a, b in clean)
    pieces = clean if tot_clean >= args.min_clean_s else [(s["start"], s["end"]) for s in mine]
    out, tot = [], 0.0
    for a, b in sorted(pieces, key=lambda p: p[0] - p[1]):
        a2, b2 = a, min(b, a + args.max_enroll_s - tot)
        x = wav[int(a2 * SR): int(b2 * SR)]
        if len(x):
            out.append(x)
            tot += len(x) / SR
        if tot >= args.max_enroll_s - 1e-3:
            break
    return (np.concatenate(out) if out else np.zeros(0, np.float32)), tot, tot_clean >= args.min_clean_s


def link(segs, wav, embedder, args):
    spks = sorted({s["speaker"] for s in segs})
    chunk_of = {sp: sp.split("_", 1)[0] for sp in spks}
    info, audios, strong = {}, [], []
    for sp in spks:
        a, tot, clean = enroll_audio(wav, segs, sp, args)
        info[sp] = {"enroll_s": round(tot, 2), "clean": clean}
        if tot >= args.min_embed_s:
            strong.append(sp)
            audios.append(a)
    E = embedder.embed(audios) if audios else np.zeros((0, 192), np.float32)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    emb = {sp: E[i] for i, sp in enumerate(strong)}
    S = E @ E.T
    idx = {sp: i for i, sp in enumerate(strong)}
    clusters = [[sp] for sp in strong]

    def avg(c1, c2):
        return float(np.mean([S[idx[a], idx[b]] for a in c1 for b in c2]))

    def admissible(c1, c2):
        return not ({chunk_of[a] for a in c1} & {chunk_of[b] for b in c2})

    merges = 0
    while True:
        best, pair = -2.0, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if admissible(clusters[i], clusters[j]):
                    v = avg(clusters[i], clusters[j])
                    if v > best:
                        best, pair = v, (i, j)
        if pair is None or best < args.threshold:
            break
        i, j = pair
        clusters[i] += clusters[j]
        del clusters[j]
        merges += 1
    label = {}
    for k, c in enumerate(clusters):
        for sp in c:
            label[sp] = k
    weak = [sp for sp in spks if sp not in emb]
    n_weak_attached = 0
    for sp in weak:  # short speakers: embed what there is (if any) and attach
        a, tot, _ = enroll_audio(wav, segs, sp, args)
        if tot < 0.2 or not clusters:
            clusters.append([sp])
            label[sp] = len(clusters) - 1
            continue
        e = embedder.embed([a])[0]
        e = e / (np.linalg.norm(e) + 1e-9)
        sims = [(float(np.mean([e @ emb[x] for x in c if x in emb])) if any(x in emb for x in c) else -2.0,
                 admissible(c, [sp]), k) for k, c in enumerate(clusters)]
        cand = [t for t in sims if t[1]] or sims
        v, _, k = max(cand)
        clusters[k].append(sp)
        label[sp] = k
        n_weak_attached += 1
    dur = defaultdict(float)
    for s in segs:
        dur[label[s["speaker"]]] += s["end"] - s["start"]
    order = {k: f"spk{r}" for r, k in enumerate(sorted(dur, key=lambda k: -dur[k]))}
    out = [dict(s, local_speaker=s["speaker"], speaker=order[label[s["speaker"]]]) for s in segs]
    meta = {"n_local_speakers": len(spks), "n_strong": len(strong), "n_weak": len(weak),
            "n_weak_attached": n_weak_attached, "merges": merges, "n_global_speakers": len(order),
            "global_speech_s": {order[k]: round(v, 1) for k, v in dur.items()},
            "local_to_global": {sp: order[label[sp]] for sp in spks}, "local_info": info}
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="+")
    ap.add_argument("--system-name", default="tagspeech_asr")
    ap.add_argument("--hyps", default=None, help="default hyps/<system-name>")
    ap.add_argument("--embedder", default="eres2netv2_zh")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=0.40)
    ap.add_argument("--max-enroll-s", type=float, default=30.0)
    ap.add_argument("--min-clean-s", type=float, default=1.0)
    ap.add_argument("--min-embed-s", type=float, default=1.0)
    ap.add_argument("--suffix", default="linked", help="excerpt mode output suffix")
    ap.add_argument("--no-hyps", action="store_true")
    args = ap.parse_args(argv)
    from mtasr.speaker.embedding import get_embedder
    embedder = get_embedder(args.embedder, device=args.device)
    hyps_dir = Path(args.hyps) if args.hyps else PROJECT_ROOT / "hyps" / args.system_name
    for p in map(Path, args.raw):
        r = json.loads(p.read_text("utf-8"))
        t0 = time.time()
        wav = load_audio(r["audio"])
        segs = [s for s in r["segments"] if s["end"] > s["start"] and s["text"]]
        linked, meta = link(segs, wav, embedder, args)
        meta.update({"embedder": args.embedder, "threshold": args.threshold, "max_enroll_s": args.max_enroll_s,
                     "min_clean_s": args.min_clean_s, "min_embed_s": args.min_embed_s,
                     "n_dropped_empty_or_zero_dur": len(r["segments"]) - len(segs),
                     "link_wall_s": round(time.time() - t0, 1)})
        print(f"[link] {r['file_id']}: {meta['n_local_speakers']} local -> {meta['n_global_speakers']} global "
              f"speakers ({meta['n_weak']} weak) in {meta['link_wall_s']}s", flush=True)
        r2 = dict(r, segments=linked, speaker_ids="global (tagspeech_link)", link=meta)
        if r.get("offset_s", 0.0) or "_smoke" in str(p.parent):
            outp = p.with_suffix(f".{args.suffix}.json")
            outp.write_text(json.dumps(r2, ensure_ascii=False, indent=1), "utf-8")
            continue
        from mtasr.pipeline import write_outputs
        from mtasr.segments import Segment
        fdir = p.parent
        (fdir / "linked_output.json").write_text(json.dumps(r2, ensure_ascii=False, indent=1), "utf-8")
        objs = [Segment(s["start"], s["end"], s["speaker"], s["text"]) for s in linked]
        cfg = r["config"]
        rmeta = {"diarizer": args.system_name, "asr": args.system_name, "separator": "none",
                 "num_speakers_mode": "auto", "ref": None, "file_id": r["file_id"], "audio": r["audio"],
                 "model_id": cfg["model_id"], "revision": cfg["revision"], "auden_commit": cfg["auden_commit"],
                 "dtype": cfg["dtype_llm"], "chunk_s": cfg["chunk_s"], "snap_s": cfg["snap_s"],
                 "decoding": cfg["decoding"], "timestamp_source": "model (chunk-relative + chunk offset)",
                 "speaker_linking": meta, "n_hyp_speakers": meta["n_global_speakers"], "n_segments_asr": len(objs),
                 "generated_tokens": r["generated_tokens"], "prompt_tokens": r["prompt_tokens"],
                 "n_chunks": r["n_chunks"], "n_hit_max_new_tokens": r["n_hit_max_new_tokens"],
                 "n_repetition_stops": r["n_repetition_stops"], "audio_dur_s": round(r["audio_dur_s"], 2),
                 "time_asr_s": round(r["wall_s"], 2), "time_total_s": round(r["wall_s"] + meta["link_wall_s"], 2),
                 "wall_time_s": round(r["wall_s"], 2), "peak_vram_gb": round(r["peak_vram_gb"], 2),
                 "transformers": cfg["transformers"], "torch": cfg["torch"]}
        write_outputs(fdir, r["file_id"], objs, objs, rmeta)
        if not args.no_hyps:
            hyps_dir.mkdir(parents=True, exist_ok=True)
            prov = {"model_id": cfg["model_id"], "revision": cfg["revision"], "dtype": cfg["dtype_llm"],
                    "chunk_s": cfg["chunk_s"], "decoding": cfg["decoding"], "run_name": fdir.parent.name,
                    "timestamp_source": "model (chunk-relative + chunk offset)",
                    "speaker_linking": f"{args.embedder} avg-linkage cannot-link thr={args.threshold}",
                    "confidence": "exp(mean token log-prob) of the whole chunk"}
            with open(hyps_dir / f"{r['session']}_{r['device']}.jsonl", "w", encoding="utf-8") as f:
                for s in sorted(linked, key=lambda x: (x["start"], x["end"], x["speaker"])):
                    f.write(json.dumps({"session": r["session"], "device": r["device"], "speaker": s["speaker"],
                                        "start": s["start"], "end": s["end"], "text": s["text"],
                                        "confidence": s["confidence"], "system": args.system_name,
                                        "provenance": prov}, ensure_ascii=False) + "\n")
        print(f"[link] wrote {fdir}", flush=True)


if __name__ == "__main__":
    main()
