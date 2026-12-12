"""reattr2 (R2-F grid, LOSO families, adopted config `split+A-raw-cos-m0.05`) on an arbitrary MOSS anchor.

reattr2.py hard-codes the greedy anchor (reattribute.ANCHOR) and its embedding caches. This wrapper re-points
the module (anchor(), EMB_OLD, EMB_NEW) to a per-anchor cache directory and reuses reattr2's grid / pipeline /
LOSO (reattr_sens.loso_shared) / scoring (p2score) unchanged. Nothing in reattr2.py is modified.

Per-anchor cache layout: results/phase2/reattr2/emb_anchor/<anchor>/<model>/<key>.npz.
ERes2NetV2 and ERes2Net-aug entries are symlinks to the variant_ens caches (same segment layout, sig-checked):
  reattribute/emb/eres2netv2_zh/<anchor>__<key>.npz   (variant_ens embed)
  reattr2/emb/eres2net_aug_zh/<anchor>__<key>.npz     (written here, same code path as variant_ens.embed_aug)
CAM++, WeSpeaker, ECAPA and turn re-embeddings are written directly (reattr2.embed_segments_model / embed_turns).

    .venv/bin/python -m mtasr.ensemble.reattr2_anchor embed-aug --systems moss__beam2,moss__sampleT0.7_s0,...
    .venv/bin/python -m mtasr.ensemble.reattr2_anchor embed --anchor moss__beam2      # C/W/V + turns
    .venv/bin/python -m mtasr.ensemble.reattr2_anchor run --anchor moss__beam2 --prefix moss-reattr2-beam2
    .venv/bin/python -m mtasr.ensemble.reattr2_anchor run --anchor moss_transcribe_diarize --prefix - # repro check
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import reattr2 as R
from . import reattribute as RA
from . import reattr_sens as RS
from . import p2score as P
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, split_recording, write_jsonl
from .common import write_json

GREEDY = "moss_transcribe_diarize"
ROOT = R.OUT / "emb_anchor"
GPU_CAP_GB = 2.5


def _sig(hyps):
    return [[h.start, h.end, h.speaker] for h in hyps]


def configure(anchor):
    """Re-point reattr2 / reattr_sens / reattribute at `anchor`."""
    def anc(key):
        return read_jsonl(HYPS_ROOT / anchor / f"{key}.jsonl")
    for m in (R, RA, RS):
        m.anchor = anc
        m.ANCHOR = anchor
    R._C.clear(); R._TC.clear(); R._SPLIT.clear()
    if anchor == GREEDY:
        return
    d = ROOT / anchor
    R.EMB_OLD = d
    R.EMB_NEW = d
    links = {"eres2netv2_zh": RA.EMB / "eres2netv2_zh", "eres2net_aug_zh": R.OUT / "emb" / "eres2net_aug_zh"}
    for model, src_dir in links.items():
        (d / model).mkdir(parents=True, exist_ok=True)
        for key in recordings():
            src = src_dir / f"{anchor}__{key}.npz"
            dst = d / model / f"{key}.npz"
            if src.exists() and not dst.exists():
                dst.symlink_to(src.resolve())
    # CAM++ for a non-greedy anchor lives in the per-anchor dir too (EMB_OLD == d)


def _cap_gpu():
    import torch
    R._wait_gpu(GPU_CAP_GB + 0.6)
    torch.cuda.set_per_process_memory_fraction(GPU_CAP_GB * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    torch.cuda.reset_peak_memory_stats()


def embed_aug(systems, max_batch=4):
    """ERes2Net-aug per-segment embeddings for MOSS variant systems, variant_ens layout
    (reattr2/emb/eres2net_aug_zh/<system>__<key>.npz); same code as variant_ens.embed_aug."""
    import torch, gc
    from ..asr.base import load_audio, SR
    from ..data import WAV16_ROOT
    from .reattribute import MIN_S, nonovl_pieces
    A = R.OUT / "emb" / "eres2net_aug_zh"
    emb, times = None, {}
    for s in systems:
        for key in recordings():
            hp = HYPS_ROOT / s / f"{key}.jsonl"
            if not hp.exists():
                continue
            hyps = read_jsonl(hp)
            sig = _sig(hyps)
            p = A / f"{s}__{key}.npz"
            if p.exists() and json.loads(str(np.load(p, allow_pickle=False)["sig"])) == sig:
                continue
            if emb is None:
                _cap_gpu()
                emb = R.ERes2NetAugEmbedder(device="cuda", max_batch=max_batch)
            sess, dev = split_recording(key)
            wav = load_audio(str(WAV16_ROOT / sess / f"{dev}.wav"))
            full_idx, full_w, no_idx, no_w = [], [], [], []
            for i, h in enumerate(hyps):
                if h.end - h.start >= MIN_S:
                    full_idx.append(i)
                    full_w.append(wav[int(h.start * SR):int(h.end * SR)])
                pcs = nonovl_pieces(hyps, i)
                if sum(b - a for a, b in pcs) >= MIN_S:
                    no_idx.append(i)
                    no_w.append(np.concatenate([wav[int(a * SR):int(b * SR)] for a, b in pcs]))
            t0 = time.time()
            ef, en = emb.embed(full_w), emb.embed(no_w)
            dt = time.time() - t0
            F = np.full((len(hyps), 192), np.nan, np.float32)
            N = np.full((len(hyps), 192), np.nan, np.float32)
            F[full_idx] = ef
            N[no_idx] = en
            nonovl_s = np.array([sum(b - a for a, b in nonovl_pieces(hyps, i)) for i in range(len(hyps))], np.float32)
            np.savez(p, full=F, nonovl=N, nonovl_s=nonovl_s, sig=json.dumps(sig))
            times[f"eres2net_aug_zh/{s}/{key}"] = round(dt, 1)
            print(f"[r2a-aug] {s} {key}: {len(full_idx)}/{len(no_idx)} in {dt:.1f}s peak alloc "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GB",
                  flush=True)
            torch.cuda.empty_cache()
    if emb is not None:
        times["_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        times["_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        del emb
        gc.collect(); torch.cuda.empty_cache()
    return times


def embed_anchor(anchor):
    """CAM++ / WeSpeaker / ECAPA segment embeddings and ERes2NetV2 turn re-embeddings for `anchor`."""
    configure(anchor)
    import torch
    _cap_gpu()
    log = {}
    for model in ("campplus_zh", "wespeaker_resnet34lm", "ecapa_voxceleb"):
        t = time.time()
        times, peak = R.embed_segments_model(model)
        log[model] = {"per_recording_s": times, "wall_s": round(time.time() - t, 1), "peak_GB": round(peak, 2)}
    t = time.time()
    times, peak = R.embed_turns()
    log["turns_eres2netv2_zh"] = {"per_recording_s": times, "wall_s": round(time.time() - t, 1), "peak_GB": round(peak, 2)}
    log["_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return log


def families(cfgs, fam):
    """Identical to the family definitions in reattr2.run()."""
    fams = {
        "fuse": [n for n in cfgs if fam[n] == "fuse"],
        "tf1": [n for n in cfgs if fam[n] == "tf1"],
        "fsplit": [n for n in cfgs if fam[n] == "fsplit"],
        "turn": [n for n in cfgs if fam[n] == "turn"],
        "turn-mean": [n for n in cfgs if fam[n] == "turn" and cfgs[n]["pool"] == "mean"],
        "turn-reemb": [n for n in cfgs if fam[n] == "turn" and cfgs[n]["pool"] == "reemb"],
        "turn-hybrid": [n for n in cfgs if fam[n] in ("turn", "turn-fuse") and cfgs[n].get("override")],
        "turn-fuse": [n for n in cfgs if fam[n] == "turn-fuse"],
        "third": [n for n in cfgs if fam[n] == "third"],
        "all": [n for n in cfgs if n != R.cfg_name(dict(margin=None))],
        "posthoc-fuse-raw": [n for n in cfgs if fam[n] == "fuse" and cfgs[n]["tf"] == "raw"],
        "posthoc-fuse-raw-mean": [n for n in cfgs if fam[n] == "fuse" and cfgs[n]["tf"] == "raw" and cfgs[n]["rule"] == "mean"],
        "posthoc-A-only": [n for n in cfgs if tuple(cfgs[n].get("models", ())) == ("eres2net_aug_zh",)],
    }
    return {k: v for k, v in fams.items() if v}


ADOPTED = "split+A-raw-cos-m0.05"


def run(anchor, prefix, out_tag):
    import pandas as pd
    configure(anchor)
    t0 = time.time()
    cfgs, fam = R.build_grid()
    assert ADOPTED in cfgs, f"{ADOPTED} not in grid (aug cache missing?) models={R.available_models()}"
    scores, labs, infos = R.run_grid(cfgs)
    base_members = [n for n in cfgs if fam[n] == "base" and cfgs[n].get("margin") is not None]
    rows, sel_rows, written = [], [], []

    def wr(name, lab_by_key, extra):
        for key, lab in lab_by_key.items():
            hyps = R.anchor(key)
            out = [h.replace(speaker=l, system=name, provenance={"anchor": anchor, "method": "reattr2 (reattr2_anchor)",
                                                                   "orig_speaker": h.speaker, **extra})
                   for h, l in zip(hyps, lab)]
            write_jsonl(out, HYPS_ROOT / name / f"{key}.jsonl")
        written.append(name)
    for f, members in families(cfgs, fam).items():
        for with_base in (False, True):
            if with_base and f == "all":
                continue
            mem = list(dict.fromkeys((base_members if with_base else []) + members))
            sel, cv = RS.loso_shared({n: scores[n] for n in mem}, mem)
            ins = min(mem, key=lambda n: np.mean(list(scores[n].values())))
            tag = f + ("+base" if with_base else "")
            rows.append({"anchor": anchor, "family": tag, "n_configs": len(mem), "LOSO_D1": cv["D1"] * 100,
                         "LOSO_R1": cv["R1"] * 100, "insample_best": ins,
                         "insample_best_D1": np.mean([scores[ins][f"{s}_D1"] for s in SESSIONS]) * 100,
                         "insample_best_R1": np.mean([scores[ins][f"{s}_R1"] for s in SESSIONS]) * 100,
                         "selected": "; ".join(f"{s}:{sel[s]}" for s in SESSIONS)})
            for s in SESSIONS:
                sel_rows.append({"anchor": anchor, "family": tag, "heldout": s, "selected": sel[s],
                                 "cpCER_D1": scores[sel[s]][f"{s}_D1"] * 100, "cpCER_R1": scores[sel[s]][f"{s}_R1"] * 100})
            if prefix and tag in ("third", "posthoc-A-only", "all", "third+base"):
                wr(f"{prefix}__loso-{tag}", {f"{s}_{d}": labs[(sel[s], f"{s}_{d}")] for s in SESSIONS for d in DEVICES},
                   {"selection": "LOSO, params shared across D1/R1, chosen on the other 2 sessions (4 recordings)",
                    "selected_per_heldout": json.dumps(sel)})
    if prefix:
        wr(f"{prefix}__{R.safe(ADOPTED)}", {k: labs[(ADOPTED, k)] for k in recordings()},
           {"cfg_name": ADOPTED, "cfg": json.dumps({**R.DEFAULT, **cfgs[ADOPTED]}, default=str)})
    grid = pd.DataFrame([{"anchor": anchor, "family": fam[n], "config": n, **{k: scores[n][k] * 100 for k in recordings()},
                          **{f"{d}_mean": np.mean([scores[n][f"{s}_{d}"] for s in SESSIONS]) * 100 for d in DEVICES}}
                         for n in cfgs])
    out = R.OUT / out_tag
    out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out / "grid.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "loso_cv.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "loso_selection.csv", index=False)
    write_json(out / "meta.json", {"anchor": anchor, "prefix": prefix, "n_configs": len(cfgs),
                                   "models_available": R.available_models(), "written": written,
                                   "cpu_s": round(time.time() - t0, 1)})
    print(pd.DataFrame(rows)[["family", "LOSO_D1", "LOSO_R1", "insample_best_D1", "insample_best_R1"]].to_string())
    a = grid[grid.config == ADOPTED].iloc[0]
    print(f"[r2a] {anchor} {ADOPTED}: D1 {a.D1_mean:.2f} R1 {a.R1_mean:.2f}", flush=True)
    return grid, pd.DataFrame(rows), written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed-aug", "embed", "run"])
    ap.add_argument("--anchor", default=GREEDY)
    ap.add_argument("--systems", default="")
    ap.add_argument("--prefix", default="-")
    ap.add_argument("--out-tag", default=None)
    a = ap.parse_args()
    if a.cmd == "embed-aug":
        print(json.dumps(embed_aug(a.systems.split(",")), indent=1))
    elif a.cmd == "embed":
        print(json.dumps(embed_anchor(a.anchor), indent=1))
    else:
        run(a.anchor, None if a.prefix == "-" else a.prefix, a.out_tag or f"anchor_{a.anchor}")
