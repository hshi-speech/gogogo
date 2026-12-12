"""DiariZen worker (runs in envs/diarizen/venv, NOT the main .venv).

One recording per process. Writes, for each variant:
  results/phase2/diar_guided/rttm/<variant>/<rec>.rttm
  results/phase2/diar_guided/frames/<variant>/<rec>.npz   keys: t0 (s, centre of frame 0), hop (s),
      probs (float32 [T, K] = binarised per-speaker activity after clustering + count-constrained
      reconstruction, exactly what the RTTM is made of), agg (float32 [T, K] aggregated clustered local
      EEND activations before top-`count` binarisation, un-normalised overlap-add of binary powerset
      decisions), count (int8 [T] instantaneous speaker count), speakers (K labels, = RTTM labels)
  results/phase2/diar_guided/meta/<variant>/<rec>.json  timing / memory / clustering facts

Variants: diarizen_v2 (default VBx clustering of the HF config) and diarizen_v2_nmoss (speaker count
constrained to the number of distinct speakers in MOSS's own hypothesis for that recording; VBx ignores
min/max clusters, so: AHC init with criterion=maxclust at N followed by VBx; if VBx prunes to != N,
pyannote AgglomerativeClustering(centroid) with num_clusters=N on the same embeddings). The segmentation
and embedding passes are shared between variants (computed once per recording).

    envs/diarizen/venv/bin/python mtasr/diar/diarizen_run.py 20260909-6_D1 [--batch 8] [--max-gb 6]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# pyannote 3.1 / lightning checkpoints pickle TorchVersion etc.; torch>=2.6 defaults to weights_only=True.
# Trusted HF checkpoints (BUT-FIT DiariZen, pyannote WeSpeaker) -> restore the pre-2.6 default for this process.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "phase2" / "diar_guided"
WAV16 = ROOT / "data" / "ear1_16k"
REPO = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"


def gpu_free_gb():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().splitlines()[0]
    u, t = (float(x) for x in o.split(","))
    return (t - u) / 1024


def moss_nspk(rec):
    spk = set()
    with open(ROOT / "hyps" / "moss_transcribe_diarize" / f"{rec}.jsonl") as f:
        for line in f:
            spk.add(json.loads(line)["speaker"])
    return len(spk)


def outputs(variant, rec):
    return (OUT / "rttm" / variant / f"{rec}.rttm", OUT / "frames" / variant / f"{rec}.npz",
            OUT / "meta" / variant / f"{rec}.json")


def write_variant(variant, rec, pipe, segmentations, hard_clusters, count, extra):
    from pyannote.audio.utils.signal import Binarize
    count = count.__class__(np.minimum(count.data, pipe.max_speakers).astype(np.int8), count.sliding_window)
    inactive = np.sum(segmentations.data, axis=1) == 0
    hc = hard_clusters.copy()
    hc[inactive] = -2
    disc, act = pipe.reconstruct(segmentations, hc, count)
    ann = Binarize(onset=0.5, offset=0.5, min_duration_on=0.0, min_duration_off=0.0)(disc)
    K = disc.data.shape[1]
    labels = [f"spk{k:02d}" for k in range(K)]
    rttm, frames, meta = outputs(variant, rec)
    for p in (rttm, frames, meta):
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(rttm, "w") as f:
        for seg, _, lab in ann.itertracks(yield_label=True):
            f.write(f"SPEAKER {rec} 1 {seg.start:.3f} {seg.duration:.3f} <NA> <NA> {labels[int(lab)]} <NA> <NA>\n")
    sw = disc.sliding_window
    cnt = count.crop(disc.extent, return_data=True) if hasattr(count, "crop") else count.data
    cnt = np.asarray(cnt).reshape(-1)[: disc.data.shape[0]].astype(np.int8)
    np.savez(frames, t0=np.float64(sw[0].middle), hop=np.float64(sw.step), probs=disc.data.astype(np.float32),
             agg=np.nan_to_num(act.data[:, :K]).astype(np.float32), count=cnt, speakers=np.array(labels))
    active = sorted({str(l) for l in ann.labels()})
    meta.write_text(json.dumps({"variant": variant, "rec": rec, "n_speakers_rttm": len(active), "K_frames": K,
                                "speech_s": round(float(ann.get_timeline().support().duration()), 1), **extra},
                               indent=1))
    print(f"[diarizen] {variant} {rec}: {len(active)} speakers, K={K}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-gb", type=float, default=6.0)
    ap.add_argument("--need-free-gb", type=float, default=8.0)
    ap.add_argument("--variants", default="diarizen_v2,diarizen_v2_nmoss")
    a = ap.parse_args()
    variants = [v for v in a.variants.split(",") if not all(p.exists() for p in outputs(v, a.rec)[:2])]
    if not variants:
        print(f"[diarizen] {a.rec}: cached, skip")
        return
    while gpu_free_gb() < a.need_free_gb:
        print(f"[diarizen] GPU free {gpu_free_gb():.1f} GB < {a.need_free_gb} GB; waiting 60 s", flush=True)
        time.sleep(60)
    import torch
    import toml
    from huggingface_hub import snapshot_download, hf_hub_download
    from diarizen.pipelines.inference import DiariZenPipeline
    from scipy.ndimage import median_filter
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30)))
    hub = Path(snapshot_download(REPO))
    emb_model = hf_hub_download("pyannote/wespeaker-voxceleb-resnet34-LM", "pytorch_model.bin")
    cfg = toml.load(hub / "config.toml")
    cfg["inference"]["args"]["batch_size"] = a.batch
    t_load = time.time()
    pipe = DiariZenPipeline(diarizen_hub=hub, embedding_model=emb_model, config_parse=cfg)
    t_load = time.time() - t_load

    import soundfile as sf
    wav, sr = sf.read(str(WAV16 / a.rec.split("_")[0] / f"{a.rec.split('_')[1]}.wav"), dtype="float32", always_2d=True)
    assert sr == 16000
    waveform = torch.from_numpy(wav[:, 0][None])
    audio = {"waveform": waveform, "sample_rate": sr}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    seg = pipe.get_segmentations(audio, soft=False)
    if pipe.apply_median_filtering:
        seg.data = median_filter(seg.data, size=(1, 11, 1), mode="reflect")
    count = pipe.speaker_count(seg, pipe._segmentation.model._receptive_field, warm_up=(0.0, 0.0))
    t_seg = time.time() - t0
    t1 = time.time()
    emb = pipe.get_embeddings(audio, seg, exclude_overlap=pipe.embedding_exclude_overlap)
    t_emb = time.time() - t1
    peak = torch.cuda.max_memory_allocated() / 2**30
    common = {"model": REPO, "hub_snapshot": hub.name, "batch_size": a.batch, "load_s": round(t_load, 1),
              "seg_s": round(t_seg, 1), "emb_s": round(t_emb, 1), "peak_GB": round(peak, 2),
              "audio_s": round(wav.shape[0] / sr, 1), "torch": torch.__version__}
    for v in variants:
        t2 = time.time()
        extra = dict(common)
        if v == "diarizen_v2":
            hc, _, _ = pipe.clustering(embeddings=emb, segmentations=seg, min_clusters=pipe.min_speakers,
                                       max_clusters=pipe.max_speakers)
            extra["clustering"] = "VBx (HF config: AHC distance 0.6, Fa 0.07, Fb 0.8)"
        elif v == "diarizen_v2_nmoss":
            N = moss_nspk(a.rec)
            extra["N_moss"] = N
            old = (pipe.clustering.ahc_criterion, pipe.clustering.ahc_threshold)
            pipe.clustering.ahc_criterion, pipe.clustering.ahc_threshold = "maxclust", N
            hc, _, _ = pipe.clustering(embeddings=emb, segmentations=seg)
            pipe.clustering.ahc_criterion, pipe.clustering.ahc_threshold = old
            n_got = int(hc.max()) + 1
            extra["clustering"] = f"AHC maxclust={N} + VBx -> {n_got} clusters"
            if n_got != N:
                from pyannote.audio.pipelines.clustering import AgglomerativeClustering
                ahc = AgglomerativeClustering(metric="cosine")
                ahc.instantiate({"method": "centroid", "min_cluster_size": 13, "threshold": 0.7})
                hc, _, _ = ahc(embeddings=emb, segmentations=seg, num_clusters=N)
                extra["clustering"] += f"; != N, fallback pyannote AHC(centroid, num_clusters={N}) -> {int(hc.max()) + 1}"
        else:
            raise SystemExit(f"unknown variant {v}")
        extra["cluster_s"] = round(time.time() - t2, 1)
        write_variant(v, a.rec, pipe, seg, hc, count, extra)


if __name__ == "__main__":
    main()
