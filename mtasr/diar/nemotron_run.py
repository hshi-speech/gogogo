"""nvidia/Nemotron-3-Diarization worker (Transformers-native, transformers>=5.27).

Runs ONE recording per process (GPU etiquette) and writes the shared diar_guided layout:
  results/phase2/diar_guided/rttm/<model>/<rec>.rttm
  results/phase2/diar_guided/frames/<model>/<rec>.npz   (t0, hop, probs [T,K] float32, speakers [K])

Modes
  offline : whole recording in one forward; the model chunks internally with the card's offline
            config (CHUNK_LEN 340, RIGHT_CONTEXT 40, FIFO 40, SPKCACHE 264, UPDATE 300; 30.4 s latency).
            model dir name: nemotron3
  stream  : card's Transformers streaming loop, processor.set_streaming_mode(<latency mode>),
            default "low_latency" (CHUNK 9, RIGHT_CONTEXT 4, FIFO 264, SPKCACHE 264; 1.04 s).
            model dir name: nemotron3_stream

Binarisation = the card's processor.extract_speaker_dict rule (sigmoid > 0.5, no smoothing / min-dur).
Only output channels that are active at least once are kept (labels spk<channel>, arrival order).
Env: envs/nemotron_diar/venv.  Usage:
  python -m mtasr.diar.nemotron_run --rec 20260909-1_D1 --mode offline
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from mtasr.data import WAV16_ROOT, PROJECT_ROOT

MODEL_ID = "nvidia/Nemotron-3-Diarization"
OUT_ROOT = PROJECT_ROOT / "results" / "phase2" / "diar_guided"
HOP = 0.01  # logits are at the spectrogram frame rate (10 ms)


def load_wav16(rec: str) -> np.ndarray:
    sess, mic = rec.rsplit("_", 1)
    wav, sr = sf.read(str(WAV16_ROOT / sess / f"{mic}.wav"), dtype="float32", always_2d=False)
    assert sr == 16000, sr
    if wav.ndim == 2:
        wav = wav.mean(1)
    return wav


def run_offline(model, processor, audio):
    sr = processor.feature_extractor.sampling_rate
    inputs = processor(audio, sampling_rate=sr).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits
    return logits[0].float().cpu()


def run_stream(model, processor, audio, mode):
    processor.set_streaming_mode(mode)
    sr = processor.feature_extractor.sampling_rate

    def gen():  # verbatim structure of the model-card streaming loop
        yield processor(audio[: processor.num_samples_first_audio_chunk], sampling_rate=sr,
                        is_streaming=True, is_first_audio_chunk=True)
        mel_idx = processor.num_mel_frames_per_step
        st = processor.audio_chunk_start(mel_idx)
        while (en := st + processor.num_samples_per_audio_chunk) <= audio.shape[0]:
            yield processor(audio[st:en], sampling_rate=sr, is_streaming=True, is_first_audio_chunk=False)
            mel_idx += processor.num_mel_frames_per_step
            st = processor.audio_chunk_start(mel_idx)
        yield processor(audio[st:], sampling_rate=sr, is_streaming=True, is_first_audio_chunk=False,
                        is_last_audio_chunk=True)

    cache, out = None, []
    with torch.inference_mode():
        for inp in gen():
            inp = inp.to(model.device, dtype=model.dtype)
            o = model(**inp, speaker_cache=cache)
            out.append(o.logits[0].float().cpu())
            cache = o.speaker_cache
    return torch.cat(out, 0)


def to_segments(active: np.ndarray, hop: float):
    """active [T,K] bool -> list of (start, end, k)."""
    segs = []
    pad = np.zeros((1, active.shape[1]), dtype=np.int8)
    d = np.diff(np.concatenate([pad, active.astype(np.int8), pad]), axis=0)
    for k in range(active.shape[1]):
        st = np.nonzero(d[:, k] == 1)[0]
        en = np.nonzero(d[:, k] == -1)[0]
        segs += [(round(s * hop, 2), round(e * hop, 2), k) for s, e in zip(st, en)]
    return sorted(segs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--mode", choices=["offline", "stream"], default="offline")
    ap.add_argument("--stream-mode", default="low_latency")
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    name = a.model_name or ("nemotron3" if a.mode == "offline" else "nemotron3_stream")
    rttm = OUT_ROOT / "rttm" / name / f"{a.rec}.rttm"
    npz = OUT_ROOT / "frames" / name / f"{a.rec}.npz"
    if rttm.exists() and npz.exists():
        print(f"[skip] {name} {a.rec} cached")
        return
    rttm.parent.mkdir(parents=True, exist_ok=True)
    npz.parent.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    import transformers
    t_load = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioFrameClassification.from_pretrained(MODEL_ID).to("cuda").eval()
    audio = load_wav16(a.rec)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    logits = run_offline(model, processor, audio) if a.mode == "offline" else \
        run_stream(model, processor, audio, a.stream_mode)
    torch.cuda.synchronize()
    t_inf = time.time() - t0
    probs_all = torch.sigmoid(logits).numpy().astype(np.float32)  # [T, 8]
    n_exp = int(np.ceil(len(audio) / 160))
    active_all = probs_all > a.threshold
    keep = [k for k in range(probs_all.shape[1]) if active_all[:, k].any()]
    speakers = np.array([f"spk{k}" for k in keep])
    probs = probs_all[:, keep]
    segs = to_segments(active_all[:, keep], HOP)
    with open(rttm, "w") as f:
        for s, e, k in segs:
            f.write(f"SPEAKER {a.rec} 1 {s:.2f} {e - s:.2f} <NA> <NA> {speakers[k]} <NA> <NA>\n")
    np.savez_compressed(npz, t0=np.float64(0.0), hop=np.float64(HOP), probs=probs, speakers=speakers)
    meta = {"model": MODEL_ID, "name": name, "rec": a.rec, "mode": a.mode,
            "stream_mode": a.stream_mode if a.mode == "stream" else None,
            "threshold": a.threshold, "transformers": transformers.__version__, "torch": torch.__version__,
            "audio_s": len(audio) / 16000, "frames": int(probs_all.shape[0]), "frames_expected": n_exp,
            "n_channels_active": len(keep), "channels_active": keep, "n_segments": len(segs),
            "inference_s": round(t_inf, 2), "load_s": round(t0 - t_load, 2),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    (npz.parent / f"{a.rec}.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
