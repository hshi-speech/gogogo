"""Acoustic views of a whole recording (16 kHz mono), cached as
data/frontend/<view>/<session>/<device>.wav (float32 WAV) + <device>.meta.json.

Each device is processed independently (only that device's audio is read).

views
  peaknorm            peak -> -1 dBFS
  lufs23              integrated loudness -> -23 LUFS (pyloudnorm, BS.1770)
  frcrn_se16k         ClearerVoice FRCRN_SE_16K on the 16 kHz input
  mossformergan_se16k ClearerVoice MossFormerGAN_SE_16K on the 16 kHz input
  mossformer2_se48k   ClearerVoice MossFormer2_SE_48K on the ORIGINAL 48 kHz file, soxr VHQ -> 16 kHz
  frcrn_mix50         0.5*x + 0.5*FRCRN(x) (lag-compensated by cross-correlation)
  wpe10 / wpe20       nara_wpe single-channel WPE, STFT 512/128, taps 10/20, delay 3, 3 iterations
  wpe10_blk30         (extra) as wpe10 but filter statistics per 30 s block (whole-file WPE was ~identity)
  --- R3-F near-identity TTA views (same length, lag 0, 16 kHz) ---
  gain_m6             peaknorm then -6 dB
  gain_p6             lufs23 then +6 dB, hard clip at -0.1 dBFS (clipped sample count in meta)
  noise40             x + white Gaussian noise at 40 dB SNR w.r.t. the recording RMS (numpy default_rng seed 0)
  wpe10_blk60         as wpe10_blk30 with 60 s blocks
  lufs20              integrated loudness -> -20 LUFS (same code path as lufs23)
  ss2                 MossFormer2_SS_16K (mtasr.separation, 8 s windows / 1 s overlap stitching)
                      -> <device>.s1.wav, <device>.s2.wav
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from ..data import PROJECT_ROOT

log = logging.getLogger("frontend")
SR = 16000
FE_ROOT = PROJECT_ROOT / "data" / "frontend"
IN16 = PROJECT_ROOT / "data" / "ear1_16k"
ORIG = PROJECT_ROOT / "ear1"
VIEWS = ["peaknorm", "lufs23", "frcrn_se16k", "mossformergan_se16k", "mossformer2_se48k",
         "frcrn_mix50", "wpe10", "wpe20", "ss2", "wpe10_blk30",
         "gain_m6", "gain_p6", "noise40", "wpe10_blk60", "lufs20"]
TTA_R3F = ["gain_m6", "gain_p6", "noise40", "wpe10_blk60", "lufs20"]


def input_path(session, device):
    return IN16 / session / f"{device}.wav"


def orig_path(session, device):
    d = ORIG / session
    for p in d.iterdir():
        if p.stem == device and p.suffix.lower() == ".wav":
            return p
    raise FileNotFoundError(f"no original wav for {session} {device}")


def out_paths(view, session, device):
    d = FE_ROOT / view / session
    if view == "ss2":
        return [d / f"{device}.s1.wav", d / f"{device}.s2.wav"]
    return [d / f"{device}.wav"]


def meta_path(view, session, device):
    return FE_ROOT / view / session / f"{device}.meta.json"


def load16(session, device):
    x, sr = sf.read(str(input_path(session, device)), dtype="float32")
    assert sr == SR and x.ndim == 1
    return x


def fix_length(y, n):
    """Trim / zero-pad to n samples. Returns (y, n_diff) with n_diff = len(y_in) - n."""
    d = len(y) - n
    if d > 0:
        y = y[:n]
    elif d < 0:
        y = np.pad(y, (0, -d))
    return np.ascontiguousarray(y, dtype=np.float32), int(d)


def estimate_lag(x, y, max_lag=2000, seg_s=60.0, n_seg=5):
    """Lag (samples) of y relative to x maximising cross-correlation, median over a few
    high-energy segments. Positive lag = y is delayed."""
    from scipy.signal import correlate
    L = int(seg_s * SR)
    n = min(len(x), len(y))
    starts = np.linspace(0, max(0, n - L - 1), n_seg + 2)[1:-1].astype(int)
    lags, peaks = [], []
    for st in starts:
        a = x[st:st + L].astype(np.float64)
        b = y[st:st + L].astype(np.float64)
        c = correlate(b, a, mode="full", method="fft")
        mid = len(a) - 1
        w = c[mid - max_lag: mid + max_lag + 1]
        k = int(np.argmax(np.abs(w)))
        lags.append(k - max_lag)
        peaks.append(float(np.abs(w[k]) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
    return int(np.median(lags)), lags, peaks


def shift(y, lag):
    """Undo a delay of `lag` samples (positive = y late)."""
    if lag > 0:
        return np.concatenate([y[lag:], np.zeros(lag, y.dtype)])
    if lag < 0:
        return np.concatenate([np.zeros(-lag, y.dtype), y[:lag]])
    return y


def level_stats(y):
    y = np.asarray(y, dtype=np.float64)
    rms = float(np.sqrt((y ** 2).mean() + 1e-20))
    peak = float(np.abs(y).max())
    return {"rms_dbfs": round(20 * np.log10(rms + 1e-12), 2),
            "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
            "dur_s": round(len(y) / SR, 3), "n_samples": int(len(y))}


# ---------------------------------------------------------------- ClearerVoice SE
_CV_CACHE = {}


def clearvoice_model(name):
    if name in _CV_CACHE:
        return _CV_CACHE[name]
    from huggingface_hub import snapshot_download
    from clearvoice.network_wrapper import network_wrapper
    import clearvoice.networks as N
    ck = snapshot_download(f"alibabasglab/{name}")
    nw = network_wrapper()
    nw.model_name = name
    nw.load_args_se()
    args = nw.args
    args.task = "speech_enhancement"
    args.network = name
    args.checkpoint_dir = ck
    cls = getattr(N, f"CLS_{name}")
    m = cls(args)
    _CV_CACHE.clear()  # keep one model resident
    _CV_CACHE[name] = m
    return m


def clearvoice_enhance(name, x):
    import torch
    from clearvoice.utils.decode import decode_one_audio
    m = clearvoice_model(name)
    with torch.inference_mode():
        y = decode_one_audio(m.model, m.device, np.asarray(x, dtype=np.float32)[None], m.args)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    return y, {"model": f"alibabasglab/{name}", "decode_window_s": m.args.decode_window,
               "one_time_decode_length_s": m.args.one_time_decode_length}


# ---------------------------------------------------------------- WPE
def wpe_dereverb(x, taps, delay=3, iterations=3, size=512, shift_=128):
    from nara_wpe.wpe import wpe
    from nara_wpe.utils import stft, istft
    Y = stft(x[None].astype(np.float64), size=size, shift=shift_)  # (1, T, F)
    Y = Y.transpose(2, 0, 1)  # (F, D=1, T)
    Z = wpe(Y, taps=taps, delay=delay, iterations=iterations, statistics_mode="full")
    z = istft(Z.transpose(1, 2, 0), size=size, shift=shift_)[0]
    return z.astype(np.float32), {"impl": "nara_wpe.wpe.wpe (numpy)", "stft_size": size,
                                  "stft_shift": shift_, "taps": taps, "delay": delay,
                                  "iterations": iterations, "statistics_mode": "full (whole file)"}


def wpe_blockwise(x, taps, block_s=30.0, ovl_s=1.0, **kw):
    """WPE with filter statistics re-estimated per block (block_s, ovl_s crossfade)."""
    B, O = int(block_s * SR), int(ovl_s * SR)
    out = np.zeros(len(x), np.float32)
    st = 0
    while st < len(x):
        a = max(0, st - O)
        en = min(len(x), st + B)
        z, info = wpe_dereverb(x[a:en], taps, **kw)
        z = z[:en - a]
        if len(z) < en - a:
            z = np.pad(z, (0, en - a - len(z)))
        if a < st:  # crossfade over [a, st)
            f = np.linspace(0, 1, st - a, dtype=np.float32)
            out[a:st] = out[a:st] * (1 - f) + z[:st - a] * f
        out[st:en] = z[st - a:]
        st = en
    info = dict(info, statistics_mode=f"per block ({block_s:g} s blocks, {ovl_s:g} s crossfade)")
    return out, info


# ---------------------------------------------------------------- level views
def _peaknorm(x):
    g = 10 ** (-1 / 20) / (np.abs(x).max() + 1e-12)
    return x * g, {"target_peak_dbfs": -1.0, "gain_db": round(20 * np.log10(g), 2)}


def _lufs(x, target):
    import pyloudnorm as pyln
    meter = pyln.Meter(SR)
    L = meter.integrated_loudness(x.astype(np.float64))
    g = 10 ** ((target - L) / 20)
    return x * g, {"target_lufs": target, "input_lufs": round(float(L), 2), "gain_db": round(20 * np.log10(g), 2),
                   "meter": "pyloudnorm BS.1770-4"}


# ---------------------------------------------------------------- driver
def build(view, session, device, force=False):
    outs = out_paths(view, session, device)
    mp = meta_path(view, session, device)
    if not force and all(p.exists() for p in outs) and mp.exists():
        return json.loads(mp.read_text())
    import torch
    x = load16(session, device)
    n = len(x)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    params, extra = {}, {}
    src = str(input_path(session, device))
    if view == "peaknorm":
        y, params = _peaknorm(x)
        ys = [y]
    elif view in ("lufs23", "lufs20"):
        y, params = _lufs(x, -23.0 if view == "lufs23" else -20.0)
        ys = [y]
    elif view == "gain_m6":
        y, params = _peaknorm(x)
        g2 = 10 ** (-6 / 20)
        ys = [y * g2]
        params = dict(params, extra_gain_db=-6.0, total_gain_db=round(params["gain_db"] - 6.0, 2),
                      chain="peaknorm(-1 dBFS) then -6 dB")
    elif view == "gain_p6":
        y, params = _lufs(x, -23.0)
        y = y.astype(np.float64) * 10 ** (6 / 20)
        lim = 10 ** (-0.1 / 20)
        n_clip = int((np.abs(y) > lim).sum())
        ys = [np.clip(y, -lim, lim).astype(np.float32)]
        params = dict(params, extra_gain_db=6.0, total_gain_db=round(params["gain_db"] + 6.0, 2),
                      limiter="hard clip at -0.1 dBFS", clip_level_linear=round(lim, 6),
                      n_clipped_samples=n_clip, frac_clipped=n_clip / len(y),
                      chain="lufs23 then +6 dB then hard clip")
    elif view == "noise40":
        seed, snr = 0, 40.0
        rms = float(np.sqrt((x.astype(np.float64) ** 2).mean()))
        sd = rms * 10 ** (-snr / 20)
        rng = np.random.default_rng(seed)
        ys = [(x.astype(np.float64) + rng.standard_normal(len(x)) * sd).astype(np.float32)]
        params = {"noise": "white Gaussian", "snr_db": snr, "snr_reference": "whole-recording RMS",
                  "signal_rms_dbfs": round(20 * np.log10(rms + 1e-12), 2),
                  "noise_rms_dbfs": round(20 * np.log10(sd + 1e-12), 2),
                  "rng": "numpy.random.default_rng", "seed": seed}
    elif view in ("frcrn_se16k", "mossformergan_se16k"):
        name = {"frcrn_se16k": "FRCRN_SE_16K", "mossformergan_se16k": "MossFormerGAN_SE_16K"}[view]
        y, params = clearvoice_enhance(name, x)
        ys = [y]
    elif view == "mossformer2_se48k":
        import soxr
        op = orig_path(session, device)
        src = str(op)
        x48, sr48 = sf.read(str(op), dtype="float32")
        if x48.ndim > 1:
            x48 = x48.mean(axis=1)
        assert sr48 == 48000, sr48
        y48, params = clearvoice_enhance("MossFormer2_SE_48K", x48)
        y = soxr.resample(y48.astype(np.float64), 48000, SR, quality="VHQ").astype(np.float32)
        params["resampler"] = "soxr VHQ 48k->16k"
        params["input_48k"] = str(op)
        ys = [y]
    elif view == "frcrn_mix50":
        fr = build("frcrn_se16k", session, device)
        y_se, _ = sf.read(out_paths("frcrn_se16k", session, device)[0], dtype="float32")
        y_se, _ = fix_length(y_se, n)
        lag = fr.get("lag_samples", 0)  # frcrn view is already lag-compensated (see below)
        ys = [0.5 * x + 0.5 * y_se]
        params = {"mix": "0.5*x + 0.5*frcrn_se16k(x)", "frcrn_lag_compensated_samples": lag}
    elif view in ("wpe10_blk30", "wpe10_blk60"):
        y, params = wpe_blockwise(x, taps=10, block_s=30.0 if view == "wpe10_blk30" else 60.0)
        ys = [y]
    elif view in ("wpe10", "wpe20"):
        y, params = wpe_dereverb(x, taps=10 if view == "wpe10" else 20)
        ys = [y]
    elif view == "ss2":
        from ..separation.mossformer2 import MossFormer2SS16K
        sep = MossFormer2SS16K()
        est = sep.separate_array(x, SR)
        ys = [est[0], est[1]]
        params = {"model": "alibabasglab/MossFormer2_SS_16K", "win_s": 8.0, "ovl_s": 1.0,
                  "stitching": "mtasr.separation.chunking.separate_chunked (LS scale, perm by overlap corr, "
                               "crossfade, global RMS match)"}
        del sep
    else:
        raise ValueError(view)
    proc = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    fixed, diffs = [], []
    for y in ys:
        y, d = fix_length(np.asarray(y, dtype=np.float32), n)
        fixed.append(y)
        diffs.append(d)
    # processing delay check (single-stream views): cross-correlation against the input
    lag_info = {}
    if view not in ("ss2", "peaknorm", "lufs23"):
        lag, lags, peaks = estimate_lag(x, fixed[0])
        lag_info = {"lag_samples_est": lag, "lags_per_segment": lags, "xcorr_peaks": [round(p, 3) for p in peaks]}
        if lag != 0 and view != "frcrn_mix50":
            fixed[0] = shift(fixed[0], lag)
            lag_info["compensated"] = True
            lag2, _, _ = estimate_lag(x, fixed[0])
            lag_info["lag_after_compensation"] = lag2
        extra["lag_samples"] = lag if view != "frcrn_mix50" else 0
    if view in TTA_R3F:  # whole-signal Pearson correlation with the input (near-identity check)
        a, b = x.astype(np.float64), fixed[0].astype(np.float64)
        extra["corr_with_input"] = round(float(np.corrcoef(a, b)[0, 1]), 6)
    for p, y in zip(outs, fixed):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.wav")
        sf.write(str(tmp), y, SR, subtype="FLOAT")
        tmp.replace(p)
    meta = {"view": view, "session": session, "device": device, "source_audio": src,
            "input_16k": str(input_path(session, device)), "outputs": [str(p) for p in outs],
            "params": params, "proc_time_s": round(proc, 2), "peak_vram_gb": round(peak_vram, 2),
            "input_level": level_stats(x), "output_level": [level_stats(y) for y in fixed],
            "length_diff_samples_before_fix": diffs, "length_fixed": any(d != 0 for d in diffs),
            "xcorr_lag": lag_info, **extra}
    mp.write_text(json.dumps(meta, indent=1, default=float))
    log.info("%s %s %s: %.1fs, peak %.2f GB, len diff %s, lag %s", view, session, device, proc, peak_vram,
             diffs, lag_info.get("lag_samples_est"))
    return meta
