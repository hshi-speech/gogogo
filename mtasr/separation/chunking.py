"""Window-based separation of inputs longer than a model's comfortable length.

``separate_chunked(fn, wav)``: split into windows of <= ``win_s`` (default 8 s) with
``ovl_s`` (default 1 s) overlap, separate each window with ``fn(chunk)->[K,t]``,
fix the stream scale per window by least squares against the mixture (separation
models are scale-invariant), resolve the permutation between consecutive windows by
maximising correlation on the overlapping region, overlap-add with a linear
crossfade, and finally rescale all streams by one global gain so that the RMS of the
sum of the streams equals the input RMS.
"""
from __future__ import annotations

import itertools
from typing import Callable

import numpy as np

SR = 16000


def _ls_scale(mix: np.ndarray, est: np.ndarray) -> np.ndarray:
    """Per-stream gains a minimising ||mix - sum_k a_k est_k||^2 (polarity follows mix)."""
    A = est.T.astype(np.float64)  # [t,K]
    try:
        a, *_ = np.linalg.lstsq(A, mix.astype(np.float64), rcond=None)
    except np.linalg.LinAlgError:
        a = np.ones(est.shape[0])
    # guard against degenerate solutions: fall back to rms matching
    bad = ~np.isfinite(a) | (np.abs(a) < 1e-6)
    if bad.any():
        r = np.sqrt((mix ** 2).mean() + 1e-12) / (np.sqrt((est ** 2).mean(axis=1)) + 1e-9)
        a = np.where(bad, r, a)
    return (est * a[:, None]).astype(np.float32)


def best_permutation(prev: np.ndarray, cur: np.ndarray):
    """prev, cur: [K,t] on the same samples. Return perm p so that cur[p] aligns with prev."""
    K = prev.shape[0]

    def nc(x, y):
        return float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
    best, best_s = tuple(range(K)), -np.inf
    for p in itertools.permutations(range(K)):
        s = sum(nc(prev[k], cur[p[k]]) for k in range(K))
        if s > best_s:
            best, best_s = p, s
    return list(best)


def separate_chunked(fn: Callable[[np.ndarray], np.ndarray], wav: np.ndarray, sr: int = SR,
                     win_s: float = 8.0, ovl_s: float = 1.0) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    T = len(wav)
    win, ovl = int(win_s * sr), int(ovl_s * sr)
    if T <= win:
        starts = [0]
    else:
        hop = win - ovl
        starts = list(range(0, T - win, hop)) + [T - win]
        starts = sorted(set(starts))
    out = None
    prev_end = 0
    for i, st in enumerate(starts):
        en = min(T, st + win)
        chunk = wav[st:en]
        est = np.asarray(fn(chunk), dtype=np.float32)
        if est.shape[1] != len(chunk):  # some models pad
            est = est[:, :len(chunk)] if est.shape[1] > len(chunk) else np.pad(est, ((0, 0), (0, len(chunk) - est.shape[1])))
        est = _ls_scale(chunk, est)
        if out is None:
            out = np.zeros((est.shape[0], T), dtype=np.float32)
            out[:, st:en] = est
        else:
            o = prev_end - st  # overlap length with previous window
            if o > 0:
                perm = best_permutation(out[:, st:prev_end], est[:, :o])
                est = est[perm]
                fade = np.linspace(0.0, 1.0, o, dtype=np.float32)
                out[:, st:prev_end] = out[:, st:prev_end] * (1 - fade) + est[:, :o] * fade
                out[:, prev_end:en] = est[:, o:]
            else:
                out[:, st:en] = est
        prev_end = en
    rms_in = np.sqrt((wav ** 2).mean() + 1e-12)
    rms_sum = np.sqrt((out.sum(axis=0) ** 2).mean() + 1e-12)
    return out * (rms_in / rms_sum)
