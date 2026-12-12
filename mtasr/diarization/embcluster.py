"""VAD + sliding-window speaker embeddings + clustering diarizer (no overlap handling).

fsmn-vad (damo/speech_fsmn_vad_zh-cn-16k-common-pytorch) -> speech regions ->
1.5 s windows with 0.75 s hop inside each region (the last window is aligned to the
region end; regions shorter than one window form a single window) -> L2-normalised
embeddings from a configurable backend (mtasr.speaker.embedding.EMBEDDERS; default
eres2netv2_zh, the winner of scripts/embedding_bakeoff.py) -> clustering:
  * num_speakers given: agglomerative (cosine, average linkage) with that k
  (``cluster="spectral"``: spectral clustering on a row-pruned cosine affinity instead,
   with oracle k or k from the eigengap -- added because average linkage with oracle k
   degenerates into outlier singletons on full-recording windows)
  * otherwise:          agglomerative with distance threshold ``dist_thr`` (default 0.7,
                        the setting with the smallest k error for eres2netv2_zh in the
                        bake-off), then clusters holding < ``min_cluster_frac`` of the windows
                        are absorbed into the nearest remaining cluster (centroid cosine)
-> every window owns the span between the midpoints to its neighbours' centres ->
consecutive same-cluster spans are merged into segments.
The estimated k (raw and after absorption) is kept in ``self.last_info``.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from .base import Diarizer
from ..segments import Segment

log = logging.getLogger("mtasr")
SR = 16000
VAD_MODEL = "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch"


def make_windows(regions, win=1.5, hop=0.75):
    """regions: [(start, end)] seconds -> list of (region_idx, w_start, w_end)."""
    out = []
    for ri, (a, b) in enumerate(regions):
        if b - a <= win:
            out.append((ri, a, b))
            continue
        t = a
        while t + win <= b + 1e-6:
            out.append((ri, t, t + win))
            t += hop
        if out[-1][2] < b - 1e-3:  # align a last window to the region end
            out.append((ri, b - win, b))
    return out


def windows_to_segments(regions, wins, labels) -> List[Segment]:
    segs = []
    for ri, (a, b) in enumerate(regions):
        idx = [i for i, w in enumerate(wins) if w[0] == ri]
        centers = [(wins[i][1] + wins[i][2]) / 2 for i in idx]
        for j, i in enumerate(idx):
            st = a if j == 0 else (centers[j - 1] + centers[j]) / 2
            en = b if j == len(idx) - 1 else (centers[j] + centers[j + 1]) / 2
            spk = f"spk{int(labels[i])}"
            if segs and segs[-1].speaker == spk and abs(segs[-1].end - st) < 1e-6:
                segs[-1].end = en
            else:
                segs.append(Segment(st, en, spk))
    return segs


def absorb_small(E, labels, min_frac):
    labels = labels.copy()
    n = len(labels)
    while True:
        ids, cnt = np.unique(labels, return_counts=True)
        small = ids[cnt < max(1, min_frac * n)]
        big = ids[cnt >= max(1, min_frac * n)]
        if len(small) == 0 or len(big) == 0:
            return labels
        cents = np.stack([E[labels == c].mean(0) for c in big])
        cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9
        for c in small:
            m = labels == c
            labels[m] = big[np.argmax(E[m] @ cents.T, axis=1)]


def pruned_affinity(E, p_keep):
    n = len(E)
    A = np.clip(E @ E.T, 0, None)
    keep = max(2, int(np.ceil(p_keep * n)))
    P = np.zeros_like(A)
    top = np.argsort(-A, axis=1)[:, :keep]
    rows = np.arange(n)[:, None]
    P[rows, top] = A[rows, top]
    return 0.5 * (P + P.T)


def spectral_cluster(E, k=None, p_keep=0.1, kmax=10):
    """Spectral clustering on a row-pruned cosine affinity; k from the eigengap if not given."""
    from scipy.linalg import eigh
    from sklearn.cluster import KMeans
    A = pruned_affinity(E, p_keep)
    d = A.sum(1)
    dinv = 1 / np.sqrt(np.maximum(d, 1e-9))
    L = np.eye(len(E)) - dinv[:, None] * A * dinv[None, :]
    ev, U = eigh(L)
    est = int(np.argmax(np.diff(ev[:kmax + 1])) + 1)
    k = int(k) if k else est
    X = U[:, :k]
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X), est


class EmbClusterDiarizer(Diarizer):
    name = "embcluster"

    def __init__(self, embedder: str = "eres2netv2_zh", dist_thr: float = 0.7,
                 min_cluster_frac: float = 0.02, win: float = 1.5, hop: float = 0.75,
                 vad_model: str = VAD_MODEL, device: str = "cuda", cluster: str = "agglo",
                 p_keep: float = 0.1, **kw):
        from funasr import AutoModel
        from ..speaker.embedding import get_embedder
        self.vad = AutoModel(model=vad_model, device=device, disable_update=True,
                             disable_pbar=True, log_level="ERROR")
        self.emb = get_embedder(embedder, device=device)
        self.embedder_name = embedder
        self.dist_thr, self.min_cluster_frac = dist_thr, min_cluster_frac
        self.win, self.hop = win, hop
        self.cluster, self.p_keep = cluster, p_keep
        self.last_info = {}

    def diarize(self, wav_16k_path: str, num_speakers: Optional[int] = None) -> List[Segment]:
        from sklearn.cluster import AgglomerativeClustering
        from ..asr.base import load_audio
        wav = load_audio(wav_16k_path)
        res = self.vad.generate(input=wav, disable_pbar=True)
        regions = [(a / 1000.0, b / 1000.0) for a, b in res[0]["value"] if b > a]
        wins = make_windows(regions, self.win, self.hop)
        if not wins:
            return []
        E = self.emb.embed([wav[int(a * SR):int(b * SR)] for _, a, b in wins])
        info = {"embedder": self.embedder_name, "n_regions": len(regions), "n_windows": len(wins),
                "vad_speech_s": round(sum(b - a for a, b in regions), 1)}
        if len(wins) < 2:
            labels = np.zeros(len(wins), int)
        elif self.cluster == "spectral":
            labels, est = spectral_cluster(E, int(num_speakers) if num_speakers else None, self.p_keep)
            info.update(mode="spectral_oracle_k" if num_speakers else "spectral_eigengap",
                        p_keep=self.p_keep, est_k_eigengap=est, k=int(len(set(labels))))
        elif num_speakers:
            k = min(int(num_speakers), len(wins))
            labels = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(E)
            info.update(mode="oracle_k", k=k)
        else:
            labels = AgglomerativeClustering(n_clusters=None, distance_threshold=self.dist_thr,
                                             metric="cosine", linkage="average").fit_predict(E)
            info.update(mode="threshold", dist_thr=self.dist_thr, est_k_raw=int(len(set(labels))))
            if self.min_cluster_frac > 0:
                labels = absorb_small(E, labels, self.min_cluster_frac)
            info["est_k"] = int(len(set(labels)))
        info["cluster_sizes"] = sorted(np.unique(labels, return_counts=True)[1].tolist(), reverse=True)
        self.last_info = info
        log.info("embcluster: %s", info)
        return windows_to_segments(regions, wins, labels)
