"""PixIT joint diarization + separation: pyannote/speech-separation-ami-1.0 (pyannote.audio >= 3.3).

The pipeline returns ``(diarization, sources)``; ``sources`` is a SlidingWindowFeature with
``data`` of shape [T, n_speakers] (16 kHz waveforms, peak-normalised, zeroed outside each
speaker's activity +- asr_collar). Column i corresponds to ``diarization.labels()[i]``:
verified in pyannote/audio/pipelines/speech_separation.py (SpeechSeparation.apply, pyannote.audio
4.2.0), which renames the integer cluster labels to SPEAKER_xx and then re-orders
``sources.data[:, [inverse_mapping[label] for label in diarization.labels()]]``. We also check
it empirically on every file (energy of each column inside vs outside each label's turns; see
``self.last_info["mapping_check"]``).

``separated_asr=True`` (CLI: ``--diarizer pixit --primary-source separated``) makes the pipeline
transcribe each segment from its speaker's separated source instead of the mixture; the source
segment is rescaled to the RMS of the mixture segment first.

If the whole file does not fit in memory, it is processed in overlapping chunks; chunk speakers
are linked to global speakers by Hungarian matching of their activity in the overlap region
(no re-clustering) and turns / sources are cut at the middle of each overlap.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

from .base import Diarizer
from .pyannote31 import load_pipeline, to_segments
from ..segments import Segment

log = logging.getLogger("mtasr")
SR = 16000


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, MemoryError) or "out of memory" in str(e).lower() or \
        type(e).__name__ == "OutOfMemoryError"


def _sources_array(sources, n_samples: int) -> np.ndarray:
    """SlidingWindowFeature [T', n] -> np.float32 [n_samples, n] indexed by absolute sample."""
    data = np.asarray(sources.data, dtype=np.float32)
    sw = sources.sliding_window
    off = int(round((sw[0].middle - sw.step / 2) * SR))  # first sample's start time
    out = np.zeros((n_samples, data.shape[1]), np.float32)
    a, b = max(0, off), min(n_samples, off + len(data))
    if b > a:
        out[a:b] = data[a - off:b - off]
    return out


def mapping_check(segs: List[Segment], labels: List[str], src: np.ndarray) -> Dict:
    """For every label: column with the highest in/out energy ratio, should be its own column."""
    res, ok = {}, True
    n = len(src)
    for j, lab in enumerate(labels):
        m = np.zeros(n, bool)
        for s in segs:
            if s.speaker == lab:
                m[int(s.start * SR):int(s.end * SR)] = True
        if not m.any() or m.all():
            continue
        r = [float((src[m, k] ** 2).mean() / ((src[~m, k] ** 2).mean() + 1e-12)) for k in range(src.shape[1])]
        best = int(np.argmax(r))
        ok &= best == j
        res[lab] = {"column": j, "best_column": best, "ratio_own": round(r[j], 2),
                    "ratio_best_other": round(max([x for k, x in enumerate(r) if k != j], default=0.0), 2)}
    return {"all_match": bool(ok), "per_label": res}


class PixITDiarizer(Diarizer):
    name = "pixit"

    def __init__(self, model: str = "pyannote/speech-separation-ami-1.0", device: str = "cuda",
                 separated_asr: bool = False, chunk_s: Optional[float] = None,
                 chunk_overlap_s: float = 60.0, **kw):
        self.pipe = load_pipeline(model, device)
        self.separated_asr = separated_asr
        self.chunk_s = chunk_s              # None: whole file, fall back to 300 s chunks on OOM
        self.chunk_overlap_s = chunk_overlap_s
        self.sources: Optional[np.ndarray] = None   # [T, n_speakers] for the last diarized file
        self.source_index: Dict[str, int] = {}      # speaker label -> column of self.sources
        self.last_info: Dict = {}

    # ------------------------------------------------------------------ diarization
    def _apply(self, wav: np.ndarray, num_speakers, as_max: bool = False):
        import torch
        kw = {("max_speakers" if as_max else "num_speakers"): int(num_speakers)} if num_speakers else {}
        out = self.pipe({"waveform": torch.from_numpy(wav[None].copy()), "sample_rate": SR}, **kw)
        dia, sources = out[0], out[1]
        dia = getattr(dia, "speaker_diarization", dia)
        labels = list(dia.labels())
        segs = to_segments(dia)
        src = _sources_array(sources, len(wav)) if sources is not None else np.zeros((len(wav), 0), np.float32)
        return segs, labels, src

    def diarize(self, wav_16k_path: str, num_speakers: Optional[int] = None) -> List[Segment]:
        import torch
        from ..asr.base import load_audio
        wav = load_audio(wav_16k_path)
        info = {"chunked": False}
        if self.chunk_s is None:
            try:
                segs, labels, src = self._apply(wav, num_speakers)
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e):
                    raise
                log.warning("PixIT OOM on the whole file (%s); falling back to 300 s chunks", e)
                torch.cuda.empty_cache()
                segs, labels, src, info = self._chunked(wav, num_speakers, 300.0)
        else:
            segs, labels, src, info = self._chunked(wav, num_speakers, self.chunk_s)
        self.sources = src
        self.source_index = {lab: j for j, lab in enumerate(labels)}
        info["mapping_check"] = mapping_check(segs, labels, src)
        info["labels"] = labels
        self.last_info = info
        log.info("PixIT: %d speakers, column<->label energy check all_match=%s",
                 len(labels), info["mapping_check"]["all_match"])
        return segs

    def _chunked(self, wav, num_speakers, chunk_s):
        """Overlapping chunks; link chunk speakers to global ones in the overlap (Hungarian)."""
        from scipy.optimize import linear_sum_assignment
        n, L, O = len(wav), int(chunk_s * SR), int(self.chunk_overlap_s * SR)
        starts = list(range(0, max(1, n - O), L - O))
        g_segs: List[Segment] = []
        g_src = np.zeros((n, 0), np.float32)
        prev = None  # (segs in absolute time with global labels, chunk end sample)
        n_glob = 0
        for ci, a in enumerate(starts):
            b = min(n, a + L)
            # a chunk may contain fewer speakers than the file: oracle count -> max_speakers
            segs, labels, src = self._apply(wav[a:b], num_speakers, as_max=True)
            segs = [Segment(s.start + a / SR, s.end + a / SR, s.speaker) for s in segs]
            # cut point between this chunk and the previous one: middle of their overlap
            cut_lo = a + (prev[1] - a) // 2 if prev is not None else 0
            mapping = {}
            if prev is not None and labels:
                ov_a, ov_b = a, prev[1]
                frames = np.arange(ov_a, ov_b, int(0.01 * SR)) / SR
                def act(sg, lab):
                    m = np.zeros(len(frames), bool)
                    for s in sg:
                        if s.speaker == lab:
                            m |= (frames >= s.start) & (frames < s.end)
                    return m
                glabs = sorted({s.speaker for s in prev[0]})
                C = np.array([[float((act(prev[0], g) & act(segs, l)).sum()) * 0.01 for g in glabs]
                              for l in labels]) if glabs else np.zeros((len(labels), 0))
                if C.size:
                    r, c = linear_sum_assignment(-C)
                    for i, j in zip(r, c):
                        if C[i, j] >= 0.5:          # >= 0.5 s co-activity in the overlap
                            mapping[labels[i]] = glabs[j]
            for lab in labels:
                if lab not in mapping:
                    mapping[lab] = f"SPEAKER_{n_glob:02d}"
                    n_glob += 1
                    g_src = np.concatenate([g_src, np.zeros((n, 1), np.float32)], axis=1)
            # truncate the previous chunk's contribution at cut_lo and add this chunk from cut_lo
            g_segs = [Segment(s.start, min(s.end, cut_lo / SR), s.speaker) for s in g_segs if s.start < cut_lo / SR]
            g_segs += [Segment(max(s.start, cut_lo / SR), s.end, mapping[s.speaker]) for s in segs
                       if s.end > cut_lo / SR]
            col = {f"SPEAKER_{k:02d}": k for k in range(n_glob)}
            g_src[cut_lo:] = 0.0
            for j, lab in enumerate(labels):
                g_src[cut_lo:b, col[mapping[lab]]] = src[cut_lo - a:b - a, j]
            prev = ([Segment(s.start, s.end, mapping[s.speaker]) for s in segs], b)
        labels = [f"SPEAKER_{k:02d}" for k in range(n_glob)]
        return g_segs, labels, g_src, {"chunked": True, "chunk_s": chunk_s,
                                       "chunk_overlap_s": self.chunk_overlap_s, "n_chunks": len(starts)}

    # ------------------------------------------------------------------ ASR on separated sources
    def transcribe_separated(self, wav_16k_path: str, segments: List[Segment], asr) -> List[Segment]:
        """ASR of each segment on its speaker's separated source, RMS-matched to the mixture."""
        from ..asr.base import load_audio
        mix = load_audio(wav_16k_path)
        arrays, idx = [], []
        n_fallback = 0
        for i, s in enumerate(segments):
            a, b = max(0, int(round(s.start * SR))), min(len(mix), int(round(s.end * SR)))
            if b - a < int(0.1 * SR):
                continue
            m = mix[a:b]
            j = self.source_index.get(s.speaker)
            if j is None or self.sources is None or j >= self.sources.shape[1]:
                x, n_fallback = m, n_fallback + 1
            else:
                x = self.sources[a:b, j].astype(np.float32)
                rx = float(np.sqrt((x.astype(np.float64) ** 2).mean()))
                if rx < 1e-8:
                    x, n_fallback = m, n_fallback + 1
                else:
                    x = x * (float(np.sqrt((m.astype(np.float64) ** 2).mean())) / rx)
            arrays.append(np.ascontiguousarray(x, dtype=np.float32))
            idx.append(i)
        texts = asr.transcribe_arrays(arrays) if arrays else []
        out = [Segment(s.start, s.end, s.speaker, "") for s in segments]
        for i, t in zip(idx, texts):
            out[i].text = (t or "").strip()
        self.last_info["separated_asr_fallback_to_mixture"] = n_fallback
        return out
