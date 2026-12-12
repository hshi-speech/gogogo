"""CAM++ speaker embeddings (iic/speech_campplus_sv_zh-cn_16k-common, 192-d).

We use the ModelScope CAMPPlus network directly (not the pipeline) so we get raw
embeddings and can batch equal-length inputs on the GPU. Embeddings are
L2-normalised, so cosine == dot product. Published EER threshold ~0.31 cosine.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Sequence

import numpy as np

from ..segments import Segment

log = logging.getLogger("mtasr")
SR = 16000
MODEL_ID = "iic/speech_campplus_sv_zh-cn_16k-common"
MIN_SAMPLES = int(0.3 * SR)  # shorter inputs are tiled to this length


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity; works for vectors or [n,d] x [m,d] -> [n,m]."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    an = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)
    bn = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-9)
    if an.ndim == 1 and bn.ndim == 1:
        return float(an @ bn)
    return np.atleast_2d(an) @ np.atleast_2d(bn).T


class SpeakerEmbedder:
    dim = 192

    def __init__(self, model: str = MODEL_ID, device: str = "cuda", max_batch: int = 64):
        import torch
        from modelscope.hub.snapshot_download import snapshot_download
        from modelscope.models.audio.sv.DTDNN import CAMPPlus
        local = model if os.path.isdir(model) else snapshot_download(model)
        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        net = CAMPPlus(80, 192)
        sd = torch.load(os.path.join(local, "campplus_cn_common.bin"), map_location="cpu")
        net.load_state_dict(sd, strict=True)
        self.net = net.to(self.device).eval()
        self.max_batch = max_batch

    def _fbank(self, wav):
        import torchaudio.compliance.kaldi as kaldi
        f = kaldi.fbank(wav.unsqueeze(0), num_mel_bins=80, sample_frequency=SR, dither=0.0)
        return f - f.mean(dim=0, keepdim=True)

    def embed(self, wavs: Sequence[np.ndarray], sr: int = SR) -> np.ndarray:
        """list of 1-D float arrays -> [n,192] L2-normalised embeddings.
        Inputs of identical length are batched together."""
        torch = self.torch
        assert sr == SR, "CAM++ expects 16 kHz"
        out = np.zeros((len(wavs), self.dim), dtype=np.float32)
        prepped = []
        for w in wavs:
            w = np.asarray(w, dtype=np.float32).reshape(-1)
            if len(w) < MIN_SAMPLES:  # tile very short inputs
                w = np.tile(w, int(np.ceil(MIN_SAMPLES / max(len(w), 1)))) if len(w) else np.zeros(MIN_SAMPLES, np.float32)
            prepped.append(w)
        groups: Dict[int, List[int]] = {}
        for i, w in enumerate(prepped):
            groups.setdefault(len(w), []).append(i)
        with torch.inference_mode():
            for L, idx in groups.items():
                for b in range(0, len(idx), self.max_batch):
                    ids = idx[b:b + self.max_batch]
                    x = torch.from_numpy(np.stack([prepped[i] for i in ids])).to(self.device)
                    feats = torch.stack([self._fbank(xi) for xi in x])
                    e = self.net(feats).float()
                    e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
                    out[ids] = e
        return out


def _near_other(seg: Segment, others: List[Segment], margin: float) -> bool:
    for o in others:
        if o.start < seg.end + margin and o.end > seg.start - margin:
            return True
    return False


def build_enrollments(wav: np.ndarray, segments: List[Segment], embedder: SpeakerEmbedder,
                      max_total_s: float = 30.0, margin: float = 0.3, sr: int = SR):
    """Per hypothesised speaker: concatenate that speaker's longest 'clean' segments
    (no other speaker within ``margin`` s) up to ``max_total_s`` and embed.
    Falls back to the longest segments if a speaker has no clean segment.
    Returns (enrollment_embeddings: dict spk->[192], info: dict)."""
    by_spk: Dict[str, List[Segment]] = {}
    for s in segments:
        by_spk.setdefault(s.speaker, []).append(s)
    spks = sorted(by_spk)
    audios, info = [], {}
    for spk in spks:
        mine = sorted(by_spk[spk], key=lambda s: -s.dur)
        others = [s for s in segments if s.speaker != spk]
        clean = [s for s in mine if not _near_other(s, others, margin)]
        used_fallback = not clean
        pool = clean or mine
        pieces, tot = [], 0.0
        for s in pool:
            a = wav[int(s.start * sr):int(s.end * sr)]
            if tot + len(a) / sr > max_total_s:
                a = a[:int((max_total_s - tot) * sr)]
            if len(a) == 0:
                continue
            pieces.append(a)
            tot += len(a) / sr
            if tot >= max_total_s - 1e-3:
                break
        audios.append(np.concatenate(pieces) if pieces else np.zeros(sr, np.float32))
        info[spk] = {"enroll_s": round(tot, 2), "n_clean_segments": len(clean),
                     "n_segments": len(mine), "fallback": used_fallback}
    embs = embedder.embed(audios, sr) if audios else np.zeros((0, 192), np.float32)
    enroll = {spk: embs[i] for i, spk in enumerate(spks)}
    cm = cosine(embs, embs) if len(spks) else np.zeros((0, 0))
    matrix = {a: {b: round(float(cm[i, j]), 3) for j, b in enumerate(spks)} for i, a in enumerate(spks)}
    offd = [cm[i, j] for i in range(len(spks)) for j in range(len(spks)) if i < j]
    log.info("enrollments: %s; pairwise cosine (off-diag) %s", info,
             [round(float(x), 3) for x in offd])
    return enroll, {"speakers": info, "cosine_matrix": matrix, "enroll_audio": dict(zip(spks, audios))}


# ---------------------------------------------------------------------------
# Multiple embedding backends behind one interface:
#   emb = get_embedder("campplus_zh" | "eres2netv2_zh" | "wespeaker_resnet34lm" | "ecapa_voxceleb")
#   emb.embed(list_of_16k_float_arrays) -> [n, dim] L2-normalised
# ``SpeakerEmbedder`` above is the CAM++ backend (kept for backward compatibility).
# ---------------------------------------------------------------------------
class _BatchedEmbedder:
    """Shared batching logic: group equal-length inputs, tile very short ones."""
    dim = 0
    name = "base"

    def __init__(self, device: str = "cuda", max_batch: int = 64):
        import torch
        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_batch = max_batch

    def _forward(self, x):  # x: torch [B, T] float on self.device -> [B, dim]
        raise NotImplementedError

    def embed(self, wavs: Sequence[np.ndarray], sr: int = SR) -> np.ndarray:
        torch = self.torch
        assert sr == SR, f"{self.name} expects 16 kHz"
        out = np.zeros((len(wavs), self.dim), dtype=np.float32)
        prepped = []
        for w in wavs:
            w = np.asarray(w, dtype=np.float32).reshape(-1)
            if len(w) < MIN_SAMPLES:
                w = np.tile(w, int(np.ceil(MIN_SAMPLES / max(len(w), 1)))) if len(w) else np.zeros(MIN_SAMPLES, np.float32)
            prepped.append(w)
        groups: Dict[int, List[int]] = {}
        for i, w in enumerate(prepped):
            groups.setdefault(len(w), []).append(i)
        with torch.inference_mode():
            for L, idx in groups.items():
                for b in range(0, len(idx), self.max_batch):
                    ids = idx[b:b + self.max_batch]
                    x = torch.from_numpy(np.stack([prepped[i] for i in ids])).to(self.device)
                    e = self._forward(x).float().reshape(len(ids), -1)
                    out[ids] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
        return out


def _kaldi_fbank_cmn(torch, x):
    import torchaudio.compliance.kaldi as kaldi
    feats = []
    for xi in x:
        f = kaldi.fbank(xi.unsqueeze(0), num_mel_bins=80, sample_frequency=SR, dither=0.0)
        feats.append(f - f.mean(dim=0, keepdim=True))
    return torch.stack(feats)


class CampplusEmbedder(_BatchedEmbedder):
    """CAM++ zh-cn common (ModelScope iic/speech_campplus_sv_zh-cn_16k-common), 192-d."""
    name, dim = "campplus_zh", 192

    def __init__(self, device="cuda", max_batch=64, **kw):
        self._inner = SpeakerEmbedder(device=device, max_batch=max_batch)
        self.torch, self.device, self.max_batch = self._inner.torch, self._inner.device, max_batch

    def embed(self, wavs, sr=SR):
        return self._inner.embed(wavs, sr)


class ERes2NetV2Embedder(_BatchedEmbedder):
    """3D-Speaker ERes2NetV2 zh-cn common (iic/speech_eres2netv2_sv_zh-cn_16k-common), 192-d.
    Network built directly from modelscope.models.audio.sv.ERes2NetV2 (same fbank+CMN as the
    ModelScope pipeline)."""
    name, dim = "eres2netv2_zh", 192
    MODEL_ID = "iic/speech_eres2netv2_sv_zh-cn_16k-common"

    def __init__(self, model=MODEL_ID, device="cuda", max_batch=64, **kw):
        super().__init__(device, max_batch)
        import json as _json
        from modelscope.hub.snapshot_download import snapshot_download
        from modelscope.models.audio.sv.ERes2NetV2 import ERes2NetV2
        local = model if os.path.isdir(model) else snapshot_download(
            model, ignore_file_pattern=[r".*\.png", r".*\.jpg", r"examples/.*", r".*\.onnx"])
        cfg = _json.load(open(os.path.join(local, "configuration.json")))["model"]
        mc = cfg["model_config"]
        net = ERes2NetV2(embed_dim=mc["embed_dim"], baseWidth=mc["baseWidth"], scale=mc["scale"],
                         expansion=mc["expansion"])
        sd = self.torch.load(os.path.join(local, cfg["pretrained_model"]), map_location="cpu")
        net.load_state_dict(sd, strict=True)
        self.net = net.to(self.device).eval()
        self.dim = mc["embed_dim"]

    def _forward(self, x):
        return self.net(_kaldi_fbank_cmn(self.torch, x))


class WeSpeakerResNet34Embedder(_BatchedEmbedder):
    """pyannote/wespeaker-voxceleb-resnet34-LM (pyannote.audio Model; fbank inside), 256-d."""
    name, dim = "wespeaker_resnet34lm", 256
    MODEL_ID = "pyannote/wespeaker-voxceleb-resnet34-LM"

    def __init__(self, model=MODEL_ID, device="cuda", max_batch=64, **kw):
        super().__init__(device, max_batch)
        from pyannote.audio import Model
        self.net = Model.from_pretrained(model).to(self.device).eval()
        self.dim = int(self.net.dimension)

    def _forward(self, x):
        return self.net(x.unsqueeze(1))


class EcapaVoxcelebEmbedder(_BatchedEmbedder):
    """speechbrain/spkrec-ecapa-voxceleb (EncoderClassifier.encode_batch), 192-d."""
    name, dim = "ecapa_voxceleb", 192
    MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"

    def __init__(self, model=MODEL_ID, device="cuda", max_batch=64, **kw):
        super().__init__(device, max_batch)
        import torchaudio
        if not hasattr(torchaudio, "list_audio_backends"):
            # torchaudio>=2.9 removed it; speechbrain 1.0.x calls it at import time.
            torchaudio.list_audio_backends = lambda: ["soundfile"]
        from speechbrain.inference.speaker import EncoderClassifier
        self.net = EncoderClassifier.from_hparams(
            source=model, savedir=os.path.expanduser("~/.cache/speechbrain/spkrec-ecapa-voxceleb"),
            run_opts={"device": str(self.device)})
        self.net.eval()

    def _forward(self, x):
        return self.net.encode_batch(x).squeeze(1)


EMBEDDERS = {
    "campplus_zh": CampplusEmbedder,
    "eres2netv2_zh": ERes2NetV2Embedder,
    "wespeaker_resnet34lm": WeSpeakerResNet34Embedder,
    "ecapa_voxceleb": EcapaVoxcelebEmbedder,
}


def get_embedder(name: str = "campplus_zh", **kw) -> _BatchedEmbedder:
    if name not in EMBEDDERS:
        raise KeyError(f"unknown embedder {name!r}; choose from {sorted(EMBEDDERS)}")
    return EMBEDDERS[name](**kw)
