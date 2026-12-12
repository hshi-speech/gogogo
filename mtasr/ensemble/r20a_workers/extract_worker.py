"""R20-A extraction worker: one front-end view on the S crops of one recording.  Runs inside the view's own venv
(no mtasr import):

    envs/spkbeam/venv/bin/python -I extract_worker.py --view spkbeam --in X --out_dir D --meta M
    envs/usef_tse/venv/bin/python -I extract_worker.py --view usef --in X --out_dir D --meta M
    envs/sepformer_whamr/venv/bin/python -I extract_worker.py --view sfwhamr --in X --out_dir D --meta M

Input JSON (written by `mtasr.ensemble.r20a prep`): {"wav": 16 kHz recording, "items": [{"id", "a", "b", "spk"}]
(sample bounds of the ovl_retx crop), "enrol": {spk: [[a, b] samples, ...]}, "enr_max_s": 40}.  The enrolment of a
speaker = concatenation of its segments truncated to enr_max_s (exactly `ovl_retx.cmd_extract`).

Views
- spkbeam: TD-SpeakerBeam (ESPnet2 `TDSpeakerBeamExtractor`, conv encoder/decoder), 16 kHz, trained on Libri2Mix
  clean (HF wyz/librimix_tse_clean_2mix_training_td_speakerbeam_16k, `last.ckpt` as in its conf/inference.yaml).
- usef: USEF-TSE TF-GridNet trained on WHAMR! (8 kHz; HF ZBang/USEF-TSE, code github ZBang/USEF-TSE).  Crop and
  enrolment are resampled 16 k -> 8 k, the output back to 16 k (band-limited to 4 kHz).
- sfwhamr: SepFormer trained on WHAMR! 16 kHz (speechbrain/sepformer-whamr16k), blind 2-stream separation; both
  streams are written (`<id>_s0.wav`, `<id>_s1.wav`); the stream is chosen in the main venv by ERes2Net-aug cosine to
  the enrolment, as ovl_retx does for MossFormer2.
TSE outputs are rescaled by the least-squares gain against the crop (WeSepTSE rule: g > 0 -> y*g, else RMS match).
Long crops: processed whole (max crop ≈ 17 s).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

SR = 16000
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def ls_gain(y, x):
    g = float(np.dot(y, x) / (np.dot(y, y) + 1e-9))
    if g > 0:
        return y * g
    return y * (np.sqrt((x ** 2).mean()) / (np.sqrt((y ** 2).mean()) + 1e-9))


# --------------------------------------------------------------------------------------------- backends ----
class SpkBeam:
    sr = 16000

    def __init__(self, dev):
        from espnet2.enh.encoder.conv_encoder import ConvEncoder
        from espnet2.enh.decoder.conv_decoder import ConvDecoder
        from espnet2.enh.extractor import td_speakerbeam_extractor as TDX
        from espnet2.enh.extractor.td_speakerbeam_extractor import TDSpeakerBeamExtractor
        # batch of 1, full-length enrolment: the padding mask is all-False.  ESPnet's traceable make_pad_mask builds a
        # (L+1)^2 matrix (1.5 GB for a 40 s enrolment), so it is replaced by its exact batch-1 value in this process.
        TDX.make_pad_mask = lambda lengths, xs, length_dim=-1: torch.zeros_like(xs, dtype=torch.bool)
        md = os.path.join(ROOT, "envs", "spkbeam", "models", "exp", "training_td_speakerbeam_16k")
        self.enc = ConvEncoder(channel=256, kernel_size=32, stride=16)
        self.dec = ConvDecoder(channel=256, kernel_size=32, stride=16)
        self.ext = TDSpeakerBeamExtractor(input_dim=256, layer=8, stack=4, bottleneck_dim=256, hidden_dim=512,
                                          skip_dim=256, kernel=3, causal=False, norm_type="gLN",
                                          pre_nonlinear="prelu", nonlinear="linear", i_adapt_layer=7,
                                          adapt_layer_type="mul", adapt_enroll_dim=256, use_spk_emb=False)
        sd = torch.load(os.path.join(md, "last.ckpt"), map_location="cpu", weights_only=True)["state_dict"]
        sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
        for name, mod in (("encoder.", self.enc), ("decoder.", self.dec), ("extractor.", self.ext)):
            sub = {k[len(name):]: v for k, v in sd.items() if k.startswith(name)}
            missing, unexpected = mod.load_state_dict(sub, strict=True), None
        self.dev = dev
        for m in (self.enc, self.dec, self.ext):
            m.to(dev).eval()
        self._e = None

    def enrol(self, w):
        with torch.inference_mode():
            e = torch.from_numpy(w)[None].to(self.dev)
            f, fl = self.enc(e, torch.tensor([len(w)], device=self.dev))
            self._e = (f, fl)

    def extract(self, x):
        with torch.inference_mode():
            m = torch.from_numpy(x)[None].to(self.dev)
            ml = torch.tensor([len(x)], device=self.dev)
            f, fl = self.enc(m, ml)
            masked, _, _ = self.ext(f, fl, self._e[0], self._e[1], suffix_tag="_spk1")
            y = self.dec(masked, ml)[0]
            return y[0, :len(x)].float().cpu().numpy()


class Usef:
    sr = 8000

    def __init__(self, dev):
        repo = os.path.join(ROOT, "envs", "usef_tse", "src", "repo")
        sys.path.insert(0, repo)
        from hyperpyyaml import load_hyperpyyaml
        import torchaudio.functional as AF
        md = os.path.join(ROOT, "envs", "usef_tse", "models", "chkpt", "USEF-TFGridNet")
        with open(os.path.join(md, "config.yaml")) as f:
            cfg = load_hyperpyyaml(f)
        self.model = cfg["modules"]["masknet"]
        import numpy
        # restricted (weights_only) unpickler; the checkpoint also stores numpy scalars, allow-listed here
        from numpy._core.multiarray import _reconstruct, scalar
        allow = [(_reconstruct, "numpy.core.multiarray._reconstruct"), (scalar, "numpy.core.multiarray.scalar"),
                 numpy.ndarray, numpy.dtype] + [type(numpy.dtype(t)) for t in ("float64", "float32", "int64", "int32", "uint32", "uint64", "bool")]
        with torch.serialization.safe_globals(allow):
            ck = torch.load(os.path.join(md, "whamr!", "temp_best.pth.tar"), map_location="cpu", weights_only=True)
        sd = {k.replace("module.", "").replace("convolution_", "convolution_module."): v
              for k, v in ck["model_state_dict"].items()}
        self.model.load_state_dict(sd)
        self.model.to(dev).eval()
        self.dev, self.AF = dev, AF
        self._e = None

    def _down(self, w):
        return self.AF.resample(torch.from_numpy(w)[None], SR, 8000)[0]

    def enrol(self, w):
        self._e = self._down(w).to(self.dev)[None]

    def extract(self, x):
        with torch.inference_mode():
            m = self._down(x).to(self.dev)[None]
            y = self.model(m, self._e)[0]
            y = self.AF.resample(y[None].float().cpu(), 8000, SR)[0].numpy()
        if len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        return y[:len(x)]


class SepformerWhamr:
    sr = 16000

    def __init__(self, dev):
        import torchaudio
        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]
        from speechbrain.inference.separation import SepformerSeparation
        md = os.path.join(ROOT, "envs", "sepformer_whamr", "models")
        self.model = SepformerSeparation.from_hparams(source=md, savedir=md, run_opts={"device": str(dev)})
        assert int(self.model.hparams.sample_rate) == 16000
        self.dev = dev

    def separate(self, x):
        with torch.inference_mode():
            est = self.model.separate_batch(torch.from_numpy(x)[None].to(self.dev))[0].T  # [K, t]
            est = est[:, :len(x)].float().cpu().numpy()
        if est.shape[1] < len(x):
            est = np.pad(est, ((0, 0), (0, len(x) - est.shape[1])))
        return est


BACKENDS = {"spkbeam": SpkBeam, "usef": Usef, "sfwhamr": SepformerWhamr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, choices=list(BACKENDS))
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    spec = json.load(open(a.inp, encoding="utf-8"))
    x, sr = sf.read(spec["wav"], dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == SR
    enr = {}
    for s, segs in spec["enrol"].items():
        w = np.concatenate([x[p:q] for p, q in segs])[:int(spec["enr_max_s"] * SR)]
        if len(w) >= SR:
            enr[s] = np.ascontiguousarray(w, dtype=np.float32)
    dev = torch.device("cuda")
    t0 = time.time()
    be = BACKENDS[a.view](dev)
    load_s = time.time() - t0
    os.makedirs(a.out_dir, exist_ok=True)
    items = spec["items"][:a.limit] if a.limit else spec["items"]
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    cur = None
    n = 0
    for it in sorted(items, key=lambda r: r["spk"]):
        c = np.ascontiguousarray(x[it["a"]:it["b"]], dtype=np.float32)
        if a.view == "sfwhamr":
            st = be.separate(c)
            for j in range(st.shape[0]):
                sf.write(os.path.join(a.out_dir, f"{it['id']}_s{j}.wav"), np.clip(st[j], -1, 1), SR, subtype="FLOAT")
        else:
            if cur != it["spk"]:
                be.enrol(enr[it["spk"]])
                cur = it["spk"]
            y = ls_gain(be.extract(c).astype(np.float32), c)
            sf.write(os.path.join(a.out_dir, f"{it['id']}.wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
        n += 1
    meta = dict(view=a.view, n=n, load_s=round(load_s, 1), run_s=round(time.time() - t1, 1),
                audio_s=round(sum(it["b"] - it["a"] for it in items) / SR, 1),
                peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), torch=torch.__version__)
    with open(a.meta, "w") as f:
        json.dump(meta, f)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
