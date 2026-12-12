"""R19: profile-based target-speaker VAD (SOND, Alibaba, AliMeeting-trained) on the ear1 recordings.

Model: ModelScope `iic/speech_diarization_sond-zh-cn-alimeeting-16k-n16k4-pytorch` (Apache-2.0; N = 16 profile slots,
K = 4 max simultaneous speakers, power-set (PSE) output at 80 ms) with its own profile extractor
`iic/speech_xvector_sv-zh-cn-cnceleb-16k-spk3465-pytorch` (Apache-2.0, ResNet34 x-vector, 256-d). Weights in
`envs/sond/models/`, code = funasr 0.8.8 (pinned, own venv `envs/sond/venv`, torch 2.7.1+cu128).
SOND cannot take ERes2Net-aug centroids (its speaker encoder expects its own 256-d x-vectors), so the profiles are
x-vectors of the adopted system's single-speaker segments (see `prep`).

Two sub-commands:
  prep (main .venv)   : per recording and adopted speaker, the profile segments (reference-free):
                        anchor segments (round-4 anchor = labels / times of the adopted system) that overlap no other
                        segment and last >= 1 s, longest first, up to 60 s. Fallback when a speaker has < 5 s of those:
                        non-overlapped segments >= 0.5 s; if still < 3 s: all its segments (overlapped too), longest
                        first, up to 60 s. -> results/phase2/r19/profiles/<rec>.json
  run  (envs/sond)    : one recording per process. Profile = one x-vector of the concatenated profile audio per speaker
                        (the model card's demo: one enrolment waveform per speaker). Inference on 16 s windows with
                        8 s shift (the model's training chunks are 16 s, chunk_shift_ratio 0.5); PSE softmax averaged
                        over the windows covering a frame. Outputs, 10 ms grid (80 ms frames repeated, as funasr does):
                          probs       [T, K] per-speaker marginal posterior  P(k active) = sum of PSE probs with bit k
                          act_default [T, K] model-card binarisation: PSE argmax -> bits -> median filter 83 frames
                                             (funasr Speech2DiarizationSOND defaults), segments <= 10 frames dropped
                        npz layout = Nemotron's (t0, hop, probs, speakers) + act_default; rttm = act_default.

    .venv/bin/python -m mtasr.diar.tsvad_run prep
    PYTHONPATH=. envs/sond/venv/bin/python -m mtasr.diar.tsvad_run run --rec 20260909-1_D1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mtasr.data import WAV16_ROOT, PROJECT_ROOT

NAME = "sond"
OUT_ROOT = PROJECT_ROOT / "results" / "phase2" / "diar_guided"
PROF = PROJECT_ROOT / "results" / "phase2" / "r19" / "profiles"
MD = PROJECT_ROOT / "envs" / "sond" / "models"
DIAR = MD / "speech_diarization_sond-zh-cn-alimeeting-16k-n16k4-pytorch"
SV = MD / "speech_xvector_sv-zh-cn-cnceleb-16k-spk3465-pytorch"
SR = 16000
WIN, SHIFT = 16.0, 8.0
HOP = 0.01
PROF_MAX, PROF_MIN1, PROF_MIN2 = 60.0, 5.0, 3.0
SMOOTH, DUR_THR = 83, 10


def load_wav16(rec):
    import soundfile as sf
    sess, mic = rec.rsplit("_", 1)
    wav, sr = sf.read(str(WAV16_ROOT / sess / f"{mic}.wav"), dtype="float32", always_2d=False)
    assert sr == SR
    return wav.mean(1) if wav.ndim == 2 else wav


# ------------------------------------------------------------------ prep (main venv) ----
def cmd_prep():
    from mtasr.ensemble import asr_ens as E
    from mtasr.ensemble import clean_seg_asr as CS
    from mtasr.ensemble.schema import recordings
    PROF.mkdir(parents=True, exist_ok=True)
    for k in recordings():
        hs = list(E.load(E.ANCHOR, k))
        fl = CS.clean_flags(hs)
        out = {}
        for s in sorted({h.speaker for h in hs}):
            rule = None
            for rule, ok in (("clean>=1s", lambda i, h: fl[i] and h.dur >= 1.0),
                             ("clean>=0.5s", lambda i, h: fl[i] and h.dur >= 0.5),
                             ("any", lambda i, h: True)):
                c = sorted([(h.start, h.end) for i, h in enumerate(hs) if h.speaker == s and ok(i, h)],
                           key=lambda x: -(x[1] - x[0]))
                tot = sum(b - a for a, b in c)
                if (rule == "clean>=1s" and tot >= PROF_MIN1) or (rule == "clean>=0.5s" and tot >= PROF_MIN2) \
                        or rule == "any":
                    break
            sel, tot = [], 0.0
            for a, b in c:
                if tot >= PROF_MAX:
                    break
                sel.append([round(a, 3), round(b, 3)])
                tot += b - a
            out[s] = dict(rule=rule, seconds=round(tot, 1), segments=sel)
        (PROF / f"{k}.json").write_text(json.dumps(out, indent=1), "utf-8")
        print(k, {s: (v["rule"], v["seconds"]) for s, v in out.items()})


# ------------------------------------------------------------------ run (sond venv) ----
def token_bits(token_list, n_spk):
    """[V, n_spk] 0/1 matrix: PSE token -> active speakers (little-endian bits); oov tokens -> all zero."""
    B = np.zeros((len(token_list), n_spk), dtype=np.float32)
    for v, t in enumerate(token_list):
        try:
            x = int(t)
        except ValueError:
            continue
        for b in range(n_spk):
            if (x >> b) & 1:
                B[v, b] = 1.0
    return B


def to_segments(active, hop):
    segs = []
    for k in range(active.shape[1]):
        a = np.diff(np.concatenate([[0], active[:, k].astype(np.int8), [0]]))
        for s, e in zip(np.where(a == 1)[0], np.where(a == -1)[0]):
            segs.append((k, s * hop, (e - s) * hop))
    return sorted(segs, key=lambda x: x[1])


def cmd_run(rec, batch):
    import torch
    from scipy.ndimage import median_filter
    from funasr.bin.diar_infer import Speech2DiarizationSOND
    from funasr.bin.sv_infer import Speech2Xvector
    rttm = OUT_ROOT / "rttm" / NAME / f"{rec}.rttm"
    npz = OUT_ROOT / "frames" / NAME / f"{rec}.npz"
    if rttm.exists() and npz.exists():
        print(f"{rec}: exists, skip")
        return
    rttm.parent.mkdir(parents=True, exist_ok=True)
    npz.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 6e9 / torch.cuda.get_device_properties(0).total_memory))
    t_start = time.time()
    x = load_wav16(rec)
    prof = json.loads((PROF / f"{rec}.json").read_text("utf-8"))
    speakers = sorted(prof)
    dev = "cuda"
    sv = Speech2Xvector(sv_train_config=str(SV / "sv.yaml"), sv_model_file=str(SV / "sv.pth"), device=dev,
                       dtype="float32", streaming=False, embedding_node="resnet1_dense")
    sv.sv_model.eval()
    emb = []
    for s in speakers:
        w = np.concatenate([x[int(a * SR):int(b * SR)] for a, b in prof[s]["segments"]]).astype(np.float32)
        with torch.no_grad():
            emb.append(sv.calculate_embedding(w).float().cpu())
    profile = torch.cat(emb, 0)                                    # [K, 256]
    del sv
    torch.cuda.empty_cache()
    di = Speech2DiarizationSOND(diar_train_config=str(DIAR / "sond.yaml"), diar_model_file=str(DIAR / "sond.pth"),
                                device=dev, smooth_size=SMOOTH, dur_threshold=DUR_THR)
    m = di.diar_model
    ds = m.encoder.time_ds_ratio                                    # 8 -> 80 ms frames
    K = len(speakers)
    bits = torch.tensor(token_bits(di.token_list, 16)[:, :K])
    oov = torch.tensor(token_bits(di.token_list, 16)[:, K:].sum(1) > 0)
    n = len(x)
    T80 = int(np.ceil(n / SR / (HOP * ds)))
    win, sh = int(WIN * SR), int(SHIFT * SR)
    starts = list(range(0, max(1, n - win) + 1, sh))
    if starts[-1] + win < n:
        starts.append(n - win)
    acc = torch.zeros(T80 + 1, len(di.token_list))
    cnt = torch.zeros(T80 + 1)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    pr = profile[None].to(dev)
    with torch.no_grad():
        for b0 in range(0, len(starts), batch):
            ss = starts[b0:b0 + batch]
            sp = torch.stack([torch.from_numpy(np.pad(x[s:s + win], (0, max(0, win - len(x[s:s + win])))))
                              for s in ss]).to(dev)
            L = torch.full((len(ss),), win, dtype=torch.long, device=dev)
            lg = m.prediction_forward(sp, L, pr.expand(len(ss), -1, -1),
                                      torch.full((len(ss),), K, dtype=torch.long, device=dev))
            p = torch.softmax(lg.float(), -1).cpu()                 # [B, t, V]
            for s, pp in zip(ss, p):
                f0 = int(round(s / SR / (HOP * ds)))
                t = min(pp.shape[0], T80 + 1 - f0)
                acc[f0:f0 + t] += pp[:t]
                cnt[f0:f0 + t] += 1
    t_inf = time.time() - t1
    peak = torch.cuda.max_memory_allocated() / 1e9
    acc = acc[:T80] / cnt[:T80, None].clamp(min=1)
    marg = (acc @ bits).numpy()                                     # [T80, K]
    oov_mass = float((acc[:, oov].sum(1)).mean())
    am = acc.argmax(-1)
    lab = bits[am].numpy().astype(int)                              # argmax PSE -> bits
    # upsample to 10 ms (nearest, as funasr post_processing) then the card's median filter + duration threshold
    T = int(np.ceil(n / SR / HOP))
    rep = lambda a: np.repeat(a, ds, axis=0)[:T]
    probs = rep(marg).astype(np.float32)
    lab = rep(lab)
    lab = median_filter(lab, (SMOOTH, 1), mode="constant", cval=0.0).astype(np.int8)
    act = np.zeros_like(lab)
    for k, st, dur in to_segments(lab, 1):
        if dur > DUR_THR:
            act[int(st):int(st + dur), k] = 1
    sess = rec
    with open(rttm, "w") as f:
        for k, st, dur in to_segments(act, HOP):
            f.write(f"SPEAKER {sess} 1 {st:.2f} {dur:.2f} <NA> <NA> {speakers[k]} <NA> <NA>\n")
    np.savez_compressed(npz, t0=np.float64(0.0), hop=np.float64(HOP), probs=probs, act_default=act,
                        speakers=np.array(speakers))
    meta = dict(rec=rec, model="iic/speech_diarization_sond-zh-cn-alimeeting-16k-n16k4-pytorch",
                sv_model="iic/speech_xvector_sv-zh-cn-cnceleb-16k-spk3465-pytorch", funasr="0.8.8",
                win_s=WIN, shift_s=SHIFT, n_windows=len(starts), batch=batch, speakers=speakers,
                profile_rule={s: prof[s]["rule"] for s in speakers},
                profile_s={s: prof[s]["seconds"] for s in speakers},
                profile_cos={f"{a}|{b}": float(torch.nn.functional.cosine_similarity(profile[i], profile[j], 0))
                             for i, a in enumerate(speakers) for j, b in enumerate(speakers) if i < j},
                oov_pse_mass=round(oov_mass, 5), infer_s=round(t_inf, 1), wall_s=round(time.time() - t_start, 1),
                peak_gb=round(peak, 2), audio_s=round(n / SR, 1),
                active_frac_default=[round(float(a), 4) for a in act.mean(0)],
                active_frac_p05=[round(float(a), 4) for a in (probs > 0.5).mean(0)])
    (npz.parent / f"{rec}.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run"])
    ap.add_argument("--rec")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        cmd_prep()
    else:
        cmd_run(a.rec, a.batch)


if __name__ == "__main__":
    main()
