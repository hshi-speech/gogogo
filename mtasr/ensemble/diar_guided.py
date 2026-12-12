"""Phase 2: diarizer-guided re-attribution of MOSS segments (overlap-aware diarizers, e.g. DiariZen).

Inputs: an anchor hyps system derived from MOSS (same segments as `moss_transcribe_diarize`, only speaker
labels may differ: `moss_transcribe_diarize` or `moss-reattr2__split_A-raw-cos-m0.05`) and a diarizer
output directory pair
    results/phase2/diar_guided/rttm/<model>/<rec>.rttm
    results/phase2/diar_guided/frames/<model>/<rec>.npz   (t0, hop, probs [T, K], speakers [K])
Frame activity = probs >= 0.5 (if the npz is missing, the RTTM is rasterised at 10 ms).

Methods (decision code never reads references; D1 and R1 are processed independently):
  M1 relabel   Hungarian map diarizer speakers <-> anchor speakers by co-occurrence time (diarizer active
               time inside the anchor's segments); a segment takes the mapped label of its dominant
               diarizer speaker when that speaker's share of the segment >= s and its share exceeds the share
               of the diarizer speaker mapped to the segment's current label by >= delta. scope = nonovl (only
               segments with >= 0.6 s of anchor-non-overlapped speech, the reattr2 eligibility) or all.
               new = x: an unmapped diarizer speaker becomes a new hyp speaker if the segments it would take
               cover >= x s (none = never).
  M2 mask      reattr2 centroid step with ERes2Net-aug, but the segment embedding is computed only on the
               segment's frames where exactly one diarizer speaker is active (dom: the segment's dominant
               diarizer speaker alone; single: any single speaker), >= 0.4 s. Centroids are the reattr2 ones
               (anchor labels, non-overlapped embeddings of >= 1.5 s segments). scope = ovl (only segments the
               anchor marks overlapped, i.e. not eligible in reattr2) or all.
  M3 count     vestigial anchor speakers (< 1 % chars) are dissolved to the nearest centroid; the number of
               diarizer speakers with >= 3 % of the diarizer's speech time decides split / merge / nothing.
               split mode diar: the unmapped diarizer speaker's dominant segments (share >= 0.5) become a new
               speaker; emb: 2-means split (ERes2NetV2, reattr2's split embedder) of the anchor speaker the
               unmapped diarizer speaker co-occurs with most, the half co-occurring more with it is the new
               speaker. merge: an anchor speaker without a Hungarian partner merges into the speaker mapped to
               the diarizer speaker it co-occurs with most. post = c: followed by the adopted centroid step
               (ERes2Net-aug raw cos, margin 0.05).
  ORACLE       (reference-aware, headroom only) map: diarizer speaker -> reference speaker -> anchor label
               (Hungarian on time overlap), every segment takes its dominant diarizer speaker's label;
               select: per segment pick the anchor label or the M1 candidate, whichever is right;
               best-of-grid per recording.

    .venv/bin/python -m mtasr.ensemble.diar_guided der diarizen_v2 diarizen_v2_nmoss     # dev analysis (ORACLE)
    .venv/bin/python -m mtasr.ensemble.diar_guided embed diarizen_v2                     # GPU, cached (M2)
    .venv/bin/python -m mtasr.ensemble.diar_guided run diarizen_v2                       # grid, LOSO, hyps
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..asr.base import load_audio, SR
from ..data import WAV16_ROOT
from ..textnorm import tokenize
from .common import md_table, write_json
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, split_recording, write_jsonl
from . import p2score as P
from .reattribute import ANCHOR, MIN_S, LONG_S, nonovl_pieces, _norm, centroids
from .reattr_sens import loso_shared, oracle_move_correct, oracle_seg_labels, _two_means
from .reattr2 import seg_E, transform, step_centroid_fused, ERes2NetAugEmbedder, _wait_gpu

OUT = P.P2 / "diar_guided"
EMB = OUT / "emb"
BEST = "moss-reattr2__split_A-raw-cos-m0.05"
ANCHORS = {"moss": ANCHOR, "best": BEST}
SEG = ANCHOR      # the MOSS decode whose segments all anchors share (greedy by default)


def anchor(key):
    """Segments (with the decode's own labels) of the current segment system SEG."""
    if (SEG, key) not in _SEGC:
        _SEGC[(SEG, key)] = read_jsonl(HYPS_ROOT / SEG / f"{key}.jsonl")
    return _SEGC[(SEG, key)]


_SEGC = {}


def set_segments(seg, anchors):
    """Switch to another MOSS decode (e.g. moss__beam2): re-points reattr2 / reattr_sens / reattribute at its
    per-anchor embedding caches (reattr2_anchor.configure) and sets the anchor label systems {tag: system}."""
    global SEG
    from . import reattr2_anchor
    if seg != ANCHOR:
        reattr2_anchor.configure(seg)
    SEG = seg
    ANCHORS.clear()
    ANCHORS.update(anchors)
    _A.clear()


def rundir(name):
    return OUT / "runs" / (name if SEG == ANCHOR else f"{name}__{SEG}")


def emb_path(model, key):
    d = EMB / model / "eres2net_aug_zh"
    return d / (f"{key}.npz" if SEG == ANCHOR else f"{SEG}__{key}.npz")
MIN_CLEAN = 0.4
VEST = 0.01


# ============================================================================ diarizer I/O ====
class Diar:
    """Frame-level activity of one diarizer on one recording."""

    def __init__(self, model, key):
        base, thr = parse_model(model)
        fp = OUT / "frames" / base / f"{key}.npz"
        rp = OUT / "rttm" / base / f"{key}.rttm"
        if fp.exists():
            z = np.load(fp, allow_pickle=False)
            self.t0, self.hop = float(z["t0"]), float(z["hop"])
            self.act = np.asarray(z["probs"]) >= thr
            self.speakers = [str(s) for s in z["speakers"]]
        else:
            segs = read_rttm(rp)
            self.speakers = sorted({s for _, _, s in segs})
            self.hop, self.t0 = 0.01, 0.005
            T = int(max(e for _, e, _ in segs) / self.hop) + 2
            self.act = np.zeros((T, len(self.speakers)), bool)
            for a, b, s in segs:
                self.act[int(a / self.hop):int(np.ceil(b / self.hop)), self.speakers.index(s)] = True
        self.rttm = read_rttm(rp) if rp.exists() else None
        self.K = self.act.shape[1]

    def frames(self, a, b):
        i0 = max(0, int(np.ceil((a - self.t0) / self.hop)))
        i1 = min(len(self.act), int(np.ceil((b - self.t0) / self.hop)))
        return i0, max(i0, i1)

    def seg_matrix(self, hyps):
        """A[i, k] = seconds diarizer speaker k is active inside segment i; dur[i]."""
        A = np.zeros((len(hyps), self.K))
        for i, h in enumerate(hyps):
            i0, i1 = self.frames(h.start, h.end)
            A[i] = self.act[i0:i1].sum(0) * self.hop
        return A

    def speech_share(self):
        t = self.act.sum(0).astype(float)
        return t / max(t.sum(), 1e-9)

    def clean_intervals(self, a, b, k=None):
        """Sub-intervals of [a, b] where exactly one speaker (k, if given) is active."""
        i0, i1 = self.frames(a, b)
        x = self.act[i0:i1]
        ok = x.sum(1) == 1
        if k is not None:
            ok &= x[:, k]
        out, run = [], None
        for j, v in enumerate(ok):
            if v and run is None:
                run = j
            if not v and run is not None:
                out.append((run, j)); run = None
        if run is not None:
            out.append((run, len(ok)))
        tt = lambda j: self.t0 + (i0 + j) * self.hop - self.hop / 2
        return [(max(a, tt(s)), min(b, tt(e))) for s, e in out]


def parse_model(model):
    """'<dir>' or '<dir>@t<thr>' (activity threshold on the saved probs; default 0.5)."""
    if "@t" in model:
        b, t = model.split("@t")
        return b, float(t)
    return model, 0.5


def diar_items(model, key):
    """(start, end, speaker) segments of the diarizer at the model's threshold (RTTM if threshold 0.5)."""
    base, thr = parse_model(model)
    if thr == 0.5:
        return read_rttm(OUT / "rttm" / base / f"{key}.rttm")
    D = diar(model, key)
    out = []
    for k, sp in enumerate(D.speakers):
        x = np.concatenate([[False], D.act[:, k], [False]])
        on = np.flatnonzero(x[1:] & ~x[:-1]); off = np.flatnonzero(~x[1:] & x[:-1])
        out += [(D.t0 + a * D.hop, D.t0 + b * D.hop, sp) for a, b in zip(on, off)]
    return out


def read_rttm(p):
    segs = []
    for line in Path(p).read_text().splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            segs.append((float(f[3]), float(f[3]) + float(f[4]), f[7]))
    return segs


def models_available():
    r = OUT / "rttm"
    return sorted(d.name for d in r.iterdir() if d.is_dir() and all((d / f"{k}.rttm").exists() for k in recordings())) if r.exists() else []


_D = {}


def diar(model, key):
    if (model, key) not in _D:
        _D[(model, key)] = Diar(model, key)
    return _D[(model, key)]


_A = {}


def anchor_labels(atag, key):
    if (atag, key) not in _A:
        _A[(atag, key)] = [h.speaker for h in read_jsonl(HYPS_ROOT / ANCHORS[atag] / f"{key}.jsonl")]
    return _A[(atag, key)]


def nonovl_s(key):
    return seg_E("eres2net_aug_zh", key)[1]


# ========================================================================= DER / dev (ORACLE) ====
def _raster(items, T, hop=0.01):
    spk = sorted({s for _, _, s in items})
    M = np.zeros((T, len(spk)), bool)
    for a, b, s in items:
        M[int(a / hop):int(np.ceil(b / hop)), spk.index(s)] = True
    return M, spk


def der_table(models):
    """ORACLE/dev: DER (collar 0.25, overlap scored) + miss/FA/confusion, speaker counts, overlap recall
    (share of reference overlapped time where the system has >= 2 active speakers) and overlap precision."""
    from .. import evaluate as EV
    from .schema import load_reference
    import pandas as pd
    rows = []
    for key in recordings():
        ref = load_reference(key)
        ref_items = [(u.start, u.end, u.speaker) for u in ref]
        T = int(max(b for _, b, _ in ref_items) / 0.01) + 200
        R, rspk = _raster(ref_items, T)
        rov = R.sum(1) >= 2
        systems = {"MOSS (anchor)": [(h.start, h.end, h.speaker) for h in anchor(key)],
                   "best (reattr2)": [(h.start, h.end, h.speaker) for h in read_jsonl(HYPS_ROOT / BEST / f"{key}.jsonl")]}
        for m in models:
            systems[m] = diar_items(m, key)
        for name, items in systems.items():
            from ..segments import Segment
            d = EV.compute_der([u.to_utterance() if hasattr(u, "to_utterance") else u for u in ref],
                               [Segment(a, b, s, "") for a, b, s in items])
            H, hspk = _raster(items, max(T, int(max(b for _, b, _ in items) / 0.01) + 2))
            H = H[:T]
            hov = H.sum(1) >= 2
            dur = H.sum(0) * 0.01
            rows.append({"recording": key, "system": name, "DER": 100 * d["DER"], "miss": 100 * d["miss"],
                         "FA": 100 * d["FA"], "confusion": 100 * d["confusion"],
                         "n_spk": len(hspk), "n_spk_ge3pct": int((dur / dur.sum() >= 0.03).sum()),
                         "n_ref_spk": len(rspk),
                         "ovl_recall": 100 * (hov & rov).sum() / max(rov.sum(), 1),
                         "ovl_precision": 100 * (hov & rov).sum() / max(hov.sum(), 1),
                         "ref_ovl_s": rov.sum() * 0.01, "sys_ovl_s": hov.sum() * 0.01})
    df = pd.DataFrame(rows)
    return df


def ref_speaker_coverage(key, items_by_system):
    """ORACLE/dev: for each reference speaker, the share of its speech time covered by the single system
    speaker that covers most of it, and how many system speakers hold >= 15 % of it (smearing)."""
    from .schema import load_reference
    ref = load_reference(key)
    ref_items = [(u.start, u.end, u.speaker) for u in ref]
    T = int(max(b for _, b, _ in ref_items) / 0.01) + 200
    R, rspk = _raster(ref_items, T)
    rows = []
    for name, items in items_by_system.items():
        H, hspk = _raster(items, max(T, int(max(b for _, b, _ in items) / 0.01) + 2))
        H = H[:T]
        C = R.T.astype(float) @ H.astype(float) * 0.01  # [ref, hyp] seconds
        for r, rs in enumerate(rspk):
            tot = R[:, r].sum() * 0.01
            sh = C[r] / max(tot, 1e-9)
            o = np.argsort(-sh)
            rows.append({"recording": key, "system": name, "ref_spk": rs, "ref_s": round(tot, 1),
                         "top_sys_spk": hspk[o[0]], "top_share_%": round(100 * sh[o[0]], 1),
                         "n_sys_spk_ge15%": int((sh >= 0.15).sum()),
                         "mix": ", ".join(f"{hspk[j]} {100 * sh[j]:.0f}%" for j in o if sh[j] >= 0.05)})
    return rows


# ================================================================================ M2 embeds ====
def embed(model, keys=None):
    """ERes2Net-aug embeddings of each anchor segment restricted to diarizer-clean frames."""
    import torch, gc
    keys = keys or recordings()
    emb, log = None, {}
    for key in keys:
        p = emb_path(model, key)
        hyps = anchor(key)
        sig = [[h.start, h.end] for h in hyps]
        if p.exists() and json.loads(str(np.load(p, allow_pickle=False)["sig"])) == sig:
            continue
        if emb is None:
            _wait_gpu(8.0)
            torch.cuda.set_per_process_memory_fraction(min(1.0, 3.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30)))
            emb = ERes2NetAugEmbedder(device="cuda", max_batch=8)
        D = diar(model, key)
        A = D.seg_matrix(hyps)
        sess, dev = split_recording(key)
        wav = load_audio(str(WAV16_ROOT / sess / f"{dev}.wav"))
        out, secs = {}, {}
        for mask in ("dom", "single"):
            idx, ws, s = [], [], np.zeros(len(hyps), np.float32)
            for i, h in enumerate(hyps):
                k = int(np.argmax(A[i])) if A[i].max() > 0 else None
                if mask == "dom" and k is None:
                    continue
                pcs = D.clean_intervals(h.start, h.end, k if mask == "dom" else None)
                s[i] = sum(b - a for a, b in pcs)
                if s[i] >= MIN_CLEAN:
                    idx.append(i)
                    ws.append(np.concatenate([wav[int(a * SR):int(b * SR)] for a, b in pcs]))
            t0 = time.time()
            X = emb.embed(ws) if ws else np.zeros((0, 192), np.float32)
            E = np.full((len(hyps), 192), np.nan, np.float32)
            E[idx] = X
            out[mask], secs[mask] = E, s
            log[f"{key}/{mask}"] = {"n": len(idx), "s": round(time.time() - t0, 1)}
            print(f"[diarg] {model} {key} {mask}: {len(idx)} segments embedded", flush=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, dom=out["dom"], single=out["single"], dom_s=secs["dom"], single_s=secs["single"], sig=json.dumps(sig))
    if emb is not None:
        log["peak_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        del emb
        gc.collect(); torch.cuda.empty_cache()
    wp = EMB / model / "walltime.json"
    old = json.loads(wp.read_text()) if wp.exists() else {}
    old.update(log)
    write_json(wp, old)


def diar_E(model, key, mask):
    z = np.load(emb_path(model, key), allow_pickle=False)
    return z[mask].astype(np.float32), z[f"{mask}_s"]


# ================================================================================== methods ====
def hungarian(W, rows, cols):
    """Maximise co-occurrence W[rows x cols]; returns {row: col} for matched pairs with W > 0."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-W)
    return {rows[i]: cols[j] for i, j in zip(r, c) if W[i, j] > 0}


def cooc(A, labels):
    spk = sorted(set(labels))
    W = np.zeros((A.shape[1], len(spk)))
    for i, l in enumerate(labels):
        W[:, spk.index(l)] += A[i]
    return W, spk


def m1(key, model, labels, s_min, delta, scope, new_x):
    hyps = anchor(key)
    A = diar(model, key).seg_matrix(hyps)
    dur = np.array([h.end - h.start for h in hyps])
    ns = nonovl_s(key)
    W, spk = cooc(A, labels)
    K = A.shape[1]
    mp = hungarian(W, list(range(K)), spk)
    inv = {s: k for k, s in mp.items()}
    dom = A.argmax(1)
    share = A[np.arange(len(hyps)), dom] / np.maximum(dur, 1e-9)
    if new_x is not None:
        for k in range(K):
            if k in mp:
                continue
            cover = sum(A[i, k] for i in range(len(hyps)) if dom[i] == k and share[i] >= s_min)
            if cover >= new_x:
                mp[k] = f"D{k:02d}"
    new = list(labels)
    for i in range(len(hyps)):
        if scope == "nonovl" and ns[i] < MIN_S:
            continue
        if A[i].max() <= 0 or share[i] < s_min:
            continue
        tgt = mp.get(int(dom[i]))
        if tgt is None or tgt == labels[i]:
            continue
        own = inv.get(labels[i])
        own_share = A[i, own] / dur[i] if own is not None else 0.0
        if share[i] - own_share >= delta:
            new[i] = tgt
    return new


def _cent_M(key, labels):
    E = transform(seg_E("eres2net_aug_zh", key)[0], "raw")
    ns = nonovl_s(key)
    C = centroids([None] * len(labels), E, ns, labels)
    spks = sorted(C)
    return spks, np.stack([C[s] for s in spks])


def m2(key, model, labels, mask, scope, margin):
    Ed, sd = diar_E(model, key, mask)
    ns = nonovl_s(key)
    spks, M = _cent_M(key, labels)
    new = list(labels)
    for i in range(len(labels)):
        if scope == "ovl" and ns[i] >= MIN_S:
            continue
        if np.isnan(Ed[i]).any() or labels[i] not in spks:
            continue
        cs = _norm(Ed[i]) @ M.T
        j = int(np.argmax(cs))
        if spks[j] != labels[i] and cs[j] - cs[spks.index(labels[i])] > margin:
            new[i] = spks[j]
    return new


def centroid_step(key, labels, margin=0.05):
    """The adopted reattr2 centroid step (ERes2Net-aug raw cosine, non-overlapped segments)."""
    Es = [transform(seg_E("eres2net_aug_zh", key)[0], "raw")]
    return step_centroid_fused(Es, nonovl_s(key), list(labels), "mean", margin)


def m3(key, model, labels, mode, min_share=0.03, post=None, info=None):
    hyps = anchor(key)
    D = diar(model, key)
    A = D.seg_matrix(hyps)
    dur = np.array([h.end - h.start for h in hyps])
    ns = nonovl_s(key)
    info = info if info is not None else {}
    chars = defaultdict(int)
    for h, l in zip(hyps, labels):
        chars[l] += len(tokenize(h.text))
    tot = sum(chars.values()) or 1
    vest = sorted(s for s in chars if chars[s] / tot < VEST)
    keep = [s for s in chars if s not in vest]
    new = list(labels)
    if vest:
        Ea = transform(seg_E("eres2net_aug_zh", key)[0], "raw")
        C = centroids(hyps, Ea, ns, labels)
        for i, l in enumerate(labels):
            if l in vest:
                cand = [s for s in keep if s in C]
                if not np.isnan(Ea[i]).any() and cand:
                    new[i] = max(cand, key=lambda s: float(Ea[i] @ C[s]))
                else:
                    new[i] = max(keep, key=lambda s: chars[s])
    big = [k for k, v in enumerate(D.speech_share()) if v >= min_share]
    Nd, Na = len(big), len(keep)
    info.update(vestigial=vest, N_diar=Nd, N_anchor=Na)
    Ab = A[:, big]
    W, spk = cooc(Ab, new)
    mp = hungarian(W, big, spk)
    if Nd > Na:
        free = sorted([k for k in big if k not in mp], key=lambda k: -D.speech_share()[k])[:Nd - Na]
        names = list(vest) + [f"D{k:02d}" for k in free]
        info["action"] = f"split x{len(free)} ({mode})"
        for n_k, k in enumerate(free):
            lab_new = names[n_k]
            dom = A.argmax(1)
            share = A[np.arange(len(hyps)), dom] / np.maximum(dur, 1e-9)
            if mode == "diar":
                for i in range(len(hyps)):
                    if dom[i] == k and share[i] >= 0.5:
                        new[i] = lab_new
            else:
                Wk = defaultdict(float)
                for i, l in enumerate(new):
                    Wk[l] += A[i, k]
                tgt = max(Wk, key=Wk.get)
                E = transform(seg_E("eres2netv2_zh", key)[0], "raw")
                idx = [i for i, l in enumerate(new) if l == tgt and not np.isnan(E[i]).any()]
                if len(idx) < 4:
                    continue
                Ct = centroids(hyps, E, ns, new)[tgt]
                a, _ = _two_means(_norm(E[idx]), Ct)
                # half co-occurring more (per second) with diarizer speaker k becomes the new speaker
                rate = [sum(A[idx[t], k] for t in range(len(idx)) if a[t] == j) /
                        max(1e-9, sum(dur[idx[t]] for t in range(len(idx)) if a[t] == j)) for j in range(2)]
                hj = int(np.argmax(rate))
                for t, i in enumerate(idx):
                    if a[t] == hj:
                        new[i] = lab_new
                info.setdefault("split_target", []).append(tgt)
    elif Nd < Na:
        partners = set(mp.values())
        orphans = [s for s in spk if s not in partners]
        info["action"] = f"merge {orphans}"
        for s in orphans:
            j = spk.index(s)
            kk = big[int(np.argmax(W[:, j]))]
            into = mp.get(kk)
            if into is None or into == s:
                continue
            new = [into if l == s else l for l in new]
    else:
        info["action"] = "none"
    if post == "c":
        new = centroid_step(key, new, 0.05)
    return new


# ================================================================================== ORACLE ====
def oracle_map_nonovl(key, model, labels):
    """ORACLE-map restricted to the segments M1 scope=nonovl may move (>= 0.6 s anchor-non-overlapped)."""
    ns = nonovl_s(key)
    o = oracle_map(key, model, labels)
    return [x if ns[i] >= MIN_S else l for i, (l, x) in enumerate(zip(labels, o))]


def oracle_map(key, model, labels, s_min=0.5):
    """ORACLE: diarizer speaker -> reference speaker -> anchor label (Hungarian on time overlap)."""
    from .schema import load_reference
    hyps = anchor(key)
    D = diar(model, key)
    A = D.seg_matrix(hyps)
    dur = np.array([h.end - h.start for h in hyps])
    ref = load_reference(key)
    rspk = sorted({u.speaker for u in ref})
    T = len(D.act)
    R = np.zeros((T, len(rspk)), bool)
    for u in ref:
        i0, i1 = D.frames(u.start, u.end)
        R[i0:i1, rspk.index(u.speaker)] = True
    Wd = D.act.T.astype(float) @ R.astype(float)
    d2r = hungarian(Wd, list(range(D.K)), rspk)
    _, ovs = oracle_seg_labels(key)
    spk = sorted(set(labels))
    Wa = np.zeros((len(spk), len(rspk)))
    for l, ov in zip(labels, ovs):
        for r, o in ov.items():
            Wa[spk.index(l), rspk.index(r)] += o
    a2r = hungarian(Wa, spk, rspk)
    r2a = {r: a for a, r in a2r.items()}
    new = list(labels)
    dom = A.argmax(1)
    for i in range(len(hyps)):
        if A[i].max() <= 0 or A[i, dom[i]] / dur[i] < s_min:
            continue
        r = d2r.get(int(dom[i]))
        if r is None:
            continue
        new[i] = r2a.get(r, f"O{r}")
    return new


def oracle_select(key, model, labels):
    """ORACLE: per segment keep the anchor label or take the M1 candidate (s 0.5, no margin, all segments,
    no new speakers), whichever has the segment's clean reference speaker as its dominant speaker."""
    cand = m1(key, model, labels, 0.5, -1.0, "all", None)
    ok_c, lab, _ = oracle_move_correct(key, cand)
    ok_a, _, _ = oracle_move_correct(key, labels)
    return [c if (lab[i] is not None and ok_c[i] and not ok_a[i]) else l for i, (l, c) in enumerate(zip(labels, cand))]


# ==================================================================================== grid ====
def build_grid():
    cfgs = {}
    for scope in ("nonovl", "all"):
        for s in (0.5, 0.8):
            for d in (0.1, 0.3):
                for x in (None, 30.0):
                    cfgs[f"M1-{scope}-s{s:g}-d{d:g}-new{'none' if x is None else f'{x:g}s'}"] = (
                        "M1", dict(s_min=s, delta=d, scope=scope, new_x=x))
    for mask in ("dom", "single"):
        for scope in ("ovl", "all"):
            for m in (0.05, 0.10):
                cfgs[f"M2-{mask}-{scope}-m{m:g}"] = ("M2", dict(mask=mask, scope=scope, margin=m))
    for mode in ("diar", "emb"):
        for post in (None, "c"):
            cfgs[f"M3-{mode}" + ("+c0.05" if post else "")] = ("M3", dict(mode=mode, post=post))
    return cfgs


def apply(key, model, atag, method, prm):
    lab = anchor_labels(atag, key)
    if method == "M1":
        return m1(key, model, lab, **prm)
    if method == "M2":
        return m2(key, model, lab, **prm)
    if method == "M3":
        return m3(key, model, lab, **prm)
    if method == "noop":
        return list(lab)
    raise ValueError(method)


def safe(n):
    return n.replace("+", "_").replace(".", "p") if False else n.replace("+", "_")


def sname(model):
    return model.replace("@t", "-t")


def write_hyps(name, labs_by_key, meta):
    for key, lab in labs_by_key.items():
        hyps = anchor(key)
        out = [h.replace(speaker=l, system=name, provenance={**meta, "orig_moss_speaker": h.speaker}) for h, l in zip(hyps, lab)]
        write_jsonl(out, HYPS_ROOT / name / f"{key}.jsonl")


def move_stats(key, atag, lab):
    base = anchor_labels(atag, key)
    ns = nonovl_s(key)
    corr, clean, _ = oracle_move_correct(key, lab)
    mv = [i for i in range(len(lab)) if lab[i] != base[i]]
    mvc = [i for i in mv if clean[i] is not None]
    return {"moves": len(mv), "moves_anchor_nonovl": sum(ns[i] >= MIN_S for i in mv),
            "moves_anchor_ovl": sum(ns[i] < MIN_S for i in mv), "moves_clean": len(mvc),
            "moves_correct": sum(bool(corr[i]) for i in mvc),
            "moved_s": round(sum(anchor(key)[i].end - anchor(key)[i].start for i in mv), 1)}


def run(model):
    import pandas as pd
    t0 = time.time()
    out = rundir(model)
    out.mkdir(parents=True, exist_ok=True)
    cfgs = build_grid()
    have_emb = all(emb_path(model, k).exists() for k in recordings())
    if not have_emb:
        cfgs = {n: c for n, c in cfgs.items() if c[0] != "M2"}
        print(f"[diarg] {model}: no M2 embedding cache, M2 skipped", flush=True)
    scores, labs, mstats, infos = {}, {}, {}, {}
    for atag in ANCHORS:
        noop = f"{atag}:noop"
        scores[noop] = {}
        for key in recordings():
            lab = anchor_labels(atag, key)
            labs[(noop, key)] = lab
            scores[noop][key] = P.score("diarg", key, [h.replace(speaker=l) for h, l in zip(anchor(key), lab)], fast=True)["cpCER"]
        for n, (meth, prm) in cfgs.items():
            cn = f"{atag}:{n}"
            scores[cn] = {}
            for key in recordings():
                if meth == "M3":
                    info = {}
                    lab = m3(key, model, anchor_labels(atag, key), **prm, info=info)
                    infos[(cn, key)] = info
                else:
                    lab = apply(key, model, atag, meth, prm)
                labs[(cn, key)] = lab
                mstats[(cn, key)] = move_stats(key, atag, lab)
                scores[cn][key] = P.score("diarg", key, [h.replace(speaker=l) for h, l in zip(anchor(key), lab)], fast=True)["cpCER"]
        for on, fn in (("ORACLE-map", oracle_map), ("ORACLE-map-nonovl", oracle_map_nonovl), ("ORACLE-select", oracle_select)):
            cn = f"{atag}:{on}"
            scores[cn] = {}
            for key in recordings():
                lab = fn(key, model, anchor_labels(atag, key))
                labs[(cn, key)] = lab
                mstats[(cn, key)] = move_stats(key, atag, lab)
                scores[cn][key] = P.score("diarg", key, [h.replace(speaker=l) for h, l in zip(anchor(key), lab)], fast=True)["cpCER"]
    t_grid = time.time() - t0

    def mean_dev(cn, d):
        return 100 * np.mean([scores[cn][f"{s}_{d}"] for s in SESSIONS])

    grows = []
    for cn in scores:
        atag, n = cn.split(":", 1)
        r = {"anchor": atag, "config": n, "method": n.split("-")[0] if ":" in cn else n}
        for k in recordings():
            r[k] = 100 * scores[cn][k]
        r["D1_mean"], r["R1_mean"] = mean_dev(cn, "D1"), mean_dev(cn, "R1")
        st = [mstats.get((cn, k)) for k in recordings()]
        if st[0] is not None:
            for f in st[0]:
                r[f] = sum(x[f] for x in st)
            r["ORACLE_move_acc_%"] = 100 * r["moves_correct"] / max(1, r["moves_clean"])
            r["moves_6-6_D1"] = mstats[(cn, "20260909-6_D1")]["moves"]
        if (cn, recordings()[0]) in infos:
            r["M3_actions"] = "; ".join(f"{k}:{infos[(cn, k)].get('action')}(Nd{infos[(cn, k)]['N_diar']}/Na{infos[(cn, k)]['N_anchor']})" for k in recordings())
        grows.append(r)
    gdf = pd.DataFrame(grows)

    # ---- LOSO (params shared across D1/R1, both devices of the held-out session)
    loso_rows, sel_rows, written = [], [], []
    for atag in ANCHORS:
        fams = {f: [f"{atag}:{n}" for n, c in cfgs.items() if c[0] == f] for f in ("M1", "M2", "M3")}
        fams["ALL"] = [f"{atag}:{n}" for n in cfgs]
        for f in list(fams):
            if not fams[f]:
                del fams[f]
                continue
            fams[f + "+noop"] = [f"{atag}:noop"] + fams[f]
        for f, mem in fams.items():
            sel, cv = loso_shared({n: scores[n] for n in mem}, mem)
            ins = min(mem, key=lambda n: np.mean(list(scores[n].values())))
            name = f"moss-diarg__{sname(model)}__{atag}__loso-{safe(f)}"
            write_hyps(name, {f"{s}_{d}": labs[(sel[s], f"{s}_{d}")] for s in SESSIONS for d in DEVICES},
                       {"anchor": ANCHORS[atag], "diarizer": model, "method": "diar_guided LOSO " + f,
                        "selected": json.dumps({s: sel[s] for s in SESSIONS}),
                        "selection": "LOSO, params shared across D1/R1, chosen on the other 2 sessions"})
            written.append(name)
            mv = [mstats[(sel[s], f"{s}_{d}")] for s in SESSIONS for d in DEVICES if (sel[s], f"{s}_{d}") in mstats]
            loso_rows.append({"anchor": atag, "family": f, "n_configs": len(mem),
                              "anchor_D1": mean_dev(f"{atag}:noop", "D1"), "anchor_R1": mean_dev(f"{atag}:noop", "R1"),
                              "insample_best": ins.split(":", 1)[1], "IS_D1": mean_dev(ins, "D1"), "IS_R1": mean_dev(ins, "R1"),
                              "LOSO_D1": 100 * cv["D1"], "LOSO_R1": 100 * cv["R1"],
                              "LOSO_moves": sum(x["moves"] for x in mv),
                              "LOSO_ORACLE_move_acc_%": 100 * sum(x["moves_correct"] for x in mv) / max(1, sum(x["moves_clean"] for x in mv)),
                              "selected": "; ".join(f"{s}:{sel[s].split(':', 1)[1]}" for s in SESSIONS)})
            for s in SESSIONS:
                sel_rows.append({"anchor": atag, "family": f, "heldout": s, "selected": sel[s],
                                 "cpCER_D1": 100 * scores[sel[s]][f"{s}_D1"], "cpCER_R1": 100 * scores[sel[s]][f"{s}_R1"]})
    ldf = pd.DataFrame(loso_rows)

    # ---- fixed systems: in-sample best per (anchor, method) + ORACLE rows + pre-declared representatives
    fixed = {}
    for atag in ANCHORS:
        for f in ("M1", "M2", "M3"):
            mem = [f"{atag}:{n}" for n, c in cfgs.items() if c[0] == f]
            if mem:
                fixed[min(mem, key=lambda n: np.mean(list(scores[n].values())))] = f"insample-best {f}"
        for rep in ("M1-nonovl-s0.5-d0.1-newnone", "M1-all-s0.5-d0.1-new30s", "M2-dom-ovl-m0.1", "M3-diar+c0.05"):
            if rep in cfgs:
                fixed.setdefault(f"{atag}:{rep}", "pre-declared representative")
        fixed[f"{atag}:ORACLE-map"] = "ORACLE"
        fixed[f"{atag}:ORACLE-select"] = "ORACLE"
        fixed[f"{atag}:ORACLE-map-nonovl"] = "ORACLE"
    for cn, why in fixed.items():
        atag, n = cn.split(":", 1)
        name = f"moss-diarg__{sname(model)}__{atag}__{safe(n)}"
        write_hyps(name, {k: labs[(cn, k)] for k in recordings()},
                   {"anchor": ANCHORS[atag], "diarizer": model, "method": "diar_guided", "config": n,
                    "cfg": json.dumps(cfgs.get(n, (n, {}))[1], default=str), "why_written": why})
        written.append(name)
    df = P.score_systems(list(dict.fromkeys([SEG] + list(ANCHORS.values()) + written)))
    df.to_csv(out / "full_scores.csv", index=False)
    # ORACLE best-of-grid per recording
    ob = []
    for atag in ANCHORS:
        r = {"anchor": atag, "system": f"ORACLE best-of-grid per recording ({atag})"}
        for k in recordings():
            r[k] = min(100 * scores[f"{atag}:{n}"][k] for n in cfgs)
        r["D1_mean"] = np.mean([r[f"{s}_D1"] for s in SESSIONS])
        r["R1_mean"] = np.mean([r[f"{s}_R1"] for s in SESSIONS])
        ob.append(r)
    gdf.to_csv(out / "grid.csv", index=False)
    ldf.to_csv(out / "loso_cv.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "loso_selection.csv", index=False)
    pd.DataFrame(ob).to_csv(out / "ORACLE_best_of_grid.csv", index=False)
    meta = {"model": model, "segments": SEG, "anchors": ANCHORS, "n_configs_per_anchor": len(cfgs), "cpu_s_grid": round(t_grid, 1),
            "cpu_s_total": round(time.time() - t0, 1), "written": written}
    write_json(out / "meta.json", meta)
    return gdf, ldf, df, pd.DataFrame(ob), meta


def labels_for(model, atag, n, key):
    if n == "noop":
        return list(anchor_labels(atag, key))
    meth, prm = build_grid()[n]
    return apply(key, model, atag, meth, prm)


def loso_combine(models, tag):
    """LOSO over the union of several runs (e.g. activity thresholds of one diarizer): the threshold is
    selected jointly with the method parameters on the 2 training sessions (shared across D1/R1)."""
    import pandas as pd
    rows, written = [], []
    grids = {m: pd.read_csv(rundir(m) / "grid.csv") for m in models}
    for atag in ANCHORS:
        sc = {}
        fam_of = {}
        for m, g in grids.items():
            for _, r in g[g.anchor == atag].iterrows():
                if str(r.config).startswith("ORACLE"):
                    continue
                if r.config == "noop":
                    sc["noop|noop"] = {k: r[k] / 100 for k in recordings()}
                    continue
                cn = f"{m}|{r.config}"
                sc[cn] = {k: r[k] / 100 for k in recordings()}
                fam_of[cn] = str(r.config).split("-")[0]
        fams = {f: [c for c in sc if fam_of.get(c) == f] for f in ("M1", "M2", "M3")}
        fams["ALL"] = [c for c in sc if c != "noop|noop"]
        for f in list(fams):
            fams[f + "+noop"] = ["noop|noop"] + fams[f]
        for f, mem in fams.items():
            if not [c for c in mem if c != "noop|noop"]:
                continue
            sel, cv = loso_shared({c: sc[c] for c in mem}, mem)
            ins = min(mem, key=lambda c: np.mean(list(sc[c].values())))
            name = f"moss-diarg__{tag}__{atag}__loso-{safe(f)}"
            labs = {}
            for s_ in SESSIONS:
                m, n = sel[s_].split("|")
                for d in DEVICES:
                    k = f"{s_}_{d}"
                    labs[k] = labels_for(m if m != "noop" else models[0], atag, n, k)
            write_hyps(name, labs, {"anchor": ANCHORS[atag], "diarizer": tag, "method": "diar_guided LOSO " + f,
                                    "selected": json.dumps(sel), "selection": "LOSO over runs " + ",".join(models)})
            written.append(name)
            rows.append({"anchor": atag, "family": f, "n_configs": len(mem),
                         "IS_best": ins, "IS_D1": 100 * np.mean([sc[ins][f"{x}_D1"] for x in SESSIONS]),
                         "IS_R1": 100 * np.mean([sc[ins][f"{x}_R1"] for x in SESSIONS]),
                         "LOSO_D1": 100 * cv["D1"], "LOSO_R1": 100 * cv["R1"],
                         "selected": "; ".join(f"{x}:{sel[x]}" for x in SESSIONS)})
    df = pd.DataFrame(rows)
    rundir(tag).mkdir(parents=True, exist_ok=True)
    df.to_csv(rundir(tag) / "loso_cv.csv", index=False)
    P.score_systems(written).to_csv(rundir(tag) / "full_scores.csv", index=False)
    return df


def chain(model, atag, steps, key):
    """Apply grid configs in sequence on the anchor's labels, e.g. steps=('M3-diar+c0.05', 'M1-nonovl-s0.5-d0.1-new30s')."""
    g = build_grid()
    lab = list(anchor_labels(atag, key))
    for n in steps:
        meth, prm = g[n]
        lab = {"M1": m1, "M2": m2, "M3": m3}[meth](key, model, lab, **prm)
    return lab


def run_chain(model, atag):
    """Pre-registered follow-up (results.md 6b): M3>M1 vs M3 alone (2-config LOSO family), control M1>M3."""
    import pandas as pd
    M3, M1 = "M3-diar+c0.05", "M1-nonovl-s0.5-d0.1-new30s"
    cfgs = {M3: (M3,), "M3>M1": (M3, M1), "M1>M3": (M1, M3)}
    labs, sc, ms = {}, {}, {}
    for n, steps in cfgs.items():
        sc[n] = {}
        for key in recordings():
            lab = chain(model, atag, steps, key)
            labs[(n, key)] = lab
            ms[(n, key)] = move_stats(key, atag, lab)
            sc[n][key] = P.score("diarg", key, [h.replace(speaker=l) for h, l in zip(anchor(key), lab)], fast=True)["cpCER"]
    out, written = [], []
    for fam in ([M3, "M3>M1"], [M3, "M1>M3"]):
        sel, cv = loso_shared({n: sc[n] for n in fam}, fam)
        tag = "chain-" + fam[1].replace(">", "-then-")
        name = f"moss-diarg__{sname(model)}__{atag}__loso-{tag}"
        write_hyps(name, {f"{s}_{d}": labs[(sel[s], f"{s}_{d}")] for s in SESSIONS for d in DEVICES},
                   {"anchor": ANCHORS[atag], "diarizer": model, "method": "diar_guided chain LOSO", "family": json.dumps(fam),
                    "selected": json.dumps(sel)})
        written.append(name)
        out.append({"family": " vs ".join(fam), "LOSO_D1": 100 * cv["D1"], "LOSO_R1": 100 * cv["R1"],
                    "selected": "; ".join(f"{s}:{sel[s]}" for s in SESSIONS)})
    for n in cfgs:
        name = f"moss-diarg__{sname(model)}__{atag}__{n.replace('>', '-then-')}"
        write_hyps(name, {k: labs[(n, k)] for k in recordings()},
                   {"anchor": ANCHORS[atag], "diarizer": model, "method": "diar_guided chain", "steps": json.dumps(cfgs[n])})
        written.append(name)
    rows = []
    for n in cfgs:
        r = {"config": n}
        for k in recordings():
            r[k] = 100 * sc[n][k]
        r["D1_mean"] = np.mean([r[f"{s}_D1"] for s in SESSIONS])
        r["R1_mean"] = np.mean([r[f"{s}_R1"] for s in SESSIONS])
        r["moves"] = sum(ms[(n, k)]["moves"] for k in recordings())
        rows.append(r)
    d = rundir(model) / "chain"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "insample.csv", index=False)
    pd.DataFrame(out).to_csv(d / "loso.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(out), written


# ================================================================================= reports ====
def report(models):
    """results tables per model (markdown snippets) + combined results.csv."""
    import pandas as pd
    lines, allr = [], []
    for model in models:
        out = OUT / "runs" / model
        if not (out / "grid.csv").exists():
            continue
        g = pd.read_csv(out / "grid.csv")
        l = pd.read_csv(out / "loso_cv.csv")
        fs = pd.read_csv(out / "full_scores.csv")
        ob = pd.read_csv(out / "ORACLE_best_of_grid.csv")
        lines += [f"### {model}: LOSO (shared params) vs in-sample", "",
                  md_table(l[["anchor", "family", "n_configs", "anchor_D1", "anchor_R1", "IS_D1", "IS_R1", "LOSO_D1", "LOSO_R1",
                              "LOSO_moves", "LOSO_ORACLE_move_acc_%", "insample_best", "selected"]]), ""]
        cols = ["anchor", "config"] + recordings() + ["D1_mean", "R1_mean", "moves", "moves_anchor_nonovl", "moves_anchor_ovl",
                                                      "moves_clean", "ORACLE_move_acc_%", "moves_6-6_D1"]
        lines += [f"### {model}: full grid (in-sample cpCER %, moves relative to the anchor's labels)", "",
                  md_table(g[[c for c in cols if c in g]]), ""]
        if "M3_actions" in g:
            m3r = g[g.config.astype(str).str.startswith("M3")][["anchor", "config", "M3_actions"]]
            lines += [f"### {model}: M3 decisions", "", md_table(m3r), ""]
        lines += [f"### {model}: ORACLE best config per recording", "", md_table(ob), ""]
        # per-recording full metrics of written systems
        fs = fs.copy()
        for c in ["cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER"]:
            fs[c] = fs[c] * 100
        fs["spk_count_err"] = fs.n_hyp_spk - fs.n_ref_spk
        keep = ["system", "recording", "cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER", "n_hyp_spk",
                "n_ref_spk", "spk_count_err"]
        lines += [f"### {model}: per-recording metrics of the written systems", "", md_table(fs[keep]), ""]
        for sysn, gg in fs.groupby("system", sort=False):
            r = {"diarizer": model, "system": sysn, "type": "LOSO" if "__loso-" in sysn else ("ORACLE" if "ORACLE" in sysn else "system")}
            for _, x in gg.iterrows():
                r[f"{x.recording}_cpCER"] = x.cpCER
                r[f"{x.recording}_DER"] = x.DER
            for d in DEVICES:
                r[f"MEAN_{d}"] = gg[gg.device == d].cpCER.mean()
            allr.append(r)
    (OUT / "tables_methods.md").write_text("\n".join(lines) + "\n", "utf-8")
    rdf = pd.DataFrame(allr).drop_duplicates("system")
    rdf.to_csv(OUT / "results.csv", index=False)
    return rdf


if __name__ == "__main__":
    argv = list(sys.argv)
    if "--segments" in argv:
        i = argv.index("--segments")
        seg = argv[i + 1]
        del argv[i:i + 2]
        anc = {"moss": ANCHOR, "best": BEST}
        if "--anchors" in argv:
            j = argv.index("--anchors")
            anc = dict(x.split("=") for x in argv[j + 1].split(","))
            del argv[j:j + 2]
        set_segments(seg, anc)
    sys.argv = argv
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    ms = sys.argv[2:] or models_available()
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "der":
        import pandas as pd
        df = der_table(ms)
        df.to_csv(OUT / "der.csv", index=False)
        cov = []
        for key in recordings():
            items = {"MOSS (anchor)": [(h.start, h.end, h.speaker) for h in anchor(key)],
                     "best (reattr2)": [(h.start, h.end, h.speaker) for h in read_jsonl(HYPS_ROOT / BEST / f"{key}.jsonl")]}
            for m in ms:
                items[m] = diar_items(m, key)
            cov += ref_speaker_coverage(key, items)
        pd.DataFrame(cov).to_csv(OUT / "ORACLE_ref_speaker_coverage.csv", index=False)
        print(df.to_string())
    elif cmd == "embed":
        for m in ms:
            embed(m)
    elif cmd == "run":
        for m in ms:
            g, l, df, ob, meta = run(m)
            print(l.to_string())
            print(meta)
    elif cmd == "chain":
        a, b, w = run_chain(sys.argv[2], sys.argv[3])
        print(a.round(2).to_string()); print(b.round(2).to_string()); print(w)
    elif cmd == "combine":
        print(loso_combine(sys.argv[3:], sys.argv[2]).to_string())
    elif cmd == "report":
        print(report(ms).to_string())
    else:
        raise SystemExit(__doc__)
