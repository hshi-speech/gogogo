"""Phase 2 round 2 R2-F: refinements of the best re-attribution pipeline (split + centroid, non-overlapped).

Three refinements, all applied on top of the vestigial split (split first, then a refined centroid step):
  1. multi-embedding affinity fusion (ERes2NetV2 + CAM++; per-recording centering / shrinkage whitening;
     mean cosine, z-scored average, product of ranks, two-model agreement); fused split criterion
  2. turn-level pooling (consecutive same-speaker segments with gap < g; length-weighted mean of the
     cached segment embeddings, or ERes2NetV2 re-embedding of the turn's concatenated non-overlapped
     audio); whole-turn moves; hybrid turn decision with per-segment override
  3. third embedding model(s) for fusion (ERes2Net-aug zh v1 if downloadable, WeSpeaker ResNet34-LM
     and ECAPA VoxCeleb from the local cache)

Decision code never reads references. Functions prefixed `oracle_` are reference-aware dev analysis
(labelled ORACLE everywhere). D1 and R1 are processed independently (all statistics per recording);
LOSO shares parameters across D1/R1 and holds out both devices of a session together.

    .venv/bin/python -m mtasr.ensemble.reattr2 embed    # GPU: third models + turn re-embeddings (cached)
    .venv/bin/python -m mtasr.ensemble.reattr2 run      # CPU: grid, LOSO, ORACLE, hyps, results
    .venv/bin/python -m mtasr.ensemble.reattr2 run --only split+A-raw-cos-m0.05,split+A-raw-cos-m0.025
                                                        # CPU: just these configs' hyps (no grid)
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

from ..asr.base import load_audio, SR
from ..data import WAV16_ROOT
from ..textnorm import tokenize
from .common import md_table, write_json
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, split_recording, write_jsonl
from . import p2score as P
from .reattribute import ANCHOR, LONG_S, MIN_S, anchor, nonovl_pieces, _norm, centroids
from .reattr_sens import step_split, loso_shared, oracle_move_correct, oracle_seg_labels, BEST_NAME

OUT = P.P2 / "reattr2"
EMB_OLD = P.P2 / "reattribute" / "emb"          # read-only (ERes2NetV2, CAM++ per-segment caches)
EMB_NEW = OUT / "emb"                            # third models + turn re-embeddings
BASE_MODELS = ["eres2netv2_zh", "campplus_zh"]
THIRD_CANDIDATES = ["eres2net_aug_zh", "wespeaker_resnet34lm", "ecapa_voxceleb"]
SHORT = {"eres2netv2_zh": "E", "campplus_zh": "C", "eres2net_aug_zh": "A", "wespeaker_resnet34lm": "W",
         "ecapa_voxceleb": "V"}
GAPS = (0.5, 1.0)
WHITEN_ALPHA = 0.25    # shrinkage of the per-recording covariance toward its mean eigenvalue (fixed a priori)


# ===================================================================================== GPU ====
class ERes2NetAugEmbedder:
    """iic/speech_eres2net_sv_zh-cn_16k-common (ERes2Net-aug, 3D-Speaker zh-cn common, 192-d)."""
    name, dim = "eres2net_aug_zh", 192
    MODEL_ID = "iic/speech_eres2net_sv_zh-cn_16k-common"

    def __init__(self, device="cuda", max_batch=64):
        import torch
        from modelscope.hub.snapshot_download import snapshot_download
        from modelscope.models.audio.sv.ERes2Net_aug import ERes2Net_aug
        from ..speaker.embedding import _BatchedEmbedder
        local = snapshot_download(self.MODEL_ID, ignore_file_pattern=[r".*\.png", r".*\.jpg", r"examples/.*", r".*\.onnx"])
        cfg = json.load(open(os.path.join(local, "configuration.json")))["model"]
        net = ERes2Net_aug()
        net.load_state_dict(torch.load(os.path.join(local, cfg["pretrained_model"]), map_location="cpu"), strict=True)
        self._b = _BatchedEmbedder(device, max_batch)
        self._b.dim, self._b.name = 192, self.name
        net = net.to(self._b.device).eval()
        from ..speaker.embedding import _kaldi_fbank_cmn
        self._b._forward = lambda x: net(_kaldi_fbank_cmn(torch, x))
        self.torch = torch

    def embed(self, wavs, sr=SR):
        return self._b.embed(wavs, sr)


def _get_embedder(model):
    if model == "eres2net_aug_zh":
        return ERes2NetAugEmbedder(device="cuda", max_batch=8)
    from ..speaker.embedding import get_embedder
    return get_embedder(model, device="cuda", max_batch=32)


def _gpu_free_gb():
    import subprocess
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()[0]
    used, tot = (float(x) for x in out.split(","))
    return (tot - used) / 1024


def _wait_gpu(need_gb=6.0):
    while _gpu_free_gb() < need_gb:
        print(f"[reattr2] GPU free {_gpu_free_gb():.1f} GB < {need_gb} GB, waiting 60 s", flush=True)
        time.sleep(60)


def embed_segments_model(model, keys=None):
    """Per-MOSS-segment embeddings (full / nonovl), same layout as reattribute.embed_all."""
    import torch, gc
    keys = keys or recordings()
    emb, times = None, {}
    for key in keys:
        p = EMB_NEW / model / f"{key}.npz"
        hyps = anchor(key)
        sig = [[h.start, h.end, h.speaker] for h in hyps]
        if p.exists() and json.loads(str(np.load(p, allow_pickle=False)["sig"])) == sig:
            continue
        if emb is None:
            emb = _get_embedder(model)
        sess, dev = split_recording(key)
        wav = load_audio(str(WAV16_ROOT / sess / f"{dev}.wav"))
        full_idx, full_w, no_idx, no_w = [], [], [], []
        for i, h in enumerate(hyps):
            if h.end - h.start >= MIN_S:
                full_idx.append(i)
                full_w.append(wav[int(h.start * SR):int(h.end * SR)])
            pcs = nonovl_pieces(hyps, i)
            if sum(b - a for a, b in pcs) >= MIN_S:
                no_idx.append(i)
                no_w.append(np.concatenate([wav[int(a * SR):int(b * SR)] for a, b in pcs]))
        t0 = time.time()
        ef = emb.embed(full_w)
        en = emb.embed(no_w)
        dt = time.time() - t0
        dim = ef.shape[1]
        F = np.full((len(hyps), dim), np.nan, np.float32)
        N = np.full((len(hyps), dim), np.nan, np.float32)
        F[full_idx] = ef
        N[no_idx] = en
        nonovl_s = np.array([sum(b - a for a, b in nonovl_pieces(hyps, i)) for i in range(len(hyps))], np.float32)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, full=F, nonovl=N, nonovl_s=nonovl_s, sig=json.dumps(sig))
        times[key] = round(dt, 1)
        print(f"[reattr2] {model} {key}: full {len(full_idx)} nonovl {len(no_idx)} in {dt:.1f}s "
              f"(peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB)", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30 if emb is not None else 0.0
    del emb
    gc.collect(); torch.cuda.empty_cache()
    return times, peak


def turn_sets(key):
    """Turn definitions that need re-embedding: turns over the post-split labels (default split,
    ERes2NetV2) for each gap."""
    hyps = anchor(key)
    E, ns = seg_E("eres2netv2_zh", key)
    lab, _ = step_split(hyps, E, ns, [h.speaker for h in hyps])
    return {g: make_turns(hyps, lab, g) for g in GAPS}


def embed_turns(keys=None):
    """ERes2NetV2 embedding of each multi-segment turn's concatenated non-overlapped audio."""
    import torch, gc
    keys = keys or recordings()
    emb, times = None, {}
    for key in keys:
        p = EMB_NEW / "turns_eres2netv2_zh" / f"{key}.json"
        hyps = anchor(key)
        ts = turn_sets(key)
        want = sorted({tuple(t) for g in GAPS for t in ts[g]})
        if p.exists():
            old = json.loads(p.read_text())
            if old.get("sig") == [[h.start, h.end, h.speaker] for h in hyps] and set(map(tuple, old["turns"])) >= set(want):
                continue
        if emb is None:
            emb = _get_embedder("eres2netv2_zh")
        sess, dev = split_recording(key)
        wav = load_audio(str(WAV16_ROOT / sess / f"{dev}.wav"))
        pcs_all = [nonovl_pieces(hyps, i) for i in range(len(hyps))]
        turns, ws = [], []
        for t in want:
            pcs = [pc for i in t for pc in pcs_all[i]]
            if sum(b - a for a, b in pcs) >= MIN_S:
                turns.append(list(t))
                ws.append(np.concatenate([wav[int(a * SR):int(b * SR)] for a, b in pcs]))
        t0 = time.time()
        # long concatenations: batch by length is automatic; cap batch to keep memory low
        X = emb.embed(ws)
        dt = time.time() - t0
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"sig": [[h.start, h.end, h.speaker] for h in hyps], "turns": turns,
                                 "emb": X.round(6).tolist()}))
        times[key] = round(dt, 1)
        print(f"[reattr2] turns {key}: {len(turns)} turns embedded in {dt:.1f}s "
              f"(peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB)", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30 if emb is not None else 0.0
    del emb
    gc.collect(); torch.cuda.empty_cache()
    return times, peak


def embed_main(models=None, turns=True):
    import torch
    t0 = time.time()
    _wait_gpu(6.0)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 3.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30)))
    log = {}
    for model in (models if models is not None else THIRD_CANDIDATES):
        t = time.time()
        try:
            times, peak = embed_segments_model(model)
            log[model] = {"per_recording_s": times, "wall_s_incl_load": round(time.time() - t, 1), "peak_GB": round(peak, 2)}
        except Exception as e:   # noqa: BLE001 - third models are optional
            log[model] = {"error": repr(e)[:300]}
            print(f"[reattr2] {model} failed: {e!r}", flush=True)
    if turns:
        t = time.time()
        times, peak = embed_turns()
        log["turns_eres2netv2_zh"] = {"per_recording_s": times, "wall_s_incl_load": round(time.time() - t, 1), "peak_GB": round(peak, 2)}
    log["_total_wall_s"] = round(time.time() - t0, 1)
    wp = EMB_NEW / "walltime.json"
    old = json.loads(wp.read_text()) if wp.exists() else {}
    old.update(log)
    write_json(wp, old)
    print(json.dumps(log, indent=1))


# ============================================================================ embeddings ====
_C = {}


def seg_E(model, key):
    """Non-overlapped-only segment embeddings (NaN rows = < 0.6 s non-overlapped speech), nonovl_s."""
    if (model, key) not in _C:
        root = EMB_OLD if model in BASE_MODELS else EMB_NEW
        z = np.load(root / model / f"{key}.npz", allow_pickle=False)
        _C[(model, key)] = (z["nonovl"].astype(np.float32), z["nonovl_s"])
    return _C[(model, key)]


def available_models():
    return BASE_MODELS + [m for m in THIRD_CANDIDATES if all((EMB_NEW / m / f"{k}.npz").exists() for k in recordings())]


def transform(E, tf):
    """Per-recording transform on the recording's own valid segments (unsupervised, reference-free):
    raw = L2; c = subtract the mean unit embedding, L2; w = centre + shrinkage-ZCA whitening, L2."""
    ok = ~np.isnan(E).any(1)
    X = np.full_like(E, np.nan)
    U = _norm(E[ok])
    if tf == "raw":
        X[ok] = U
        return X
    mu = U.mean(0)
    Z = U - mu
    if tf == "w":
        C = np.cov(Z, rowvar=False)
        lam = np.trace(C) / C.shape[0]
        C = (1 - WHITEN_ALPHA) * C + WHITEN_ALPHA * lam * np.eye(C.shape[0])
        ev, V = np.linalg.eigh(C)
        W = V @ np.diag(1 / np.sqrt(np.maximum(ev, 1e-9))) @ V.T
        Z = Z @ W
    X[ok] = _norm(Z)
    return X


def concat(Es):
    """Unit-norm concat / sqrt(k): dot product = mean cosine of the per-model unit vectors."""
    parts = [_norm(np.nan_to_num(E)) + np.where(np.isnan(E), np.nan, 0.0) for E in Es]
    return (np.concatenate(parts, 1) / np.sqrt(len(parts))).astype(np.float32)


def get_views(key, models, tf):
    return [transform(seg_E(m, key)[0], tf) for m in models], seg_E(models[0], key)[1]


# ============================================================================== methods ====
def _ok(E, i):
    return not np.isnan(E[i]).any()


def per_model_scores(Es, ns, labels, idx_E=None):
    """Centroids per model (LONG_S rule, reattribute.centroids) on the current labels. Returns spks and
    a list of M_m [n_spk, d] matrices."""
    hy = [None] * len(labels)
    Cs = [centroids(hy, E, ns, labels) for E in Es]
    spks = [s for s in sorted(set(labels)) if all(s in C for C in Cs)]
    return spks, [np.stack([C[s] for s in spks]) for C in Cs]


def decide(cs_list, own_j, rule, margin, zstats=None):
    """One item's decision from per-model cosine vectors to the centroids.
    Returns (target index or None, decision margin used for reporting)."""
    k = len(cs_list)
    if rule == "mean":
        s = np.mean(cs_list, 0)
    elif rule == "z":
        s = np.mean([(c - mu) / sd for c, (mu, sd) in zip(cs_list, zstats)], 0)
    elif rule == "rank":
        # product of ranks (1 = best) across models; move only if strictly better than own
        ranks = [np.argsort(np.argsort(-c)) + 1 for c in cs_list]
        pr = np.prod(ranks, 0).astype(float)
        j = int(np.argmin(pr + 1e-6 * np.arange(len(pr))))
        if j != own_j and pr[j] < pr[own_j] and min(pr) == pr[j] and (pr == pr[j]).sum() == 1:
            return j, float(pr[own_j] - pr[j])
        return None, 0.0
    elif rule == "agree":
        js = [int(np.argmax(c)) for c in cs_list]
        if len(set(js)) == 1 and js[0] != own_j and all(c[js[0]] - c[own_j] > margin for c in cs_list):
            return js[0], float(min(c[js[0]] - c[own_j] for c in cs_list))
        return None, 0.0
    else:
        raise ValueError(rule)
    j = int(np.argmax(s))
    if j != own_j and s[j] - s[own_j] > margin:
        return j, float(s[j] - s[own_j])
    return None, 0.0


def _zstats(Es, ok_idx, Ms):
    """Per-model mean/std of the cosine matrix (valid segments x centroids) of this recording."""
    out = []
    for E, M in zip(Es, Ms):
        S = _norm(E[ok_idx]) @ M.T
        out.append((float(S.mean()), float(S.std() + 1e-9)))
    return out


def step_centroid_fused(Es, ns, labels, rule, margin, min_move=MIN_S):
    spks, Ms = per_model_scores(Es, ns, labels)
    ok_idx = [i for i in range(len(labels)) if all(_ok(E, i) for E in Es)]
    zs = _zstats(Es, ok_idx, Ms) if rule == "z" else None
    new = list(labels)
    for i in ok_idx:
        if labels[i] not in spks or ns[i] < min_move:
            continue
        cs = [_norm(E[i]) @ M.T for E, M in zip(Es, Ms)]
        j, _ = decide(cs, spks.index(labels[i]), rule, margin, zs)
        if j is not None:
            new[i] = spks[j]
    return new


# ------------------------------------------------------------------------------- turns ----
def make_turns(hyps, labels, gap):
    """Consecutive segments of the same label (in that speaker's own time order) with start - running
    end < gap form one turn. Returns a list of index lists (every segment in exactly one turn)."""
    by = defaultdict(list)
    for i, l in enumerate(labels):
        by[l].append(i)
    turns = []
    for l, idx in by.items():
        idx = sorted(idx, key=lambda i: (hyps[i].start, hyps[i].end))
        cur, end = [idx[0]], hyps[idx[0]].end
        for i in idx[1:]:
            if hyps[i].start - end < gap:
                cur.append(i)
                end = max(end, hyps[i].end)
            else:
                turns.append(cur)
                cur, end = [i], hyps[i].end
        turns.append(cur)
    return sorted(turns, key=lambda t: hyps[t[0]].start)


def turn_mean_emb(E, ns, t):
    v = [i for i in t if _ok(E, i)]
    if not v:
        return None
    w = np.array([ns[i] for i in v], np.float32)
    return _norm((_norm(E[v]) * w[:, None]).sum(0))


_TC = {}


def turn_reemb(key):
    if key not in _TC:
        z = json.loads((EMB_NEW / "turns_eres2netv2_zh" / f"{key}.json").read_text())
        _TC[key] = {tuple(t): np.array(e, np.float32) for t, e in zip(z["turns"], z["emb"])}
    return _TC[key]


def step_turn(key, hyps, Es, ns, labels, gap, pool, margin, members="all", override=None, rule="mean"):
    """Whole-turn centroid moves. Centroids from segment embeddings (as in the segment-level step).
    pool='mean': length-weighted mean of segment embeddings per model; 'reemb': ERes2NetV2 re-embedding
    of the turn's non-overlapped audio (single-model; Es must be [ERes2NetV2 raw]).
    members='all' moves every segment of the turn; 'emb' only segments with their own embedding.
    override=x: a segment with its own embedding whose preferred label p beats the turn's decision by
    >= x (cosine, mean over models) takes p (hybrid)."""
    spks, Ms = per_model_scores(Es, ns, labels)
    turns = make_turns(hyps, labels, gap)
    RE = turn_reemb(key) if pool == "reemb" else None
    ok_idx = [i for i in range(len(labels)) if all(_ok(E, i) for E in Es)]
    zs = _zstats(Es, ok_idx, Ms) if rule == "z" else None
    new = list(labels)
    n_turn_moves = 0
    for t in turns:
        own = labels[t[0]]
        if own not in spks:
            continue
        if pool == "reemb":
            e = RE.get(tuple(t))
            if e is None:
                continue
            embs = [_norm(e)]
        else:
            embs = [turn_mean_emb(E, ns, t) for E in Es]
            if any(x is None for x in embs):
                continue
        cs = [x @ M.T for x, M in zip(embs, Ms)]
        j, _ = decide(cs, spks.index(own), rule, margin, zs)
        dec = spks[j] if j is not None else own
        if j is not None:
            n_turn_moves += 1
            for i in t:
                if members == "all" or (all(_ok(E, i) for E in Es) and ns[i] >= MIN_S):
                    new[i] = dec
        if override is not None:
            for i in t:
                if not all(_ok(E, i) for E in Es) or ns[i] < MIN_S:
                    continue
                s = np.mean([_norm(E[i]) @ M.T for E, M in zip(Es, Ms)], 0)
                p = int(np.argmax(s))
                d = spks.index(new[i]) if new[i] in spks else spks.index(dec)
                if spks[p] != new[i] and s[p] - s[d] >= override:
                    new[i] = spks[p]
    return new, n_turn_moves


# ----------------------------------------------------------------------------- pipeline ----
DEFAULT = dict(split="E", models=("eres2netv2_zh",), tf="raw", rule="mean", margin=0.05, level="seg",
               gap=None, pool=None, members="all", override=None)


def cfg_name(c):
    c = {**DEFAULT, **c}
    if c["margin"] is None and c["level"] == "seg":
        return f"split{'' if c['split'] == 'E' else '[' + c['split'] + ']'}"
    ms = "".join(SHORT[m] for m in c["models"])
    parts = [f"split{'' if c['split'] == 'E' else '[' + c['split'] + ']'}"]
    rule = c["rule"] if len(c["models"]) > 1 else "cos"
    st = f"{ms}-{c['tf']}-{rule}" + ("" if c["rule"] == "rank" else f"-m{c['margin']:g}")
    if c["level"] == "turn":
        st = f"turn[g{c['gap']:g},{c['pool']},{c['members']}" + (f",ovr{c['override']:g}" if c["override"] else "") + "]-" + st
    parts.append(st)
    return "+".join(parts)


def split_labels(key, hyps, split):
    """split='E': ERes2NetV2 raw (current best); 'EC-c': concat of centred ERes2NetV2+CAM++;
    'EC-raw': concat raw; 'C': CAM++ raw."""
    if split == "E":
        Es, ns = get_views(key, ["eres2netv2_zh"], "raw")
    elif split == "C":
        Es, ns = get_views(key, ["campplus_zh"], "raw")
    else:
        ms, tf = split.split("-")
        models = [m for m in BASE_MODELS + THIRD_CANDIDATES if SHORT[m] in ms]
        Es, ns = get_views(key, models, tf)
    E = Es[0] if len(Es) == 1 else concat(Es)
    lab, info = step_split(hyps, E, ns, [h.speaker for h in hyps])
    return lab, info


_SPLIT = {}


def pipeline(key, cfg):
    c = {**DEFAULT, **cfg}
    hyps = anchor(key)
    if (key, c["split"]) not in _SPLIT:
        _SPLIT[(key, c["split"])] = split_labels(key, hyps, c["split"])
    lab, sinfo = _SPLIT[(key, c["split"])]
    after_split = list(lab)
    info = {"after_split": after_split, "split": sinfo}
    if c["margin"] is None and c["level"] == "seg":
        return hyps, lab, info
    Es, ns = get_views(key, list(c["models"]), c["tf"])
    if c["level"] == "seg":
        lab = step_centroid_fused(Es, ns, lab, c["rule"], c["margin"])
    else:
        lab, nt = step_turn(key, hyps, Es, ns, lab, c["gap"], c["pool"], c["margin"], c["members"], c["override"],
                            c["rule"])
        info["n_turn_moves"] = nt
    return hyps, lab, info


# ================================================================================ grid ====
def build_grid():
    cfgs, fam = {}, {}

    def add(f, **c):
        n = cfg_name(c)
        if n not in cfgs:
            cfgs[n] = c
            fam[n] = f
    M = [0.0, 0.025, 0.05, 0.075, 0.10]
    add("base", margin=None)
    for m in M:
        add("base", margin=m)                       # current best family (m=0.05 is the current best)
    EC = ("eres2netv2_zh", "campplus_zh")
    # 1. two-model fusion
    for tf in ("raw", "c", "w"):
        for m in M:
            add("fuse", models=EC, tf=tf, rule="mean", margin=m)
            add("fuse", models=EC, tf=tf, rule="agree", margin=m)
        for zm in (0.0, 0.25, 0.5):
            add("fuse", models=EC, tf=tf, rule="z", margin=zm)
        add("fuse", models=EC, tf=tf, rule="rank", margin=0.0)
    # single-model transforms (does centring/whitening alone matter?)
    for tf in ("c", "w"):
        for m in M:
            add("tf1", tf=tf, margin=m)
    # fused split criterion, then base centroid or fused centroid
    for sp in ("EC-raw", "EC-c"):
        add("fsplit", split=sp, margin=None)
        for m in M:
            add("fsplit", split=sp, margin=m)
            add("fsplit", split=sp, models=EC, tf="c", rule="mean", margin=m)
            add("fsplit", split=sp, models=EC, tf="c", rule="agree", margin=m)
    # 2. turn-level
    for g in GAPS:
        for pool in ("mean", "reemb"):
            for m in (0.0, 0.05, 0.10):
                for mem in ("all", "emb"):
                    add("turn", level="turn", gap=g, pool=pool, margin=m, members=mem)
                    add("turn", level="turn", gap=g, pool=pool, margin=m, members=mem, override=0.15)
        for m in (0.0, 0.05, 0.10):     # turn-level with the two-model centred mean
            add("turn-fuse", level="turn", gap=g, pool="mean", models=EC, tf="c", rule="mean", margin=m)
            add("turn-fuse", level="turn", gap=g, pool="mean", models=EC, tf="c", rule="mean", margin=m, override=0.15)
    # 3. third model(s)
    av = available_models()
    thirds = [m for m in av if m not in BASE_MODELS]
    for t3 in thirds:
        for m in M:
            add("third", models=(t3,), tf="raw", margin=m)
            add("third", models=("eres2netv2_zh", t3), tf="c", rule="mean", margin=m)
            add("third", models=EC + (t3,), tf="c", rule="mean", margin=m)
            add("third", models=EC + (t3,), tf="c", rule="agree", margin=m)
        for zm in (0.0, 0.25, 0.5):
            add("third", models=EC + (t3,), tf="c", rule="z", margin=zm)
    if len(thirds) >= 2:
        allm = tuple(av)
        for m in M:
            add("third", models=allm, tf="c", rule="mean", margin=m)
    return cfgs, fam


def run_grid(cfgs):
    scores, labs, infos = {}, {}, {}
    for n, c in cfgs.items():
        scores[n] = {}
        for key in recordings():
            hyps, lab, info = pipeline(key, c)
            labs[(n, key)], infos[(n, key)] = lab, info
            scores[n][key] = P.score("reattr2", key, [h.replace(speaker=l) for h, l in zip(hyps, lab)], fast=True)["cpCER"]
    return scores, labs, infos


# ============================================================================== ORACLE ====
def oracle_moves(labs, infos, cfgs):
    """ORACLE move accuracy of the centroid/turn step (moves relative to the post-split labels), and of
    all moves relative to MOSS."""
    rows = []
    cache = {}
    for (n, key), lab in labs.items():
        hyps = anchor(key)
        after = infos[(n, key)]["after_split"]
        corr, clean, _ = oracle_move_correct(key, lab)
        mv = [i for i in range(len(lab)) if lab[i] != after[i]]
        mvc = [i for i in mv if clean[i] is not None]
        allmv = [i for i in range(len(lab)) if lab[i] != hyps[i].speaker]
        allc = [i for i in allmv if clean[i] is not None]
        rows.append({"config": n, "recording": key, "n_moves": len(mv), "n_moves_clean": len(mvc),
                     "n_moves_correct": sum(bool(corr[i]) for i in mvc),
                     "moved_s": round(sum(hyps[i].end - hyps[i].start for i in mv), 1),
                     "n_all_moves_vs_MOSS": len(allmv), "n_all_clean": len(allc),
                     "n_all_correct": sum(bool(corr[i]) for i in allc)})
    return rows


def _eer(same, sc):
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, _ = roc_curve(same, sc)
    return 100 * float(fpr[np.nanargmin(np.abs((1 - tpr) - fpr))]), float(roc_auc_score(same, sc))


def oracle_eer():
    """ORACLE EER of pairwise segment similarity on clean-labelled segments (non-overlapped variant,
    same segment set for every model/fusion), per recording; plus turn-level EER (gap 1.0 / 0.5, mean
    pooling and re-embedding) on clean turns."""
    rows = []
    av = available_models()
    for key in recordings():
        hyps = anchor(key)
        lab, ovs = oracle_seg_labels(key)
        ok = [i for i in range(len(hyps)) if lab[i] and all(_ok(seg_E(m, key)[0], i) for m in av)]
        y = np.array([lab[i] for i in ok])
        iu = np.triu_indices(len(ok), 1)
        same = (y[:, None] == y[None, :])[iu]

        def S_of(models, tf, how="mean"):
            Xs = [transform(seg_E(m, key)[0], tf)[ok] for m in models]
            Ss = [X @ X.T for X in Xs]
            if how == "z":
                Ss = [(S - S[iu].mean()) / S[iu].std() for S in Ss]
            return np.mean(Ss, 0)[iu]
        sims = {}
        for m in av:
            sims[f"{m} raw"] = S_of([m], "raw")
            sims[f"{m} c"] = S_of([m], "c")
            sims[f"{m} w"] = S_of([m], "w")
        EC = ["eres2netv2_zh", "campplus_zh"]
        for tf in ("raw", "c", "w"):
            sims[f"E+C mean-{tf}"] = S_of(EC, tf)
        sims["E+C z-raw"] = S_of(EC, "raw", "z")
        sims["E+C z-c"] = S_of(EC, "c", "z")
        sims["E+C rank-avg"] = None
        for t3 in [m for m in av if m not in BASE_MODELS]:
            sims[f"E+{SHORT[t3]} mean-c"] = S_of(["eres2netv2_zh", t3], "c")
            sims[f"E+C+{SHORT[t3]} mean-c"] = S_of(EC + [t3], "c")
        if len(av) > 3:
            sims["all mean-c"] = S_of(av, "c")
        for k, sc in sims.items():
            if sc is None:
                continue
            e, a = _eer(same, sc)
            rows.append({"recording": key, "level": "segment", "similarity": k, "n": len(ok), "EER_%": e, "AUC": a})
        # turn level (ERes2NetV2 raw), turns over the post-split labels, clean turn label from ORACLE overlaps
        E, ns = seg_E("eres2netv2_zh", key)
        slab, _ = step_split(hyps, E, ns, [h.speaker for h in hyps])
        RE = turn_reemb(key)
        for g in GAPS:
            turns = make_turns(hyps, slab, g)
            tl, tm, tr = [], [], []
            for t in turns:
                ov = defaultdict(float)
                for i in t:
                    for r, o in ovs[i].items():
                        ov[r] += o
                d = sum(hyps[i].end - hyps[i].start for i in t)
                best = max(ov, key=ov.get) if ov else None
                if not best or ov[best] < 0.5 * d or sum(ov.values()) - ov[best] > 0.2 * d:
                    continue
                em = turn_mean_emb(E, ns, t)
                er = RE.get(tuple(t))
                if em is None or er is None:
                    continue
                tl.append(best); tm.append(em); tr.append(_norm(er))
            y2 = np.array(tl)
            iu2 = np.triu_indices(len(tl), 1)
            same2 = (y2[:, None] == y2[None, :])[iu2]
            for nm, X in (("turn mean-pool", np.stack(tm)), ("turn re-embed", np.stack(tr))):
                e, a = _eer(same2, (X @ X.T)[iu2])
                rows.append({"recording": key, "level": f"turn g{g:g}", "similarity": f"eres2netv2_zh {nm}",
                             "n": len(tl), "EER_%": e, "AUC": a})
    return rows


# ================================================================================= run ====
def write_cfg_hyps(name, n, labs, cfgs, extra=None):
    for key in recordings():
        hyps = anchor(key)
        lab = labs[(n, key)]
        out = [h.replace(speaker=l, system=name, provenance={"anchor": ANCHOR, "method": "reattr2", "cfg_name": n,
                                                               "cfg": json.dumps({**DEFAULT, **cfgs[n]}, default=str),
                                                               "orig_speaker": h.speaker, **(extra or {})})
               for h, l in zip(hyps, lab)]
        write_jsonl(out, HYPS_ROOT / name / f"{key}.jsonl")


def write_loso(name, sel, labs, cfgs):
    for s, n in sel.items():
        for d in DEVICES:
            key = f"{s}_{d}"
            hyps = anchor(key)
            out = [h.replace(speaker=l, system=name, provenance={
                "anchor": ANCHOR, "method": "reattr2", "selected": n, "cfg": json.dumps({**DEFAULT, **cfgs[n]}, default=str),
                "selection": "LOSO, params shared across D1/R1, chosen on the other 2 sessions (4 recordings)",
                "orig_speaker": h.speaker}) for h, l in zip(hyps, labs[(n, key)])]
            write_jsonl(out, HYPS_ROOT / name / f"{key}.jsonl")


def safe(n):
    return n.replace("+", "_").replace("[", "(").replace("]", ")").replace(",", "_")


def run():
    import pandas as pd
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs, fam = build_grid()
    scores, labs, infos = run_grid(cfgs)
    t_grid = time.time() - t0
    base_n = cfg_name(dict(margin=0.05))
    repro = {k: P.score(BEST_NAME, k, read_jsonl(HYPS_ROOT / BEST_NAME / f"{k}.jsonl"), fast=True)["cpCER"] for k in recordings()}
    repro_ok = all(abs(repro[k] - scores[base_n][k]) < 1e-12 for k in recordings())

    mv = pd.DataFrame(oracle_moves(labs, infos, cfgs))
    eer = pd.DataFrame(oracle_eer())

    # ---- per-config table
    rows = []
    for n in cfgs:
        r = {"family": fam[n], "config": n}
        for k in recordings():
            r[k] = scores[n][k] * 100
        for d in DEVICES:
            r[f"{d}_mean"] = np.mean([scores[n][f"{s}_{d}"] for s in SESSIONS]) * 100
        m = mv[mv.config == n]
        r["moves"] = int(m.n_moves.sum())
        r["moves_clean"] = int(m.n_moves_clean.sum())
        r["ORACLE_move_acc_%"] = 100 * m.n_moves_correct.sum() / max(1, m.n_moves_clean.sum())
        r["moves_6-6"] = int(m[m.recording.str.startswith("20260909-6")].n_moves.sum())
        r["ORACLE_move_acc_6-6_%"] = 100 * m[m.recording.str.startswith("20260909-6")].n_moves_correct.sum() / max(
            1, m[m.recording.str.startswith("20260909-6")].n_moves_clean.sum())
        rows.append(r)
    gdf = pd.DataFrame(rows)

    # ---- LOSO per family (family alone, and family + current-best m-grid)
    base_members = [n for n in cfgs if fam[n] == "base" and cfgs[n].get("margin") is not None]
    families = {
        "fuse": [n for n in cfgs if fam[n] == "fuse"],
        "tf1": [n for n in cfgs if fam[n] == "tf1"],
        "fsplit": [n for n in cfgs if fam[n] == "fsplit"],
        "turn": [n for n in cfgs if fam[n] == "turn"],
        "turn-mean": [n for n in cfgs if fam[n] == "turn" and cfgs[n]["pool"] == "mean"],
        "turn-reemb": [n for n in cfgs if fam[n] == "turn" and cfgs[n]["pool"] == "reemb"],
        "turn-hybrid": [n for n in cfgs if fam[n] in ("turn", "turn-fuse") and cfgs[n].get("override")],
        "turn-fuse": [n for n in cfgs if fam[n] == "turn-fuse"],
        "third": [n for n in cfgs if fam[n] == "third"],
        "all": [n for n in cfgs if n != cfg_name(dict(margin=None))],
        # POST HOC (defined after seeing the grid: centring/whitening hurt, raw fusion and ERes2Net-aug looked
        # best) - reported for transparency, not eligible as a pre-registered result
        "posthoc-fuse-raw": [n for n in cfgs if fam[n] == "fuse" and cfgs[n]["tf"] == "raw"],
        "posthoc-fuse-raw-mean": [n for n in cfgs if fam[n] == "fuse" and cfgs[n]["tf"] == "raw" and cfgs[n]["rule"] == "mean"],
        "posthoc-A-only": [n for n in cfgs if tuple(cfgs[n].get("models", ())) == ("eres2net_aug_zh",)],
    }
    families = {k: v for k, v in families.items() if v}
    loso_rows, sel_rows, written = [], [], []
    for f, members in families.items():
        for with_base in (False, True):
            mem = list(dict.fromkeys((base_members if with_base else []) + members))
            if with_base and f == "all":
                continue
            sel, cv = loso_shared({n: scores[n] for n in mem}, mem)
            ins = min(mem, key=lambda n: np.mean(list(scores[n].values())))
            tag = f + ("+base" if with_base else "")
            name = f"moss-reattr2__loso-{tag}"
            write_loso(name, sel, labs, cfgs)
            written.append(name)
            # ORACLE move accuracy of the LOSO composite
            mc = mv[[(r.config == sel[r.recording.split("_")[0]]) for r in mv.itertuples()]]
            loso_rows.append({"family": tag, "n_configs": len(mem), "LOSO_D1": cv["D1"] * 100, "LOSO_R1": cv["R1"] * 100,
                              "insample_best": ins,
                              "insample_best_D1": np.mean([scores[ins][f"{s}_D1"] for s in SESSIONS]) * 100,
                              "insample_best_R1": np.mean([scores[ins][f"{s}_R1"] for s in SESSIONS]) * 100,
                              "LOSO_moves": int(mc.n_moves.sum()),
                              "LOSO_ORACLE_move_acc_%": 100 * mc.n_moves_correct.sum() / max(1, mc.n_moves_clean.sum()),
                              "selected": "; ".join(f"{s}:{sel[s]}" for s in SESSIONS)})
            for s in SESSIONS:
                sel_rows.append({"family": tag, "heldout": s, "selected": sel[s],
                                 "cpCER_D1": scores[sel[s]][f"{s}_D1"] * 100, "cpCER_R1": scores[sel[s]][f"{s}_R1"] * 100})
    ldf = pd.DataFrame(loso_rows)

    # ---- fixed-config hyps: in-sample best per family + pre-declared representatives
    fixed = {}
    for f, members in families.items():
        if f == "all":
            continue
        ins = min(members, key=lambda n: np.mean(list(scores[n].values())))
        fixed[ins] = f"insample-best of {f}"
    EC = ("eres2netv2_zh", "campplus_zh")
    for c, why in ((dict(models=EC, tf="c", rule="mean", margin=0.05), "pre-declared fusion (a)"),
                   (dict(models=EC, tf="raw", rule="z", margin=0.25), "pre-declared fusion (b) z"),
                   (dict(models=EC, tf="raw", rule="rank", margin=0.0), "pre-declared fusion (b) rank"),
                   (dict(models=EC, tf="raw", rule="agree", margin=0.0), "pre-declared fusion (c)"),
                   (dict(level="turn", gap=1.0, pool="mean", margin=0.05), "pre-declared turn mean"),
                   (dict(level="turn", gap=1.0, pool="reemb", margin=0.05), "pre-declared turn reemb"),
                   (dict(level="turn", gap=1.0, pool="mean", margin=0.05, override=0.15), "pre-declared hybrid"),
                   (dict(split="EC-c", margin=0.05), "pre-declared fused split")):
        n = cfg_name(c)
        if n in cfgs:
            fixed.setdefault(n, why)
    for n, why in fixed.items():
        name = f"moss-reattr2__{safe(n)}"
        write_cfg_hyps(name, n, labs, cfgs, {"why_written": why})
        written.append(name)

    # ---- full-metric scoring of written systems; results.csv
    df = P.score_systems([ANCHOR, BEST_NAME] + written)
    res_rows = []
    for sysn, g in df.groupby("system", sort=False):
        typ = "LOSO" if "__loso-" in sysn else "system"
        r = {"type": typ, "system": sysn}
        for k in recordings():
            v = g[g.recording == k].cpCER
            r[k] = float(v.iloc[0]) * 100 if len(v) else np.nan
        for d in DEVICES:
            r[f"MEAN_{d}"] = np.mean([r[f"{s}_{d}"] for s in SESSIONS])
        if sysn.startswith("moss-reattr2__") and "__loso-" not in sysn:
            n = [n for n in fixed if f"moss-reattr2__{safe(n)}" == sysn][0]
            m = mv[mv.config == n]
            r.update(config=n, moves=int(m.n_moves.sum()),
                     ORACLE_move_acc_pct=100 * m.n_moves_correct.sum() / max(1, m.n_moves_clean.sum()))
        elif "__loso-" in sysn:
            lr = ldf[ldf.family == sysn.split("__loso-")[1]].iloc[0]
            r.update(config=lr.selected, moves=lr.LOSO_moves, ORACLE_move_acc_pct=lr["LOSO_ORACLE_move_acc_%"])
        elif sysn == BEST_NAME:
            m = mv[mv.config == base_n]
            r.update(config=base_n, moves=int(m.n_moves.sum()),
                     ORACLE_move_acc_pct=100 * m.n_moves_correct.sum() / max(1, m.n_moves_clean.sum()))
        res_rows.append(r)
    # ORACLE rows: per-config oracle best-of-grid per recording (headroom only)
    orow = {"type": "ORACLE", "system": "best config per recording over the whole R2-F grid"}
    for k in recordings():
        orow[k] = min(scores[n][k] for n in cfgs) * 100
    for d in DEVICES:
        orow[f"MEAN_{d}"] = np.mean([orow[f"{s}_{d}"] for s in SESSIONS])
    res_rows.append(orow)
    rdf = pd.DataFrame(res_rows)

    gdf.to_csv(OUT / "grid.csv", index=False)
    ldf.to_csv(OUT / "loso_cv.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "loso_selection.csv", index=False)
    mv.to_csv(OUT / "ORACLE_moves_per_recording.csv", index=False)
    eer.to_csv(OUT / "ORACLE_eer.csv", index=False)
    rdf.to_csv(OUT / "results.csv", index=False)
    meta = {"repro_of_current_best_exact": repro_ok, "cpu_s_grid": round(t_grid, 1), "cpu_s_total": round(time.time() - t0, 1),
            "n_configs": len(cfgs), "models_available": available_models(), "written": written,
            "whiten_alpha": WHITEN_ALPHA}
    write_json(OUT / "meta.json", meta)
    return dict(gdf=gdf, ldf=ldf, mv=mv, eer=eer, rdf=rdf, meta=meta)


def run_only(names):
    """Reproduce selected configs only (no grid, no LOSO): write hyps/moss-reattr2__<config>/ and print the
    per-recording fast cpCER. Config names as in grid.csv, e.g. 'split+A-raw-cos-m0.05'."""
    cfgs, _ = build_grid()
    missing = [n for n in names if n not in cfgs]
    if missing:
        raise SystemExit(f"unknown config(s) {missing} (missing embedding cache?)")
    out = {}
    for n in names:
        labs = {}
        sc = {}
        for key in recordings():
            hyps, lab, _ = pipeline(key, cfgs[n])
            labs[(n, key)] = lab
            sc[key] = P.score("reattr2", key, [h.replace(speaker=l) for h, l in zip(hyps, lab)], fast=True)["cpCER"] * 100
        name = f"moss-reattr2__{safe(n)}"
        write_cfg_hyps(name, n, labs, {n: cfgs[n]}, {"why_written": "adopted configuration (run --only)"})
        out[name] = sc
        print(name, {k: round(v, 2) for k, v in sc.items()},
              "D1 %.2f R1 %.2f" % tuple(np.mean([sc[f"{s}_{d}"] for s in SESSIONS]) for d in DEVICES))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "embed":
        ms = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "-" else None
        embed_main(ms, turns=not (len(sys.argv) > 3 and sys.argv[3] == "noturns"))
    elif cmd == "turns":
        print(embed_turns())
    elif cmd == "run" and "--only" in sys.argv:
        run_only(sys.argv[sys.argv.index("--only") + 1].split(","))
    else:
        r = run()
        print(r["meta"])
        print(r["ldf"].to_string())
