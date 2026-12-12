"""Phase 2 round 2: MOSS variants as multiple diarization hypotheses of (nearly) one transcript.

Variant pool (auto-discovered under hyps/, or --pool): greedy (`moss_transcribe_diarize`), T=0.7 samples
(`moss__sampleT0.7_s*`), near-identity front-end views decoded by greedy MOSS (`moss__fe-wpe*`,
`moss__fe-lufs*`, `moss__fe-peaknorm*`). A variant missing a recording is skipped for that recording.

  1. re-attribute each variant with the current-best pipeline (vestigial split + ERes2NetV2 centroid
     m=0.05 on non-overlapped segments; embeddings of the variant's own segments, from the mixture);
  2. reference-free selection among the re-attributed variants per recording (+ trust diagnostics);
  3. DOVER-Lap-style speaker-label voting across variants (vote->re-attribution, re-attribution->vote,
     agreement gate), for nested pools of growing size and a TTA-only pool;
  4. iterated centroid reassignment (cited from results/phase2/reattribute_sens, LOSO recomputed).

Decision code never reads references; scoring goes through p2score (score_hyps vs hyps/reference);
`oracle_*` functions and ORACLE rows are reference-aware dev analysis.

    .venv/bin/python -m mtasr.ensemble.variant_ens embed [--pool sys1,sys2,...]   # GPU, cached
    .venv/bin/python -m mtasr.ensemble.variant_ens run   [--pool sys1,sys2,...]   # CPU
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict

import numpy as np

from ..asr.base import load_audio, SR
from ..data import WAV16_ROOT
from .common import md_table, write_json, char_similarity
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, split_recording, write_jsonl
from . import p2score as P
from .reattribute import EMB, MIN_S, nonovl_pieces, _norm, centroids
from .reattr_sens import step_split, step_centroid, separability, loso_shared, BEST_NAME

OUT = P.P2 / "moss_variant_ens"
MODEL = "eres2netv2_zh"
GREEDY = "moss_transcribe_diarize"
DEFAULT_PATTERNS = ["moss__sampleT0.7_s*", "moss__fe-wpe*", "moss__fe-lufs*", "moss__fe-peaknorm*"]
BASE4 = ["greedy", "s0", "s1", "s2"]
PREFIX = "moss-vens__"
VARIANTS = {}   # short name -> system dir (filled by configure)
ORDER = []


def short(system):
    if system == GREEDY:
        return "greedy"
    m = re.fullmatch(r"moss__sampleT0\.7_s(\d+)", system)
    if m:
        return f"s{m.group(1)}"
    return system[len("moss__fe-"):] if system.startswith("moss__fe-") else system


def configure(pool=None):
    """pool: list of system dirs (greedy always included first), or None = glob DEFAULT_PATTERNS.
    Order: greedy, samples by seed, front-end views alphabetically."""
    if pool is None:
        found = []
        for pat in DEFAULT_PATTERNS:
            found += [d.name for d in sorted(HYPS_ROOT.glob(pat)) if d.is_dir() and any(d.glob("*.jsonl"))]
    else:
        found = [p for p in pool if p != GREEDY]
    samp = sorted([f for f in found if short(f).startswith("s") and short(f)[1:].isdigit()], key=lambda f: int(short(f)[1:]))
    fe = sorted(f for f in found if f not in samp)
    VARIANTS.clear()
    VARIANTS["greedy"] = GREEDY
    for f in samp + fe:
        VARIANTS[short(f)] = f
    ORDER[:] = list(VARIANTS)
    return VARIANTS


def has(v, key):
    return (HYPS_ROOT / VARIANTS[v] / f"{key}.jsonl").exists()


def load_hyps(v, key):
    return read_jsonl(HYPS_ROOT / VARIANTS[v] / f"{key}.jsonl")


def emb_path(v, key):
    # greedy == the baseline whose cache already exists (identical segments, checked by signature)
    if v == "greedy":
        return EMB / MODEL / f"{key}.npz"
    return EMB / MODEL / f"{VARIANTS[v]}__{key}.npz"


def _sig(hyps):
    return [[h.start, h.end, h.speaker] for h in hyps]


# ------------------------------------------------------------------------------ embeddings ----
def embed_all(max_batch=4):
    """Same code path as reattribute.embed_all (full + non-overlapped segment embeddings from the
    16 kHz mixture; front-end views only perturb the MOSS decode, the embeddings stay on the mixture)."""
    import torch
    from ..speaker.embedding import get_embedder
    emb, times = None, {}
    t_all = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for v in ORDER:
        for key in recordings():
            if not has(v, key):
                print(f"[vens] skip {v} {key}: no hyps", flush=True)
                continue
            p = emb_path(v, key)
            hyps = load_hyps(v, key)
            sig = _sig(hyps)
            if p.exists() and json.loads(str(np.load(p, allow_pickle=False)["sig"])) == sig:
                continue
            if v == "greedy":
                raise RuntimeError(f"baseline cache missing/stale: {p}")
            if emb is None:
                emb = get_embedder(MODEL, device="cuda", max_batch=max_batch)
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
            ef = emb.embed(full_w) if full_w else np.zeros((0, 192), np.float32)
            en = emb.embed(no_w) if no_w else np.zeros((0, 192), np.float32)
            dt = time.time() - t0
            dim = ef.shape[1] if len(ef) else 192
            F = np.full((len(hyps), dim), np.nan, np.float32)
            N = np.full((len(hyps), dim), np.nan, np.float32)
            F[full_idx] = ef
            N[no_idx] = en
            nonovl_s = np.array([sum(b - a for a, b in nonovl_pieces(hyps, i)) for i in range(len(hyps))], np.float32)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p, full=F, nonovl=N, nonovl_s=nonovl_s, sig=json.dumps(sig))
            times[f"{VARIANTS[v]}/{key}"] = round(dt, 1)
            print(f"[vens] {v} {key}: full {len(full_idx)} nonovl {len(no_idx)} in {dt:.1f}s "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    if emb is not None:
        del emb
        import gc
        gc.collect(); torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    wp = OUT / "embed_walltime.json"
    old = json.loads(wp.read_text()) if wp.exists() else {}
    if times:
        times["_last_run_total_incl_load_s"] = round(time.time() - t_all, 1)
        times["_last_run_peak_torch_alloc_gb"] = round(peak, 2)
        old.update(times)
        write_json(wp, old)


_EC = {}


def get_E(v, key):
    """Non-overlapped-only embeddings, unit-normalised; NaN rows = < 0.6 s non-overlapped speech."""
    if (v, key) not in _EC:
        z = np.load(emb_path(v, key), allow_pickle=False)
        assert json.loads(str(z["sig"])) == _sig(load_hyps(v, key)), f"stale embedding cache {v} {key}"
        N = z["nonovl"]
        E = _norm(np.nan_to_num(N)) + np.where(np.isnan(N), np.nan, 0.0)
        _EC[(v, key)] = (E.astype(np.float32), z["nonovl_s"])
    return _EC[(v, key)]


def reattr(hyps, E, ns, labels=None, margin=0.05, iters=1):
    """Current-best pipeline: vestigial split (1% chars, het) -> centroid m on non-overlapped segs.
    Returns (final labels, labels after split)."""
    labels = list(labels) if labels is not None else [h.speaker for h in hyps]
    lab_s, _ = step_split(hyps, E, ns, labels)
    return step_centroid(hyps, E, ns, lab_s, margin, iters), lab_s


def make_out(name, hyps, labels, **prov):
    return [h.replace(speaker=l, system=name, provenance={**(h.provenance or {}), "orig_speaker": h.speaker,
                                                          "method": "variant_ens", **prov})
            for h, l in zip(hyps, labels)]


def dirname(name):
    """Filesystem/shell-friendly hyps dir name for a config label."""
    return PREFIX + name.replace("[", "_").replace("]", "").replace(",", "_").replace(":", "_").replace("(", "_").replace(")", "")


def write_sys(name, by_rec):
    """by_rec: {key: list[Hyp]} (already relabelled)."""
    for key, hs in by_rec.items():
        write_jsonl([h.replace(system=dirname(name)) for h in hs], HYPS_ROOT / dirname(name) / f"{key}.jsonl")


# ------------------------------------------------------------------------- selection criteria ----
def crit_intra_inter(hyps, E, ns, labels, min_s=1.0):
    """mean seg-to-own-centroid cosine minus mean inter-centroid cosine (non-ovl segs >= min_s)."""
    idx = [i for i in range(len(hyps)) if not np.isnan(E[i]).any() and ns[i] >= min_s]
    lab = np.array([labels[i] for i in idx])
    X = E[idx]
    spk = [s for s in sorted(set(lab)) if (lab == s).sum() >= 2]
    keep = np.isin(lab, spk)
    X, lab = X[keep], lab[keep]
    if len(spk) < 2:
        return np.nan
    C = {s: _norm(X[lab == s].mean(0)) for s in spk}
    intra = float(np.mean([X[t] @ C[lab[t]] for t in range(len(lab))]))
    inter = float(np.mean([C[a] @ C[b] for k, a in enumerate(spk) for b in spk[k + 1:]]))
    return intra - inter


def _pick_max(vals):
    """vals {variant: score} (dict order = pool order, greedy first); NaN never wins; ties -> pool order."""
    order = list(vals)
    ok = {v: x for v, x in vals.items() if x == x}
    return max(order, key=lambda v: (ok.get(v, -np.inf), -order.index(v))) if ok else "greedy"


# ------------------------------------------------------------------------------ label voting ----
FR = 0.01  # 10 ms frames


def _activity(hyps, labels, n):
    act = {}
    for h, l in zip(hyps, labels):
        a = act.setdefault(l, np.zeros(n, bool))
        a[int(round(h.start / FR)):int(round(h.end / FR))] = True
    return act


def align_spaces(base_hyps, base_labels, others):
    """DOVER-Lap-style incremental global alignment. others: [(hyps, labels)]. The label space starts
    with the base speakers; each other system's speakers are Hungarian-matched to the current space
    on frame-level co-activity (10 ms); unmatched / zero-overlap speakers open new labels (N1, N2...).
    Returns a list of {orig_label: space_label} per other system."""
    from scipy.optimize import linear_sum_assignment
    n = int(np.ceil(max([h.end for h in base_hyps] + [h.end for hs, _ in others for h in hs]) / FR)) + 2
    space = _activity(base_hyps, base_labels, n)
    maps, k = [], 1
    for hs, ls in others:
        act = _activity(hs, ls, n)
        vs, ss = sorted(act), list(space)
        W = np.array([[float(np.sum(act[a] & space[b])) for b in ss] for a in vs])
        r, c = linear_sum_assignment(-W)
        mp = {vs[i]: ss[j] for i, j in zip(r, c) if W[i, j] > 0}
        for a in vs:
            if a not in mp:
                while f"N{k}" in space:
                    k += 1
                mp[a] = f"N{k}"
                space[mp[a]] = act[a].copy()
        maps.append(mp)
    return maps


def vote(base_hyps, base_labels, others, w_base=1.0, textmatch=False, tm_thr=60):
    """Per base segment: votes = w_base for its label + for each other system, its (mapped) labels of
    the segments overlapping the base span, weighted by overlap fraction (a system's total <= 1).
    textmatch: only other-system segments whose text matches (rapidfuzz partial_ratio >= tm_thr)."""
    from rapidfuzz import fuzz
    from ..textnorm import normalize
    maps = align_spaces(base_hyps, base_labels, others)
    btxt = [normalize(h.text or "") for h in base_hyps]
    prepared = []
    for (hs, ls), mp in zip(others, maps):
        st = np.array([h.start for h in hs]); en = np.array([h.end for h in hs])
        prepared.append((hs, [mp[l] for l in ls], st, en, [normalize(h.text or "") for h in hs]))
    new = list(base_labels)
    for i, h in enumerate(base_hyps):
        d = max(h.end - h.start, 1e-3)
        votes = defaultdict(float)
        votes[base_labels[i]] += w_base
        for hs, ml, st, en, tx in prepared:
            ov = np.minimum(en, h.end) - np.maximum(st, h.start)
            js = np.nonzero(ov > 0)[0]
            wv = defaultdict(float)
            for j in js:
                if textmatch:
                    a, b = btxt[i], tx[j]
                    if not a or not b or fuzz.partial_ratio(a, b) < tm_thr:
                        continue
                wv[ml[j]] += ov[j] / d
            tot = sum(wv.values())
            for l, x in wv.items():
                votes[l] += x / max(1.0, tot)
        win = max(votes, key=lambda l: (votes[l], l == base_labels[i]))
        if win != base_labels[i] and votes[win] > votes[base_labels[i]]:
            new[i] = win
    return new


# ---------------------------------------------------------------------------- ORACLE helpers ----
def oracle_clean(key, hyps):
    """ORACLE: clean ref label per segment (dominant ref spk >= 50%, others <= 20%) + overlaps."""
    from .schema import load_reference
    ref = load_reference(key)
    lab, ovs = [], []
    for h in hyps:
        ov = defaultdict(float)
        for u in ref:
            o = min(h.end, u.end) - max(h.start, u.start)
            if o > 0:
                ov[u.speaker] += o
        d = h.end - h.start
        best = max(ov, key=ov.get) if ov else None
        lab.append(best if best and ov[best] >= 0.5 * d and sum(ov.values()) - ov[best] <= 0.2 * d else None)
        ovs.append(dict(ov))
    return lab, ovs


def oracle_moves(key, hyps, old, new):
    """ORACLE: of the relabelled segments with a clean ref label, how many end on a label whose
    dominant ref speaker (time overlap, over the final labelling) is the segment's ref speaker, and
    how many were already right before (dominant ref of the old labelling)."""
    lab, ovs = oracle_clean(key, hyps)

    def domr(labels):
        dom = defaultdict(lambda: defaultdict(float))
        for l, ov in zip(labels, ovs):
            for r, o in ov.items():
                dom[l][r] += o
        return {l: max(v, key=v.get) for l, v in dom.items() if v}
    dn, do = domr(new), domr(old)
    moved = [i for i in range(len(hyps)) if new[i] != old[i]]
    clean = [i for i in moved if lab[i]]
    good = sum(dn.get(new[i]) == lab[i] for i in clean)
    was = sum(do.get(old[i]) == lab[i] for i in clean)
    return {"n_relabelled": len(moved), "n_relabelled_clean": len(clean), "moved_to_correct": good,
            "moved_away_from_correct": was, "frac_correct": good / len(clean) if clean else np.nan}


# ------------------------------------------------------------------------------------- driver ----
def _score_task(args):
    name, key, hyps, fast = args
    return name, key, P.score(name, key, hyps, fast=fast)


def score_many(items, fast, jobs=12):
    """items: {(name, key): hyps} -> {(name, key): metrics}."""
    from concurrent.futures import ProcessPoolExecutor
    out = {}
    with ProcessPoolExecutor(jobs) as ex:
        for name, key, m in ex.map(_score_task, [(n, k, h, fast) for (n, k), h in items.items()], chunksize=1):
            out[(name, key)] = m
    return out

# ------------------------------------------------------------------------------------- driver ----
W_GRID = [1.0, 1.5, 2.0]
TM_GRID = [False, True]


def _tag(w, tm):
    return f"w{w:g}{'-tm' if tm else ''}"


def pool_defs():
    """name -> (members, name suffix, write hyps?). Sampling-seed pools and the TTA pool are kept separate
    (never mixed): p4 = greedy + s0-s2 (round-2 names, no suffix); seeds<n> = greedy + the first n-1 seeds
    (nested, n >= 5); tta<n> = greedy + all front-end views. (Before 2026-12-12 evening, p5/p6 were mixed
    seed+view prefixes; the `*-p5`/`*-p6` hyps dirs are from that older layout.)"""
    P = {}
    seeds = ["greedy"] + [v for v in ORDER if re.fullmatch(r"s\d+", v)]
    if all(v in seeds for v in BASE4):
        P["p4"] = (BASE4, "", True)
    for n in range(5, len(seeds) + 1):
        P[f"seeds{n}"] = (seeds[:n], f"-seeds{n}", n == len(seeds))
    fe = [v for v in ORDER if VARIANTS[v].startswith("moss__fe-")]
    if fe:
        P[f"tta{1 + len(fe)}"] = (["greedy"] + fe, f"-tta{1 + len(fe)}", True)
    return P


def run():
    import pandas as pd
    from scipy.stats import spearmanr
    from .moss_family import sym_dist
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    keys = recordings()
    H = {(v, k): load_hyps(v, k) for v in ORDER for k in keys if has(v, k)}
    systems, meta, extra = {}, {}, {}

    def add(name, by_rec, family, pool="", write=True, **kw):
        systems[name] = by_rec
        meta[name] = {"family": family, "pool": pool, "write": write, **kw}

    # ---- 1. re-attribute every variant ------------------------------------------------------------
    RA, SPL = {}, {}
    for (v, k), hy in H.items():
        E, ns = get_E(v, k)
        RA[(v, k)], SPL[(v, k)] = reattr(hy, E, ns)
    best = {k: read_jsonl(HYPS_ROOT / BEST_NAME / f"{k}.jsonl") for k in keys}
    repro = all([h.speaker for h in best[k]] == RA[("greedy", k)] for k in keys)
    print(f"[vens] pool {ORDER}; reproduction of {BEST_NAME}: {repro}", flush=True)
    add("raw__current-best", best, "reference", note="current best (existing hyps)", write=False)
    for v in ORDER:
        ks = [k for k in keys if has(v, k)]
        add(f"raw__{v}", {k: H[(v, k)] for k in ks}, "raw variant", note=VARIANTS[v], write=False)
        add(f"ra__{v}", {k: make_out(f"ra__{v}", H[(v, k)], RA[(v, k)], base=VARIANTS[v],
                                       step="split+centroid-m0.05-nonovlonly") for k in ks}, "re-attributed variant")

    # ---- per-recording criterion values (pool independent) ----------------------------------------
    CV = {}
    for (v, k), hy in H.items():
        E, ns = get_E(v, k)
        CV[(v, k)] = {"sil": separability(hy, E, ns, RA[(v, k)])["sil"],
                      "intra_inter": crit_intra_inter(hy, E, ns, RA[(v, k)]),
                      "nspk": len(set(RA[(v, k)]))}
    cand = {(v, k): [h.replace(speaker=l) for h, l in zip(hy, RA[(v, k)])] for (v, k), hy in H.items()}
    DIST = {}

    def dist(k, a, b):
        kk = (k, *sorted((a, b)))
        if kk not in DIST:
            DIST[kk] = sym_dist(cand[(a, k)], cand[(b, k)])
        return DIST[kk]

    # ---- 2+3. per pool: selection + voting --------------------------------------------------------
    POOLS = pool_defs()
    crit_rows, picks_all, vote_lab, vote_ref, vote_base, pool_size = [], {}, {}, {}, {}, {}
    for pname, (members, sfx, wr) in POOLS.items():
        avail = {k: [v for v in members if has(v, k)] for k in keys}
        pool_size[pname] = {k: len(a) for k, a in avail.items()}
        picks = defaultdict(dict)
        for k in keys:
            av = avail[k]
            vals = {c: {v: CV[(v, k)][c] for v in av} for c in ("sil", "intra_inter", "nspk")}
            mbr = {v: sum(dist(k, v, u) for u in av if u != v) for v in av}
            picks["sil-max"][k] = _pick_max(vals["sil"])
            picks["intra-inter-max"][k] = _pick_max(vals["intra_inter"])
            picks["nspk-max"][k] = _pick_max(vals["nspk"])
            cnt = defaultdict(int)
            for v in av:
                cnt[vals["nspk"][v]] += 1
            mode_n = max(cnt, key=lambda n: (cnt[n], n == vals["nspk"]["greedy"]))
            picks["nspk-mode"][k] = next(v for v in av if vals["nspk"][v] == mode_n)
            picks["mbr-medoid"][k] = min(av, key=lambda v: (mbr[v], av.index(v)))
            for v in av:
                crit_rows.append({"pool": pname, "recording": k, "variant": v, "silhouette": vals["sil"][v],
                                  "intra_minus_inter": vals["intra_inter"][v], "n_spk_after_RA": vals["nspk"][v],
                                  "mbr_sum_dist": mbr[v]})
        picks_all[pname] = {c: dict(p) for c, p in picks.items()}
        for c, pk in picks.items():
            add(f"sel__{c}{sfx}", {k: make_out(f"sel__{c}", H[(pk[k], k)], RA[(pk[k], k)], base=VARIANTS[pk[k]],
                                                 selection=c, pool=pname) for k in keys},
                "selection", pool=pname, write=wr, picks=dict(pk))
        # voting
        full = pname == "p4"
        for w in W_GRID:
            for tm in TM_GRID:
                tag = _tag(w, tm)
                for k in keys:
                    av = avail[k]
                    E, ns = get_E("greedy", k)
                    g = H[("greedy", k)]
                    graw = [h.speaker for h in g]
                    oth_raw = [(H[(v, k)], [h.speaker for h in H[(v, k)]]) for v in av if v != "greedy"]
                    oth_ra = [(H[(v, k)], RA[(v, k)]) for v in av if v != "greedy"]
                    V0 = vote(g, graw, oth_raw, w, tm)
                    Vp, _ = reattr(g, E, ns, labels=V0)
                    Vq = vote(g, RA[("greedy", k)], oth_ra, w, tm)
                    for nm, lab, ref in ((f"vote-only[{tag}]{sfx}", V0, graw), (f"vote-pre[{tag}]{sfx}", Vp, graw),
                                         (f"vote-post[{tag}]{sfx}", Vq, RA[("greedy", k)])):
                        vote_lab.setdefault(nm, {})[k] = lab
                        vote_ref.setdefault(nm, {})[k] = ref
                        vote_base[nm] = ("greedy", pname, wr)
                    if not full:
                        continue
                    S = SPL[("greedy", k)]
                    Vs = vote(g, S, oth_ra, w, tm)
                    for m in (0.0, 0.025, 0.05):
                        C = step_centroid(g, E, ns, S, m)
                        nm = f"agree[{tag},m{m:g}]"
                        vote_lab.setdefault(nm, {})[k] = [c if c == vv else s for c, vv, s in zip(C, Vs, S)]
                        vote_ref.setdefault(nm, {})[k] = S
                        vote_base[nm] = ("greedy", pname, wr)
                    for b in av[1:]:
                        oth = [(H[(v, k)], RA[(v, k)]) for v in av if v != b]
                        nm = f"vote-post-base{b}[{tag}]"
                        vote_lab.setdefault(nm, {})[k] = vote(H[(b, k)], RA[(b, k)], oth, w, tm)
                        vote_ref.setdefault(nm, {})[k] = RA[(b, k)]
                        vote_base[nm] = (b, pname, wr)
        print(f"[vens] pool {pname} ({members}) done at {time.time() - t0:.0f}s", flush=True)
    for nm, labs in vote_lab.items():
        b, pname, wr = vote_base[nm]
        fam = re.sub(r"\[.*$", "", nm)
        add(nm, {k: make_out(nm, H[(b, k)], labs[k], base=VARIANTS[b], config=nm, pool=pname) for k in keys},
            "voting:" + fam, pool=pname, write=wr, base=b)

    # ---- 4. iterated centroid ---------------------------------------------------------------------
    for it in (2, 3):
        nm = f"iter-centroid[m0.05,it{it}]"
        add(nm, {k: make_out(nm, H[("greedy", k)], reattr(H[("greedy", k)], *get_E("greedy", k), iters=it)[0],
                             iters=it) for k in keys}, "iterated centroid")
    print(f"[vens] built {len(systems)} systems in {time.time() - t0:.1f}s", flush=True)

    # ---- scoring ----------------------------------------------------------------------------------
    items = {(n, k): hs for n, by in systems.items() for k, hs in by.items()}
    fast = score_many(items, fast=True)
    cp = {n: {k: fast[(n, k)]["cpCER"] for k in by} for n, by in systems.items()}

    # LOSO (params shared across D1/R1, both devices of the held-out session held out together)
    loso_defs = {}
    for pname, (members, sfx, wr) in POOLS.items():
        P_ = lambda n: meta[n]["pool"] == pname
        loso_defs[f"LOSO:selection-criterion{sfx}"] = ([n for n in systems if P_(n) and meta[n]["family"] == "selection"], pname, wr)
        fams = sorted({meta[n]["family"] for n in systems if P_(n) and meta[n]["family"].startswith("voting:")})
        for f in fams:
            loso_defs[f"LOSO:{f}{sfx}"] = ([n for n in systems if P_(n) and meta[n]["family"] == f], pname, wr)
        loso_defs[f"LOSO:all-greedy-base-voting+current-best{sfx}"] = (
            ["ra__greedy"] + [n for n in systems if P_(n) and meta[n]["family"] in
                              ("voting:vote-only", "voting:vote-pre", "voting:vote-post", "voting:agree")], pname, wr)
    full6 = [v for v in ORDER if all(has(v, k) for k in keys)]
    loso_defs["LOSO:ra-variant"] = ([f"ra__{v}" for v in full6], "", True)
    loso_defs["LOSO:iters(m0.05)"] = (["ra__greedy", "iter-centroid[m0.05,it2]", "iter-centroid[m0.05,it3]"], "", True)
    loso_rows = []
    for ln, (members, pname, wr) in loso_defs.items():
        sel, cvv = loso_shared({n: cp[n] for n in members}, members)
        lname = "loso__" + ln.split(":", 1)[1].replace("+", "-plus-")
        by = {f"{s}_{d}": [h.replace(provenance={**(h.provenance or {}), "loso_selected": n})
                           for h in systems[n][f"{s}_{d}"]] for s, n in sel.items() for d in DEVICES}
        add(lname, by, ln, pool=pname, write=wr, type="LOSO")
        for k in keys:
            items[(lname, k)] = by[k]
        loso_rows.append({"loso_family": ln, "pool": pname, "n_configs": len(members), "D1_LOSO": cvv["D1"] * 100,
                          "R1_LOSO": cvv["R1"] * 100,
                          "selected (held-out session: config)": "; ".join(f"{s}: {n}" for s, n in sel.items())})

    # ORACLE best-of-pool + trust diagnostics of the criteria
    diag_rows = []
    for pname, (members, sfx, wr) in POOLS.items():
        orc = {}
        for k in keys:
            av = [v for v in members if has(v, k)]
            c = {v: cp[f"ra__{v}"][k] * 100 for v in av}
            ob = min(av, key=lambda v: (c[v], av.index(v)))
            orc[k] = systems[f"ra__{ob}"][k]
            extra[(f"ORACLE__best-of-pool{sfx or '-p4'}", k)] = {"oracle_pick": ob}
            pk = picks_all[pname]
            cb = [CV[(v, k)]["intra_inter"] for v in av]
            ca = [CV[(v, k)]["sil"] for v in av]
            cc = [c[v] for v in av]
            diag_rows.append({
                "pool": pname, "recording": k, "pool_size": len(av),
                "spearman_b_vs_cpCER": spearmanr(cb, cc).correlation if len(set(cc)) > 1 else np.nan,
                "spearman_a_vs_cpCER": spearmanr(ca, cc).correlation if len(set(cc)) > 1 else np.nan,
                "oracle_pick": ob, "oracle_cpCER": c[ob],
                "b_pick": pk["intra-inter-max"][k], "b_regret": c[pk["intra-inter-max"][k]] - c[ob],
                "a_pick": pk["sil-max"][k], "a_regret": c[pk["sil-max"][k]] - c[ob],
                "greedy_regret": c["greedy"] - c[ob],
                "random_pick_expected_regret": float(np.mean(cc)) - c[ob],
                "b_margin_pick_minus_greedy": CV[(pk["intra-inter-max"][k], k)]["intra_inter"] - CV[("greedy", k)]["intra_inter"],
                "b_rank_of_oracle": int(1 + sorted(av, key=lambda v: -CV[(v, k)]["intra_inter"]).index(ob))})
        nm = f"ORACLE__best-of-pool{sfx or '-p4'}"
        add(nm, orc, "ORACLE", pool=pname, write=False, type="ORACLE")
        for k in keys:
            items[(nm, k)] = orc[k]
    diag = pd.DataFrame(diag_rows)

    full = score_many(items, fast=False)
    print(f"[vens] scored in {time.time() - t0:.1f}s", flush=True)

    # ORACLE relabel accuracy for voting configs and the re-attributed variants
    mv_rows = []
    for nm in list(vote_lab) + [f"ra__{v}" for v in ORDER]:
        b = vote_base[nm][0] if nm in vote_base else nm[4:]
        for k in systems[nm]:
            hy = H[(b, k)]
            new = vote_lab[nm][k] if nm in vote_lab else RA[(b, k)]
            r = {"system": nm, "pool": meta[nm]["pool"], "recording": k}
            if nm in vote_ref:
                r.update({f"step_{a}": x for a, x in oracle_moves(k, hy, vote_ref[nm][k], new).items()})
            r.update({f"vs_raw_{a}": x for a, x in oracle_moves(k, hy, [h.speaker for h in hy], new).items()})
            mv_rows.append(r)
            extra.setdefault((nm, k), {}).update({"n_relabelled_step": r.get("step_n_relabelled", np.nan),
                                                  "n_relabelled_vs_raw": r["vs_raw_n_relabelled"]})
    mv = pd.DataFrame(mv_rows)
    mv.to_csv(OUT / "relabel_ORACLE.csv", index=False)

    # ---- write hyps for deployable systems --------------------------------------------------------
    for n, by in systems.items():
        if n.startswith("ORACLE") or not meta[n]["write"]:
            continue
        write_sys(n, by)

    # ---- tables -----------------------------------------------------------------------------------
    rows = []
    for n, by in systems.items():
        typ = meta[n].get("type") or "system"
        if n == "raw__current-best":
            hd = BEST_NAME
        elif n.startswith("raw__"):
            hd = meta[n]["note"]
        elif typ == "ORACLE" or not meta[n]["write"]:
            hd = ""
        else:
            hd = dirname(n)
        pn = meta[n]["pool"]
        for k in by:
            m = full[(n, k)]
            s, d = split_recording(k)
            rows.append({"type": typ, "system": n, "family": meta[n]["family"], "pool": pn,
                         "pool_size": pool_size[pn][k] if pn in pool_size else np.nan, "hyps_dir": hd,
                         "device": d, "session": s, "recording": k,
                         "cpCER": m["cpCER"] * 100, "cpCER_sub_rate": m["cpCER_sub_rate"] * 100,
                         "cpCER_ins_rate": m["cpCER_ins_rate"] * 100, "cpCER_del_rate": m["cpCER_del_rate"] * 100,
                         "DER": m["DER"] * 100, "n_hyp_spk": m["n_hyp_spk"], "n_ref_spk": m["n_ref_spk"],
                         **extra.get((n, k), {})})
    df = pd.DataFrame(rows)
    num = ["pool_size", "cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER", "n_hyp_spk", "n_ref_spk",
           "n_relabelled_step", "n_relabelled_vs_raw"]
    mrows = []
    for (n, d), g in df.groupby(["system", "device"], sort=False):
        r = {c: g[c].iloc[0] for c in ("type", "system", "family", "pool", "hyps_dir", "device")}
        r.update(session="MEAN" if len(g) == len(SESSIONS) else f"MEAN ({len(g)}/{len(SESSIONS)})", recording=f"MEAN_{d}")
        for c in num:
            if c in g:
                r[c] = g[c].mean()
        mrows.append(r)
    allrows = pd.concat([df, pd.DataFrame(mrows)], ignore_index=True)
    allrows.to_csv(OUT / "results.csv", index=False)
    crit = pd.DataFrame(crit_rows)
    crit.to_csv(OUT / "selection_criteria.csv", index=False)
    loso = pd.DataFrame(loso_rows)
    loso.to_csv(OUT / "loso.csv", index=False)
    diag.to_csv(OUT / "criterion_trust.csv", index=False)
    wall = time.time() - t0
    write_json(OUT / "meta.json", {"pool": VARIANTS, "pools": {p: {"members": m, "suffix": s, "hyps_written": w,
                                                                    "size_per_recording": pool_size[p]}
                                                                for p, (m, s, w) in POOLS.items()},
                                   "reproduction_of_current_best": repro, "cpu_wall_s": round(wall, 1),
                                   "picks": picks_all, "systems": {n: meta[n] for n in systems}})
    return dict(df=allrows, crit=crit, loso=loso, mv=mv, diag=diag, picks=picks_all, repro=repro, wall=wall,
                pools=POOLS, pool_size=pool_size)


CONCLUSION = """## Conclusion (written for the pool as of 2026-12-12: greedy, s0-s2, wpe10, lufs23 [4/6 recordings])

The generated tables update on re-run. This text does not, so re-check it when the pool grows.

* **Nothing beats the current best on both in-sample and LOSO on both devices with a defensible margin.**
  The current best is 34.71 / 36.57 in-sample and 34.79 / 36.64 LOSO.
* **TTA views alone.** After re-attribution, wpe10 gets 35.09 / 36.31. lufs23, on the 2 sessions it covers, gets
  42.21 / 44.22, against 41.95 / 44.38 for the current best on those sessions. Both are the current best +-0.4 pp,
  as expected for near-identity audio. The ORACLE best-of-pool for the TTA pool (greedy, lufs23, wpe10) is
  34.59 / 36.30, so there is very little headroom. MBR medoid over that pool reaches 34.69 / 36.32 and LOSO over
  criteria 34.73 / 36.32. Both are nominally better on both devices, but the difference is <= 0.3 pp and comes
  from one recording (20260909-6_R1 picks wpe10, 55.20 vs 55.96). That is noise, not a result.
* **Criterion (b), intra minus inter, over p6.** In-sample it is unchanged at 34.28 / 34.08: it never picks a
  front-end view. LOSO over criteria gives 34.90 / 36.64. Trust diagnostics:
  - Mean Spearman(b, cpCER) is -0.29 and negative on 4 of 6 recordings. It is strongly negative only on
    20260909-6 (-0.66 / -0.77) and +0.70 on 20260915-6_D1.
  - Mean regret vs the ORACLE is 0.32 pp, against 1.78 for greedy and 2.23 for a random pick.
  - That advantage comes entirely from 20260909-6, where the partitions differ by 5-8 pp. It also avoids the
    catastrophic s0 on 20260915-6_R1 (36 %). On the 4 easy recordings, (b) costs 0.13-0.60 pp over the ORACLE,
    and greedy's regret is smaller there (0.05-0.27).
  - **(b) picks s1 on 5 of 6 recordings.** The winning margin is 0.004-0.014 everywhere except 20260909-6_D1
    (0.138). On 20260909-6_R1, the recording that carries the R1 gain, the margin is 0.014, inside the range of
    the easy recordings. So no threshold could separate "trust" from "noise".
  - **Verdict:** (b) behaves like a weak safety filter. It rejects grossly wrong partitions (the 5-speaker or
    6-speaker variants, or ones much worse in silhouette terms). But the headline R1 gain is mostly the luck of
    seed s1, which (b) happens to prefer across the board. That is closer to luck than to mechanism. It is
    worth re-testing once s3-s5 exist: if (b) keeps choosing a single seed across recordings, that confirms the
    bias.
* **Voting vs pool size.** A larger pool does not help. For re-attribute-then-vote (w2, text match), going from
  p4 to p5 to p6 changes the relabels 46 -> 57 -> 69, while ORACLE relabel accuracy falls 0.81 -> 0.63 -> 0.53
  and MEAN cpCER moves 34.72/36.49 -> 34.89/36.60 -> 34.89/36.56. Family LOSO goes 34.72/36.50 -> 34.89/36.69 ->
  34.86/36.62. Vote-then-re-attribute shows the same trend (LOSO 34.73/36.51 -> 34.82/37.07 -> 34.82/36.71).
  The uniform vote (w1) is worse everywhere. With the TTA pool alone, the w2 vote changes nothing (0 relabels):
  greedy MOSS on near-identity audio rarely disagrees with itself strongly enough to outvote the base. **Voting
  is null and degrades as variants are added.** The new variants add label noise that is not independent of
  the errors already being made.
"""


def _mean_table(df, systems, best="raw__current-best"):
    m = df[df.session.astype(str).str.startswith("MEAN") & df.system.isin(systems)]
    t = m.pivot_table(index=["type", "system"], columns="device", values="cpCER", sort=False).reset_index()
    b = df[(df.system == best) & (df.session == "MEAN")].set_index("device").cpCER
    for d in DEVICES:
        if d in t:
            t[f"d{d}_vs_best"] = t[d] - b[d]
    ss = m.drop_duplicates("system").set_index("system").session
    t["mean_over"] = [ss[s] for s in t.system]
    t = t.set_index("system").loc[[s for s in systems if s in set(t.system)]].reset_index()
    return t[["type", "system"] + [c for c in t.columns if c not in ("type", "system")]]


def _relabel_table(mv, systems):
    cols = ["step_n_relabelled", "step_n_relabelled_clean", "step_moved_to_correct", "step_moved_away_from_correct",
            "vs_raw_n_relabelled", "vs_raw_n_relabelled_clean", "vs_raw_moved_to_correct"]
    m = mv[mv.system.isin(systems)]
    g = m.groupby("system", sort=False)[cols].sum()
    g["step_frac_correct_ORACLE"] = g.step_moved_to_correct / g.step_n_relabelled_clean
    g["vs_raw_frac_correct_ORACLE"] = g.vs_raw_moved_to_correct / g.vs_raw_n_relabelled_clean
    g6 = m[m.recording.str.startswith("20260909-6")].groupby("system", sort=False)[cols].sum()
    g["909-6_step_n_relabelled"] = g6.step_n_relabelled
    g["909-6_step_frac_correct_ORACLE"] = g6.step_moved_to_correct / g6.step_n_relabelled_clean
    return g.reset_index()


def write_md(R):
    import pandas as pd
    df, crit, loso, mv, diag, picks, POOLS, psize = (R[k] for k in ("df", "crit", "loso", "mv", "diag", "picks",
                                                                     "pools", "pool_size"))
    keys = recordings()
    allsys = list(dict.fromkeys(df.system))
    emb = json.loads((OUT / "embed_walltime.json").read_text()) if (OUT / "embed_walltime.json").exists() else {}
    big = max(POOLS, key=lambda p: (not p.startswith("tta"), len(POOLS[p][0])))
    big_sfx = POOLS[big][1]
    tta = next((p for p in POOLS if p.startswith("tta")), None)
    L = ["# MOSS variants as diarization hypotheses: re-attribution, selection, label voting", "",
         "Variant pool (auto-discovered: " + ", ".join(f"`{p}`" for p in DEFAULT_PATTERNS) + "; greedy = `" + GREEDY +
         "`): " + ", ".join(f"{v} = `{s}`" for v, s in VARIANTS.items()) + ". Front-end views (`moss__fe-*`) are greedy "
         "MOSS decodes of near-identity processed audio (test-time augmentation). Their timestamps share the mixture "
         "timeline, and ERes2NetV2 embeddings are always taken from the mixture.",
         "Re-attribution = the current-best pipeline (vestigial split 1% chars + centroid margin 0.05 on non-overlapped "
         "segments, centroids from >= 1.5 s), applied per variant on that variant's own segments. "
         f"Reproduction: re-attributed greedy == `{BEST_NAME}` on all 6 recordings: **{R['repro']}**.",
         "Scoring: p2score.score (score_hyps vs hyps/reference). Rates are in %. MEAN = mean over sessions per device "
         "(`mean_over` shows `MEAN (2/3)` when a variant lacks recordings). D1 and R1 are processed independently. "
         "LOSO = leave-one-session-out, both devices of the held-out session held out together, parameters shared "
         "across D1/R1, ties broken by grid order. **ORACLE rows are headroom only. No gain is claimed from them.**",
         f"Cost: embedding cache log `embed_walltime.json` (first run: {emb.get('_total_incl_load_s', '?')} s, "
         f"{emb.get('peak_torch_alloc_gb', '?')} GB; last run: {emb.get('_last_run_total_incl_load_s', '-')} s, "
         f"{emb.get('_last_run_peak_torch_alloc_gb', '-')} GB peak torch alloc). CPU part: {R['wall']:.0f} s.", ""]
    pt = pd.DataFrame([{"pool": p, "members": ",".join(m), "suffix": s or "(none)", "hyps written": w,
                        **{k: psize[p][k] for k in keys}} for p, (m, s, w) in POOLS.items()])
    L += ["## Pools (size per recording; a variant missing a recording is skipped there)", "", md_table(pt), "",
          "Seed pools (p4, seeds<n>) and the TTA pool (tta<n>) are never mixed. Hyps are written for p4 (round-2 names, "
          "no suffix), the largest seed pool and the TTA pool. Intermediate seed pools are scored only.", ""]
    written_for = ["greedy", "s0", "s1", "s2", "lufs23", "wpe10"]
    L += [CONCLUSION if list(VARIANTS) == written_for else
          "## Conclusion\n\nThe hand-written conclusion was written for the pool " + ", ".join(written_for)
          + ". It does not apply to this pool. Read the tables. The TTA-pool trust analysis is in `tta*/results.md`.", ""]
    # 1. standalone re-attributed variants
    st = ["raw__current-best"] + [f"{p}__{v}" for v in ORDER for p in ("raw", "ra")]
    L += ["## 1. Each variant re-attributed (standalone)", "", md_table(_mean_table(df, st)), ""]
    pr = df[(~df.session.astype(str).str.startswith("MEAN")) & df.system.isin(st)].pivot_table(
        index="system", columns="recording", values="cpCER", sort=False).reset_index()
    L += [md_table(pr), ""]
    # 2. selection over the pools
    for p in [big] + ([tta] if tta else []):
        sfx = POOLS[p][1]
        ss = ["raw__current-best"] + [f"sel__{c}{sfx}" for c in ("sil-max", "intra-inter-max", "nspk-max",
                                                                   "nspk-mode", "mbr-medoid")] + \
             [f"loso__selection-criterion{sfx}", f"ORACLE__best-of-pool{sfx}"]
        L += [f"## 2. Selection criteria, pool {p} ({','.join(POOLS[p][0])})", "", md_table(_mean_table(df, ss)), "",
              "LOSO over criteria: " + "; ".join(f"{r.loso_family}: {r.D1_LOSO:.2f} / {r.R1_LOSO:.2f} ({r['selected (held-out session: config)']})"
                                                 for _, r in loso[loso.loso_family == f'LOSO:selection-criterion{sfx}'].iterrows()), "",
              "Picks: " + "; ".join(f"**{c}**: " + ", ".join(f"{k}={v}" for k, v in pk.items()) for c, pk in picks[p].items()), ""]
    # 3. criterion trust
    L += ["## 3. How trustworthy are the criteria? (per recording, across the re-attributed pool variants)", "",
          "spearman_x_vs_cpCER < 0 means a higher criterion value goes with a lower cpCER (what a mechanism predicts). "
          "Regret = cpCER(pick) - cpCER(ORACLE best of pool), in pp. random_pick_expected_regret = mean over the pool "
          "minus the ORACLE. b_rank_of_oracle = rank of the ORACLE variant by criterion (b) (1 = it would be picked). "
          "With 4-6 variants per recording a single Spearman value is very noisy. Read the sign pattern and the "
          "regret, not one coefficient.", ""]
    for p in [big] + ([tta] if tta else []) + (["p4"] if "p4" in POOLS else []):
        d = diag[diag.pool == p]
        L += [f"### pool {p}", "", md_table(d, 3), ""]
        agg = {c: d[c].mean() for c in ("spearman_b_vs_cpCER", "spearman_a_vs_cpCER", "b_regret", "a_regret",
                                        "greedy_regret", "random_pick_expected_regret")}
        L += ["Means over the 6 recordings: " + ", ".join(f"{c} = {v:.3f}" for c, v in agg.items())
              + f"; recordings with spearman_b < 0: {(d.spearman_b_vs_cpCER < 0).sum()}/6; "
                f"with spearman_a < 0: {(d.spearman_a_vs_cpCER < 0).sum()}/6.", ""]
    # 4. voting vs pool size
    vrows = []
    for p in POOLS:
        sfx = POOLS[p][1]
        for base in ("vote-only[w1]", "vote-only[w2-tm]", "vote-pre[w1]", "vote-pre[w2-tm]", "vote-post[w1]", "vote-post[w2-tm]"):
            n = base + sfx
            if n not in allsys:
                continue
            mm = df[(df.system == n) & (df.session == "MEAN")].set_index("device").cpCER
            m6 = df[(df.system == n) & (df.session == "20260909-6")].set_index("device").cpCER
            g = mv[mv.system == n]
            rl = g.step_n_relabelled.sum()
            cl = g.step_n_relabelled_clean.sum()
            fam = base.split("[")[0]
            lr = loso[loso.loso_family == f"LOSO:voting:{fam}{sfx}"]
            vrows.append({"pool": p, "pool_size(min-max)": f"{min(psize[p].values())}-{max(psize[p].values())}",
                          "config": base, "D1": mm.get("D1"), "R1": mm.get("R1"),
                          "909-6_D1": m6.get("D1"), "909-6_R1": m6.get("R1"),
                          "n_relabel_step": rl, "frac_correct_ORACLE": g.step_moved_to_correct.sum() / cl if cl else np.nan,
                          "family_LOSO_D1": lr.D1_LOSO.iloc[0] if len(lr) else np.nan,
                          "family_LOSO_R1": lr.R1_LOSO.iloc[0] if len(lr) else np.nan})
    L += ["## 4. Label voting vs pool size (base = greedy)", "",
          "Current best: 34.71 / 36.57 in-sample, 34.79 / 36.64 LOSO. `n_relabel_step` = relabels made by the vote step "
          "(vote-only/pre: vs raw greedy labels; post: vs re-attributed greedy). frac_correct_ORACLE as in "
          "reattribute.py (clean-labelled segments only). family_LOSO = LOSO over the 6 (w, text-match) configs of "
          "that family in that pool.", "", md_table(pd.DataFrame(vrows)), ""]
    L += ["### LOSO (all families, all pools)", "", md_table(loso), ""]
    # 909-6
    s6l = ["raw__current-best"] + [f"ra__{v}" for v in ORDER] + \
          [f"sel__intra-inter-max{POOLS[p][1]}" for p in POOLS] + [f"vote-post[w2-tm]{POOLS[p][1]}" for p in POOLS] + \
          [f"ORACLE__best-of-pool{POOLS[p][1] or '-p4'}" for p in POOLS]
    s6 = df[(df.session == "20260909-6") & df.system.isin(s6l)][
        ["type", "system", "device", "cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER", "n_hyp_spk",
         "n_ref_spk"]]
    L += ["## 20260909-6 (the dominant error)", "", md_table(s6), ""]
    # pool = 4 (round-2 tables, reproduced)
    if "p4" in POOLS:
        p4 = [s for s in allsys if df[df.system == s].pool.iloc[0] == "p4" or (
            df[df.system == s].pool.iloc[0] == "" and not re.match(r"(raw|ra)__", s) and s != "loso__ra-variant")
            or s in ["raw__current-best"] + [f"{p}__{v}" for v in BASE4 for p in ("raw", "ra")]]
        L += ["## pool = 4 (greedy, s0, s1, s2): round-2 tables, regenerated (identical to the first round-2 run, "
              "copy of that run in `pool4_v1/`)", "",
              "Round-2 verdict for pool 4: nothing beats the current best on both in-sample and LOSO on both devices. "
              "sel__intra-inter-max 34.28 / 34.08 in-sample, but LOSO over criteria gives 34.90 / 36.64. Voting is null "
              "(best LOSO vote-post 34.72 / 36.50). The agreement gate is precise but loses recall. Iterated centroid "
              "is null.", "", md_table(_mean_table(df, p4)), "",
              md_table(loso[(loso.pool == "p4") | (loso.loso_family == "LOSO:iters(m0.05)")]), "",
              "(LOSO over the 4 re-attributed variants alone was 34.90 / 36.64 in the first run. `LOSO:ra-variant` above "
              "now covers every variant with all 6 recordings.)", "",
              "Relabels (ORACLE accuracy):", "",
              md_table(_relabel_table(mv, [s for s in p4 if s in set(mv.system)]), 3), ""]
    L += ["## Iterated centroid", "",
          "Already evaluated in round 1b (`results/phase2/reattribute_sens/grid.csv`, d:iters), regenerated here: "
          "m0.05 it2 = 34.42 / 36.71, it3 = 34.42 / 36.67. LOSO over {1,2,3} passes = "
          + " / ".join(f"{loso[loso.loso_family == 'LOSO:iters(m0.05)'][c].iloc[0]:.2f}" for c in ("D1_LOSO", "R1_LOSO"))
          + ". Round-1b LOSO over iters x margin = 35.29 / 37.08. Null.", ""]
    L += ["## All systems: MEAN cpCER", "", md_table(_mean_table(df, allsys)), "",
          "Relabel counts and ORACLE accuracy for all voting systems: `relabel_ORACLE.csv`. Criterion values: "
          "`selection_criteria.csv`. Criterion diagnostics: `criterion_trust.csv`.", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n", "utf-8")


# ===================================================================== TTA pool, two pipelines ====
# Pipeline E = round-1 best (split + centroid m0.05, both on ERes2NetV2), = `ra__*` above.
# Pipeline A = adopted round-2 best `moss-reattr2__split_A-raw-cos-m0.05` (split on ERes2NetV2, centroid
# step on ERes2Net-aug, m0.05; mtasr/ensemble/reattr2.py).
A_MODEL = "eres2net_aug_zh"
A_EMB = P.P2 / "reattr2" / "emb" / A_MODEL
A_BEST = "moss-reattr2__split_A-raw-cos-m0.05"
OUT_TTA = OUT


def tta_members():
    return ["greedy"] + [v for v in ORDER if VARIANTS[v].startswith("moss__fe-")]


def a_emb_path(v, key):
    return A_EMB / (f"{key}.npz" if v == "greedy" else f"{VARIANTS[v]}__{key}.npz")


def embed_aug(max_batch=4):
    """ERes2Net-aug per-segment embeddings for the TTA views (same layout as reattr2.embed_segments_model)."""
    import torch, gc
    from .reattr2 import ERes2NetAugEmbedder, _wait_gpu
    emb, times = None, {}
    t_all = time.time()
    for v in tta_members():
        for key in recordings():
            if not has(v, key):
                continue
            p = a_emb_path(v, key)
            hyps = load_hyps(v, key)
            sig = _sig(hyps)
            if p.exists() and json.loads(str(np.load(p, allow_pickle=False)["sig"])) == sig:
                continue
            if v == "greedy":
                raise RuntimeError(f"reattr2 aug cache missing/stale: {p}")
            if emb is None:
                _wait_gpu(6.0)
                # hard cap on this process's GPU footprint (caching allocator included): < 3 GB
                torch.cuda.set_per_process_memory_fraction(
                    2.8 * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
                torch.cuda.reset_peak_memory_stats()
                emb = ERes2NetAugEmbedder(device="cuda", max_batch=max_batch)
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
            ef, en = emb.embed(full_w), emb.embed(no_w)
            dt = time.time() - t0
            F = np.full((len(hyps), 192), np.nan, np.float32)
            N = np.full((len(hyps), 192), np.nan, np.float32)
            F[full_idx] = ef
            N[no_idx] = en
            nonovl_s = np.array([sum(b - a for a, b in nonovl_pieces(hyps, i)) for i in range(len(hyps))], np.float32)
            np.savez(p, full=F, nonovl=N, nonovl_s=nonovl_s, sig=json.dumps(sig))
            times[f"{A_MODEL}/{VARIANTS[v]}/{key}"] = round(dt, 1)
            print(f"[vens-aug] {v} {key}: {len(full_idx)}/{len(no_idx)} in {dt:.1f}s "
                  f"peak alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
                  f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GB", flush=True)
            torch.cuda.empty_cache()
    if emb is not None:
        times["_aug_last_run_peak_torch_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        times["_aug_last_run_peak_torch_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        times["_aug_last_run_total_incl_load_s"] = round(time.time() - t_all, 1)
        del emb
        gc.collect(); torch.cuda.empty_cache()
        wp = OUT / "embed_walltime.json"
        old = json.loads(wp.read_text()) if wp.exists() else {}
        old.update(times)
        write_json(wp, old)


def get_EA(v, key):
    z = np.load(a_emb_path(v, key), allow_pickle=False)
    assert json.loads(str(z["sig"])) == _sig(load_hyps(v, key)), f"stale aug cache {v} {key}"
    N = z["nonovl"]
    return (_norm(np.nan_to_num(N)) + np.where(np.isnan(N), np.nan, 0.0)).astype(np.float32), z["nonovl_s"]


def reattr_A(hyps, E, ns, EA, nsA, margin=0.05):
    from .reattr2 import step_centroid_fused
    lab_s, _ = step_split(hyps, E, ns, [h.speaker for h in hyps])
    return step_centroid_fused([EA], nsA, lab_s, "mean", margin)


def run_tta():
    """Criterion-trust analysis of reference-free selection over the TTA pool (greedy + front-end
    views only, no sampling seeds), for pipelines E and A. Outputs under results/phase2/moss_variant_ens/
    tta<N>/ and hyps moss-vens__tta<N>-{E,A}__*."""
    import pandas as pd
    from scipy.stats import spearmanr
    from .moss_family import sym_dist
    t0 = time.time()
    keys = recordings()
    mem = tta_members()
    N = len(mem)
    tag = f"tta{N}"
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    avail = {k: [v for v in mem if has(v, k)] for k in keys}
    H = {(v, k): load_hyps(v, k) for k in keys for v in avail[k]}
    LAB = {}
    for (v, k), hy in H.items():
        E, ns = get_E(v, k)
        LAB[("E", v, k)] = reattr(hy, E, ns)[0]
        EA, nsA = get_EA(v, k)
        LAB[("A", v, k)] = reattr_A(hy, E, ns, EA, nsA)
    repro = {"E": all([h.speaker for h in read_jsonl(HYPS_ROOT / BEST_NAME / f"{k}.jsonl")] == LAB[("E", "greedy", k)] for k in keys),
             "A": all([h.speaker for h in read_jsonl(HYPS_ROOT / A_BEST / f"{k}.jsonl")] == LAB[("A", "greedy", k)] for k in keys)}
    print(f"[vens-tta] pool {mem}; reproduction E={repro['E']} A={repro['A']}", flush=True)
    systems, meta = {}, {}

    def add(name, by, typ="system", **kw):
        systems[name] = by
        meta[name] = {"type": typ, **kw}
    for pl in ("E", "A"):
        for v in mem:
            add(f"{tag}-{pl}__ra-{v}", {k: make_out(f"{tag}-{pl}__ra-{v}", H[(v, k)], LAB[(pl, v, k)], base=VARIANTS[v],
                                                      pipeline=pl) for k in keys if has(v, k)}, pipeline=pl, write=True)
    fast = score_many({(n, k): hs for n, by in systems.items() for k, hs in by.items()}, fast=True)
    cp = {n: {k: fast[(n, k)]["cpCER"] * 100 for k in by} for n, by in systems.items()}
    # criteria
    crit_rows, trust_rows, picks = [], [], {}
    CRITS = {"sel-sil": "sil", "sel-ii": "ii", "sel-silA": "silA", "sel-nspkmax": "nspk", "sel-nspkmode": None, "sel-mbr": None}
    for pl in ("E", "A"):
        pk = defaultdict(dict)
        for k in keys:
            av = avail[k]
            vals = defaultdict(dict)
            for v in av:
                E, ns = get_E(v, k)
                EA, _ = get_EA(v, k)
                lab = LAB[(pl, v, k)]
                vals["sil"][v] = separability(H[(v, k)], E, ns, lab)["sil"]
                vals["silA"][v] = separability(H[(v, k)], EA, ns, lab)["sil"]
                vals["ii"][v] = crit_intra_inter(H[(v, k)], E, ns, lab)
                vals["nspk"][v] = len(set(lab))
            candh = {v: [h.replace(speaker=l) for h, l in zip(H[(v, k)], LAB[(pl, v, k)])] for v in av}
            mbr = {v: sum(sym_dist(candh[v], candh[u]) for u in av if u != v) for v in av}
            c = {v: cp[f"{tag}-{pl}__ra-{v}"][k] for v in av}
            for cn, key_ in CRITS.items():
                if key_:
                    pk[cn][k] = _pick_max(vals[key_])
            cnt = defaultdict(int)
            for v in av:
                cnt[vals["nspk"][v]] += 1
            mode_n = max(cnt, key=lambda n: (cnt[n], n == vals["nspk"]["greedy"]))
            pk["sel-nspkmode"][k] = next(v for v in av if vals["nspk"][v] == mode_n)
            pk["sel-mbr"][k] = min(av, key=lambda v: (mbr[v], av.index(v)))
            for v in av:
                crit_rows.append({"pool": tag, "pipeline": pl, "recording": k, "variant": v, "cpCER": c[v],
                                  "silhouette_E": vals["sil"][v], "silhouette_A": vals["silA"][v],
                                  "intra_minus_inter_E": vals["ii"][v], "n_spk": vals["nspk"][v], "mbr_sum_dist": mbr[v]})
            ob = min(av, key=lambda v: (c[v], av.index(v)))
            r = {"pool": tag, "pipeline": pl, "recording": k, "n": len(av), "oracle_pick": ob, "oracle_cpCER": c[ob]}
            for nm, key_ in (("sil", "sil"), ("ii", "ii"), ("silA", "silA")):
                x = [vals[key_][v] for v in av]
                srt = sorted(x, reverse=True)
                pv = pk[f"sel-{nm}"][k]
                r[f"spearman_{nm}_vs_cpCER"] = spearmanr(x, [c[v] for v in av]).correlation
                r[f"{nm}_pick"] = pv
                r[f"{nm}_margin_over_2nd"] = srt[0] - srt[1]
                r[f"{nm}_regret"] = c[pv] - c[ob]
            r["greedy_regret"] = c["greedy"] - c[ob]
            r["random_pick_expected_regret"] = float(np.mean(list(c.values()))) - c[ob]
            r["cpCER_spread(max-min)"] = max(c.values()) - min(c.values())
            trust_rows.append(r)
        picks[pl] = {cn: dict(v) for cn, v in pk.items()}
        for cn, p_ in pk.items():
            nm = f"{tag}-{pl}__{cn}"
            add(nm, {k: make_out(nm, H[(p_[k], k)], LAB[(pl, p_[k], k)], base=VARIANTS[p_[k]], selection=cn,
                                 pipeline=pl) for k in keys}, pipeline=pl, write=True)
            fs = score_many({(nm, k): systems[nm][k] for k in keys}, fast=True)
            cp[nm] = {k: fs[(nm, k)]["cpCER"] * 100 for k in keys}
        # gated silhouette (introduced after seeing the tta6 trust table): leave greedy only when the best
        # silhouette exceeds greedy's by > tau; tau selected by LOSO (shared across D1/R1)
        sil_by = {k: {r["variant"]: r["silhouette_E"] for r in crit_rows if r["pipeline"] == pl and r["recording"] == k}
                  for k in keys}
        gate_names = []
        for tau in TAU_GRID:
            nm = f"{tag}-{pl}__sel-sil-gate{tau:g}"
            ch = {k: (pk["sel-sil"][k] if sil_by[k][pk["sel-sil"][k]] - sil_by[k]["greedy"] > tau else "greedy")
                  for k in keys}
            add(nm, {k: make_out(nm, H[(ch[k], k)], LAB[(pl, ch[k], k)], base=VARIANTS[ch[k]],
                                 selection=f"sil-gate tau={tau}", pipeline=pl) for k in keys}, pipeline=pl, write=True,
                picks=ch)
            fs = score_many({(nm, k): systems[nm][k] for k in keys}, fast=True)
            cp[nm] = {k: fs[(nm, k)]["cpCER"] * 100 for k in keys}
            gate_names.append(nm)
        sel_g, _ = loso_shared({n: {k: cp[n][k] / 100 for k in keys} for n in gate_names}, gate_names)
        nm = f"{tag}-{pl}__sel-sil-gate-loso"
        add(nm, {f"{s_}_{d}": [h.replace(provenance={**(h.provenance or {}), "loso_selected": n})
                               for h in systems[n][f"{s_}_{d}"]] for s_, n in sel_g.items() for d in DEVICES},
            "LOSO", pipeline=pl, write=True, selected=sel_g)
        # LOSO over criteria
        members = [f"{tag}-{pl}__{cn}" for cn in CRITS]
        sel, cvv = loso_shared({n: {k: cp[n][k] / 100 for k in keys} for n in members}, members)
        nm = f"{tag}-{pl}__loso-criteria"
        add(nm, {f"{s_}_{d}": [h.replace(provenance={**(h.provenance or {}), "loso_selected": n})
                               for h in systems[n][f"{s_}_{d}"]] for s_, n in sel.items() for d in DEVICES},
            "LOSO", pipeline=pl, write=True, selected=sel)
        # LOSO over a fixed view (choose one view on the training sessions, apply it to the held-out one)
        fv = [f"{tag}-{pl}__ra-{v}" for v in mem if all(has(v, k) for k in keys)]
        sel_f, _ = loso_shared({n: {k: cp[n][k] / 100 for k in keys} for n in fv}, fv)
        nm = f"{tag}-{pl}__loso-fixed-view"
        add(nm, {f"{s_}_{d}": [h.replace(provenance={**(h.provenance or {}), "loso_selected": n})
                               for h in systems[n][f"{s_}_{d}"]] for s_, n in sel_f.items() for d in DEVICES},
            "LOSO", pipeline=pl, write=True, selected=sel_f)
        # ORACLE
        orc = {}
        for k in keys:
            ob = min(avail[k], key=lambda v: (cp[f"{tag}-{pl}__ra-{v}"][k], avail[k].index(v)))
            orc[k] = systems[f"{tag}-{pl}__ra-{ob}"][k]
        add(f"ORACLE__{tag}-{pl}__best-of-pool", orc, "ORACLE", pipeline=pl, write=False)
    add("current-best-A", {k: read_jsonl(HYPS_ROOT / A_BEST / f"{k}.jsonl") for k in keys}, "reference",
        pipeline="A", write=False, hyps_dir=A_BEST)
    add("round1-best-E", {k: read_jsonl(HYPS_ROOT / BEST_NAME / f"{k}.jsonl") for k in keys}, "reference",
        pipeline="E", write=False, hyps_dir=BEST_NAME)
    full = score_many({(n, k): hs for n, by in systems.items() for k, hs in by.items()}, fast=False)
    for n, by in systems.items():
        if meta[n].get("write"):
            write_sys(n, by)
    rows = []
    for n, by in systems.items():
        for k in by:
            m = full[(n, k)]
            s_, d = split_recording(k)
            rows.append({"type": meta[n]["type"], "pool": tag, "pipeline": meta[n]["pipeline"], "system": n,
                         "hyps_dir": meta[n].get("hyps_dir") or (dirname(n) if meta[n].get("write") else ""),
                         "device": d, "session": s_, "recording": k, "cpCER": m["cpCER"] * 100,
                         "cpCER_sub_rate": m["cpCER_sub_rate"] * 100, "cpCER_ins_rate": m["cpCER_ins_rate"] * 100,
                         "cpCER_del_rate": m["cpCER_del_rate"] * 100, "DER": m["DER"] * 100,
                         "n_hyp_spk": m["n_hyp_spk"], "n_ref_spk": m["n_ref_spk"]})
    df = pd.DataFrame(rows)
    mrows = []
    for (n, d), g in df.groupby(["system", "device"], sort=False):
        r = {c_: g[c_].iloc[0] for c_ in ("type", "pool", "pipeline", "system", "hyps_dir", "device")}
        r.update(session="MEAN" if len(g) == 3 else f"MEAN ({len(g)}/3)", recording=f"MEAN_{d}")
        for c_ in ("cpCER", "cpCER_sub_rate", "cpCER_ins_rate", "cpCER_del_rate", "DER", "n_hyp_spk", "n_ref_spk"):
            r[c_] = g[c_].mean()
        mrows.append(r)
    df = pd.concat([df, pd.DataFrame(mrows)], ignore_index=True)
    df.to_csv(out / "results.csv", index=False)
    trust = pd.DataFrame(trust_rows)
    trust.to_csv(out / "criterion_trust.csv", index=False)
    crit = pd.DataFrame(crit_rows)
    crit.to_csv(out / "criterion_values.csv", index=False)
    write_json(out / "meta.json", {"pool": {v: VARIANTS[v] for v in mem}, "reproduction": repro, "picks": picks,
                                   "loso": {n: meta[n].get("selected") for n in systems if meta[n]["type"] == "LOSO"},
                                   "cpu_wall_s": round(time.time() - t0, 1)})
    write_md_tta(out, tag, mem, df, trust, crit, picks, repro, time.time() - t0)


TTA_VERDICT = """## Verdict (written for tta6 = greedy, lufs23, peaknorm, wpe10, wpe10_blk30, wpe20)

* **Signal: yes, partly.** Silhouette is negatively rank-correlated with cpCER on **6/6** recordings in both
  pipelines (mean Spearman -0.46 for E, -0.47 for A). On the sampling-seed pools it was 3/6 (silhouette) and
  4/6 (intra-inter). Mean regret is 0.50 / 0.67 pp, against 2.6 / 2.8 for greedy and 1.7 / 1.9 for a random
  pick. So, unlike across seeds, silhouette over same-text TTA decodes is not pure noise.
* **But it fails the other two mechanism tests.**
  - *Low regret on every recording:* no. Regret is <= 0.5 pp on only 3/6 recordings. It is 1.1-1.8 pp on
    20260909-6_R1 (the best view, peaknorm, ranks 4th under E and 2nd under A) and 1.0 on 20260915-6_D1, where
    lufs23 is picked over wpe20.
  - *Clear separation:* no. Margins over the second-best value are 0.000-0.007 on 5 of 6 recordings, and 0.023
    only on 20260915-6_R1.
  - On 20260915-6_R1 the over-split (5-speaker) decodes are **not** separated by a gap. The 4-speaker views
    (0.570, 0.539, 0.533) interleave with the 5-speaker ones (0.547, 0.543, 0.536). Only wpe10_blk30 stands out.
* **The whole gain is R1, and it is mostly a view effect.**
  - On D1, ungated silhouette selection costs +0.23 (E) / +0.32 (A) pp, and is worse on 2 of 3 recordings.
  - All of the R1 gain comes from 20260909-6_R1 and 20260915-6_R1. Both pick **wpe10_blk30**.
  - Simply using wpe10_blk30 everywhere is chosen by LOSO in every fold under A, and gives 34.50 / 31.81. That
    is the same as silhouette selection (34.51 / 31.86).
  - So silhouette's ungated picks vary over 5 views, but the decisive ones all point to one view. On this
    evidence the R1 gain is at least as well explained by "the wpe10_blk30 front end gives a better R1 decode"
    as by selection.
* **Gated silhouette.** Leave greedy only when the best silhouette beats greedy's by > tau, with tau selected by
  LOSO; the gate was introduced after seeing this table. Under A, LOSO picks tau = 0.005 in every fold: **34.19 / 31.90** in-sample and LOSO.
  D1 is untouched (the gate never fires there). R1 is -4.56 pp against the current best (34.19 / 36.46;
  LOSO 34.73 / 36.59). It switches only 20260909-6_R1 and 20260915-6_R1, both to wpe10_blk30, where the gains
  over greedy are 0.014 and 0.023. Every non-switched recording is <= 0.004.
  - On the BOTH-in-sample-and-LOSO rule: R1 clearly better; D1 equal (not better).
  - It rests on 2 recordings and one view. **Treat it as a candidate, not a result.** Only new sessions can tell
    "silhouette selects good decodes" apart from "wpe10_blk30 is a better R1 front end".
"""
TAU_GRID = [0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]


def write_md_tta(out, tag, mem, df, trust, crit, picks, repro, wall):
    import pandas as pd
    L = [f"# Reference-free selection over the TTA pool `{tag}`: criterion trust, pipelines E and A", "",
         f"**Pool tag `{tag}`** = greedy MOSS on the mixture + greedy MOSS on near-identity front-end views: "
         + ", ".join(f"{v} = `{VARIANTS[v]}`" for v in mem) + ". **Sampling seeds are excluded** from this analysis. "
         "The seed pools are in `../results.md` and `../pool4_v1/`.",
         "Pipeline **E** = round-1 best (vestigial split + centroid m0.05, both on ERes2NetV2), compare with "
         f"`{BEST_NAME}` 34.71 / 36.57. Pipeline **A** = adopted round-2 best (split on ERes2NetV2, centroid m0.05 on "
         f"ERes2Net-aug), compare with `{A_BEST}` **34.19 / 36.46** (LOSO 34.73 / 36.59). Each pipeline is applied to "
         f"each view's own segments, with embeddings always taken from the mixture. Reproduction on greedy: E = {repro['E']}, A = {repro['A']}.",
         "Criteria (reference-free, computed on the final partition): sil = cosine silhouette on ERes2NetV2 embeddings "
         "of non-overlapped segments >= 1 s (reattr_sens.separability). silA = the same on ERes2Net-aug. ii = mean "
         "seg-to-own-centroid cosine minus mean inter-centroid cosine (ERes2NetV2). nspk max/mode. MBR medoid. Ties go "
         "to greedy. LOSO over criteria: leave-one-session-out, both devices of a session held out together, shared "
         "across D1/R1. **ORACLE rows are headroom only.**",
         f"CPU wall {wall:.0f} s.", "", TTA_VERDICT, "",
         "LOSO selections: " + "; ".join(f"`{n}`: " + ", ".join(f"{s_}={v}" for s_, v in sel.items())
                                         for n, sel in json.loads((out / "meta.json").read_text())["loso"].items()), ""]
    for pl in ("E", "A"):
        ref = "current-best-A" if pl == "A" else "round1-best-E"
        ss = [ref] + [f"{tag}-{pl}__ra-{v}" for v in mem] + [f"{tag}-{pl}__{c}" for c in
              ("sel-sil", "sel-ii", "sel-silA", "sel-nspkmax", "sel-nspkmode", "sel-mbr", "loso-criteria")] + \
             [f"{tag}-{pl}__sel-sil-gate{t:g}" for t in TAU_GRID] + [f"{tag}-{pl}__sel-sil-gate-loso", f"{tag}-{pl}__loso-fixed-view"] + \
             [f"ORACLE__{tag}-{pl}__best-of-pool"]
        d = df[df.system.isin(ss)]
        pm = d[d.session.astype(str).str.startswith("MEAN")].pivot_table(index=["type", "system"], columns="device",
                                                                         values="cpCER", sort=False).reset_index()
        b = df[(df.system == ref) & (df.session == "MEAN")].set_index("device").cpCER
        pm["dD1_vs_ref"] = pm.D1 - b["D1"]
        pm["dR1_vs_ref"] = pm.R1 - b["R1"]
        pr = d[~d.session.astype(str).str.startswith("MEAN")].pivot_table(index="system", columns="recording",
                                                                          values="cpCER", sort=False).reset_index()
        L += [f"## Pipeline {pl}: MEAN cpCER (reference row `{ref}`)", "", md_table(pm), "", md_table(pr), ""]
        tr = trust[trust.pipeline == pl]
        L += [f"### Pipeline {pl}: criterion trust per recording", "",
              "spearman < 0 = higher criterion value goes with lower cpCER. margin_over_2nd = top criterion value minus "
              "the second-best (in criterion units). Regret = cpCER(pick) - cpCER(ORACLE best of pool), in pp.", "",
              md_table(tr.drop(columns=["pool", "pipeline"]), 3), "",
              "Means: " + ", ".join(f"{c_} = {tr[c_].mean():.3f}" for c_ in
                                    ("spearman_sil_vs_cpCER", "spearman_ii_vs_cpCER", "spearman_silA_vs_cpCER",
                                     "sil_regret", "ii_regret", "silA_regret", "greedy_regret",
                                     "random_pick_expected_regret"))
              + f"; recordings with spearman_sil < 0: {(tr.spearman_sil_vs_cpCER < 0).sum()}/6; with sil_regret <= 0.5 pp: "
                f"{(tr.sil_regret <= 0.5).sum()}/6.", "",
              "Picks per recording:", "",
              md_table(pd.DataFrame(picks[pl]).reset_index().rename(columns={"index": "recording"})), ""]
        for k in ("20260915-6_R1", "20260909-6_R1"):
            c_ = crit[(crit.pipeline == pl) & (crit.recording == k)].drop(columns=["pool", "pipeline"])
            L += [f"### Pipeline {pl}: criterion values for {k}", "", md_table(c_.sort_values("silhouette_E", ascending=False), 4), ""]
    (out / "results.md").write_text("\n".join(L) + "\n", "utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=["embed", "run", "embed-tta-aug", "tta"])
    ap.add_argument("--pool", default=None, help="comma-separated hyps dirs (default: glob DEFAULT_PATTERNS)")
    a = ap.parse_args()
    configure(a.pool.split(",") if a.pool else None)
    print(f"[vens] variants: {VARIANTS}", flush=True)
    if a.cmd == "embed":
        embed_all()
    elif a.cmd == "embed-tta-aug":
        embed_aug()
    elif a.cmd == "tta":
        run_tta()
    else:
        write_md(run())
