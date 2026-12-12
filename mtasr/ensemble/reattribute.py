"""Phase 2 B3: embedding-based speaker re-attribution of the MOSS anchor's segments.

Embeddings (ERes2NetV2 / CAM++) per MOSS segment >= MIN_S from the mixture audio, two variants:
  full   = the whole segment [start, end]
  nonovl = the concatenated parts of the segment that overlap no other MOSS segment (>= MIN_S)
Reference-free re-attribution methods (centroid margin, re-clustering, merge, vestigial split)
never read references; the ORACLE analysis (purity, cosine distributions) is in `oracle_analysis`.

    .venv/bin/python -m mtasr.ensemble.reattribute embed     # GPU, cached
    .venv/bin/python -m mtasr.ensemble.reattribute run       # CPU: systems + scoring + tables
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict

import numpy as np

from ..asr.base import load_audio, SR
from ..data import WAV16_ROOT
from ..textnorm import tokenize
from .common import md_table, write_json, union
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, split_recording, write_jsonl

ANCHOR = "moss_transcribe_diarize"
OUT = __import__("mtasr.ensemble.p2score", fromlist=["P2"]).P2 / "reattribute"
EMB = OUT / "emb"
MIN_S = 0.6
LONG_S = 1.5
MODELS = ["eres2netv2_zh", "campplus_zh"]


def anchor(key):
    return read_jsonl(HYPS_ROOT / ANCHOR / f"{key}.jsonl")


def nonovl_pieces(hyps, i):
    """Intervals of segment i that no other segment overlaps."""
    h = hyps[i]
    others = union([(o.start, o.end) for j, o in enumerate(hyps) if j != i and o.start < h.end and o.end > h.start])
    pieces, cur = [], h.start
    for a, b in others:
        if a > cur:
            pieces.append((cur, min(a, h.end)))
        cur = max(cur, b)
        if cur >= h.end:
            break
    if cur < h.end:
        pieces.append((cur, h.end))
    return [(a, b) for a, b in pieces if b > a]


# ------------------------------------------------------------------------------- embeddings ----
def embed_all(keys=None):
    from ..speaker.embedding import get_embedder
    keys = keys or recordings()
    times = {}
    for model in MODELS:
        emb = None
        t_m = time.time()
        for key in keys:
            p = EMB / model / f"{key}.npz"
            hyps = anchor(key)
            sig = [[h.start, h.end, h.speaker] for h in hyps]
            if p.exists() and json.loads(str(np.load(p, allow_pickle=False)["sig"])) == sig:
                continue
            if emb is None:
                emb = get_embedder(model, device="cuda")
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
            times[f"{model}/{key}"] = round(dt, 1)
            print(f"[reattr] {model} {key}: full {len(full_idx)} nonovl {len(no_idx)} in {dt:.1f}s", flush=True)
        if emb is not None:
            times[f"{model}/_total_incl_load"] = round(time.time() - t_m, 1)
            del emb
            import torch, gc
            gc.collect(); torch.cuda.empty_cache()
    wp = EMB / "walltime.json"
    old = json.loads(wp.read_text()) if wp.exists() else {}
    old.update(times)
    write_json(wp, old)


def load_emb(model, key):
    z = np.load(EMB / model / f"{key}.npz", allow_pickle=False)
    return z["full"], z["nonovl"], z["nonovl_s"]


def _norm(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def seg_emb(model, key, pref="nonovl"):
    """Per-segment embedding: non-overlapped variant when available (pref='nonovl'), else full.
    Returns E [n, d] (NaN rows = no embedding), nonovl_s."""
    F, N, ns = load_emb(model, key)
    if pref == "full":
        return F, ns
    if pref == "nonovlonly":   # only segments with >= MIN_S of non-overlapped speech get an embedding
        return N, ns
    E = np.where(np.isnan(N).any(1, keepdims=True), F, N)
    return E, ns


# --------------------------------------------------------------------------------- methods ----
def centroids(hyps, E, ns, labels, long_s=LONG_S):
    cents = {}
    for spk in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == spk and not np.isnan(E[i]).any()]
        good = [i for i in idx if ns[i] >= long_s]
        use = good or idx
        if use:
            cents[spk] = _norm(_norm(E[use]).mean(0))
    return cents


def m_centroid(hyps, E, ns, margin):
    labels = [h.speaker for h in hyps]
    C = centroids(hyps, E, ns, labels)
    spks = list(C)
    M = np.stack([C[s] for s in spks])
    new = list(labels)
    for i, h in enumerate(hyps):
        if np.isnan(E[i]).any() or h.speaker not in C:
            continue
        cs = _norm(E[i]) @ M.T
        own = cs[spks.index(h.speaker)]
        j = int(np.argmax(cs))
        if spks[j] != h.speaker and cs[j] - own > margin:
            new[i] = spks[j]
    return new


def _hungarian_map(hyps, labels_new, labels_old):
    """Map new cluster ids to old labels maximising time overlap of same-index segments."""
    from scipy.optimize import linear_sum_assignment
    nn, oo = sorted(set(labels_new)), sorted(set(labels_old))
    W = np.zeros((len(nn), len(oo)))
    for h, a, b in zip(hyps, labels_new, labels_old):
        W[nn.index(a), oo.index(b)] += h.end - h.start
    r, c = linear_sum_assignment(-W)
    mp = {nn[i]: oo[j] for i, j in zip(r, c)}
    k = 1
    for a in nn:
        if a not in mp:
            while f"R{k:02d}" in oo:
                k += 1
            mp[a] = f"R{k:02d}"
            k += 1
    return mp


def m_recluster(hyps, E, ns, k=None, thr=None):
    from sklearn.cluster import AgglomerativeClustering
    labels = [h.speaker for h in hyps]
    idx = [i for i in range(len(hyps)) if not np.isnan(E[i]).any()]
    X = _norm(E[idx])
    if k is not None:
        ac = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
    else:
        ac = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine", linkage="average")
    lab = ac.fit_predict(X)
    lab_new = [f"c{x}" for x in lab]
    mp = _hungarian_map([hyps[i] for i in idx], lab_new, [labels[i] for i in idx])
    new = list(labels)
    for i, l in zip(idx, lab_new):
        new[i] = mp[l]
    return new


def m_merge(hyps, E, ns, T):
    labels = [h.speaker for h in hyps]
    C = centroids(hyps, E, ns, labels)
    spks = list(C)
    dur = defaultdict(float)
    for h in hyps:
        dur[h.speaker] += h.end - h.start
    parent = {s: s for s in set(labels)}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for a in range(len(spks)):
        for b in range(a + 1, len(spks)):
            if float(C[spks[a]] @ C[spks[b]]) > T:
                ra, rb = find(spks[a]), find(spks[b])
                if ra != rb:
                    keep, drop = (ra, rb) if dur[ra] >= dur[rb] else (rb, ra)
                    parent[drop] = keep
    return [find(l) for l in labels]


def m_split(hyps, E, ns, vest_frac=0.01, seed=0):
    """Drop vestigial speakers (< vest_frac of hypothesis chars; their segments go to the nearest
    remaining centroid) and split the most heterogeneous remaining speaker (largest mean cosine
    distance to its own centroid) into two with spherical 2-means; the smaller half takes the
    first vestigial label. No vestigial speaker -> labels unchanged."""
    labels = [h.speaker for h in hyps]
    chars = defaultdict(int)
    for h in hyps:
        chars[h.speaker] += len(tokenize(h.text))
    tot = sum(chars.values()) or 1
    vest = sorted(s for s in chars if chars[s] / tot < vest_frac)
    if not vest or len(chars) - len(vest) < 1:
        return labels, {"vestigial": [], "split": None}
    keep = [s for s in chars if s not in vest]
    C = centroids(hyps, E, ns, labels)
    new = list(labels)
    for i, l in enumerate(labels):
        if l in vest:
            if not np.isnan(E[i]).any():
                new[i] = max((s for s in keep if s in C), key=lambda s: float(_norm(E[i]) @ C[s]))
            else:
                new[i] = max(keep, key=lambda s: chars[s])
    C2 = centroids(hyps, E, ns, new)
    het = {}
    for s in keep:
        idx = [i for i, l in enumerate(new) if l == s and not np.isnan(E[i]).any()]
        if len(idx) >= 4 and s in C2:
            het[s] = float(np.mean(1 - _norm(E[idx]) @ C2[s]))
    if not het:
        return new, {"vestigial": vest, "split": None}
    target = max(het, key=het.get)
    idx = [i for i, l in enumerate(new) if l == target and not np.isnan(E[i]).any()]
    X = _norm(E[idx])
    rng = np.random.default_rng(seed)
    # spherical 2-means, init with the farthest pair from the centroid
    d = 1 - X @ C2[target]
    c0 = X[int(np.argmax(d))]
    c1 = X[int(np.argmax(1 - X @ c0))]
    cent = np.stack([c0, c1])
    for _ in range(50):
        a = np.argmax(X @ cent.T, 1)
        newc = np.stack([_norm(X[a == j].mean(0)) if (a == j).any() else cent[j] for j in range(2)])
        if np.allclose(newc, cent):
            break
        cent = newc
    durs = [sum(hyps[idx[t]].end - hyps[idx[t]].start for t in range(len(idx)) if a[t] == j) for j in range(2)]
    small = int(np.argmin(durs))
    for t, i in enumerate(idx):
        if a[t] == small:
            new[i] = vest[0]
    return new, {"vestigial": vest, "split": target, "heterogeneity": het, "moved_s": round(durs[small], 1)}


# ------------------------------------------------------------------------------ the driver ----
def variants():
    """name -> (fn(hyps, E, ns) -> labels, param-family, param)"""
    V = {}
    for model, tag in (("eres2netv2_zh", ""), ("campplus_zh", "-campp")):
        for pref, ptag in (("nonovl", ""), ("full", "-fullemb")):
            sfx = tag + ptag
            for M in (0.05, 0.10, 0.15):
                V[f"moss-reattr__centroid-m{M:.2f}{sfx}"] = (model, pref, lambda h, E, n, M=M: m_centroid(h, E, n, M),
                                                             "centroid" + sfx, M)
            V[f"moss-reattr__recluster-k{sfx}"] = (model, pref, lambda h, E, n: m_recluster(h, E, n, k=len({x.speaker for x in h})),
                                                  "recluster-k" + sfx, "k")
            for thr in (0.5, 0.6, 0.7, 0.8):
                V[f"moss-reattr__recluster-thr{thr}{sfx}"] = (model, pref, lambda h, E, n, t=thr: m_recluster(h, E, n, thr=t),
                                                             "recluster-thr" + sfx, thr)
            for T in (0.6, 0.7):
                V[f"moss-reattr__merge-t{T}{sfx}"] = (model, pref, lambda h, E, n, T=T: m_merge(h, E, n, T),
                                                     "merge" + sfx, T)
            V[f"moss-reattr__split{sfx}"] = (model, pref, lambda h, E, n: m_split(h, E, n)[0], "split" + sfx, "1%")
    # added after the first round: centroid moves restricted to segments with >= 0.6 s non-overlapped
    # speech (the ORACLE move analysis showed most moves happen on mixed/overlapped segments), and
    # vestigial split followed by that restricted centroid reassignment.
    for M in (0.05, 0.10, 0.15):
        V[f"moss-reattr__centroid-m{M:.2f}-nonovlonly"] = ("eres2netv2_zh", "nonovlonly",
                                                           lambda h, E, n, M=M: m_centroid(h, E, n, M),
                                                           "centroid-nonovlonly", M)
        V[f"moss-reattr__split+centroid-m{M:.2f}-nonovlonly"] = ("eres2netv2_zh", "nonovlonly",
                                                                 lambda h, E, n, M=M: _split_then_centroid(h, E, n, M),
                                                                 "split+centroid-nonovlonly", M)
    return V


def _split_then_centroid(hyps, E, ns, M):
    lab, _ = m_split(hyps, E, ns)
    h2 = [h.replace(speaker=l) for h, l in zip(hyps, lab)]
    return m_centroid(h2, E, ns, M)


def run():
    from . import p2score as P
    import pandas as pd
    t0 = time.time()
    keys = recordings()
    V = variants()
    info = {}
    for name, (model, pref, fn, fam, prm) in V.items():
        for key in keys:
            hyps = anchor(key)
            E, ns = seg_emb(model, key, pref)
            labels = fn(hyps, E, ns)
            n_changed = sum(a != h.speaker for a, h in zip(labels, hyps))
            info[(name, key)] = n_changed
            out = [h.replace(speaker=l, system=name, provenance={"anchor": ANCHOR, "method": fam, "param": str(prm),
                                                                   "embedder": model, "emb_variant": pref,
                                                                   "orig_speaker": h.speaker})
                   for h, l in zip(hyps, labels)]
            write_jsonl(out, HYPS_ROOT / name / f"{key}.jsonl")
    # split details
    split_info = {}
    for key in keys:
        hyps = anchor(key)
        E, ns = seg_emb("eres2netv2_zh", key, "nonovl")
        split_info[key] = m_split(hyps, E, ns)[1]
        E2, _ = seg_emb("eres2netv2_zh", key, "nonovlonly")
        split_info[key + " (nonovlonly emb)"] = m_split(hyps, E2, ns)[1]
    cpu_methods = time.time() - t0
    # score (full metrics) every variant
    systems = [ANCHOR] + list(V)
    df = P.score_systems(systems)
    # LOSO per family (per device)
    fams = defaultdict(list)
    for name, (_, _, _, fam, prm) in V.items():
        fams[fam].append(name)
    cv_rows, sel_rows = [], []
    for fam, names in fams.items():
        for dev in DEVICES:
            d = df[df.device == dev]
            gs = {n: {s: float(d[(d.system == n) & (d.session == s)].cpCER.iloc[0]) for s in SESSIONS} for n in names}
            sel, cv = P.loso_select(gs)
            cv_rows.append({"family": fam, "device": dev, "CV_cpCER": cv * 100,
                            "MOSS": d[d.system == ANCHOR].cpCER.mean() * 100,
                            "selected": "; ".join(f"{s}:{n.split('__')[1]}" for s, (n, _) in sel.items())})
            for s, (n, c) in sel.items():
                sel_rows.append({"family": fam, "device": dev, "heldout": s, "selected": n, "cpCER": c * 100})
    # family-level LOSO across ALL variants (choose method+param on 2 sessions)
    for dev in DEVICES:
        d = df[df.device == dev]
        gs = {n: {s: float(d[(d.system == n) & (d.session == s)].cpCER.iloc[0]) for s in SESSIONS}
              for n in [ANCHOR] + list(V)}
        sel, cv = P.loso_select(gs)
        cv_rows.append({"family": "ANY (incl. no-op MOSS)", "device": dev, "CV_cpCER": cv * 100,
                        "MOSS": d[d.system == ANCHOR].cpCER.mean() * 100,
                        "selected": "; ".join(f"{s}:{n.split('__')[-1]}" for s, (n, _) in sel.items())})
    cv = pd.DataFrame(cv_rows)
    pd.DataFrame(sel_rows).to_csv(OUT / "loso_selection.csv", index=False)
    cv.to_csv(OUT / "loso_cv.csv", index=False)
    chg = pd.DataFrame([{"system": n, "recording": k, "n_segments_relabelled": v} for (n, k), v in info.items()])
    chg.to_csv(OUT / "relabel_counts.csv", index=False)
    write_json(OUT / "split_info.json", split_info)
    return df, cv, chg, split_info, cpu_methods


# ------------------------------------------------------------------ ORACLE analysis (dev) ----
def oracle_analysis():
    """ORACLE (reference-aware, dev analysis only): MOSS speaker purity vs reference speakers and
    same/different-speaker cosine distributions of segment embeddings."""
    from .schema import load_reference
    from sklearn.metrics import roc_auc_score, roc_curve
    import pandas as pd
    pur_rows, cos_rows = [], []
    for key in recordings():
        hyps = anchor(key)
        ref = load_reference(key)
        rspk = sorted({u.speaker for u in ref})
        # time overlap matrix MOSS spk x ref spk
        hs = sorted({h.speaker for h in hyps})
        W = np.zeros((len(hs), len(rspk)))
        seg_lab = []
        for h in hyps:
            ov = np.zeros(len(rspk))
            for u in ref:
                o = min(h.end, u.end) - max(h.start, u.start)
                if o > 0:
                    ov[rspk.index(u.speaker)] += o
            W[hs.index(h.speaker)] += ov
            d = h.end - h.start
            j = int(np.argmax(ov)) if ov.sum() > 0 else -1
            # clean label: dominant ref speaker covers >= 50% of the segment and others <= 20%
            if j >= 0 and ov[j] >= 0.5 * d and (ov.sum() - ov[j]) <= 0.2 * d:
                seg_lab.append(rspk[j])
            else:
                seg_lab.append(None)
        chars = defaultdict(int)
        for h in hyps:
            chars[h.speaker] += len(tokenize(h.text))
        for i, s in enumerate(hs):
            tot = W[i].sum()
            j = int(np.argmax(W[i])) if tot > 0 else 0
            pur_rows.append({"recording": key, "moss_spk": s, "hyp_chars": chars[s],
                             "overlap_s": round(tot, 1), "dominant_ref": rspk[j],
                             "purity_%": 100 * W[i, j] / tot if tot else np.nan,
                             "ref_mix": ", ".join(f"{rspk[t]} {100 * W[i, t] / tot:.0f}%" for t in np.argsort(-W[i]) if tot and W[i, t] / tot >= 0.03)})
        for model in MODELS:
            for pref in ("full", "nonovl"):
                F, N, ns = load_emb(model, key)
                E = F if pref == "full" else N
                idx = [i for i in range(len(hyps)) if seg_lab[i] and not np.isnan(E[i]).any()]
                X = _norm(E[idx])
                lab = np.array([seg_lab[i] for i in idx])
                S = X @ X.T
                iu = np.triu_indices(len(idx), 1)
                same = (lab[:, None] == lab[None, :])[iu]
                sc = S[iu]
                if same.any() and (~same).any():
                    fpr, tpr, _ = roc_curve(same, sc)
                    eer = float(fpr[np.nanargmin(np.abs((1 - tpr) - fpr))])
                    auc = roc_auc_score(same, sc)
                else:
                    eer = auc = np.nan
                cos_rows.append({"recording": key, "model": model, "variant": pref, "n_segments": len(idx),
                                 "same_cos": f"{sc[same].mean():.3f}±{sc[same].std():.3f}",
                                 "diff_cos": f"{sc[~same].mean():.3f}±{sc[~same].std():.3f}",
                                 "EER_%": 100 * eer, "AUC": auc})
    pur, cos = pd.DataFrame(pur_rows), pd.DataFrame(cos_rows)
    pur.to_csv(OUT / "ORACLE_purity.csv", index=False)
    cos.to_csv(OUT / "ORACLE_cosine.csv", index=False)
    return pur, cos


def oracle_move_accuracy(systems):
    """ORACLE: of the segments a method relabelled, what fraction moved to the MOSS speaker whose
    dominant reference speaker matches the segment's (clean) reference label."""
    from .schema import load_reference
    import pandas as pd
    rows = []
    for key in recordings():
        hyps = anchor(key)
        ref = load_reference(key)
        # dominant ref per MOSS speaker
        dom = defaultdict(lambda: defaultdict(float))
        lab = []
        for h in hyps:
            ov = defaultdict(float)
            for u in ref:
                o = min(h.end, u.end) - max(h.start, u.start)
                if o > 0:
                    ov[u.speaker] += o
            for r, o in ov.items():
                dom[h.speaker][r] += o
            d = h.end - h.start
            best = max(ov, key=ov.get) if ov else None
            lab.append(best if best and ov[best] >= 0.5 * d and sum(ov.values()) - ov[best] <= 0.2 * d else None)
        domr = {s: max(v, key=v.get) for s, v in dom.items()}
        for sysn in systems:
            new = read_jsonl(HYPS_ROOT / sysn / f"{key}.jsonl")
            moved = [(i, n.speaker) for i, (n, h) in enumerate(zip(new, hyps)) if n.speaker != h.speaker]
            lab_moved = [(i, s) for i, s in moved if lab[i]]
            good = sum(1 for i, s in lab_moved if domr.get(s) == lab[i])
            was_ok = sum(1 for i, s in lab_moved if domr.get(hyps[i].speaker) == lab[i])
            rows.append({"system": sysn, "recording": key, "n_moved": len(moved), "n_moved_clean_label": len(lab_moved),
                         "moved_to_correct": good, "moved_away_from_correct": was_ok})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "embed":
        embed_all()
    elif cmd == "oracle":
        p, c = oracle_analysis()
        print(p.to_string()); print(c.to_string())
