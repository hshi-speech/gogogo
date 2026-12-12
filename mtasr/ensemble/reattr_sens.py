"""Phase 2 round 1b: sensitivity of split+centroid re-attribution (T1) and separability-gated merge (T2).

CPU only, cached embeddings (results/phase2/reattribute/emb). Decision code (pipeline, separability,
gates, LOSO selection) never reads references; scoring goes through p2score; functions prefixed
`oracle_` are reference-aware dev analysis (labelled ORACLE in all outputs).

    .venv/bin/python -m mtasr.ensemble.reattr_sens t1
    .venv/bin/python -m mtasr.ensemble.reattr_sens t2
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict

import numpy as np

from ..textnorm import tokenize
from .common import md_table, write_json
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, write_jsonl
from . import p2score as P
from .reattribute import ANCHOR, LONG_S, MIN_S, anchor, load_emb, _norm, centroids

OUT_T1 = P.P2 / "reattribute_sens"
OUT_T2 = P.P2 / "merge_gated"
M_GRID = [0.0, 0.025, 0.05, 0.075, 0.10]
EMBS = {"eres": ("eres2netv2_zh",), "campp": ("campplus_zh",), "avg": ("eres2netv2_zh", "campplus_zh")}
DEFAULT = dict(emb="eres", vest=("frac", 0.01), crit="het", split_d=0.0, merge=None, margin=0.05, iters=1,
               min_move=MIN_S, order="split-merge-centroid")
BEST_NAME = "moss-reattr__split+centroid-m0.05-nonovlonly"


# ------------------------------------------------------------------------- embeddings ----
_EC = {}


def get_E(emb, key):
    """Non-overlapped-only segment embeddings (NaN rows = < 0.6 s non-overlapped speech).
    'avg' = concat of the two L2-normalised embeddings (dot product of unit concat = mean cosine)."""
    if (emb, key) not in _EC:
        parts, ns = [], None
        for m in EMBS[emb]:
            F, N, ns = load_emb(m, key)
            parts.append(_norm(np.nan_to_num(N)) + np.where(np.isnan(N), np.nan, 0.0))
        E = np.concatenate(parts, 1) / np.sqrt(len(parts))
        _EC[(emb, key)] = (E.astype(np.float32), ns)
    return _EC[(emb, key)]


def _ok(E, i):
    return not np.isnan(E[i]).any()


# ------------------------------------------------------------------------- pipeline ----
def _two_means(X, c_own):
    d = 1 - X @ c_own
    c0 = X[int(np.argmax(d))]
    c1 = X[int(np.argmax(1 - X @ c0))]
    cent = np.stack([c0, c1])
    a = np.argmax(X @ cent.T, 1)
    for _ in range(50):
        a = np.argmax(X @ cent.T, 1)
        newc = np.stack([_norm(X[a == j].mean(0)) if (a == j).any() else cent[j] for j in range(2)])
        if np.allclose(newc, cent):
            break
        cent = newc
    a = np.argmax(X @ cent.T, 1)
    return a, cent


def step_split(hyps, E, ns, labels, vest=("frac", 0.01), crit="het", split_d=0.0):
    """Generalised m_split (reattribute.py). vest=('frac', f): speakers with < f of the hyp chars;
    ('sec', s): speakers with < s seconds of segment duration. crit='het': most heterogeneous
    speaker (mean cos distance to own centroid); 'gain': largest total drop in within-cluster cosine
    distance from 2-means. split_d > 0: split only if the two half-centroids are >= split_d apart in
    cosine distance; otherwise the whole step is a no-op (vestigial speaker kept)."""
    chars, dur = defaultdict(int), defaultdict(float)
    for h, l in zip(hyps, labels):
        chars[l] += len(tokenize(h.text))
        dur[l] += h.end - h.start
    tot = sum(chars.values()) or 1
    if vest[0] == "frac":
        vs = sorted(s for s in chars if chars[s] / tot < vest[1])
    else:
        vs = sorted(s for s in dur if dur[s] < vest[1])
    info = {"vestigial": vs, "vest_chars": {s: chars[s] for s in vs}, "vest_s": {s: round(dur[s], 1) for s in vs},
            "split": None}
    if not vs or len(chars) - len(vs) < 1:
        return list(labels), info
    keep = [s for s in chars if s not in vs]
    C = centroids(hyps, E, ns, labels)
    new = list(labels)
    for i, l in enumerate(labels):
        if l in vs:
            cand = [s for s in keep if s in C]
            if _ok(E, i) and cand:
                new[i] = max(cand, key=lambda s: float(_norm(E[i]) @ C[s]))
            else:
                new[i] = max(keep, key=lambda s: chars[s])
    C2 = centroids(hyps, E, ns, new)
    score, halves = {}, {}
    for s in keep:
        idx = [i for i, l in enumerate(new) if l == s and _ok(E, i)]
        if len(idx) >= 4 and s in C2:
            X = _norm(E[idx])
            if crit == "het":
                score[s] = float(np.mean(1 - X @ C2[s]))
            else:
                a, cent = _two_means(X, C2[s])
                before = float(np.sum(1 - X @ C2[s]))
                after = float(np.sum(1 - np.sum(X * cent[a], 1)))
                score[s] = before - after
            halves[s] = idx
    if not score:
        return new, info
    target = max(score, key=score.get)
    idx = halves[target]
    a, cent = _two_means(_norm(E[idx]), C2[target])
    cdist = float(1 - cent[0] @ cent[1])
    info.update(split=target, crit_scores={k: round(v, 4) for k, v in score.items()}, half_cos_dist=round(cdist, 3))
    if cdist < split_d:
        info.update(split=None, split_rejected=f"half-centroid distance {cdist:.3f} < {split_d}")
        return list(labels), info
    durs = [sum(hyps[idx[t]].end - hyps[idx[t]].start for t in range(len(idx)) if a[t] == j) for j in range(2)]
    small = int(np.argmin(durs))
    for t, i in enumerate(idx):
        if a[t] == small:
            new[i] = vs[0]
    info["moved_s"] = round(durs[small], 1)
    return new, info


def separability(hyps, E, ns, labels, min_s=1.0):
    """Reference-free separability of the label set on non-overlapped segments >= min_s:
    sil = cosine silhouette; ratio = mean between-centroid cos distance / mean seg-to-own-centroid
    cos distance; maxcos = cosine of the two closest centroids."""
    from sklearn.metrics import silhouette_score
    idx = [i for i in range(len(hyps)) if _ok(E, i) and ns[i] >= min_s]
    X = _norm(E[idx])
    lab = np.array([labels[i] for i in idx])
    spk = [s for s in sorted(set(lab)) if (lab == s).sum() >= 2]
    keep = np.isin(lab, spk)
    X, lab = X[keep], lab[keep]
    out = {"n_seg": int(len(lab)), "n_spk": len(spk)}
    if len(spk) < 2:
        return {**out, "sil": np.nan, "ratio": np.nan, "maxcos": np.nan}
    out["sil"] = float(silhouette_score(X, lab, metric="cosine"))
    C = {s: _norm(X[lab == s].mean(0)) for s in spk}
    within = float(np.mean([1 - X[t] @ C[lab[t]] for t in range(len(lab))]))
    pair = [float(C[a] @ C[b]) for k, a in enumerate(spk) for b in spk[k + 1:]]
    out["ratio"] = float(np.mean([1 - p for p in pair]) / within)
    out["maxcos"] = float(max(pair))
    return out


def step_merge(hyps, E, ns, labels, score="sil", s=None, t=0.6):
    """Merge the two closest speakers (centroid cosine, LONG_S centroids) iff separability[score] >= s
    and their cosine > t; at most one merge; never below 2 speakers. The shorter speaker is absorbed."""
    C = centroids(hyps, E, ns, labels)
    spks = sorted(C)
    info = {"merged": None}
    if len(set(labels)) <= 2 or len(spks) < 2:
        return list(labels), info
    sep = separability(hyps, E, ns, labels)
    pairs = [(float(C[a] @ C[b]), a, b) for k, a in enumerate(spks) for b in spks[k + 1:]]
    c, a, b = max(pairs)
    info.update(sep={k: (round(v, 4) if isinstance(v, float) else v) for k, v in sep.items()},
                closest=(a, b), closest_cos=round(c, 4))
    if s is not None and not (sep[score] >= s):
        return list(labels), info
    if c <= t:
        return list(labels), info
    dur = defaultdict(float)
    for h, l in zip(hyps, labels):
        dur[l] += h.end - h.start
    keep, drop = (a, b) if dur[a] >= dur[b] else (b, a)
    info["merged"] = f"{drop}->{keep}"
    return [keep if l == drop else l for l in labels], info


def step_centroid(hyps, E, ns, labels, margin, iters=1, min_move=MIN_S):
    """m_centroid on non-overlapped-only embeddings, optional iteration (centroids recomputed after
    each pass, stop when no change) and a minimum non-overlapped duration for a segment to move."""
    cur = list(labels)
    for _ in range(iters):
        C = centroids(hyps, E, ns, cur)
        spks = list(C)
        M = np.stack([C[s] for s in spks])
        new = list(cur)
        for i in range(len(hyps)):
            if not _ok(E, i) or cur[i] not in C or ns[i] < min_move:
                continue
            cs = _norm(E[i]) @ M.T
            own = cs[spks.index(cur[i])]
            j = int(np.argmax(cs))
            if spks[j] != cur[i] and cs[j] - own > margin:
                new[i] = spks[j]
        if new == cur:
            break
        cur = new
    return cur


def pipeline(key, cfg):
    cfg = {**DEFAULT, **cfg}
    hyps = anchor(key)
    E, ns = get_E(cfg["emb"], key)
    labels = [h.speaker for h in hyps]
    info = {}
    steps = cfg["order"].split("-")
    for st in steps:
        if st == "split" and cfg["vest"] is not None:
            labels, info["split"] = step_split(hyps, E, ns, labels, cfg["vest"], cfg["crit"], cfg["split_d"])
            info["after_split"] = list(labels)
        elif st == "merge" and cfg["merge"] is not None:
            labels, info["merge"] = step_merge(hyps, E, ns, labels, **cfg["merge"])
        elif st == "centroid" and cfg["margin"] is not None:
            labels = step_centroid(hyps, E, ns, labels, cfg["margin"], cfg["iters"], cfg["min_move"])
    return hyps, labels, info


def cfg_name(cfg):
    c = {**DEFAULT, **cfg}
    parts = []
    if c["vest"] is not None:
        v = f"v{c['vest'][1] * 100:g}pct" if c["vest"][0] == "frac" else f"v{c['vest'][1]:g}s"
        parts.append("split" + ("" if (c["vest"], c["crit"], c["split_d"]) == (("frac", 0.01), "het", 0.0)
                                else f"[{v},{c['crit']},d{c['split_d']:g}]"))
    if c["merge"] is not None:
        mg = c["merge"]
        parts.append(f"mergeG[{mg['score']}>={mg['s']},t{mg['t']}]" if mg.get("s") is not None else f"merge[t{mg['t']}]")
    if c["margin"] is not None:
        extra = ""
        if c["iters"] != 1:
            extra += f",it{c['iters']}"
        if c["min_move"] != MIN_S:
            extra += f",min{c['min_move']:g}s"
        parts.append(f"centroid-m{c['margin']:g}{extra}")
    return ("+".join(parts) or "noop(MOSS)") + ("" if c["emb"] == "eres" else f"-{c['emb']}")


def make_hyps(name, hyps, labels, cfg):
    return [h.replace(speaker=l, system=name, confidence=h.confidence,
                      provenance={"anchor": ANCHOR, "method": "reattr_sens", "cfg": json.dumps(
                          {k: v for k, v in {**DEFAULT, **cfg}.items()}, default=str), "orig_speaker": h.speaker})
            for h, l in zip(hyps, labels)]


# ------------------------------------------------------------------------- grids + LOSO ----
def run_grid(cfgs):
    """cfgs: {label: cfg} -> scores {label: {rec: cpCER}}, labels cache, infos."""
    scores, labs, infos = {}, {}, {}
    for lab, cfg in cfgs.items():
        scores[lab] = {}
        for key in recordings():
            hyps, labels, info = pipeline(key, cfg)
            labs[(lab, key)] = labels
            infos[(lab, key)] = info
            h2 = [h.replace(speaker=l) for h, l in zip(hyps, labels)]
            scores[lab][key] = P.score("sens", key, h2, fast=True)["cpCER"]
    return scores, labs, infos


def loso_shared(scores, labels_order=None):
    """Parameters shared across D1/R1: for each held-out session pick the config with the lowest mean
    cpCER over the 4 training recordings (2 sessions x 2 devices), ties -> grid order."""
    params = labels_order or list(scores)
    sel = {}
    for s in SESSIONS:
        train = [f"{t}_{d}" for t in SESSIONS if t != s for d in DEVICES]
        sel[s] = min(params, key=lambda p: (np.mean([scores[p][k] for k in train]), params.index(p)))
    cv = {d: float(np.mean([scores[sel[s]][f"{s}_{d}"] for s in SESSIONS])) for d in DEVICES}
    return sel, cv


def loso_perdev(scores):
    params = list(scores)
    out = {}
    for d in DEVICES:
        gs = {p: {s: scores[p][f"{s}_{d}"] for s in SESSIONS} for p in params}
        sel, cv = P.loso_select(gs)
        out[d] = ({s: v[0] for s, v in sel.items()}, cv)
    return out


def grid_table(scores, family_of):
    rows = []
    for lab, sc in scores.items():
        r = {"family": family_of.get(lab, ""), "config": lab}
        for k in recordings():
            r[k] = sc[k] * 100
        for d in DEVICES:
            r[f"{d}_mean"] = np.mean([sc[f"{s}_{d}"] for s in SESSIONS]) * 100
        r["all_mean"] = np.mean(list(sc.values())) * 100
        rows.append(r)
    return rows


def write_loso_composite(name, sel, labs, cfgs):
    for s, lab in sel.items():
        for d in DEVICES:
            key = f"{s}_{d}"
            hyps = anchor(key)
            out = make_hyps(name, hyps, labs[(lab, key)], cfgs[lab])
            for h in out:
                h.provenance.update(selected=lab, selection="LOSO, params shared across D1/R1, chosen on the other 2 sessions")
            write_jsonl(out, HYPS_ROOT / name / f"{key}.jsonl")


def write_fixed(name, lab, labs, cfgs):
    for key in recordings():
        write_jsonl(make_hyps(name, anchor(key), labs[(lab, key)], cfgs[lab]), HYPS_ROOT / name / f"{key}.jsonl")


# ------------------------------------------------------------------------- ORACLE helpers ----
def oracle_seg_labels(key):
    """ORACLE: clean reference label per anchor segment (dominant ref spk >= 50%, others <= 20%)."""
    from .schema import load_reference
    ref = load_reference(key)
    lab, ovs = [], []
    for h in anchor(key):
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


def oracle_move_correct(key, labels):
    """ORACLE: dominant ref speaker per (new) label via time overlap; per segment: is its label's
    dominant ref == its clean ref label (None if no clean label)."""
    lab, ovs = oracle_seg_labels(key)
    dom = defaultdict(lambda: defaultdict(float))
    for l, ov in zip(labels, ovs):
        for r, o in ov.items():
            dom[l][r] += o
    domr = {l: max(v, key=v.get) for l, v in dom.items() if v}
    return [None if lab[i] is None else domr.get(l) == lab[i] for i, l in enumerate(labels)], lab, domr


# ================================================================================ T1 ====
def t1():
    import pandas as pd
    t0 = time.time()
    OUT_T1.mkdir(parents=True, exist_ok=True)
    cfgs, fam = {}, {}

    def add(f, cfg):
        n = cfg_name(cfg)
        cfgs[n] = cfg
        fam.setdefault(n, f)
    add("baseline", dict(vest=None, margin=None))
    # (a) margin x embedder
    for e in EMBS:
        add(f"a:margin-{e}", dict(emb=e, margin=None))
        for m in M_GRID:
            add(f"a:margin-{e}", dict(emb=e, margin=m))
    # (b) vestigial threshold
    for v in [("frac", 0.005), ("frac", 0.01), ("frac", 0.02), ("frac", 0.03), ("sec", 10.0)]:
        add("b:vest", dict(vest=v, margin=None))
        for m in M_GRID:
            add("b:vest", dict(vest=v, margin=m))
    # (c) split criterion / min half-centroid distance
    for crit in ("het", "gain"):
        for d in (0.0, 0.1, 0.2, 0.3):
            add("c:split", dict(crit=crit, split_d=d, margin=None))
            for m in M_GRID:
                add("c:split", dict(crit=crit, split_d=d, margin=m))
    # (d) iterations
    for it in (1, 2, 3):
        for m in M_GRID:
            add("d:iters", dict(iters=it, margin=m))
    # (e) min move length
    for mm in (0.6, 1.0, 1.5):
        for m in M_GRID:
            add("e:minmove", dict(min_move=mm, margin=m))
    scores, labs, infos = run_grid(cfgs)
    # sanity: reproduction of the current best
    best_lab = cfg_name(dict(margin=0.05))
    repro = {k: P.score(BEST_NAME, k, read_jsonl(HYPS_ROOT / BEST_NAME / f"{k}.jsonl"), fast=True)["cpCER"] for k in recordings()}
    repro_ok = all(abs(repro[k] - scores[best_lab][k]) < 1e-9 for k in recordings())

    rows = grid_table(scores, fam)
    gdf = pd.DataFrame(rows)
    # LOSO per sub-task family (each family grid includes its own defaults) + joint
    fams = defaultdict(list)
    for n, f in fam.items():
        fams[f.split("-")[0] if f.startswith("a:") else f].append(n)
    for n in cfgs:  # every family membership (configs can appear in several families)
        pass
    fam_members = {
        "a: margin, ERes2NetV2": [n for n in cfgs if fam[n] == "a:margin-eres" or n == best_lab],
        "a: margin, CAM++": [n for n in cfgs if fam[n] == "a:margin-campp"],
        "a: margin, avg(ERes2NetV2,CAM++)": [n for n in cfgs if fam[n] == "a:margin-avg"],
        "a: margin x embedder": [n for n in cfgs if fam[n].startswith("a:")],
        "b: vest-threshold x margin": [n for n in cfgs if fam[n] == "b:vest"],
        "c: split-crit x d x margin": [n for n in cfgs if fam[n] == "c:split"],
        "d: iters x margin": [n for n in cfgs if fam[n] == "d:iters"],
        "e: min-move x margin": [n for n in cfgs if fam[n] == "e:minmove"],
        "ALL T1 (+no-op MOSS)": list(cfgs),
    }
    # re-add the shared default point to every eres family (configs deduplicated by name)
    for k in ["a: margin, ERes2NetV2", "b: vest-threshold x margin", "c: split-crit x d x margin",
              "d: iters x margin", "e: min-move x margin"]:
        for m in M_GRID + [None]:
            n = cfg_name(dict(margin=m))
            if n in cfgs and n not in fam_members[k] and (m is not None or k != "d: iters x margin"):
                if k in ("d: iters x margin", "e: min-move x margin") and m is None:
                    continue
                fam_members[k].append(n)
    loso_rows, sel_rows = [], []
    composites = {}
    for k, members in fam_members.items():
        members = [n for n in cfgs if n in set(members)]   # grid order
        sub = {n: scores[n] for n in members}
        sel, cv = loso_shared(sub)
        pdv = loso_perdev(sub)
        insample = min(members, key=lambda n: np.mean(list(scores[n].values())))
        loso_rows.append({"family": k, "n_configs": len(members),
                          "LOSO_D1": cv["D1"] * 100, "LOSO_R1": cv["R1"] * 100,
                          "LOSO_perdev_D1": pdv["D1"][1] * 100, "LOSO_perdev_R1": pdv["R1"][1] * 100,
                          "insample_best": insample,
                          "insample_best_D1": np.mean([scores[insample][f"{s}_D1"] for s in SESSIONS]) * 100,
                          "insample_best_R1": np.mean([scores[insample][f"{s}_R1"] for s in SESSIONS]) * 100,
                          "selected(shared)": "; ".join(f"{s}:{sel[s]}" for s in SESSIONS)})
        for s in SESSIONS:
            sel_rows.append({"family": k, "heldout": s, "selected": sel[s],
                             "cpCER_D1": scores[sel[s]][f"{s}_D1"] * 100, "cpCER_R1": scores[sel[s]][f"{s}_R1"] * 100})
        composites[k] = sel
    ldf = pd.DataFrame(loso_rows)

    # written systems: LOSO composites + in-sample bests per (a) embedder at m=0
    written = []
    tag = {"a: margin, ERes2NetV2": "a-eres", "a: margin, CAM++": "a-campp", "a: margin, avg(ERes2NetV2,CAM++)": "a-avg",
           "a: margin x embedder": "a-all", "b: vest-threshold x margin": "b", "c: split-crit x d x margin": "c",
           "d: iters x margin": "d", "e: min-move x margin": "e", "ALL T1 (+no-op MOSS)": "all"}
    for k, sel in composites.items():
        name = f"moss-reattr-sens__loso-{tag[k]}"
        write_loso_composite(name, sel, labs, cfgs)
        written.append(name)
    for e in EMBS:
        for m in (0.0, 0.025):
            lab = cfg_name(dict(emb=e, margin=m))
            name = f"moss-reattr-sens__{lab.replace('+', '_')}"
            write_fixed(name, lab, labs, cfgs)
            written.append(name)

    # vestigial-speaker report
    vest_rows = []
    for v in [("frac", 0.005), ("frac", 0.01), ("frac", 0.02), ("frac", 0.03), ("sec", 10.0)]:
        lab = cfg_name(dict(vest=v, margin=None))
        lab2 = cfg_name(dict(vest=v, margin=0.05))
        for key in recordings():
            inf = infos[(lab, key)]["split"]
            vest_rows.append({"vest_rule": f"<{v[1] * 100:g}% chars" if v[0] == "frac" else f"<{v[1]:g}s speech",
                              "recording": key, "dropped": ",".join(f"{s}({inf['vest_chars'][s]}ch,{inf['vest_s'][s]}s)" for s in inf["vestigial"]) or "-",
                              "split_target": inf.get("split") or "-", "moved_to_new_s": inf.get("moved_s", 0),
                              "cpCER_split": scores[lab][key] * 100, "cpCER_split+centroid-m0.05": scores[lab2][key] * 100,
                              "cpCER_MOSS": scores[cfg_name(dict(vest=None, margin=None))][key] * 100})
    vdf = pd.DataFrame(vest_rows)
    # split-criterion report
    crit_rows = []
    for crit in ("het", "gain"):
        lab = cfg_name(dict(crit=crit, split_d=0.0, margin=None))
        for key in recordings():
            inf = infos[(lab, key)]["split"]
            crit_rows.append({"crit": crit, "recording": key, "target": inf.get("split") or "-",
                              "scores": json.dumps(inf.get("crit_scores", {})), "half_cos_dist": inf.get("half_cos_dist", ""),
                              "moved_s": inf.get("moved_s", 0)})
    cdf = pd.DataFrame(crit_rows)

    # stability: moved segments of the current best (centroid step), ORACLE correctness, revert-top-k
    mv_rows, rev_rows = [], []
    for key in recordings():
        hyps, labels, info = pipeline(key, dict(margin=0.05))
        after_split = info.get("after_split", [h.speaker for h in hyps])
        E, ns = get_E("eres", key)
        corr, clean, domr = oracle_move_correct(key, labels)
        moved = [i for i in range(len(hyps)) if labels[i] != after_split[i]]
        split_moved = [i for i in range(len(hyps)) if after_split[i] != hyps[i].speaker]
        for i in moved:
            mv_rows.append({"recording": key, "step": "centroid", "idx": i, "start": hyps[i].start, "dur_s": round(hyps[i].end - hyps[i].start, 2),
                            "nonovl_s": round(float(ns[i]), 2), "from": after_split[i], "to": labels[i],
                            "chars": len(tokenize(hyps[i].text)), "ORACLE_clean_ref": clean[i], "ORACLE_to_correct": corr[i],
                            "text": (hyps[i].text or "")[:30]})
        for i in split_moved:
            mv_rows.append({"recording": key, "step": "split", "idx": i, "start": hyps[i].start, "dur_s": round(hyps[i].end - hyps[i].start, 2),
                            "nonovl_s": round(float(ns[i]), 2), "from": hyps[i].speaker, "to": after_split[i],
                            "chars": len(tokenize(hyps[i].text)), "ORACLE_clean_ref": clean[i], "ORACLE_to_correct": corr[i],
                            "text": (hyps[i].text or "")[:30]})
        base_sc = scores[best_lab][key]
        split_sc = scores[cfg_name(dict(margin=None))][key]
        order = sorted(moved, key=lambda i: -(hyps[i].end - hyps[i].start))
        tot_s = sum(hyps[i].end - hyps[i].start for i in moved)
        r = {"recording": key, "n_centroid_moves": len(moved), "centroid_moved_s": round(tot_s, 1),
             "n_split_moves": len(split_moved), "split_moved_s": round(sum(hyps[i].end - hyps[i].start for i in split_moved), 1),
             "cpCER_split_only": split_sc * 100, "cpCER_best": base_sc * 100}
        for kk in (1, 3, 5, 10):
            lab_r = list(labels)
            for i in order[:kk]:
                lab_r[i] = after_split[i]
            h2 = [h.replace(speaker=l) for h, l in zip(hyps, lab_r)]
            r[f"revert_top{kk}"] = P.score("rev", key, h2, fast=True)["cpCER"] * 100
        rev_rows.append(r)
    mvdf = pd.DataFrame(mv_rows)
    rvdf = pd.DataFrame(rev_rows)

    # full metric scoring of written systems + references rows
    df = P.score_systems([ANCHOR, BEST_NAME] + written)
    gdf.to_csv(OUT_T1 / "grid.csv", index=False)
    ldf.to_csv(OUT_T1 / "loso_cv.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT_T1 / "loso_selection.csv", index=False)
    vdf.to_csv(OUT_T1 / "vestigial.csv", index=False)
    cdf.to_csv(OUT_T1 / "split_criterion.csv", index=False)
    mvdf.to_csv(OUT_T1 / "moved_segments_ORACLE.csv", index=False)
    rvdf.to_csv(OUT_T1 / "revert_topk.csv", index=False)
    write_json(OUT_T1 / "meta.json", {"repro_of_current_best_exact": repro_ok, "cpu_s": round(time.time() - t0, 1),
                                      "n_configs": len(cfgs), "written": written})
    return dict(gdf=gdf, ldf=ldf, vdf=vdf, cdf=cdf, mvdf=mvdf, rvdf=rvdf, df=df, written=written, repro_ok=repro_ok,
                sel_rows=pd.DataFrame(sel_rows))


# ================================================================================ T2 ====
S_GRID = {"sil": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], "ratio": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]}   # set after viewing the (reference-free) separability values
T_GRID = [0.5, 0.6, 0.7]


def t2():
    import pandas as pd
    t0 = time.time()
    OUT_T2.mkdir(parents=True, exist_ok=True)
    # separability report (MOSS labels, all embedders) + ORACLE EER
    cos = pd.read_csv(P.P2 / "reattribute" / "ORACLE_cosine.csv")
    sep_rows = []
    for key in recordings():
        hyps = anchor(key)
        labels = [h.speaker for h in hyps]
        for e in ("eres", "campp"):
            E, ns = get_E(e, key)
            sp = separability(hyps, E, ns, labels)
            C = centroids(hyps, E, ns, labels)
            spks = sorted(C)
            pairs = sorted(((float(C[a] @ C[b]), a, b) for k, a in enumerate(spks) for b in spks[k + 1:]), reverse=True)
            model = EMBS[e][0]
            o = cos[(cos.recording == key) & (cos.model == model) & (cos.variant == "nonovl")]
            sep_rows.append({"recording": key, "embedder": model, "n_seg(>=1s nonovl)": sp["n_seg"],
                             "silhouette": sp["sil"], "between/within ratio": sp["ratio"],
                             "closest-centroid cos (sep set)": sp["maxcos"],
                             "closest pair (LONG_S centroids)": f"{pairs[0][1]}-{pairs[0][2]} {pairs[0][0]:.3f}",
                             "ORACLE_EER_%": float(o["EER_%"].iloc[0]), "ORACLE_AUC": float(o["AUC"].iloc[0])})
    sdf = pd.DataFrame(sep_rows)
    corr = {}
    for e in sdf.embedder.unique():
        d = sdf[sdf.embedder == e]
        from scipy.stats import spearmanr
        corr[e] = {c: float(spearmanr(d[c], d["ORACLE_EER_%"]).correlation)
                   for c in ("silhouette", "between/within ratio", "closest-centroid cos (sep set)")}

    cfgs, fam = {}, {}

    def add(f, cfg):
        n = cfg_name(cfg)
        cfgs[n] = cfg
        fam.setdefault(n, f)
    add("ref", dict(vest=None, margin=None))
    add("ref", dict(margin=0.05))
    # ungated merge (as before, one merge max) for reference
    for t in T_GRID:
        add("merge-ungated", dict(vest=None, margin=None, merge=dict(score="sil", s=None, t=t)))
    for sc, sg in S_GRID.items():
        for s in sg:
            for t in T_GRID:
                add(f"merge-gated-{sc}", dict(vest=None, margin=None, merge=dict(score=sc, s=s, t=t)))
                for m in M_GRID:
                    add(f"hybrid-{sc}", dict(margin=m, merge=dict(score=sc, s=s, t=t)))
    # hybrid without merge (= split+centroid grid) so the hybrid family contains the no-merge option
    for m in M_GRID:
        add("hybrid-nomerge", dict(margin=m))
    scores, labs, infos = run_grid(cfgs)
    rows = grid_table(scores, fam)
    gdf = pd.DataFrame(rows)
    # merge decisions per recording for the gated-merge-only configs
    dec_rows = []
    for n, f in fam.items():
        if f.startswith("merge"):
            for key in recordings():
                inf = infos[(n, key)].get("merge", {})
                dec_rows.append({"config": n, "recording": key, "merged": inf.get("merged") or "-",
                                 "closest": "-".join(inf.get("closest", ())), "closest_cos": inf.get("closest_cos"),
                                 "sil": inf.get("sep", {}).get("sil"), "ratio": inf.get("sep", {}).get("ratio"),
                                 "cpCER": scores[n][key] * 100})
    ddf = pd.DataFrame(dec_rows)
    base = cfg_name(dict(vest=None, margin=None))
    fam_members = {
        "merge-gated (sil) + no-op": [base] + [n for n in cfgs if fam[n] == "merge-gated-sil"],
        "merge-gated (ratio) + no-op": [base] + [n for n in cfgs if fam[n] == "merge-gated-ratio"],
        "merge-gated (sil|ratio) + no-op": [base] + [n for n in cfgs if fam[n].startswith("merge-gated")],
        "hybrid (sil) incl. no-merge": [n for n in cfgs if fam[n] in ("hybrid-sil", "hybrid-nomerge")],
        "hybrid (ratio) incl. no-merge": [n for n in cfgs if fam[n] in ("hybrid-ratio", "hybrid-nomerge")],
        "hybrid (sil|ratio) incl. no-merge": [n for n in cfgs if fam[n].startswith("hybrid")],
        "split+centroid only (no merge), m grid": [n for n in cfgs if fam[n] == "hybrid-nomerge"],
        "ALL T2 (+no-op MOSS)": list(cfgs),
    }
    tag = {"merge-gated (sil) + no-op": "merge-sil", "merge-gated (ratio) + no-op": "merge-ratio",
           "merge-gated (sil|ratio) + no-op": "merge-any", "hybrid (sil) incl. no-merge": "hybrid-sil",
           "hybrid (ratio) incl. no-merge": "hybrid-ratio", "hybrid (sil|ratio) incl. no-merge": "hybrid-any",
           "split+centroid only (no merge), m grid": "nomerge", "ALL T2 (+no-op MOSS)": "all"}
    loso_rows, sel_rows, written = [], [], []
    for k, members in fam_members.items():
        members = [n for n in cfgs if n in set(members)]
        sub = {n: scores[n] for n in members}
        sel, cv = loso_shared(sub)
        pdv = loso_perdev(sub)
        insample = min(members, key=lambda n: np.mean(list(scores[n].values())))
        loso_rows.append({"family": k, "n_configs": len(members), "LOSO_D1": cv["D1"] * 100, "LOSO_R1": cv["R1"] * 100,
                          "LOSO_perdev_D1": pdv["D1"][1] * 100, "LOSO_perdev_R1": pdv["R1"][1] * 100,
                          "insample_best": insample,
                          "insample_best_D1": np.mean([scores[insample][f"{s}_D1"] for s in SESSIONS]) * 100,
                          "insample_best_R1": np.mean([scores[insample][f"{s}_R1"] for s in SESSIONS]) * 100,
                          "selected(shared)": "; ".join(f"{s}:{sel[s]}" for s in SESSIONS)})
        for s in SESSIONS:
            sel_rows.append({"family": k, "heldout": s, "selected": sel[s],
                             "cpCER_D1": scores[sel[s]][f"{s}_D1"] * 100, "cpCER_R1": scores[sel[s]][f"{s}_R1"] * 100})
        name = f"moss-reattr-mergeg__loso-{tag[k]}"
        write_loso_composite(name, sel, labs, cfgs)
        written.append(name)
        # post-hoc tie-break variant: among tied configs prefer the most conservative gate (largest s;
        # no merge counts as s=+inf). Added after seeing that grid-order tie-breaking picks s=0 whenever
        # both training sessions are separable (the gate threshold is then unidentified).
        def gate_s(n):
            mg = {**DEFAULT, **cfgs[n]}["merge"]
            return np.inf if mg is None or mg.get("s") is None and False else (np.inf if mg is None else (mg["s"] if mg.get("s") is not None else -np.inf))
        cons = sorted(members, key=lambda n: -gate_s(n))
        selc, cvc = loso_shared(sub, cons)
        loso_rows[-1].update({"LOSO_consTB_D1": cvc["D1"] * 100, "LOSO_consTB_R1": cvc["R1"] * 100,
                              "selected(consTB)": "; ".join(f"{s}:{selc[s]}" for s in SESSIONS)})
        namec = f"moss-reattr-mergeg__loso-consTB-{tag[k]}"
        write_loso_composite(namec, selc, labs, cfgs)
        written.append(namec)
        ib = f"moss-reattr-mergeg__insample-{tag[k]}"
        write_fixed(ib, insample, labs, cfgs)
        written.append(ib)
    ldf = pd.DataFrame(loso_rows)
    df = P.score_systems([ANCHOR, BEST_NAME] + written)
    sdf.to_csv(OUT_T2 / "separability.csv", index=False)
    gdf.to_csv(OUT_T2 / "grid.csv", index=False)
    ddf.to_csv(OUT_T2 / "merge_decisions.csv", index=False)
    ldf.to_csv(OUT_T2 / "loso_cv.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT_T2 / "loso_selection.csv", index=False)
    write_json(OUT_T2 / "meta.json", {"cpu_s": round(time.time() - t0, 1), "n_configs": len(cfgs), "written": written,
                                      "spearman_vs_ORACLE_EER": corr, "S_GRID": S_GRID, "T_GRID": T_GRID})
    return dict(sdf=sdf, gdf=gdf, ddf=ddf, ldf=ldf, df=df, written=written, corr=corr, sel_rows=pd.DataFrame(sel_rows))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "t1"
    r = t1() if cmd == "t1" else t2()
    for k, v in r.items():
        if hasattr(v, "to_string"):
            print(f"== {k}"); print(v.to_string(max_colwidth=90))
        else:
            print(k, v)
