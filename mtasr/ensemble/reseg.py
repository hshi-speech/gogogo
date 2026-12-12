"""Phase 2 R5-A: split MOSS segments at Nemotron speaker changes (sequential two-speaker segments).

Base: the adopted best `moss-diarg__nemotron3__beam2__M3-diar+c0.05` (MOSS beam-2 segments, relabelled). Every earlier step relabels
whole segments; here a segment whose Nemotron-3 activity shows speaker p, then speaker q (each >= d_min s alone, p&q overlap < 20 % of
the segment) is cut at the Nemotron change point t*; the part whose Nemotron speaker maps to the segment's label keeps it, the other
part takes the other mapped label. Characters are divided by time proportion (MOSS has segment times only) or, variant `snap`, at the
nearest interior punctuation / space of the raw MOSS text. Nemotron speakers are mapped to base labels with diar_guided's Hungarian
co-occurrence mapping.

ORACLE rows (dev, reference-aware, headroom only): per candidate the best character split under a local fixed-assignment error
(±20 s window, ref->hyp assignment of the base's cpCER), and the TP split applied only where it lowers that error.

    .venv/bin/python -m mtasr.ensemble.reseg ceiling      # step 1 + 2 (ORACLE / dev)
    .venv/bin/python -m mtasr.ensemble.reseg run          # step 3 (reference-free grid, LOSO, hyps)
"""
from __future__ import annotations

import json
import sys
import time
import unicodedata
from collections import defaultdict

import numpy as np

from ..textnorm import normalize
from .common import md_table, write_json
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, write_jsonl, load_reference
from . import p2score as P
from .diar_guided import diar, cooc, hungarian
from .reattr_sens import loso_shared

BASE = "moss-diarg__nemotron3__beam2__M3-diar+c0.05"
MODEL = "nemotron3"
OUT = P.P2 / "reseg"
OVL_MAX = 0.2
WIN = 20.0
DMINS = (0.5, 0.8, 1.2)
SHARES = (0.2, 0.3)

_H = {}


def base(key):
    if key not in _H:
        _H[key] = read_jsonl(HYPS_ROOT / BASE / f"{key}.jsonl")
    return _H[key]


def mapping(key):
    hyps = base(key)
    D = diar(MODEL, key)
    A = D.seg_matrix(hyps)
    W, spk = cooc(A, [h.speaker for h in hyps])
    return hungarian(W, list(range(D.K)), spk)


# ============================================================================== detection ====
def detect(key, d_min):
    """Candidate sequential two-speaker segments: list of dicts (decision code; no references)."""
    hyps = base(key)
    D = diar(MODEL, key)
    mp = mapping(key)
    ks = sorted(mp)
    out = []
    for i, h in enumerate(hyps):
        i0, i1 = D.frames(h.start, h.end)
        n = i1 - i0
        dur = h.end - h.start
        if n < 3:
            continue
        X = D.act[i0:i1]
        best = None
        for p in ks:
            for q in ks:
                if p == q or mp[p] == mp[q] or h.speaker not in (mp[p], mp[q]):
                    continue
                xp = X[:, p] & ~X[:, q]
                xq = X[:, q] & ~X[:, p]
                cp = np.concatenate([[0], np.cumsum(xp)])
                cq = np.concatenate([[0], np.cumsum(xq)])
                sc = 2 * cp[1:n] - 2 * cq[1:n] + cq[n] - cp[n]
                j = int(np.argmax(sc)) + 1
                a_p, a_q = cp[j] * D.hop, (cq[n] - cq[j]) * D.hop
                both = float((X[:, p] & X[:, q]).sum()) * D.hop
                if a_p < d_min or a_q < d_min or both >= OVL_MAX * dur:
                    continue
                if best is None or sc[j - 1] > best["score"]:
                    t = min(max(D.t0 + (i0 + j) * D.hop - D.hop / 2, h.start + 1e-3), h.end - 1e-3)
                    best = {"i": i, "p": p, "q": q, "t": float(t), "score": float(sc[j - 1]), "lab1": mp[p], "lab2": mp[q],
                            "keep_first": h.speaker == mp[p], "a_p": a_p, "a_q": a_q, "both": both}
        if best is not None:
            b = best
            b["moved_share"] = (h.end - b["t"]) / dur if b["keep_first"] else (b["t"] - h.start) / dur
            b["N"] = len(normalize(h.text or ""))
            out.append(b)
    return out


# ============================================================================== splitting ====
def _cum(raw):
    """cum[b] = number of normalised chars in raw[:b]."""
    c = [0]
    for ch in raw:
        c.append(c[-1] + len(normalize(ch)))
    return c


def _is_sep(ch):
    return unicodedata.category(ch)[0] not in ("L", "N")


def tp_k(h, c):
    N = c["N"]
    return int(round(N * (c["t"] - h.start) / (h.end - h.start)))


def snap_k(h, c, k):
    raw = h.text or ""
    cum = _cum(raw)
    N = cum[-1]
    cands = [cum[b] for b in range(1, len(raw)) if _is_sep(raw[b - 1]) and 0 < cum[b] < N]
    if not cands:
        return k
    return min(cands, key=lambda x: (abs(x - k), x))


def raw_split(raw, k):
    """Split raw text after its k-th normalised char (separators after the k-th char stay with the first part)."""
    cum = _cum(raw)
    N = cum[-1]
    if k <= 0:
        return "", raw
    if k >= N:
        return raw, ""
    b = next(b for b in range(len(cum)) if cum[b] >= k)
    while b < len(raw) and _is_sep(raw[b]):
        b += 1
    return raw[:b], raw[b:]


def parts(h, c, k, tag):
    """The two hyps for split index k (None if k is not interior)."""
    if k <= 0 or k >= c["N"]:
        return None
    t1, t2 = raw_split(h.text or "", k)
    pv = {**(h.provenance or {}), "reseg": tag, "reseg_t": round(c["t"], 3), "reseg_k": k, "reseg_N": c["N"]}
    return [h.replace(end=c["t"], speaker=c["lab1"], text=t1, provenance=pv),
            h.replace(start=c["t"], speaker=c["lab2"], text=t2, provenance=pv)]


def apply_splits(key, ksel, tag, name=None):
    """ksel: {segment index: (cand, k)}; returns the new hyp list (time order of the base kept)."""
    out = []
    for i, h in enumerate(base(key)):
        if i in ksel:
            c, k = ksel[i]
            pr = parts(h, c, k, tag)
            if pr is not None:
                out += pr
                continue
        out.append(h)
    if name:
        out = [x.replace(system=name) for x in out]
    return out


def method(key, d_min, share_min, variant):
    """Reference-free: TP (or TP + snap) split of every candidate with moved share >= share_min."""
    hyps = base(key)
    ksel = {}
    for c in detect(key, d_min):
        if c["moved_share"] < share_min or c["N"] < 2:
            continue
        h = hyps[c["i"]]
        k = tp_k(h, c)
        if variant == "snap" and 0 < k < c["N"]:
            k = snap_k(h, c, k)
        if 0 < k < c["N"]:
            ksel[c["i"]] = (c, k)
    return ksel


# ================================================================================= ORACLE ====
class Local:
    """ORACLE/dev: local fixed-assignment error around a segment (reference-aware)."""

    def __init__(self, key):
        from rapidfuzz.distance import Levenshtein
        self.lev = Levenshtein.distance
        self.ref = sorted([(u.start, u.end, u.speaker, normalize(u.text or "")) for u in load_reference(key)])
        hyps = base(key)
        self.assign = P.score("reseg", key, hyps, fast=True)["speaker_assignment"]   # ref -> hyp

    def err(self, a, b, items):
        """items: hyp (start, end, label, normtext) inside the window [a, b]."""
        R = defaultdict(list)
        for s, e, r, t in self.ref:
            if e > a and s < b:
                R[r].append(t)
        H = defaultdict(list)
        for s, e, l, t in sorted(items):
            H[l].append(t)
        used = set()
        tot = 0
        for r in set(R) | set(self.assign):
            rs = "".join(R.get(r, []))
            l = self.assign.get(r)
            if l is None:
                tot += len(rs)
            else:
                used.add(l)
                tot += self.lev(rs, "".join(H.get(l, [])))
        tot += sum(len("".join(v)) for l, v in H.items() if l not in used)
        return tot


def oracle(key, cands):
    """Greedy in time order. Returns {i: k_best} (k in 1..N-1 or None = no split) and {i: (err_none, err_tp, err_best)}."""
    hyps = base(key)
    L = Local(key)
    work = [(h.start, h.end, h.speaker, normalize(h.text or "")) for h in hyps]   # replaced by parts as decided
    split_items = {}
    kbest, errs = {}, {}
    for c in sorted(cands, key=lambda c: c["i"]):
        i = c["i"]
        h = hyps[i]
        N = c["N"]
        a, b = h.start - WIN, h.end + WIN
        others = []
        for j, w in enumerate(work):
            if j == i or not (w[1] > a and w[0] < b):
                continue
            others += split_items.get(j, [w])
        txt = work[i][3]

        def e_k(k):
            if k is None:
                return L.err(a, b, others + [work[i]])
            return L.err(a, b, others + [(h.start, c["t"], c["lab1"], txt[:k]), (c["t"], h.end, c["lab2"], txt[k:])])
        e0 = e_k(None)
        best_k, best_e = None, e0
        for k in range(1, N):
            e = e_k(k)
            if e < best_e:
                best_k, best_e = k, e
        ktp = tp_k(h, c)
        etp = e_k(ktp) if 0 < ktp < N else e0
        kbest[i] = best_k
        errs[i] = (e0, etp, best_e, ktp)
        if best_k is not None:
            split_items[i] = [(h.start, c["t"], c["lab1"], txt[:best_k]), (c["t"], h.end, c["lab2"], txt[best_k:])]
    return kbest, errs


def char_accuracy(key, ksel):
    """ORACLE/dev: moved characters (interpolated times inside their part) whose single active reference speaker maps
    (base cpCER assignment ref->hyp) to the new label / to the old label."""
    ref = load_reference(key)
    assign = P.score("reseg", key, base(key), fast=True)["speaker_assignment"]
    hyps = base(key)
    n = ok_new = ok_old = 0
    for i, (c, k) in ksel.items():
        h = hyps[c["i"]]
        N = c["N"]
        if c["keep_first"]:
            idx, a, b, M = range(k, N), c["t"], h.end, N - k
            pos = [(j - k + 0.5) / M for j in idx]
        else:
            idx, a, b, M = range(0, k), h.start, c["t"], k
            pos = [(j + 0.5) / M for j in idx]
        new = c["lab2"] if c["keep_first"] else c["lab1"]
        for x in pos:
            t = a + x * (b - a)
            act = {u.speaker for u in ref if u.start <= t < u.end}
            if len(act) != 1:
                continue
            r = act.pop()
            n += 1
            ok_new += assign.get(r) == new
            ok_old += assign.get(r) == h.speaker
    return n, ok_new, ok_old


def interp_accuracy():
    """Step 2 (dev): linear interpolation of a speaker change inside reference pseudo-segments (two consecutive reference
    utterances of different speakers, gap in [0, 0.5] s, >= 2 chars each)."""
    rows = []
    for key in recordings():
        ref = sorted(load_reference(key), key=lambda u: u.start)
        for u, v in zip(ref, ref[1:]):
            if u.speaker == v.speaker:
                continue
            g = v.start - u.end
            n1, n2 = len(normalize(u.text or "")), len(normalize(v.text or ""))
            if not (0 <= g <= 0.5) or n1 < 2 or n2 < 2:
                continue
            N = n1 + n2
            t = (u.end + v.start) / 2
            kp = int(round(N * (t - u.start) / (v.end - u.start)))
            rows.append({"recording": key, "N": N, "true_k": n1, "pred_k": kp, "abs_err": abs(kp - n1),
                         "rel_err": abs(kp - n1) / N, "dur": v.end - u.start})
    return rows


# ================================================================================= drivers ====
def sc(key, hyps):
    return P.score("reseg", key, hyps, fast=True)["cpCER"]


def ceiling():
    import pandas as pd
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, krows, written = [], [], []
    for d_min in DMINS:
        r_tp, r_sel, r_best, r_base = {}, {}, {}, {}
        for key in recordings():
            hyps = base(key)
            cands = [c for c in detect(key, d_min) if c["N"] >= 2]
            kbest, errs = oracle(key, cands)
            byi = {c["i"]: c for c in cands}
            sel_best = {i: (byi[i], k) for i, k in kbest.items() if k is not None}
            sel_tp = {i: (byi[i], e[3]) for i, e in errs.items() if 0 < e[3] < byi[i]["N"] and e[1] < e[0]}
            all_tp = {i: (byi[i], e[3]) for i, e in errs.items() if 0 < e[3] < byi[i]["N"]}
            H = {"base": hyps, "ORACLE-bestk": apply_splits(key, sel_best, "ORACLE-bestk"),
                 "ORACLE-select-TP": apply_splits(key, sel_tp, "ORACLE-select-TP"),
                 "TP-all (ref-free)": apply_splits(key, all_tp, "TP-all")}
            s = {n: 100 * sc(key, h) for n, h in H.items()}
            tot_chars = sum(len(normalize(h.text or "")) for h in hyps)
            cc = sum(c["N"] for c in cands)
            nacc = char_accuracy(key, all_tp)
            rows.append({"d_min": d_min, "recording": key, "n_segments": len(hyps), "n_candidates": len(cands),
                         "cand_chars": cc, "cand_char_%": 100 * cc / tot_chars,
                         "n_ORACLE_bestk_splits": len(sel_best), "n_ORACLE_selTP_splits": len(sel_tp), "n_TP_splits": len(all_tp),
                         "base": s["base"], "ORACLE-bestk": s["ORACLE-bestk"], "ORACLE-select-TP": s["ORACLE-select-TP"],
                         "TP-all": s["TP-all (ref-free)"],
                         "TP-all_moved_chars_scored": nacc[0],
                         "TP-all_moved_ORACLE_acc_new_%": 100 * nacc[1] / max(1, nacc[0]),
                         "TP-all_moved_ORACLE_acc_old_%": 100 * nacc[2] / max(1, nacc[0])})
            for i, e in errs.items():
                krows.append({"d_min": d_min, "recording": key, "i": i, "N": byi[i]["N"], "k_tp": e[3], "k_oracle": kbest[i],
                              "err_none": e[0], "err_tp": e[1], "err_best": e[2], "moved_share": byi[i]["moved_share"],
                              "keep_first": byi[i]["keep_first"]})
            if d_min == DMINS[0]:
                for n in ("ORACLE-bestk", "ORACLE-select-TP"):
                    name = f"moss-reseg__{n}-d{d_min:g}"
                    write_jsonl([x.replace(system=name) for x in H[n]], HYPS_ROOT / name / f"{key}.jsonl")
                    written.append(name)
            print(f"[reseg] ceiling d{d_min} {key}: cands {len(cands)} {s}", flush=True)
    df = pd.DataFrame(rows)
    kdf = pd.DataFrame(krows)
    df.to_csv(OUT / "ceiling_per_recording.csv", index=False)
    kdf.to_csv(OUT / "ORACLE_candidates.csv", index=False)
    summ = []
    for d_min, g in df.groupby("d_min"):
        r = {"d_min": d_min}
        for dev in DEVICES:
            gg = g[g.recording.str.endswith(dev)]
            for c in ("base", "ORACLE-bestk", "ORACLE-select-TP", "TP-all"):
                r[f"{c}_{dev}"] = gg[c].mean()
            r[f"gain_selTP_{dev}"] = r[f"base_{dev}"] - r[f"ORACLE-select-TP_{dev}"]
            r[f"gain_bestk_{dev}"] = r[f"base_{dev}"] - r[f"ORACLE-bestk_{dev}"]
            r[f"n_cand_{dev}"] = int(gg.n_candidates.sum())
            r[f"cand_char_%_{dev}"] = gg["cand_char_%"].mean()
        summ.append(r)
    sdf = pd.DataFrame(summ)
    sdf.to_csv(OUT / "ceiling.csv", index=False)
    ia = pd.DataFrame(interp_accuracy())
    ia.to_csv(OUT / "interp_reference_pairs.csv", index=False)
    write_json(OUT / "ceiling_meta.json", {"cpu_s": round(time.time() - t0, 1), "written": sorted(set(written))})
    return df, sdf, kdf, ia


def grid():
    return {f"{v}-d{d:g}-s{s:g}": (v, d, s) for v in ("tp", "snap") for d in DMINS for s in SHARES}


def run():
    import pandas as pd
    t0 = time.time()
    cfgs = grid()
    scores, ksels = {}, {}
    for n, (v, d, s) in cfgs.items():
        scores[n] = {}
        for key in recordings():
            ks = method(key, d, s, v)
            ksels[(n, key)] = ks
            scores[n][key] = sc(key, apply_splits(key, ks, n))
        print(f"[reseg] {n}: " + " ".join(f"{100 * x:.2f}" for x in scores[n].values()), flush=True)
    base_sc = {k: sc(k, base(k)) for k in recordings()}
    written, loso_rows, sel_rows = [], [], []

    def write(name, sel_by_key, tag_by_key):
        for key in recordings():
            hy = apply_splits(key, sel_by_key[key], tag_by_key[key], name)
            write_jsonl(hy, HYPS_ROOT / name / f"{key}.jsonl")
        written.append(name)

    for n in cfgs:
        write(f"moss-reseg__{n}", {k: ksels[(n, k)] for k in recordings()}, {k: n for k in recordings()})
    for v in ("tp", "snap"):
        mem = [n for n in cfgs if cfgs[n][0] == v]
        sel, cv = loso_shared({n: scores[n] for n in mem}, mem)
        ins = min(mem, key=lambda n: np.mean(list(scores[n].values())))
        name = f"moss-reseg__loso-{v}"
        write(name, {f"{s}_{d}": ksels[(sel[s], f"{s}_{d}")] for s in SESSIONS for d in DEVICES},
              {f"{s}_{d}": sel[s] for s in SESSIONS for d in DEVICES})
        nspl = sum(len(ksels[(sel[s], f"{s}_{d}")]) for s in SESSIONS for d in DEVICES)
        acc = [char_accuracy(f"{s}_{d}", ksels[(sel[s], f"{s}_{d}")]) for s in SESSIONS for d in DEVICES]
        per = {f"{s}_{d}": 100 * scores[sel[s]][f"{s}_{d}"] for s in SESSIONS for d in DEVICES}
        worst = max(per[k] - 100 * base_sc[k] for k in per)
        loso_rows.append({"family": v, "n_configs": len(mem), "base_D1": 100 * np.mean([base_sc[f"{s}_D1"] for s in SESSIONS]),
                          "base_R1": 100 * np.mean([base_sc[f"{s}_R1"] for s in SESSIONS]),
                          "insample_best": ins, "IS_D1": 100 * np.mean([scores[ins][f"{s}_D1"] for s in SESSIONS]),
                          "IS_R1": 100 * np.mean([scores[ins][f"{s}_R1"] for s in SESSIONS]),
                          "LOSO_D1": 100 * cv["D1"], "LOSO_R1": 100 * cv["R1"], "LOSO_worst_rec_delta": worst,
                          "LOSO_splits": nspl,
                          "LOSO_moved_ORACLE_acc_new_%": 100 * sum(a[1] for a in acc) / max(1, sum(a[0] for a in acc)),
                          "LOSO_moved_ORACLE_acc_old_%": 100 * sum(a[2] for a in acc) / max(1, sum(a[0] for a in acc)),
                          "selected": "; ".join(f"{s}:{sel[s]}" for s in SESSIONS),
                          "pass_rule": bool(cv["D1"] * 100 <= 32.44 + 1e-9 and cv["R1"] * 100 <= 32.33 + 1e-9 and worst <= 0.3)})
        for s in SESSIONS:
            sel_rows.append({"family": v, "heldout": s, "selected": sel[s],
                             "cpCER_D1": 100 * scores[sel[s]][f"{s}_D1"], "cpCER_R1": 100 * scores[sel[s]][f"{s}_R1"]})
    grows = []
    for n in cfgs:
        r = {"config": n}
        for k in recordings():
            r[k] = 100 * scores[n][k]
            r[f"splits_{k}"] = len(ksels[(n, k)])
        r["D1_mean"] = np.mean([r[f"{s}_D1"] for s in SESSIONS])
        r["R1_mean"] = np.mean([r[f"{s}_R1"] for s in SESSIONS])
        r["splits"] = sum(len(ksels[(n, k)]) for k in recordings())
        acc = [char_accuracy(k, ksels[(n, k)]) for k in recordings()]
        r["moved_ORACLE_acc_new_%"] = 100 * sum(a[1] for a in acc) / max(1, sum(a[0] for a in acc))
        r["moved_ORACLE_acc_old_%"] = 100 * sum(a[2] for a in acc) / max(1, sum(a[0] for a in acc))
        grows.append(r)
    gdf, ldf = pd.DataFrame(grows), pd.DataFrame(loso_rows)
    gdf.to_csv(OUT / "grid.csv", index=False)
    ldf.to_csv(OUT / "loso_cv.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "loso_selection.csv", index=False)
    full = P.score_systems([BASE] + written + json.loads((OUT / "ceiling_meta.json").read_text())["written"])
    full.to_csv(OUT / "full_scores.csv", index=False)
    write_json(OUT / "run_meta.json", {"cpu_s": round(time.time() - t0, 1), "written": written})
    return gdf, ldf, full


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    import pandas as pd
    pd.set_option("display.width", 250)
    if cmd == "ceiling":
        df, sdf, kdf, ia = ceiling()
        print(df.round(2).to_string())
        print(sdf.round(2).T.to_string())
        print(ia.abs_err.describe())
    elif cmd == "run":
        g, l, f = run()
        print(g.round(2).to_string())
        print(l.round(2).T.to_string())
    else:
        raise SystemExit(__doc__)
