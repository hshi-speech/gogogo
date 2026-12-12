"""MOSS-family fusion over cached MOSS decoding variants (CPU only, main .venv).

    .venv/bin/python -m mtasr.ensemble.moss_family [--jobs 12]

Inputs: hyps/moss__* (written by mtasr.e2e.moss_transcribe). One recording (session x device) at a
time; D1 and R1 are never mixed. The fusion / selection code below never reads the reference;
only the scoring step (score_* functions, mtasr.ensemble.score_systems) does, and every quantity
derived from the reference is labelled ORACLE or used solely for leave-one-session-out (LOSO)
parameter selection (chosen on two sessions, applied to the held-out one).

Systems written:
- moss__mbr            : per recording, the pool hypothesis with minimum summed reference-free
                         distance to the other pool members (distance = speaker-permutation-aware
                         cpCER-style edit distance, symmetric normalisation, see cp_errors()).
- moss__rover_uniform  : char ROVER, anchor = moss__greedy_conf (weight 1.5), voters = the other
                         pool members (weight 1), speakers aligned with fusion.speaker_alignment.
- moss__rover_conf     : char ROVER with confidence-weighted votes; mode (per-segment or per-char
                         confidence) and anchor weight chosen by LOSO -> composed CV output.
- moss__confgate       : anchor segment text replaced only when its confidence < threshold AND >= 2
                         voters agree with each other (char similarity > 0.8); threshold by LOSO.
Output text of ROVER / confgate segments is normalised characters (as in fusion.RoverChar).
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..textnorm import normalize, tokenize
from .common import char_similarity, md_table, write_json
from .fusion import _Index, align_all, check_single_track
from .schema import Hyp, HYPS_ROOT, RESULTS_ROOT, DEVICES, SESSIONS, read_jsonl, write_jsonl

OUT = RESULTS_ROOT / "phase2" / "moss_decoding"
ANCHOR = "moss__greedy_conf"
BASELINE = "moss_transcribe_diarize"
SAMPLES = [f"moss__sampleT0.7_s{i}" for i in range(5)]
BEAMS = ["moss__beam4", "moss__beam2"]
POOL_CANDIDATES = [ANCHOR] + SAMPLES + BEAMS + ["moss__chunk600"]
EXTRA_VARIANTS = ["moss__chunk300", "moss__sampleT1.0_s0"]
RECS = [f"{s}_{d}" for s in SESSIONS for d in DEVICES]


def available(systems):
    return [s for s in systems if all((HYPS_ROOT / s / f"{r}.jsonl").exists() for r in RECS)]


@functools.lru_cache(maxsize=None)
def load(system, rec):
    return tuple(read_jsonl(HYPS_ROOT / system / f"{rec}.jsonl"))


# ======================================================= reference-free distance
def _spk_strings(hyps):
    d = defaultdict(list)
    for h in sorted(hyps, key=lambda h: h.start):
        d[h.speaker].append(normalize(h.text or ""))
    return {k: "".join(v) for k, v in d.items()}


def cp_errors(a_hyps, b_hyps):
    """cpCER-style error count between two hypotheses (a as pseudo-reference): Hungarian assignment
    of speakers on per-speaker character Levenshtein distances with 'unassigned' options (same
    cost construction as fusion.cpcer_hungarian; the optimum = S+I+D). Returns (errors, n_a, n_b)."""
    from rapidfuzz.distance import Levenshtein
    from scipy.optimize import linear_sum_assignment
    A, B = _spk_strings(a_hyps), _spk_strings(b_hyps)
    ak, bk = sorted(A), sorted(B)
    na, nb = len(ak), len(bk)
    big = na + nb
    C = np.zeros((big, big))
    for i in range(na):
        for j in range(nb):
            C[i, j] = Levenshtein.distance(A[ak[i]], B[bk[j]])
        C[i, nb:] = len(A[ak[i]])
    for j in range(nb):
        C[na:, j] = len(B[bk[j]])
    r, c = linear_sum_assignment(C)
    return float(C[r, c].sum()), sum(len(v) for v in A.values()), sum(len(v) for v in B.values())


def sym_dist(a, b):
    e, na, nb = cp_errors(a, b)
    return e / max(1.0, (na + nb) / 2)


def _pd_task(args):
    rec, s1, s2 = args
    return rec, s1, s2, sym_dist(load(s1, rec), load(s2, rec))


def pairwise(systems, jobs):
    tasks = [(r, a, b) for r in RECS for a, b in itertools.combinations(systems, 2)]
    D = {r: {s: {s: 0.0} for s in systems} for r in RECS}
    with ProcessPoolExecutor(jobs) as ex:
        for r, a, b, d in ex.map(_pd_task, tasks):
            D[r][a][b] = D[r][b][a] = d
    return D


def mbr_select(D, pool):
    out = {}
    for r in RECS:
        sc = {s: sum(D[r][s][t] for t in pool if t != s) for s in pool}
        best = min(pool, key=lambda s: (sc[s], s != ANCHOR))
        out[r] = (best, sc)
    return out


# ======================================================= confidence helpers
def norm_char_conf(h: Hyp):
    """[(normalised char, conf)] for a segment; per-char conf from provenance['char_conf'] when it
    aligns with the raw text, else the segment confidence (or 1.0) for every char."""
    toks = tokenize(h.text or "")
    cc = (h.provenance or {}).get("char_conf")
    raw = h.text or ""
    seg = h.confidence if h.confidence is not None else 1.0
    if cc and len(cc) == len(raw):
        out = []
        for ch, c in zip(raw, cc):
            for n in normalize(ch):
                out.append((n, c))
        if [x for x, _ in out] == toks:
            return out
    return [(t, seg) for t in toks]


def _spread(h: Hyp):
    cc = norm_char_conf(h)
    n = len(cc)
    return [(h.start + (i + 0.5) * (h.end - h.start) / n, c, w) for i, (c, w) in enumerate(cc)]


def _candidates(seg, idx, min_cover=0.5):
    """{voter: (chars, char_weights, seg_weight, segs)} of aligned same-speaker voter chars inside
    the anchor segment span (voter segments must cover >= min_cover of the span)."""
    from .common import intersect_len, union
    out = {}
    a, b = seg.start, seg.end
    if b <= a:
        return out
    for s, ix in idx.items():
        segs = ix.query(seg.speaker, a, b)
        if not segs:
            continue
        cover = intersect_len(union([(h.start, h.end) for h in segs]), [[a, b]]) / (b - a)
        if cover < min_cover:
            continue
        sp = [x for h in segs for x in _spread(h) if a <= x[0] <= b]
        confs = [h.confidence for h in segs if h.confidence is not None]
        out[s] = ([c for _, c, _ in sp], [w for _, _, w in sp],
                  float(np.mean(confs)) if confs else 1.0, segs)
    return out


def _out(h, system, text, **prov):
    return Hyp(h.session, h.device, h.speaker, h.start, h.end, text, h.confidence, system,
               {"fuser": system, "anchor_text": h.text, **prov})


# ======================================================= fusers
def rover(hbs, anchor, system, anchor_weight=1.5, mode="uniform", min_cover=0.5):
    """Char ROVER on the anchor backbone (Levenshtein star alignment as fusion.RoverChar).
    mode: uniform | seg (vote = segment confidence) | char (vote = per-char confidence; deletion /
    empty-gap votes use the voter's segment confidence)."""
    from rapidfuzz.distance import Levenshtein
    check_single_track(hbs)
    aligned, _, _ = align_all(hbs, anchor)
    idx = {s: _Index(v) for s, v in aligned.items()}
    out, n_changed = [], 0
    for h in hbs[anchor]:
        cands = _candidates(h, idx, min_cover)
        ac = norm_char_conf(h)
        base = [c for c, _ in ac]
        if not cands or not base and not any(c[0] for c in cands.values()):
            out.append(_out(h, system, "".join(base), n_voters=1))
            continue
        aseg = h.confidence if h.confidence is not None else 1.0
        slots = [defaultdict(float) for _ in base]
        gaps = [defaultdict(float) for _ in range(len(base) + 1)]
        for i, (c, w) in enumerate(ac):
            slots[i][c] += anchor_weight * ({"uniform": 1.0, "seg": aseg, "char": w}[mode])
        for g in gaps:
            g[""] += anchor_weight * (1.0 if mode == "uniform" else aseg)
        for s, (chars, cw, sw, _) in cands.items():
            vw = 1.0 if mode == "uniform" else sw
            fill = [None] * len(base)
            fillw = [vw] * len(base)
            ins = [""] * (len(base) + 1)
            insw = [[] for _ in range(len(base) + 1)]
            for op in Levenshtein.opcodes(base, chars):
                if op.tag in ("equal", "replace"):
                    for k in range(op.src_end - op.src_start):
                        fill[op.src_start + k] = chars[op.dest_start + k]
                        if mode == "char":
                            fillw[op.src_start + k] = cw[op.dest_start + k]
                elif op.tag == "delete":
                    for k in range(op.src_start, op.src_end):
                        fill[k] = ""
                elif op.tag == "insert":
                    ins[op.src_start] += "".join(chars[op.dest_start:op.dest_end])
                    insw[op.src_start] += cw[op.dest_start:op.dest_end]
            for i, f in enumerate(fill):
                slots[i][f if f is not None else ""] += fillw[i]
            for i, x in enumerate(ins):
                w = vw if (mode != "char" or not x) else float(np.mean(insw[i]))
                gaps[i][x] += w

        def vote(t, av):
            best = max(t.values())
            win = [k for k, v in t.items() if abs(v - best) < 1e-12]
            return av if av in win else sorted(win)[0]
        res = []
        for i in range(len(base) + 1):
            res.append(vote(gaps[i], ""))
            if i < len(base):
                res.append(vote(slots[i], base[i]))
        text = "".join(res)
        n_changed += text != "".join(base)
        out.append(_out(h, system, text, n_voters=1 + len(cands), anchor_weight=anchor_weight, mode=mode))
    return out, {"n_changed": n_changed}


def confgate(hbs, anchor, system, threshold=0.8, sim=0.8, min_cover=0.5):
    """Replace an anchor segment's text only if its confidence < threshold and >= 2 voters agree
    with each other (char similarity > sim); the replacement is the voter text with the most
    agreeing voters (ties: higher voter segment confidence)."""
    check_single_track(hbs)
    aligned, _, _ = align_all(hbs, anchor)
    idx = {s: _Index(v) for s, v in aligned.items()}
    out, n_changed = [], 0
    for h in hbs[anchor]:
        base = tokenize(h.text or "")
        c = h.confidence
        if c is None or c >= threshold:
            out.append(_out(h, system, "".join(base), gated=False))
            continue
        cands = _candidates(h, idx, min_cover)
        names = sorted(cands)
        best, best_key = None, None
        for v in names:
            agree = [u for u in names if u != v and char_similarity(cands[v][0], cands[u][0]) > sim]
            if not agree:
                continue
            key = (len(agree), cands[v][2])
            if best_key is None or key > best_key:
                best, best_key = v, key
        if best is None:
            out.append(_out(h, system, "".join(base), gated=True, replaced=False))
            continue
        text = "".join(cands[best][0])
        n_changed += text != "".join(base)
        out.append(_out(h, system, text, gated=True, replaced=True, source=best,
                        n_agree=best_key[0] + 1))
    return out, {"n_changed": n_changed}


# ======================================================= scoring (reads the reference)
def score_cp(rec, segs):
    """cpCER of a segment list vs the reference (dev analysis / LOSO selection only)."""
    from .fusion import score_segments
    return score_segments(rec, segs)["cpCER"]


def _fuse_task(args):
    kind, params, rec, pool = args
    hbs = {s: list(load(s, rec)) for s in pool}
    fn = rover if kind == "rover" else confgate
    segs, info = fn(hbs, ANCHOR, "tmp", **params)
    return kind, json.dumps(params, sort_keys=True), rec, score_cp(rec, segs), info["n_changed"]


def loso(grid_scores, configs):
    """grid_scores {cfg: {rec: cpCER}} -> per held-out session: chosen cfg (min mean cpCER over the
    4 recordings of the other two sessions) and its held-out recordings' cpCER."""
    res = {}
    for held in SESSIONS:
        train = [r for r in RECS if not r.startswith(held + "_")]
        best = min(configs, key=lambda c: np.mean([grid_scores[c][r] for r in train]))
        res[held] = {"chosen": best, "train_mean": float(np.mean([grid_scores[best][r] for r in train])),
                     "held_out": {r: grid_scores[best][r] for r in RECS if r.startswith(held + "_")}}
    return res


def write_system(system, segs_by_rec):
    d = HYPS_ROOT / system
    for rec, segs in segs_by_rec.items():
        write_jsonl([s.replace(system=system) for s in sorted(segs, key=lambda s: (s.start, s.end, s.speaker))],
                    d / f"{rec}.jsonl")


def produce(kind, params_by_session, system, pool, selection):
    out = {}
    for rec in RECS:
        sess = rec.rsplit("_", 1)[0]
        hbs = {s: list(load(s, rec)) for s in pool}
        p = params_by_session[sess]
        fn = rover if kind == "rover" else confgate
        segs, _ = fn(hbs, ANCHOR, system, **p)
        for x in segs:
            x.provenance["params"] = p
            x.provenance["param_selection"] = selection
        out[rec] = segs
    write_system(system, out)


def determinism_check():
    rows = []
    for r in RECS:
        if not (HYPS_ROOT / ANCHOR / f"{r}.jsonl").exists():
            continue
        a, b = load(ANCHOR, r), load(BASELINE, r)
        same_text = [x.text for x in a] == [x.text for x in b]
        same_all = [(x.speaker, x.start, x.end, x.text) for x in a] == [(x.speaker, x.start, x.end, x.text) for x in b]
        raw_a = RESULTS_ROOT / ANCHOR / r / "raw_output.json"
        raw_b = RESULTS_ROOT / "moss_transcribe_diarize__e2e" / r / "raw_output.json"
        same_raw = None
        if raw_a.exists() and raw_b.exists():
            same_raw = json.loads(raw_a.read_text("utf-8"))["raw_text"] == json.loads(raw_b.read_text("utf-8"))["raw_text"]
        rows.append({"recording": r, "n_seg_greedy_conf": len(a), "n_seg_baseline": len(b),
                     "raw_text_identical": same_raw, "segment_texts_identical": same_text,
                     "segments_identical(spk,start,end,text)": same_all,
                     "cp_dist_%": round(100 * sym_dist(a, b), 3)})
    return rows


def main(argv=None):
    import pandas as pd
    from . import score_systems as SS
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    pool = available(POOL_CANDIDATES)
    beams = [b for b in BEAMS if b in pool]
    if len(beams) > 1:
        pool.remove(beams[1])
    extras = available(EXTRA_VARIANTS)
    assert ANCHOR in pool, "anchor missing"
    print("[moss_family] pool:", pool, "extras:", extras)
    md = []
    # ---- determinism
    det = determinism_check()
    md += ["## A1 determinism check: moss__greedy_conf vs Phase-1 baseline (moss_transcribe_diarize)", "",
           md_table(pd.DataFrame(det)), ""]
    # ---- pairwise distances + MBR
    allv = [BASELINE] + pool + extras
    D = pairwise(allv, a.jobs)
    write_json(OUT / "pairwise_dist.json", D)
    md += ["## Diversity: pairwise reference-free cp distance between MOSS variants (%)", "",
           "d(a,b) = optimal speaker-permutation cpCER-style edit count / mean char count of a and b "
           "(symmetric). Reference-free.", ""]
    short = lambda s: s.replace("moss__", "").replace("moss_transcribe_diarize", "baseline")
    for r in RECS:
        m = pd.DataFrame([[100 * D[r][x][y] for y in allv] for x in allv],
                         columns=[short(y) for y in allv])
        m.insert(0, r, [short(x) for x in allv])
        md += [f"### {r}", "", md_table(m, 1), ""]
    mb = mbr_select(D, pool)
    write_system("moss__mbr", {r: [h.replace(provenance={"fuser": "mbr", "selected_from": mb[r][0],
                                                          "mbr_sum_dist": {k: round(v, 5) for k, v in mb[r][1].items()},
                                                          "pool": pool, "source_provenance": h.provenance})
                                   for h in load(mb[r][0], r)] for r in RECS})
    # ---- grids
    rover_cfgs = [{"anchor_weight": w, "mode": m} for m in ("uniform", "seg", "char")
                  for w in (1.0, 1.5, 2.0, 3.0, 5.0)]
    gate_cfgs = [{"threshold": t} for t in (0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01)]
    tasks = [("rover", c, r, tuple(pool)) for c in rover_cfgs for r in RECS] + \
            [("confgate", c, r, tuple(pool)) for c in gate_cfgs for r in RECS]
    grid = {"rover": defaultdict(dict), "confgate": defaultdict(dict)}
    changed = {"rover": defaultdict(dict), "confgate": defaultdict(dict)}
    with ProcessPoolExecutor(a.jobs) as ex:
        for kind, key, rec, cp, nch in ex.map(_fuse_task, tasks):
            grid[kind][key][rec] = cp
            changed[kind][key][rec] = nch
    anchor_cp = {r: score_cp(r, list(load(ANCHOR, r))) for r in RECS}
    # LOSO
    conf_keys = [json.dumps(c, sort_keys=True) for c in rover_cfgs if c["mode"] != "uniform"]
    uni_keys = [json.dumps(c, sort_keys=True) for c in rover_cfgs if c["mode"] == "uniform"]
    gate_keys = [json.dumps(c, sort_keys=True) for c in gate_cfgs]
    L_conf = loso(grid["rover"], conf_keys)
    L_uni = loso(grid["rover"], uni_keys)
    L_gate = loso(grid["confgate"], gate_keys)
    write_json(OUT / "fusion_grid.json", {"grid": {k: dict(v) for k, v in grid.items()},
                                          "n_changed": {k: dict(v) for k, v in changed.items()},
                                          "anchor_cpCER": anchor_cp, "loso_rover_conf": L_conf,
                                          "loso_rover_uniform_aw": L_uni, "loso_confgate": L_gate, "pool": pool})
    fixed_uni = {"anchor_weight": 1.5, "mode": "uniform"}
    produce("rover", {s: fixed_uni for s in SESSIONS}, "moss__rover_uniform", pool, "fixed (anchor weight 1.5)")
    produce("rover", {s: json.loads(L_conf[s]["chosen"]) for s in SESSIONS}, "moss__rover_conf", pool, "LOSO (chosen on the other two sessions)")
    produce("confgate", {s: json.loads(L_gate[s]["chosen"]) for s in SESSIONS}, "moss__confgate", pool, "LOSO (chosen on the other two sessions)")

    def grid_table(kind, keys):
        rows = []
        for k in keys:
            row = {"config": k.replace('"', "")}
            for r in RECS:
                row[r] = 100 * grid[kind][k][r]
            for d in DEVICES:
                row[f"mean_{d}"] = np.mean([row[r] for r in RECS if r.endswith(d)])
            row["n_seg_changed"] = sum(changed[kind][k].values())
            rows.append(row)
        row = {"config": "anchor (greedy_conf)"}
        for r in RECS:
            row[r] = 100 * anchor_cp[r]
        for d in DEVICES:
            row[f"mean_{d}"] = np.mean([row[r] for r in RECS if r.endswith(d)])
        row["n_seg_changed"] = 0
        rows.append(row)
        return md_table(pd.DataFrame(rows))

    def loso_table(L):
        rows = []
        for s in SESSIONS:
            for r, v in L[s]["held_out"].items():
                rows.append({"held_out_recording": r, "chosen_on_other_2_sessions": L[s]["chosen"].replace('"', ""),
                             "train_mean_cpCER": 100 * L[s]["train_mean"], "held_out_cpCER (CV)": 100 * v,
                             "anchor_cpCER": 100 * anchor_cp[r]})
        t = pd.DataFrame(rows)
        means = []
        for d in DEVICES:
            g = t[t.held_out_recording.str.endswith(d)]
            means.append({"held_out_recording": f"MEAN {d}", "chosen_on_other_2_sessions": "",
                          "train_mean_cpCER": math.nan, "held_out_cpCER (CV)": g["held_out_cpCER (CV)"].mean(),
                          "anchor_cpCER": g["anchor_cpCER"].mean()})
        return md_table(pd.concat([t, pd.DataFrame(means)], ignore_index=True))

    md += ["## MBR selection (reference-free) and ORACLE best-of-N", ""]
    systems_scored = [BASELINE] + pool + extras + ["moss__mbr", "moss__rover_uniform", "moss__rover_conf", "moss__confgate"]
    df = SS.score_systems(systems_scored, OUT, a.jobs)
    cp = {(r.system, r.recording): r.cpCER for r in df.itertuples()}
    rows = []
    for r in RECS:
        orc = min(pool, key=lambda s: cp[(s, r)])
        rows.append({"recording": r, "anchor_cpCER": 100 * cp[(ANCHOR, r)],
                     "MBR_pick": short(mb[r][0]), "MBR_cpCER": 100 * cp[(mb[r][0], r)],
                     "ORACLE_best_of_N": short(orc), "ORACLE_cpCER": 100 * cp[(orc, r)],
                     "ORACLE_worst_cpCER": 100 * max(cp[(s, r)] for s in pool),
                     "pool_mean_cpCER": 100 * np.mean([cp[(s, r)] for s in pool])})
    t = pd.DataFrame(rows)
    for d in DEVICES:
        g = t[t.recording.str.endswith(d)]
        rows.append({"recording": f"MEAN {d}", **{c: g[c].mean() for c in t.columns if c not in ("recording", "MBR_pick", "ORACLE_best_of_N")},
                     "MBR_pick": "", "ORACLE_best_of_N": ""})
    md += [f"Pool (N={len(pool)}): " + ", ".join(f"`{p}`" for p in pool) + ". ORACLE = picks the "
           "best pool member per recording using the reference (headroom only, not a system).", "",
           md_table(pd.DataFrame(rows)), ""]
    md += ["## Char-ROVER grid (anchor = greedy_conf; cpCER %, per recording; dev analysis)", "",
           grid_table("rover", uni_keys + conf_keys), "",
           "### LOSO for confidence-weighted ROVER (mode in {seg, char} x anchor weight) -> moss__rover_conf", "",
           loso_table(L_conf), "",
           "### LOSO over the anchor weight for uniform ROVER (info; moss__rover_uniform uses the fixed weight 1.5)", "",
           loso_table(L_uni), "",
           "## Confidence-gated replacement grid (sim > 0.8, >= 2 agreeing voters; cpCER %)", "",
           grid_table("confgate", gate_keys), "",
           "### LOSO over the threshold -> moss__confgate", "", loso_table(L_gate), ""]
    t, c = SS.write(df, systems_scored, OUT, extra_md="\n".join(md))
    print(f"[moss_family] wrote {OUT}/results.md")


if __name__ == "__main__":
    main()
