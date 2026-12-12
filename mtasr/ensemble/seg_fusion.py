"""Phase 2 B2: per-segment fusion of the MOSS anchor with segment-level cascade ASR outputs.

All inputs share the anchor's segmentation and speaker labels (hyps/moss-seg__*), so fusion is a
per-segment text decision. Fusion code never reads references; only p2score (scoring, LOSO
selection) and the explicitly labelled ORACLE section do.

    .venv/bin/python -m mtasr.ensemble.seg_fusion
"""
from __future__ import annotations

import json
import time
from collections import defaultdict

from rapidfuzz.distance import Levenshtein

from ..textnorm import tokenize
from .common import char_similarity, md_table, write_json
from .schema import HYPS_ROOT, SESSIONS, DEVICES, Hyp, read_jsonl, recordings, write_jsonl, load_reference
from . import p2score as P

ANCHOR = "moss_transcribe_diarize"
ASRS = ["paraformer", "sensevoice", "whisper_large_v3"]
OUT = P.P2 / "seg_asr"
W_GRID = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]   # task grid {1.5,2,2.5,3} + 1.0/1.25 (rover3 is MOSS-identical for w>=2)
AGREE_GRID = [0.7, 0.8, 0.9]
DISAGREE_GRID = [0.4, 0.5, 0.6]


def load_inputs(key):
    anc = read_jsonl(HYPS_ROOT / ANCHOR / f"{key}.jsonl")
    cas = {a: read_jsonl(HYPS_ROOT / f"moss-seg__{a}" / f"{key}.jsonl") for a in ASRS}
    for a, hs in cas.items():
        assert len(hs) == len(anc) and all(abs(x.start - y.start) < 1e-6 and x.speaker == y.speaker
                                           for x, y in zip(hs, anc)), f"{a} {key} not aligned to anchor"
    return anc, cas


def rover(base, others, w_base, w_others):
    """Character ROVER on the anchor backbone (same scheme as fusion.RoverChar): each other text is
    Levenshtein-aligned to the anchor characters; anchor chars are slots, gaps take insertions;
    weighted vote, ties -> anchor."""
    slots = [defaultdict(float) for _ in base]
    gaps = [defaultdict(float) for _ in range(len(base) + 1)]
    for i, c in enumerate(base):
        slots[i][c] += w_base
    for g in gaps:
        g[""] += w_base
    for chars, w in zip(others, w_others):
        fill = [None] * len(base)
        ins = [""] * (len(base) + 1)
        for op in Levenshtein.opcodes(base, chars):
            if op.tag in ("equal", "replace"):
                for k in range(op.src_end - op.src_start):
                    fill[op.src_start + k] = chars[op.dest_start + k]
            elif op.tag == "delete":
                for k in range(op.src_start, op.src_end):
                    fill[k] = ""
            elif op.tag == "insert":
                ins[op.src_start] += "".join(chars[op.dest_start:op.dest_end])
        for i, f in enumerate(fill):
            slots[i][f if f is not None else ""] += w
        for i, x in enumerate(ins):
            gaps[i][x] += w

    def vote(t, a):
        best = max(t.values())
        win = [k for k, v in t.items() if abs(v - best) < 1e-12]
        return a if a in win else sorted(win)[0]
    res = []
    for i in range(len(base) + 1):
        res.append(vote(gaps[i], ""))
        if i < len(base):
            res.append(vote(slots[i], base[i]))
    return "".join(res)


def fuse_rover(anc, cas, w, asrs):
    out = []
    for i, h in enumerate(anc):
        base = tokenize(h.text)
        others = [tokenize(cas[a][i].text) for a in asrs]
        out.append(h.replace(text=rover(base, others, w, [1.0] * len(others))))
    return out


def fuse_agree(anc, cas, agree=0.8, disagree=0.6, allow_empty=False):
    out, n_rep = [], 0
    for i, h in enumerate(anc):
        m = tokenize(h.text)
        t = {a: tokenize(cas[a][i].text) for a in ASRS}
        best = None
        pairs = [(a, b) for k, a in enumerate(ASRS) for b in ASRS[k + 1:]]
        for a, b in pairs:
            if (char_similarity(t[a], t[b]) > agree and char_similarity(t[a], m) < disagree
                    and char_similarity(t[b], m) < disagree):
                if not allow_empty and (not t[a] or not t[b]):
                    continue
                # consensus: of the pair, the text closest to all three cascade outputs (medoid)
                cand = max((a, b), key=lambda x: (sum(char_similarity(t[x], t[y]) for y in ASRS), -ASRS.index(x)))
                score = char_similarity(t[a], t[b])
                if best is None or score > best[0]:
                    best = (score, cand)
        if best is not None:
            n_rep += 1
            out.append(h.replace(text="".join(t[best[1]])))
        else:
            out.append(h)
    return out, n_rep


def relabel(hyps, system, **prov):
    return [h.replace(system=system, confidence=None,
                      provenance={"anchor": ANCHOR, "fusion": system, **prov}) for h in hyps]


# ---------------------------------------------------------------- ORACLE (reference-aware) ----
def oracle_best_of(key, anc, cas, systems_texts):
    """ORACLE: per segment, choose the candidate text with the fewest edits to the reference chars of
    the reference speaker cp-mapped to the anchor speaker, falling inside the segment span (ref chars
    spread uniformly over their utterance). Reference-aware -- analysis only."""
    from .common import spread_chars
    ref = load_reference(key)
    m = P.score(ANCHOR, key, anc, fast=True)["speaker_assignment"]  # ref -> hyp
    hyp2ref = {h: r for r, h in m.items() if h is not None}
    ref_chars = defaultdict(list)
    for u in ref:
        ref_chars[u.speaker] += spread_chars(u.start, u.end, u.text)
    out, picks = [], defaultdict(int)
    for i, h in enumerate(anc):
        r = hyp2ref.get(h.speaker)
        pool = ref_chars[r] if r else [c for v in ref_chars.values() for c in v]
        target = [c for t, c in pool if h.start <= t < h.end]
        best = min(systems_texts, key=lambda s: (Levenshtein.distance(tokenize(systems_texts[s][i]), target),
                                                 list(systems_texts).index(s)))
        picks[best] += 1
        out.append(h.replace(text=systems_texts[best][i]))
    return out, dict(picks)


def main():
    t0 = time.time()
    keys = recordings()
    inputs = {k: load_inputs(k) for k in keys}
    grid = {}   # variant family -> param -> {key: cpCER}
    written = []

    def emit(system, per_key, **prov):
        for k, hs in per_key.items():
            write_jsonl(relabel(hs, system, **prov), HYPS_ROOT / system / f"{k}.jsonl")
        written.append(system)

    # (a)/(b) ROVER grids
    fused = {}
    for fam, asrs in (("rover4", ASRS), ("rover3", ["paraformer", "sensevoice"])):
        grid[fam] = {}
        for w in W_GRID:
            per = {k: fuse_rover(*inputs[k], w, asrs) for k in keys}
            fused[(fam, w)] = per
            grid[fam][w] = {k: P.score(fam, k, v, fast=True)["cpCER"] for k, v in per.items()}
            name = f"moss-seg__{fam}" if w == 2.0 else f"moss-seg__{fam}-w{w}"
            emit(name, per, members=[ANCHOR] + [f"moss-seg__{a}" for a in asrs], moss_weight=w, other_weight=1.0)
    # (c) agree_replace grid
    grid["agree_replace"] = {}
    nrep = {}
    for ag in AGREE_GRID:
        for dis in DISAGREE_GRID:
            per, nr = {}, 0
            for k in keys:
                per[k], n = fuse_agree(*inputs[k], ag, dis)
                nrep[(ag, dis, k)] = n
            fused[("agree_replace", (ag, dis))] = per
            grid["agree_replace"][(ag, dis)] = {k: P.score("agree", k, v, fast=True)["cpCER"] for k, v in per.items()}
            name = "moss-seg__agree_replace" if (ag, dis) == (0.8, 0.6) else f"moss-seg__agree_replace-a{ag}-d{dis}"
            emit(name, per, agree_thr=ag, disagree_thr=dis, members=[f"moss-seg__{a}" for a in ASRS])

    # LOSO selection per device, per family -> composite CV systems
    cv_rows, cv_md = [], []
    for fam, g in grid.items():
        for dev in DEVICES:
            gs = {p: {s: v[f"{s}_{dev}"] for s in SESSIONS} for p, v in g.items()}
            sel, cv = P.loso_select(gs)
            for s, (p, c) in sel.items():
                cv_rows.append({"family": fam, "device": dev, "heldout": s, "selected": str(p), "cpCER": c * 100})
            cv_md.append({"family": fam, "device": dev, "CV_mean_cpCER": cv * 100,
                          "selected(per heldout)": "; ".join(f"{s}:{p}" for s, (p, _) in sel.items())})
            # write CV composite
            for s, (p, _) in sel.items():
                k = f"{s}_{dev}"
                hs = fused[(fam, p)][k]
                write_jsonl(relabel(hs, f"moss-seg__{fam}-loso", selected_param=str(p),
                                    selection="leave-one-session-out on the other 2 sessions, same device"),
                            HYPS_ROOT / f"moss-seg__{fam}-loso" / f"{k}.jsonl")
        written.append(f"moss-seg__{fam}-loso")

    # (d) ORACLE best-of-4
    oracle_md = []
    for k in keys:
        anc, cas = inputs[k]
        texts = {"moss": [h.text or "" for h in anc], **{a: [h.text or "" for h in cas[a]] for a in ASRS}}
        hs, picks = oracle_best_of(k, anc, cas, texts)
        write_jsonl(relabel(hs, "oracle__moss-seg__bestof4", note="ORACLE: reference-aware per-segment selection"),
                    HYPS_ROOT / "oracle__moss-seg__bestof4" / f"{k}.jsonl")
        oracle_md.append({"recording": k, **{f"picked_{s}": n for s, n in picks.items()}})
    written.append("oracle__moss-seg__bestof4")

    # grid table
    grid_rows = []
    for fam, g in grid.items():
        for p, v in g.items():
            for dev in DEVICES:
                row = {"family": fam, "param": str(p), "device": dev}
                row.update({s: v[f"{s}_{dev}"] * 100 for s in SESSIONS})
                row["mean"] = sum(v[f"{s}_{dev}"] for s in SESSIONS) / 3 * 100
                if fam == "agree_replace":
                    row["n_replaced"] = sum(nrep[(p[0], p[1], f"{s}_{dev}")] for s in SESSIONS)
                grid_rows.append(row)
    import pandas as pd
    gdf = pd.DataFrame(grid_rows)
    gdf.to_csv(OUT / "grid.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(OUT / "loso_selection.csv", index=False)
    write_json(OUT / "fusion_meta.json", {"written": written, "cpu_s": round(time.time() - t0, 1)})
    return written, gdf, pd.DataFrame(cv_md), pd.DataFrame(oracle_md), time.time() - t0


if __name__ == "__main__":
    w, g, cv, o, dt = main()
    print(w); print(cv.to_string()); print(o.to_string()); print(f"{dt:.0f}s")
