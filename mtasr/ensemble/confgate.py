"""Phase 2 round 1b T3: confidence-gated deletion / replacement on MOSS segments.

Inputs: hyps/moss__greedy_conf (MOSS greedy, text identical to hyps/moss_transcribe_diarize, with
segment confidence = exp(mean token log-prob)), cascade ASR on the MOSS segments (hyps/moss-seg__*),
the current best re-attribution output (same segments, relabelled speakers).
Decision rules never read references; the `oracle_` calibration analysis is reference-aware (ORACLE).

    .venv/bin/python -m mtasr.ensemble.confgate
"""
from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..textnorm import tokenize
from .common import char_similarity, md_table, spread_chars, write_json
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, write_jsonl
from . import p2score as P
from .reattr_sens import loso_shared, loso_perdev, grid_table

ANCHOR = "moss_transcribe_diarize"
CONF = "moss__greedy_conf"
REATTR = "moss-reattr__split+centroid-m0.05-nonovlonly"
ASRS = ["paraformer", "sensevoice", "whisper_large_v3"]
OUT = P.P2 / "confgate"
C_GRID = [0.5, 0.6, 0.7]
A_GRID = [0.2, 0.3, 0.4]


def load(key):
    anc = read_jsonl(HYPS_ROOT / ANCHOR / f"{key}.jsonl")
    conf = read_jsonl(HYPS_ROOT / CONF / f"{key}.jsonl")
    rea = read_jsonl(HYPS_ROOT / REATTR / f"{key}.jsonl")
    cas = {a: read_jsonl(HYPS_ROOT / f"moss-seg__{a}" / f"{key}.jsonl") for a in ASRS}
    for name, hs in [("conf", conf), ("reattr", rea)] + list(cas.items()):
        assert len(hs) == len(anc), (name, key)
        for x, y in zip(hs, anc):
            assert abs(x.start - y.start) < 1e-6 and abs(x.end - y.end) < 1e-6, (name, key)
            if name != "reattr":
                assert x.speaker == y.speaker, (name, key)
    n_text_mismatch = sum((x.text or "") != (y.text or "") for x, y in zip(conf, anc))
    feats = []
    for i, h in enumerate(anc):
        m = tokenize(h.text)
        t = {a: tokenize(cas[a][i].text) for a in ASRS}
        feats.append({"conf": float(conf[i].confidence) if conf[i].confidence is not None else 1.0,
                      "whisper_empty": len(t["whisper_large_v3"]) == 0,
                      "max_sim": max(char_similarity(m, t[a]) for a in ASRS),
                      "m": m, "t": t, "dur": h.end - h.start})
    return anc, rea, feats, n_text_mismatch


def rule_delete(base, feats, c, a):
    keep, nd = [], 0
    for h, f in zip(base, feats):
        if f["conf"] < c and (f["whisper_empty"] or f["max_sim"] < a):
            nd += 1
            continue
        keep.append(h)
    return keep, nd


def rule_replace(base, feats, c, agree=0.8, disagree=0.6):
    out, nr = [], 0
    for h, f in zip(base, feats):
        if f["conf"] < c:
            m, t = f["m"], f["t"]
            best = None
            for k, x in enumerate(ASRS):
                for y in ASRS[k + 1:]:
                    if not t[x] or not t[y]:
                        continue
                    if (char_similarity(t[x], t[y]) > agree and char_similarity(t[x], m) < disagree
                            and char_similarity(t[y], m) < disagree):
                        cand = max((x, y), key=lambda z: (sum(char_similarity(t[z], t[w]) for w in ASRS), -ASRS.index(z)))
                        sc = char_similarity(t[x], t[y])
                        if best is None or sc > best[0]:
                            best = (sc, cand)
            if best is not None:
                nr += 1
                out.append(h.replace(text="".join(t[best[1]])))
                continue
        out.append(h)
    return out, nr


# ---------------------------------------------------------------- ORACLE calibration ----
def oracle_calibration(key, anc, feats):
    """ORACLE: per anchor segment, the reference chars of the cp-mapped reference speaker inside the
    segment span (chars spread uniformly over their utterance, as in seg_fusion.oracle_best_of);
    seg error = Levenshtein(MOSS chars, target) / max(len(target), 1)."""
    from .schema import load_reference
    ref = load_reference(key)
    m = P.score(ANCHOR, key, anc, fast=True)["speaker_assignment"]
    hyp2ref = {h: r for r, h in m.items() if h is not None}
    ref_chars = defaultdict(list)
    for u in ref:
        ref_chars[u.speaker] += spread_chars(u.start, u.end, u.text)
    allc = [c for v in ref_chars.values() for c in v]
    rows = []
    for i, h in enumerate(anc):
        r = hyp2ref.get(h.speaker)
        pool = ref_chars[r] if r else []
        target = [c for t, c in pool if h.start <= t < h.end]
        any_t = [c for t, c in allc if h.start <= t < h.end]
        hyp = feats[i]["m"]
        e = Levenshtein.distance(hyp, target)
        rows.append({"recording": key, "idx": i, "speaker": h.speaker, "mapped_ref": r, "dur": h.end - h.start,
                     "n_hyp": len(hyp), "n_target": len(target), "edits": e, "seg_err": e / max(len(target), 1),
                     "pure_ins": len(target) == 0 and len(hyp) > 0, "pure_ins_anyspk": len(any_t) == 0 and len(hyp) > 0,
                     "conf": feats[i]["conf"], "max_sim": feats[i]["max_sim"], "whisper_empty": feats[i]["whisper_empty"]})
    return rows


def calib_summary(df):
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr, pearsonr
    out = []
    groups = [("ALL", df)] + [(k, g) for k, g in df.groupby("recording")]
    for name, g in groups:
        r = {"recording": name, "n_seg": len(g), "mean_conf": g.conf.mean()}
        for lab, col in (("CER>0.5", g.seg_err > 0.5), ("pure_ins(mapped spk)", g.pure_ins), ("pure_ins(any spk)", g.pure_ins_anyspk)):
            r[f"rate {lab}"] = float(col.mean())
            r[f"AUC(-conf) {lab}"] = float(roc_auc_score(col, -g.conf)) if 0 < col.sum() < len(col) else np.nan
            r[f"AUC(-max_sim) {lab}"] = float(roc_auc_score(col, -g.max_sim)) if 0 < col.sum() < len(col) else np.nan
        r["spearman(conf,dur)"] = float(spearmanr(g.conf, g.dur).correlation)
        r["pearson(conf,dur)"] = float(pearsonr(g.conf, g.dur)[0])
        r["spearman(conf,seg_err)"] = float(spearmanr(g.conf, g.seg_err).correlation)
        out.append(r)
    return out


def main():
    import pandas as pd
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    keys = recordings()
    data = {k: load(k) for k in keys}
    meta = {"text_mismatch_conf_vs_anchor": {k: v[3] for k, v in data.items()}}
    # ORACLE calibration
    cal = pd.DataFrame([r for k in keys for r in oracle_calibration(k, data[k][0], data[k][2])])
    cal.to_csv(OUT / "ORACLE_calibration_segments.csv", index=False)
    cs = pd.DataFrame(calib_summary(cal))
    cs.to_csv(OUT / "ORACLE_calibration_summary.csv", index=False)
    # bins of confidence (ORACLE)
    cal["conf_bin"] = pd.cut(cal.conf, [0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001])
    bins = cal.groupby("conf_bin", observed=True).agg(n=("idx", "size"), mean_dur=("dur", "mean"), hyp_chars=("n_hyp", "sum"),
                                                     edits=("edits", "sum"), target_chars=("n_target", "sum"),
                                                     frac_CERgt05=("seg_err", lambda x: (x > 0.5).mean()),
                                                     frac_pure_ins=("pure_ins", "mean")).reset_index()
    bins["conf_bin"] = bins.conf_bin.astype(str)
    bins.to_csv(OUT / "ORACLE_calibration_bins.csv", index=False)

    scores, counts, per = {}, {}, {}
    fam = {}
    for base_name, bidx in (("moss", 0), ("moss-reattr", 1)):
        noop = f"{base_name}__noop"
        scores[noop] = {k: P.score("cg", k, data[k][bidx], fast=True)["cpCER"] for k in keys}
        per[noop] = {k: data[k][bidx] for k in keys}
        fam[noop] = f"{base_name}-ref"
        for c in C_GRID:
            for a in A_GRID:
                n = f"{base_name}-confdel__c{c}-a{a}"
                per[n], counts[n], scores[n] = {}, {}, {}
                for k in keys:
                    hs, nd = rule_delete(data[k][bidx], data[k][2], c, a)
                    per[n][k], counts[n][k] = hs, nd
                    scores[n][k] = P.score("cg", k, hs, fast=True)["cpCER"]
                fam[n] = f"{base_name}-confdel"
        for c in C_GRID + [1.01]:
            n = f"{base_name}-confrep__c{c}" if c <= 1 else f"{base_name}-confrep__ungated"
            per[n], counts[n], scores[n] = {}, {}, {}
            for k in keys:
                hs, nr = rule_replace(data[k][bidx], data[k][2], c)
                per[n][k], counts[n][k] = hs, nr
                scores[n][k] = P.score("cg", k, hs, fast=True)["cpCER"]
            fam[n] = f"{base_name}-confrep"
    grid = pd.DataFrame(grid_table(scores, fam))
    for n in grid.config:
        grid.loc[grid.config == n, "n_changed_total"] = sum(counts.get(n, {}).values()) if n in counts else 0
        for k in keys:
            grid.loc[grid.config == n, f"n_{k}"] = counts.get(n, {}).get(k, 0)
    grid.to_csv(OUT / "grid.csv", index=False)

    fams = {}
    for base_name in ("moss", "moss-reattr"):
        fams[f"{base_name}-confdel (9)"] = [n for n in scores if fam[n] == f"{base_name}-confdel"]
        fams[f"{base_name}-confdel (9) + no-op"] = [f"{base_name}__noop"] + fams[f"{base_name}-confdel (9)"]
        fams[f"{base_name}-confrep (3)"] = [n for n in scores if fam[n] == f"{base_name}-confrep" and "ungated" not in n]
        fams[f"{base_name}-confrep (3) + no-op"] = [f"{base_name}__noop"] + fams[f"{base_name}-confrep (3)"]
    loso_rows, sel_rows, written = [], [], []
    for fk, members in fams.items():
        sub = {n: scores[n] for n in members}
        sel, cv = loso_shared(sub)
        pdv = loso_perdev(sub)
        ins = min(members, key=lambda n: np.mean(list(scores[n].values())))
        loso_rows.append({"family": fk, "n_configs": len(members), "LOSO_D1": cv["D1"] * 100, "LOSO_R1": cv["R1"] * 100,
                          "LOSO_perdev_D1": pdv["D1"][1] * 100, "LOSO_perdev_R1": pdv["R1"][1] * 100,
                          "insample_best": ins,
                          "insample_best_D1": np.mean([scores[ins][f"{s}_D1"] for s in SESSIONS]) * 100,
                          "insample_best_R1": np.mean([scores[ins][f"{s}_R1"] for s in SESSIONS]) * 100,
                          "selected(shared)": "; ".join(f"{s}:{sel[s]}" for s in SESSIONS)})
        for s in SESSIONS:
            sel_rows.append({"family": fk, "heldout": s, "selected": sel[s],
                             "cpCER_D1": scores[sel[s]][f"{s}_D1"] * 100, "cpCER_R1": scores[sel[s]][f"{s}_R1"] * 100})
        tag = fk.replace(" ", "").replace("(9)", "").replace("(3)", "").replace("+no-op", "+noop")
        name = f"{tag.split('-conf')[0]}-conf{tag.split('-conf')[1]}-loso"
        for s in SESSIONS:
            for d in DEVICES:
                k = f"{s}_{d}"
                hs = [h.replace(system=name, confidence=None,
                                provenance={"anchor": ANCHOR, "rule": fk, "selected": sel[s],
                                            "selection": "LOSO, params shared across D1/R1"}) for h in per[sel[s]][k]]
                write_jsonl(hs, HYPS_ROOT / name / f"{k}.jsonl")
        written.append(name)
    ldf = pd.DataFrame(loso_rows)
    ldf.to_csv(OUT / "loso_cv.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "loso_selection.csv", index=False)
    # write all grid systems (fixed params) for traceability
    for n in scores:
        if n.endswith("__noop"):
            continue
        for k in keys:
            hs = [h.replace(system=n, confidence=None, provenance={"anchor": ANCHOR, "rule": n}) for h in per[n][k]]
            write_jsonl(hs, HYPS_ROOT / n / f"{k}.jsonl")
        written.append(n)
    meta.update(cpu_s=round(time.time() - t0, 1), written=written)
    write_json(OUT / "meta.json", meta)
    return dict(cs=cs, bins=bins, grid=grid, ldf=ldf, sel=pd.DataFrame(sel_rows), meta=meta)


if __name__ == "__main__":
    r = main()
    import pandas as pd
    pd.set_option("display.width", 250)
    for k, v in r.items():
        print(f"== {k}")
        print(v.round(3).to_string() if hasattr(v, "to_string") else v)
