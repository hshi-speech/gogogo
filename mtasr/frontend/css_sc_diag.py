"""R11-A dev diagnostics for the NOTSOFAR-1 single-channel CSS streams (data/frontend/css_sc/<rec>/stream{0,1,2}.wav).

    .venv/bin/python -m mtasr.frontend.css_sc_diag            # GPU (ERes2Net-aug), ~1 GB

(a) pass-through: anchor segments >= 1 s where one Nemotron speaker is the only active speaker on >= 90 % of frames:
    per stream energy relative to the input crop, best (max-energy) stream correlation / SI-SDR vs the input,
    leakage energy in the other streams, sum-of-streams SI-SDR.
(b) separation on the R10-A set S (anchor-overlapped, >= 1 s, not dom80; ovl_retx.s_set / other_speaker, same crops
    with 0.3 s context, same enrolments = ovl_tse.enrol_segments): ERes2Net-aug cosine of each non-silent stream crop
    to the own vs the other speaker's enrolment; "one-stream match" = exactly one stream with cos_own - cos_other >= 0.1.
(c) same on the raw crop (+ R10-A's WeSep TSE / MossFormer2 numbers, read-only from results/phase2/ovl_retx/extract).
Stream description: active fractions, speaker -> stream purity and swaps over (a) segments.
All of this is reference-free; it is marked dev because it is a diagnostic, not a system.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd
import soundfile as sf

from ..data import PROJECT_ROOT
from ..ensemble.common import md_table
from ..ensemble import ovl_retx as RX
from ..ensemble import ovl_tse as OT

SR = 16000
CSS = PROJECT_ROOT / "data" / "frontend" / "css_sc"
OUT = PROJECT_ROOT / "results" / "phase2" / "css_sc"
SINGLE = 0.90
SILENT_DB = -20.0        # stream crop energy relative to the input crop below this -> silent
MARGIN = RX.COS_MARGIN   # 0.1


def db(a, b):
    return 10 * np.log10((a + 1e-12) / (b + 1e-12))


def si_sdr(est, ref):
    ref = ref - ref.mean(); est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return db(np.dot(t, t), np.dot(est - t, est - t))


def load_streams(key):
    ss = sorted((CSS / key).glob("stream*.wav"))
    return [sf.read(str(p), dtype="float32")[0] for p in ss]


def pass_set(key):
    """(i, nemo_col) for anchor segments >= 1 s with one Nemotron speaker alone on >= 90 % of the frames."""
    D = OT._dg().diar(OT.NEMO, key)
    hs = RX.load(RX.ANCHOR, key)
    out = []
    for i, h in enumerate(hs):
        if h.dur < 1.0:
            continue
        i0, i1 = D.frames(h.start, h.end)
        if i1 <= i0:
            continue
        a = D.act[i0:i1]
        alone = (a.sum(1) == 1)[:, None] & a
        share = alone.mean(0)
        k = int(np.argmax(share))
        if share[k] >= SINGLE:
            out.append((i, k))
    return out


def diag_a(key, x, st):
    hs = RX.load(RX.ANCHOR, key)
    rows = []
    for i, k in pass_set(key):
        h = hs[i]
        a, b = int(h.start * SR), min(len(x), int(h.end * SR))
        y = x[a:b]
        ey = float(np.dot(y, y))
        es = [float(np.dot(s[a:b], s[a:b])) for s in st]
        j = int(np.argmax(es))
        best = st[j][a:b]
        tot = sum(es)
        rows.append(dict(recording=key, i=i, nemo=k, speaker=h.speaker, start=h.start, dur=h.dur, best=j,
                         best_rel_db=db(es[j], ey), best_share=es[j] / (tot + 1e-12),
                         corr=float(np.corrcoef(best, y)[0, 1]) if np.std(best) > 0 else 0.0,
                         si_sdr_best=si_sdr(best, y), si_sdr_sum=si_sdr(sum(s[a:b] for s in st), y),
                         leak_db=db(tot - es[j], ey),
                         **{f"s{m}_rel_db": db(e, ey) for m, e in enumerate(es)}))
    return rows


def diag_b(key, x, st, EMB):
    hs = RX.load(RX.ANCHOR, key)
    S = RX.s_set(key)
    osp = RX.other_speaker(key)
    enr_segs = OT.enrol_segments(key)
    enr = {s: np.concatenate([x[int(a * SR):int(b * SR)] for a, b in v])[:int(OT.ENR_MAX * SR)]
           for s, v in enr_segs.items()}
    enr = {s: w for s, w in enr.items() if len(w) >= SR}
    spk = sorted(enr)
    enr_E = dict(zip(spk, EMB([enr[s] for s in spk])))
    ids = [i for i in S if hs[i].speaker in enr]
    crops, meta = [], []
    for i in ids:
        a, b = RX._crop_bounds(hs[i], len(x))
        y = x[a:b]
        ey = float(np.dot(y, y))
        crops.append(y); meta.append((i, "raw", 0.0))
        for m, s in enumerate(st):
            c = s[a:b]
            crops.append(c); meta.append((i, f"s{m}", db(float(np.dot(c, c)), ey)))
    E = EMB(crops)
    by = defaultdict(dict)
    for (i, v, rel), e in zip(meta, E):
        o = osp[i]
        by[i][v] = dict(rel_db=rel, cos_own=float(e @ enr_E[hs[i].speaker]),
                        cos_other=float(e @ enr_E[o]) if o in enr_E else None)
    rows = []
    for i in ids:
        h = hs[i]
        r = dict(recording=key, i=i, start=h.start, dur=h.dur, own=h.speaker, other=osp[i],
                 has_other=osp[i] in enr_E)
        for v, d in by[i].items():
            r[f"{v}_rel_db"] = d["rel_db"]; r[f"{v}_cos_own"] = d["cos_own"]; r[f"{v}_cos_other"] = d["cos_other"]
        rows.append(r)
    return rows, {f"{a}|{b}": float(enr_E[a] @ enr_E[b]) for a in spk for b in spk if a < b}


def summarise_b(df, nst):
    """Per-row derived columns: matches, chosen stream, margins."""
    out = df.copy()
    v = out[out.has_other].copy()
    sts = [f"s{m}" for m in range(nst)]
    marg = np.stack([v[f"{s}_cos_own"] - v[f"{s}_cos_other"] for s in sts], 1)
    active = np.stack([v[f"{s}_rel_db"] >= SILENT_DB for s in sts], 1)
    own = np.stack([v[f"{s}_cos_own"] for s in sts], 1)
    oth = np.stack([v[f"{s}_cos_other"] for s in sts], 1)
    m_act = np.where(active, marg, -np.inf)
    v["n_active"] = active.sum(1)
    v["n_match"] = (m_act >= MARGIN).sum(1)
    v["n_match_other"] = (np.where(active, -marg, -np.inf) >= MARGIN).sum(1)
    ch = np.argmax(np.where(active, own, -np.inf), 1)    # reference-free choice: highest cos to own enrolment
    v["chosen"] = ch
    v["css_cos_own"] = own[np.arange(len(v)), ch]
    v["css_cos_other"] = oth[np.arange(len(v)), ch]
    v["css_margin"] = v.css_cos_own - v.css_cos_other
    v["css_best_margin"] = m_act.max(1)
    # separated = own matched by one stream and other matched by a different stream
    sep = []
    for r in range(len(v)):
        js = [j for j in range(nst) if active[r, j] and marg[r, j] >= MARGIN]
        ks = [j for j in range(nst) if active[r, j] and -marg[r, j] >= MARGIN]
        sep.append(bool(js) and bool(ks) and any(a != b for a in js for b in ks))
    v["separated"] = sep
    v["raw_margin"] = v.raw_cos_own - v.raw_cos_other
    v["raw_match"] = v.raw_margin >= MARGIN
    return v


def r10a_versions(key):
    p = RX.OUT / "extract" / f"{key}.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text("utf-8"))
    out = defaultdict(dict)
    for r in d["diag"]:
        if r["cos_other"] is not None:
            out[r["version"]][r["i"]] = r["cos_own"] - r["cos_other"]
    return out


def q(s):
    s = np.asarray(s, float)
    return f"{np.percentile(s, 10):+.3f} / {np.median(s):+.3f} / {np.percentile(s, 90):+.3f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    emb = None

    def EMB(ws):
        nonlocal emb
        if emb is None:
            from ..ensemble.reattr2 import ERes2NetAugEmbedder
            OT._gpu_wait(4.0)
            emb = ERes2NetAugEmbedder(device="cuda", max_batch=8)
        e = np.asarray(emb.embed(list(ws)), dtype=np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)

    A, B, enr_cos, desc = [], [], {}, []
    cache = OUT / "_rows_cache.json"
    C = json.loads(cache.read_text()) if cache.exists() else None
    for key in RX.RECS:
        if C is not None:
            A += [r for r in C["A"] if r["recording"] == key]
            rb = [r for r in C["B"] if r["recording"] == key]; ec = C["enr"][key]
        else:
            x = OT._read16(key)
            st = load_streams(key)
            assert all(len(s) == len(x) for s in st), key
            A += diag_a(key, x, st)
            rb, ec = diag_b(key, x, st, EMB)
        B += rb; enr_cos[key] = ec
        m = json.loads((CSS / key / "meta.json").read_text())
        act = np.load(CSS / key / "activity.npz")["activity"].astype(bool)
        desc.append(dict(recording=key, wall_s=m["wall_s"], peak_gib=m["peak_gpu_alloc_gib"],
                         **{f"s{j}_active": round(float(act[:, j].mean()), 3) for j in range(act.shape[1])},
                         two_active=round(float((act.sum(1) >= 2).mean()), 3),
                         none_active=round(float((act.sum(1) == 0).mean()), 3)))
        print(f"[css_sc_diag] {key}: a={len([r for r in A if r['recording'] == key])} "
              f"b={len(rb)}", flush=True)
    if C is None:
        cache.write_text(json.dumps(dict(A=A, B=B, enr=enr_cos), default=float))
    dA, dB0 = pd.DataFrame(A), pd.DataFrame(B)
    nst = len([c for c in dB0.columns if c.endswith("_cos_own") and c.startswith("s")])
    dB = summarise_b(dB0, nst)
    dA.to_csv(OUT / "dev_passthrough_segments.csv", index=False)
    dB.to_csv(OUT / "dev_overlap_segments.csv", index=False)

    # ---- tables ----
    ta, tb, tsw = [], [], []
    for key, g in dA.groupby("recording", sort=False):
        ta.append(dict(recording=key, n=len(g), best_rel_db_med=round(g.best_rel_db.median(), 2),
                       corr_med=round(g["corr"].median(), 3), corr_ge_0_9=round((g["corr"] >= 0.9).mean(), 3),
                       si_sdr_best_med=round(g.si_sdr_best.median(), 2),
                       si_sdr_sum_med=round(g.si_sdr_sum.median(), 2),
                       leak_db_med=round(g.leak_db.median(), 2),
                       leak_gt_m10db=round((g.leak_db > -10).mean(), 3),
                       best_share_lt_0_8=round((g.best_share < 0.8).mean(), 3)))
        # speaker -> stream purity and swaps (consecutive (a) segments of the same anchor speaker)
        pur, sw, nsw = [], 0, 0
        for s, gs in g.sort_values("start").groupby("speaker"):
            cnt = gs.best.value_counts()
            pur.append((cnt.iloc[0], len(gs)))
            b = gs.best.to_numpy()
            sw += int((b[1:] != b[:-1]).sum()); nsw += max(0, len(b) - 1)
        tsw.append(dict(recording=key, speaker_stream_purity=round(sum(p for p, _ in pur) / sum(n for _, n in pur), 3),
                        swap_rate=round(sw / max(nsw, 1), 3),
                        best_stream_counts=json.dumps({int(k): int(v) for k, v in g.best.value_counts().sort_index().items()})))
    r10 = {k: r10a_versions(k) for k in RX.RECS}
    choice_rows = []
    for key, g in dB.groupby("recording", sort=False):
        row = dict(recording=key, n=len(g), raw_match=round(g.raw_match.mean(), 3),
                   css_one_match=round((g.n_match == 1).mean(), 3), css_any_match=round((g.n_match >= 1).mean(), 3),
                   css_chosen_match=round((g.css_margin >= MARGIN).mean(), 3),
                   css_separated=round(g.separated.mean(), 3),
                   raw_margin_med=round(g.raw_margin.median(), 3), css_chosen_margin_med=round(g.css_margin.median(), 3),
                   css_minus_raw_margin_med=round((g.css_margin - g.raw_margin).median(), 3),
                   n_active_mean=round(g.n_active.mean(), 2))
        for v in ("tse", "sep"):
            mm = [r10[key].get(v, {}).get(i) for i in g.i]
            mm = [m for m in mm if m is not None]
            row[f"r10a_{v}_match"] = round(float(np.mean(np.asarray(mm) >= MARGIN)), 3) if mm else None
        rr = [r10[key].get("raw", {}).get(i) for i in g.i]
        ok = [(a, b) for a, b in zip(rr, g.raw_margin) if a is not None]
        row["raw_cos_agree_r10a"] = round(float(np.max(np.abs(np.subtract(*zip(*ok))))), 4) if ok else None
        tb.append(row)
    for key in RX.RECS:
        pass
    pooled = dict(recording="ALL", n=len(dB), raw_match=round(dB.raw_match.mean(), 3),
                  css_one_match=round((dB.n_match == 1).mean(), 3), css_any_match=round((dB.n_match >= 1).mean(), 3),
                  css_chosen_match=round((dB.css_margin >= MARGIN).mean(), 3),
                  css_separated=round(dB.separated.mean(), 3),
                  raw_margin_med=round(dB.raw_margin.median(), 3), css_chosen_margin_med=round(dB.css_margin.median(), 3),
                  css_minus_raw_margin_med=round((dB.css_margin - dB.raw_margin).median(), 3),
                  n_active_mean=round(dB.n_active.mean(), 2))
    for v in ("tse", "sep"):
        mm = [r10[r.recording].get(v, {}).get(r.i) for r in dB.itertuples()]
        mm = [m for m in mm if m is not None]
        pooled[f"r10a_{v}_match"] = round(float(np.mean(np.asarray(mm) >= MARGIN)), 3) if mm else None
    tb.append(pooled)
    gA = dict(recording="ALL", n=len(dA), best_rel_db_med=round(dA.best_rel_db.median(), 2),
              corr_med=round(dA["corr"].median(), 3), corr_ge_0_9=round((dA["corr"] >= 0.9).mean(), 3),
              si_sdr_best_med=round(dA.si_sdr_best.median(), 2), si_sdr_sum_med=round(dA.si_sdr_sum.median(), 2),
              leak_db_med=round(dA.leak_db.median(), 2), leak_gt_m10db=round((dA.leak_db > -10).mean(), 3),
              best_share_lt_0_8=round((dA.best_share < 0.8).mean(), 3))
    ta.append(gA)
    # transition matrix raw-match vs css-chosen-match
    ct = pd.crosstab(dB.raw_match, dB.css_margin >= MARGIN)
    dist = dict(raw=q(dB.raw_margin), css_chosen=q(dB.css_margin), css_best=q(dB.css_best_margin),
                css_minus_raw=q(dB.css_margin - dB.raw_margin))
    # per-device pooled
    dev_rows = []
    for d in ("D1", "R1"):
        g = dB[dB.recording.str.endswith(d)]
        dev_rows.append(dict(device=d, n=len(g), raw_match=round(g.raw_match.mean(), 3),
                             css_one_match=round((g.n_match == 1).mean(), 3),
                             css_chosen_match=round((g.css_margin >= MARGIN).mean(), 3),
                             css_separated=round(g.separated.mean(), 3)))
    res = dict(desc=desc, a=ta, swaps=tsw, b=tb, b_dev=dev_rows, dist=dist,
               crosstab={f"raw{int(a)}_css{int(b)}": int(ct.loc[a, b]) if a in ct.index and b in ct.columns else 0
                         for a in (False, True) for b in (False, True)},
               n_no_other=int((~dB0.has_other).sum()), n_S_with_enrol=len(dB0), enr_cos=enr_cos,
               chosen_counts={int(k): int(v) for k, v in dB.chosen.value_counts().sort_index().items()})
    (OUT / "diag.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    # results.csv: one row per recording (+ALL) with the headline numbers
    csv = pd.DataFrame(desc).merge(pd.DataFrame(ta), on="recording", how="outer", suffixes=("", "_a")) \
        .merge(pd.DataFrame(tb), on="recording", how="outer", suffixes=("_a", "_b"))
    csv.insert(1, "dev", True)
    csv.to_csv(OUT / "results.csv", index=False)
    print("## streams\n" + md_table(pd.DataFrame(desc)))
    print("## (a)\n" + md_table(pd.DataFrame(ta)))
    print("## swaps\n" + md_table(pd.DataFrame(tsw)))
    print("## (b)/(c)\n" + md_table(pd.DataFrame(tb)))
    print(md_table(pd.DataFrame(dev_rows)))
    print(json.dumps({k: res[k] for k in ("dist", "crosstab", "n_no_other", "n_S_with_enrol", "chosen_counts")}, indent=1, default=float))

    # the per-segment stream choice is written by mtasr.ensemble.ovl_css choice (stream_choice.jsonl)


if __name__ == "__main__":
    main()
