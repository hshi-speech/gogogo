"""Speaker-embedding bake-off on oracle (reference) segments.

For every recording and every embedding backend (mtasr.speaker.embedding.EMBEDDERS):
  * clean utterances: dur >= 1.5 s, no other-speaker utterance within 0.2 s
  * utterance-level: pairwise cosine same/diff stats, EER (+threshold), AUC,
    agglomerative (cosine, average) @ oracle k -> Hungarian accuracy + purity,
    estimated k from (i) agglomerative with distance threshold 1 - EER-threshold of the
    model on the *other sessions*, (ii) a global 0.7 distance threshold, (iii) spectral eigengap
  * windowed: 1.5 s / 0.75 s windows inside clean utterances, same metrics
Writes results/embedding_bakeoff.{json,md}.

  .venv/bin/python scripts/embedding_bakeoff.py [--models a,b,...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

SR = 16000
FILES = ["20260909-1_D1", "20260909-1_R1", "20260909-6_D1", "20260909-6_R1",
         "20260915-6_D1", "20260915-6_R1"]
MIN_DUR, MARGIN, WIN, HOP = 1.5, 0.2, 1.5, 0.75
MAX_WIN_PAIRS = 4000  # subsample windows for pairwise EER (clustering uses all windows)


def session(f):
    return f.rsplit("_", 1)[0]


def clean_utts(utts):
    out = []
    for i, u in enumerate(utts):
        if u["end"] - u["start"] < MIN_DUR:
            continue
        if any(v["speaker"] != u["speaker"] and v["start"] < u["end"] + MARGIN and v["end"] > u["start"] - MARGIN
               for v in utts):
            continue
        out.append(u)
    return out


def relaxed_pieces(utts):
    """Non-overlapped portions of every utterance: subtract other speakers' utterances
    (dilated by MARGIN) and keep pieces >= MIN_DUR."""
    out = []
    for u in utts:
        if u["end"] - u["start"] < MIN_DUR:
            continue
        pieces = [(u["start"], u["end"])]
        for v in utts:
            if v["speaker"] == u["speaker"]:
                continue
            a, b = v["start"] - MARGIN, v["end"] + MARGIN
            if b <= u["start"] or a >= u["end"]:
                continue
            nxt = []
            for x, y in pieces:
                if b <= x or a >= y:
                    nxt.append((x, y))
                    continue
                if a > x:
                    nxt.append((x, a))
                if b < y:
                    nxt.append((b, y))
            pieces = nxt
        out += [{"speaker": u["speaker"], "start": x, "end": y} for x, y in pieces if y - x >= MIN_DUR]
    return out


def windows(clean):
    out = []
    for u in clean:
        t = u["start"]
        while t + WIN <= u["end"] + 1e-6:
            out.append((t, t + WIN, u["speaker"]))
            t += HOP
    return out


def pair_scores(E, labels, max_n=None, seed=0):
    labels = np.asarray(labels)
    idx = np.arange(len(labels))
    if max_n and len(idx) > max_n:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_n, replace=False))
    E, labels = E[idx], labels[idx]
    S = E @ E.T
    iu = np.triu_indices(len(labels), 1)
    s = S[iu]
    same = labels[iu[0]] == labels[iu[1]]
    return s, same


def eer_auc(s, same):
    from sklearn.metrics import roc_auc_score, roc_curve
    if same.all() or (~same).all():
        return float("nan"), float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(same.astype(int), s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i]), float(roc_auc_score(same.astype(int), s))


def hungarian_acc(true, pred):
    from scipy.optimize import linear_sum_assignment
    tl, pl = sorted(set(true)), sorted(set(pred))
    C = np.zeros((len(tl), len(pl)), int)
    ti = {t: i for i, t in enumerate(tl)}
    pi = {p: i for i, p in enumerate(pl)}
    for t, p in zip(true, pred):
        C[ti[t], pi[p]] += 1
    r, c = linear_sum_assignment(-C)
    acc = C[r, c].sum() / len(true)
    purity = C.max(axis=0).sum() / len(true)
    rec = np.zeros(len(tl))
    rec[r] = C[r, c] / C[r].sum(axis=1)
    macro = rec.mean()  # speaker-balanced: mean per-speaker recall after matching
    return float(acc), float(purity), float(macro)


def agglo(E, k=None, dist_thr=None):
    from sklearn.cluster import AgglomerativeClustering
    if len(E) < 2:
        return np.zeros(len(E), int)
    m = AgglomerativeClustering(n_clusters=k, distance_threshold=dist_thr, metric="cosine",
                                linkage="average")
    return m.fit_predict(E)


def pruned_affinity(E, p_keep=0.1):
    n = len(E)
    A = np.clip(E @ E.T, 0, None)
    keep = max(2, int(np.ceil(p_keep * n)))
    P = np.zeros_like(A)
    top = np.argsort(-A, axis=1)[:, :keep]
    rows = np.arange(n)[:, None]
    P[rows, top] = A[rows, top]
    return 0.5 * (P + P.T)


def spectral(E, k, p_keep=0.1):
    from sklearn.cluster import SpectralClustering
    if len(E) <= k:
        return np.arange(len(E))
    return SpectralClustering(n_clusters=k, affinity="precomputed", random_state=0,
                              assign_labels="cluster_qr").fit_predict(pruned_affinity(E, p_keep))


def eigengap_k(E, kmax=10, p_keep=0.1):
    """Spectral eigengap on a row-pruned cosine affinity (3D-Speaker style)."""
    n = len(E)
    if n < 3:
        return 1
    A = np.clip(E @ E.T, 0, None)
    keep = max(2, int(np.ceil(p_keep * n)))
    P = np.zeros_like(A)
    top = np.argsort(-A, axis=1)[:, :keep]
    rows = np.arange(n)[:, None]
    P[rows, top] = A[rows, top]
    A = 0.5 * (P + P.T)
    d = A.sum(1)
    dinv = 1 / np.sqrt(np.maximum(d, 1e-9))
    L = np.eye(n) - dinv[:, None] * A * dinv[None, :]
    ev = np.sort(np.linalg.eigvalsh(L))[: kmax + 1]
    return int(np.argmax(np.diff(ev)) + 1)


def block_metrics(E, labels, eer_max_n=None):
    s, same = pair_scores(E, labels, eer_max_n)
    eer, thr, auc = eer_auc(s, same)
    k = len(set(labels))
    acc, pur, macro = hungarian_acc(labels, agglo(E, k=k))
    sacc, spur, smacro = hungarian_acc(labels, spectral(E, k))
    return {"n": len(labels), "same_mean": float(s[same].mean()), "same_std": float(s[same].std()),
            "diff_mean": float(s[~same].mean()), "diff_std": float(s[~same].std()),
            "EER": eer, "EER_thr": thr, "AUC": auc, "acc_oracle_k": acc, "purity_oracle_k": pur, "macro_acc_oracle_k": macro,
            "spec_acc_oracle_k": sacc, "spec_macro_acc_oracle_k": smacro,
            "true_k": k, "_s": s, "_same": same}


def evaluate_model(emb, data):
    per, t_emb = {}, 0.0
    cache = {}
    for f in FILES:
        d = data[f]
        w = d["wav"]
        utt_audio = [w[int(u["start"] * SR):int(u["end"] * SR)] for u in d["clean"]]
        win_audio = [w[int(a * SR):int(a * SR) + int(WIN * SR)] for a, _, _ in d["wins"]]
        t0 = time.time()
        Eu = emb.embed(utt_audio)
        Ew = emb.embed(win_audio)
        t_emb += time.time() - t0
        cache[f] = (Eu, [u["speaker"] for u in d["clean"]], Ew, [x[2] for x in d["wins"]])
    for f in FILES:
        Eu, lu, Ew, lw = cache[f]
        per[f] = {"utt": block_metrics(Eu, lu), "win": block_metrics(Ew, lw, MAX_WIN_PAIRS)}
    # thresholds from the other sessions (avoid tuning on the test file / its twin mic)
    for f in FILES:
        for lvl, E in (("utt", cache[f][0]), ("win", cache[f][2])):
            others = [per[g][lvl]["EER_thr"] for g in FILES if session(g) != session(f)]
            thr = float(np.mean(others))
            m = per[f][lvl]
            m["xval_thr"] = thr
            m["est_k_agglo_xval"] = int(len(set(agglo(E, dist_thr=1 - thr))))
            m["est_k_agglo_0.7"] = int(len(set(agglo(E, dist_thr=0.7))))
            m["est_k_eigengap"] = eigengap_k(E)
    pooled = {}
    for lvl in ("utt", "win"):
        s = np.concatenate([per[f][lvl]["_s"] for f in FILES])
        same = np.concatenate([per[f][lvl]["_same"] for f in FILES])
        eer, thr, auc = eer_auc(s, same)
        mean = lambda key: float(np.mean([per[f][lvl][key] for f in FILES]))
        pooled[lvl] = {"EER": eer, "EER_thr": thr, "AUC": auc,
                       "same_mean": float(s[same].mean()), "same_std": float(s[same].std()),
                       "diff_mean": float(s[~same].mean()), "diff_std": float(s[~same].std()),
                       "acc_oracle_k_mean": mean("acc_oracle_k"),
                       "macro_acc_oracle_k_mean": mean("macro_acc_oracle_k"),
                       "purity_oracle_k_mean": mean("purity_oracle_k"),
                       "spec_acc_oracle_k_mean": mean("spec_acc_oracle_k"),
                       "spec_macro_acc_oracle_k_mean": mean("spec_macro_acc_oracle_k"),
                       "EER_mean_over_files": mean("EER"),
                       "abs_k_err_xval_mean": float(np.mean([abs(per[f][lvl]["est_k_agglo_xval"] - per[f][lvl]["true_k"]) for f in FILES])),
                       "abs_k_err_0.7_mean": float(np.mean([abs(per[f][lvl]["est_k_agglo_0.7"] - per[f][lvl]["true_k"]) for f in FILES])),
                       "abs_k_err_eigengap_mean": float(np.mean([abs(per[f][lvl]["est_k_eigengap"] - per[f][lvl]["true_k"]) for f in FILES]))}
    for f in FILES:
        for lvl in ("utt", "win"):
            per[f][lvl].pop("_s"); per[f][lvl].pop("_same")
    return {"embed_s": round(t_emb, 1), "pooled": pooled, "per_file": per}


VARIANTS = {"strict": clean_utts, "relaxed": relaxed_pieces}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="campplus_zh,eres2netv2_zh,wespeaker_resnet34lm,ecapa_voxceleb")
    ap.add_argument("--out", default=str(ROOT / "results" / "embedding_bakeoff"))
    args = ap.parse_args()
    import soundfile as sf
    from mtasr.speaker.embedding import get_embedder

    data = {v: {} for v in VARIANTS}
    for f in FILES:
        sess, mic = f.rsplit("_", 1)
        utts = json.load(open(ROOT / "data" / "refs" / f"{f}.json", encoding="utf-8"))["utterances"]
        wav, sr = sf.read(str(ROOT / "data" / "ear1_16k" / sess / f"{mic}.wav"), dtype="float32")
        assert sr == SR
        spk_all = sorted({u["speaker"] for u in utts})
        for v, fn in VARIANTS.items():
            cl = fn(utts)
            wins = windows(cl)
            data[v][f] = {"wav": wav, "clean": cl, "wins": wins,
                          "clean_per_spk": {s: sum(u["speaker"] == s for u in cl) for s in spk_all},
                          "clean_s_per_spk": {s: round(sum(u["end"] - u["start"] for u in cl if u["speaker"] == s), 1)
                                              for s in spk_all},
                          "win_per_spk": {s: sum(w[2] == s for w in wins) for s in spk_all}}
            print(v, f, "clean per spk", data[v][f]["clean_per_spk"], "windows", len(wins), flush=True)

    results = {"protocol": {"min_dur_s": MIN_DUR, "overlap_margin_s": MARGIN, "win_s": WIN, "hop_s": HOP,
                            "max_windows_for_pairwise_EER": MAX_WIN_PAIRS,
                            "linkage": "agglomerative cosine average", "eigengap_row_keep": 0.1,
                            "variants": {"strict": "whole utterances >= 1.5 s with no other-speaker utterance within 0.2 s (as specified)",
                                         "relaxed": "non-overlapped portions (other speakers' utterances dilated by 0.2 s removed) >= 1.5 s of every utterance"}},
               "data": {v: {f: {k: x for k, x in d.items() if k.endswith("per_spk")} for f, d in dv.items()}
                        for v, dv in data.items()},
               "variants": {v: {} for v in VARIANTS}, "models_meta": {}, "errors": {}}

    for name in args.models.split(","):
        print(f"=== {name}", flush=True)
        try:
            t0 = time.time()
            emb = get_embedder(name)
            t_load = time.time() - t0
        except Exception:
            import traceback
            results["errors"][name] = traceback.format_exc()
            print(results["errors"][name], flush=True)
            continue
        results["models_meta"][name] = {"dim": int(emb.dim), "load_s": round(t_load, 1)}
        for v in VARIANTS:
            r = evaluate_model(emb, data[v])
            results["variants"][v][name] = r
            print(v, name, json.dumps(r["pooled"]), flush=True)
        del emb
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()

    for v, ok in results["variants"].items():
        if ok:
            results.setdefault("winner", {})[v] = max(
                ok, key=lambda n: (round(ok[n]["pooled"]["win"]["acc_oracle_k_mean"], 3), -ok[n]["pooled"]["win"]["EER"]))
    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")
    out.with_suffix(".md").write_text(to_md(results), "utf-8")
    print(to_md(results))


def pct(x):
    return "-" if x is None or x != x else f"{100 * x:.1f}"


def to_md(R):
    L = ["# Speaker-embedding bake-off on oracle segments", "",
         f"Protocol: **strict** (as specified) = whole reference utterances >= {MIN_DUR} s with no other-speaker "
         f"utterance within {MARGIN} s; **relaxed** = the non-overlapped portions of every utterance (other speakers' "
         f"utterances dilated by {MARGIN} s are cut out), pieces >= {MIN_DUR} s -- added because the strict set leaves "
         f"several speakers with 0-3 items. Windowed = {WIN} s / {HOP} s hop windows inside those items "
         f"(pairwise EER on a random subset of <= {MAX_WIN_PAIRS} windows per file; clustering on all windows). "
         "Embeddings L2-normalised; trials = all within-file pairs (pooled EER = EER of the concatenated within-file "
         "trial lists). Clustering = agglomerative, cosine, average linkage, oracle k = number of speakers present "
         "in the item set. acc = Hungarian-matched item accuracy; macro = mean per-speaker recall after matching "
         "(speaker-balanced); pur = cluster purity; spec = spectral clustering (row-pruned cosine affinity, top 10% "
         "per row) with oracle k, reported as a secondary clustering back-end. est k: `xv` = agglomerative with distance threshold "
         "1 - (mean EER threshold of the same model on the *other sessions*' files, so neither the test file nor its "
         "twin microphone is used), `0.7` = fixed distance 0.7, `eg` = spectral eigengap (row-pruned cosine "
         "affinity, top 10% per row). Embed time = GPU time for all items+windows of all 6 files (RTX 5090).", ""]
    for v in R["variants"]:
        L += [f"## Items per speaker ({v}): count / seconds / windows", "",
              "| file | items per speaker | seconds per speaker | windows per speaker |", "|---|---|---|---|"]
        for f, d in R["data"][v].items():
            L.append(f"| {f} | " + ", ".join(f"{k} {x}" for k, x in d["clean_per_spk"].items()) + " | "
                     + ", ".join(f"{k} {x}" for k, x in d["clean_s_per_spk"].items()) + " | "
                     + ", ".join(f"{k} {x}" for k, x in d["win_per_spk"].items()) + " |")
        few = [(f, s, n) for f, d in R["data"][v].items() for s, n in d["clean_per_spk"].items() if n < 5]
        L += ["", f"Speakers with < 5 items ({v}): " + (", ".join(f"{f}:{s} ({n})" for f, s, n in few) or "none"), ""]
    for v, models in R["variants"].items():
        L += [f"## Summary -- {v} (pooled over 6 files)", "",
              "| model | dim | level | EER (%) | thr@EER | AUC | same cos | diff cos | acc@k (%) | macro@k (%) | pur (%) | spec acc@k (%) | spec macro@k (%) | mean abs k err xv / 0.7 / eg | embed s (+load) |",
              "|" + "---|" * 15]
        for n, m in models.items():
            meta = R["models_meta"][n]
            for lvl in ("utt", "win"):
                u = m["pooled"][lvl]
                L.append(f"| {n} | {meta['dim']} | {lvl} | {pct(u['EER'])} | {u['EER_thr']:.3f} | {u['AUC']:.3f} | "
                         f"{u['same_mean']:.3f}±{u['same_std']:.3f} | {u['diff_mean']:.3f}±{u['diff_std']:.3f} | "
                         f"{pct(u['acc_oracle_k_mean'])} | {pct(u['macro_acc_oracle_k_mean'])} | {pct(u['purity_oracle_k_mean'])} | "
                         f"{pct(u['spec_acc_oracle_k_mean'])} | {pct(u['spec_macro_acc_oracle_k_mean'])} | "
                         f"{u['abs_k_err_xval_mean']:.1f} / {u['abs_k_err_0.7_mean']:.1f} / {u['abs_k_err_eigengap_mean']:.1f} | "
                         f"{m['embed_s']} (+{meta['load_s']}) |")
        L.append("")
        if R.get("winner", {}).get(v):
            L += [f"**Winner ({v}; windowed oracle-k accuracy, tie-break EER): `{R['winner'][v]}`**", ""]
    for v, models in R["variants"].items():
        for n, m in models.items():
            L += [f"### {n} -- {v}, per file", "",
                  "| file | level | n | EER (%) | thr | AUC | same cos | diff cos | acc@k (%) | macro@k (%) | pur (%) | spec acc@k (%) | spec macro@k (%) | true k | est k xv (thr) | est k 0.7 | est k eg |",
                  "|" + "---|" * 17]
            for f, pm in m["per_file"].items():
                for lvl in ("utt", "win"):
                    x = pm[lvl]
                    L.append(f"| {f} | {lvl} | {x['n']} | {pct(x['EER'])} | {x['EER_thr']:.3f} | {x['AUC']:.3f} | "
                             f"{x['same_mean']:.3f}±{x['same_std']:.3f} | {x['diff_mean']:.3f}±{x['diff_std']:.3f} | "
                             f"{pct(x['acc_oracle_k'])} | {pct(x['macro_acc_oracle_k'])} | {pct(x['purity_oracle_k'])} | "
                             f"{pct(x['spec_acc_oracle_k'])} | {pct(x['spec_macro_acc_oracle_k'])} | {x['true_k']} | "
                             f"{x['est_k_agglo_xval']} ({x['xval_thr']:.3f}) | {x['est_k_agglo_0.7']} | {x['est_k_eigengap']} |")
            L.append("")
    if R.get("errors"):
        L += ["## Errors", ""] + [f"### {n}\n```\n{e}\n```" for n, e in R["errors"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
