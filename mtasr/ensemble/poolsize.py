"""Selector trust versus pool size (ledger R3-B / R3-E follow-up). CPU only, cached hyps + embeddings.

Every MOSS decode (greedy, T=0.7 seeds s0-s5, near-identity front-end views lufs23/peaknorm/wpe10/wpe10_blk30/
wpe20, beam2) is re-attributed with the ADOPTED pipeline A (vestigial split on ERes2NetV2, centroid m0.05 on
ERes2Net-aug, non-overlapped segments; variant_ens.reattr_A == moss-reattr2__split_A-raw-cos-m0.05 on greedy).
The reference-free selectors of variant_ens.run_tta (sil, ii, silA, nspk-max, nspk-mode, MBR medoid, gated
silhouette with tau by LOSO) are applied to nested pools p4 c seeds5 c seeds7 c all12 c all13 and tta6 c all12.
References are used only for ORACLE / regret / Spearman (dev analysis) and for scoring.

    .venv/bin/python -m mtasr.ensemble.poolsize
Outputs: results/phase2/moss_variant_ens/poolsize/{picks.csv,regret_by_poolsize.csv,...}; hyps
moss-vens__poolsize-A__ra-<v> and moss-vens__poolsize-<pool>-A__<selector> (new names, no collisions).
"""
from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np

from . import variant_ens as V
from .schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings, split_recording
from .reattr_sens import separability, loso_shared
from .common import write_json

OUT = V.OUT / "poolsize"
SYSTEMS = {"greedy": V.GREEDY, **{f"s{i}": f"moss__sampleT0.7_s{i}" for i in range(6)},
           "lufs23": "moss__fe-lufs23", "peaknorm": "moss__fe-peaknorm", "wpe10": "moss__fe-wpe10",
           "wpe10_blk30": "moss__fe-wpe10_blk30", "wpe20": "moss__fe-wpe20", "beam2": "moss__beam2"}
SEEDS7 = ["greedy", "s0", "s1", "s2", "s3", "s4", "s5"]
TTA6 = ["greedy", "lufs23", "peaknorm", "wpe10", "wpe10_blk30", "wpe20"]
POOLS = {"p4": SEEDS7[:4], "seeds5": SEEDS7[:5], "seeds7": SEEDS7, "tta6": TTA6,
         "all12": SEEDS7 + TTA6[1:], "all13": SEEDS7 + TTA6[1:] + ["beam2"]}
CRITS = ["sel-sil", "sel-ii", "sel-silA", "sel-nspkmax", "sel-nspkmode", "sel-mbr"]
TAU_GRID = V.TAU_GRID
BEAM2_REATTR2 = "moss-reattr2-beam2__split_A-raw-cos-m0.05"


def configure():
    V.VARIANTS.clear()
    V.VARIANTS.update(SYSTEMS)
    V.ORDER[:] = list(SYSTEMS)


def run():
    import pandas as pd
    from scipy.stats import spearmanr
    from .moss_family import sym_dist
    t0 = time.time()
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    keys = recordings()
    for v in SYSTEMS:
        for k in keys:
            assert V.has(v, k), f"missing hyps {v} {k}"
    H = {(v, k): V.load_hyps(v, k) for v in SYSTEMS for k in keys}
    LAB, CV = {}, {}
    for (v, k), hy in H.items():
        E, ns = V.get_E(v, k)
        EA, nsA = V.get_EA(v, k)
        LAB[(v, k)] = V.reattr_A(hy, E, ns, EA, nsA)
        CV[(v, k)] = {"sil": separability(hy, E, ns, LAB[(v, k)])["sil"],
                      "silA": separability(hy, EA, ns, LAB[(v, k)])["sil"],
                      "ii": V.crit_intra_inter(hy, E, ns, LAB[(v, k)]),
                      "nspk": len(set(LAB[(v, k)]))}
    # reproduction checks against existing hyps
    repro = {"greedy == moss-reattr2__split_A-raw-cos-m0.05":
             all([h.speaker for h in read_jsonl(HYPS_ROOT / V.A_BEST / f"{k}.jsonl")] == LAB[("greedy", k)] for k in keys)}
    for v in TTA6:
        repro[f"{v} == moss-vens__tta6-A__ra-{v}"] = all(
            [h.speaker for h in read_jsonl(HYPS_ROOT / f"moss-vens__tta6-A__ra-{v}" / f"{k}.jsonl")] == LAB[(v, k)] for k in keys)
    if (HYPS_ROOT / BEAM2_REATTR2).exists():
        repro[f"beam2 == {BEAM2_REATTR2}"] = all(
            [h.speaker for h in read_jsonl(HYPS_ROOT / BEAM2_REATTR2 / f"{k}.jsonl")] == LAB[("beam2", k)] for k in keys)
    print("[ps] reproduction", repro, flush=True)

    systems, meta = {}, {}

    def add(name, by, typ, pool="", **kw):
        systems[name] = by
        meta[name] = {"type": typ, "pool": pool, **kw}
    for v in SYSTEMS:
        add(f"poolsize-A__ra-{v}", {k: V.make_out(f"poolsize-A__ra-{v}", H[(v, k)], LAB[(v, k)], base=SYSTEMS[v],
                                                    pipeline="A") for k in keys}, "re-attributed variant")
    fast = V.score_many({(n, k): hs for n, by in systems.items() for k, hs in by.items()}, fast=True)
    C = {(v, k): fast[(f"poolsize-A__ra-{v}", k)]["cpCER"] * 100 for v in SYSTEMS for k in keys}
    cand = {(v, k): [h.replace(speaker=l) for h, l in zip(H[(v, k)], LAB[(v, k)])] for v in SYSTEMS for k in keys}
    DIST = {}

    def dist(k, a, b):
        kk = (k, *sorted((a, b)))
        if kk not in DIST:
            DIST[kk] = sym_dist(cand[(a, k)], cand[(b, k)])
        return DIST[kk]

    pick_rows, crit_rows, PK, SCORE = [], [], {}, {}
    for pname, mem in POOLS.items():
        pk = defaultdict(dict)
        for k in keys:
            av = list(mem)
            mbr = {v: sum(dist(k, v, u) for u in av if u != v) for v in av}
            cnt = defaultdict(int)
            for v in av:
                cnt[CV[(v, k)]["nspk"]] += 1
            # criterion "higher = preferred" for each selector (Spearman vs cpCER; < 0 is good)
            sc = {"sel-sil": {v: CV[(v, k)]["sil"] for v in av}, "sel-ii": {v: CV[(v, k)]["ii"] for v in av},
                  "sel-silA": {v: CV[(v, k)]["silA"] for v in av}, "sel-nspkmax": {v: CV[(v, k)]["nspk"] for v in av},
                  "sel-nspkmode": {v: cnt[CV[(v, k)]["nspk"]] for v in av}, "sel-mbr": {v: -mbr[v] for v in av}}
            for cn in ("sel-sil", "sel-ii", "sel-silA", "sel-nspkmax"):
                pk[cn][k] = V._pick_max(sc[cn])
            mode_n = max(cnt, key=lambda n: (cnt[n], n == CV[("greedy", k)]["nspk"]))
            pk["sel-nspkmode"][k] = next(v for v in av if CV[(v, k)]["nspk"] == mode_n)
            pk["sel-mbr"][k] = min(av, key=lambda v: (mbr[v], av.index(v)))
            for tau in TAU_GRID:
                b = pk["sel-sil"][k]
                pk[f"sel-sil-gate{tau:g}"][k] = b if CV[(b, k)]["sil"] - CV[("greedy", k)]["sil"] > tau else "greedy"
            SCORE[(pname, k)] = sc
            for v in av:
                crit_rows.append({"pool": pname, "recording": k, "variant": v, "cpCER": C[(v, k)],
                                  "silhouette_E": CV[(v, k)]["sil"], "silhouette_A": CV[(v, k)]["silA"],
                                  "intra_minus_inter_E": CV[(v, k)]["ii"], "n_spk": CV[(v, k)]["nspk"],
                                  "nspk_mode_count": cnt[CV[(v, k)]["nspk"]], "mbr_sum_dist": mbr[v]})
        PK[pname] = {cn: dict(p) for cn, p in pk.items()}
        for cn, p_ in pk.items():
            nm = f"poolsize-{pname}-A__{cn}"
            add(nm, {k: V.make_out(nm, H[(p_[k], k)], LAB[(p_[k], k)], base=SYSTEMS[p_[k]], selection=cn, pool=pname,
                                   pipeline="A") for k in keys}, "selection", pname, selector=cn, picks=dict(p_))
    # cpCER of selections (identical to the picked re-attributed variant's cpCER by construction)
    cp = {n: {k: C[(meta[n]["picks"][k], k)] for k in keys} for n in systems if meta[n]["type"] == "selection"}
    for v in SYSTEMS:
        cp[f"poolsize-A__ra-{v}"] = {k: C[(v, k)] for k in keys}
    # LOSO: gated-silhouette tau, and LOSO over the six selectors, per pool (shared params, both devices held out)
    loso_rows = []
    for pname in POOLS:
        for ln, members in (("sel-sil-gate-loso", [f"poolsize-{pname}-A__sel-sil-gate{t:g}" for t in TAU_GRID]),
                            ("loso-selectors", [f"poolsize-{pname}-A__{c}" for c in CRITS])):
            sel, cvv = loso_shared({n: {k: cp[n][k] / 100 for k in keys} for n in members}, members)
            nm = f"poolsize-{pname}-A__{ln}"
            picks = {f"{s_}_{d}": meta[sel[s_]]["picks"][f"{s_}_{d}"] for s_ in SESSIONS for d in DEVICES}
            add(nm, {f"{s_}_{d}": [h.replace(provenance={**(h.provenance or {}), "loso_selected": sel[s_]})
                                   for h in systems[sel[s_]][f"{s_}_{d}"]] for s_ in SESSIONS for d in DEVICES},
                "LOSO", pname, selector=ln, picks=picks, selected=sel)
            cp[nm] = {k: cp[sel[split_recording(k)[0]]][k] for k in keys}
            loso_rows.append({"pool": pname, "pool_size": len(POOLS[pname]), "loso": ln, "D1_LOSO": cvv["D1"] * 100,
                              "R1_LOSO": cvv["R1"] * 100,
                              "selected (held-out: selector)": "; ".join(f"{s_}: {n.split('__')[1]}" for s_, n in sel.items())})
    # per (pool, selector, recording) rows
    for n, m in meta.items():
        if m["type"] not in ("selection", "LOSO"):
            continue
        pname = m["pool"]
        mem = POOLS[pname]
        for k in keys:
            c = {v: C[(v, k)] for v in mem}
            ob = min(mem, key=lambda v: (c[v], mem.index(v)))
            p_ = m["picks"][k]
            sel_base = m["selector"].split("-gate")[0]
            sc = SCORE[(pname, k)].get(sel_base)
            rho = spearmanr([sc[v] for v in mem], [c[v] for v in mem]).correlation if sc is not None else np.nan
            s_, d = split_recording(k)
            pick_rows.append({"pool": pname, "pool_size": len(mem), "selector": m["selector"], "type": m["type"],
                              "recording": k, "device": d, "pick": p_, "cpCER_pick": c[p_],
                              "ORACLE_pick": ob, "ORACLE_cpCER": c[ob], "regret": c[p_] - c[ob],
                              "greedy_cpCER": c["greedy"], "greedy_regret": c["greedy"] - c[ob],
                              "random_expected_regret": float(np.mean(list(c.values()))) - c[ob],
                              "spearman_criterion_vs_cpCER": rho, "hyps_dir": V.dirname(n)})
    picks = pd.DataFrame(pick_rows)
    picks.to_csv(OUT / "picks.csv", index=False)
    pd.DataFrame(crit_rows).to_csv(OUT / "criterion_values.csv", index=False)
    loso = pd.DataFrame(loso_rows)
    loso.to_csv(OUT / "loso.csv", index=False)
    # summary: mean regret per device vs pool size
    summ = []
    for (pname, selr), g in picks.groupby(["pool", "selector"], sort=False):
        r = {"pool": pname, "pool_size": len(POOLS[pname]), "selector": selr, "type": g.type.iloc[0]}
        for d in DEVICES:
            gd = g[g.device == d]
            r[f"{d}_cpCER_mean"] = gd.cpCER_pick.mean()
            r[f"{d}_mean_regret"] = gd.regret.mean()
            r[f"{d}_max_regret"] = gd.regret.max()
            r[f"{d}_mean_spearman"] = gd.spearman_criterion_vs_cpCER.mean()
            r[f"{d}_greedy_regret"] = gd.greedy_regret.mean()
            r[f"{d}_random_regret"] = gd.random_expected_regret.mean()
            r[f"{d}_ORACLE_cpCER"] = gd.ORACLE_cpCER.mean()
        r["n_rec_regret_le_0.5"] = int((g.regret <= 0.5 + 1e-9).sum())
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "regret_by_poolsize.csv", index=False)
    # re-attributed variant table
    ra = pd.DataFrame([{"variant": v, "system": SYSTEMS[v], "hyps_dir": V.dirname(f"poolsize-A__ra-{v}"),
                        **{k: C[(v, k)] for k in keys},
                        **{f"MEAN_{d}": np.mean([C[(v, f'{s_}_{d}')] for s_ in SESSIONS]) for d in DEVICES}}
                       for v in SYSTEMS])
    ra.to_csv(OUT / "reattributed_variants.csv", index=False)
    for n, by in systems.items():
        V.write_sys(n, by)
    write_json(OUT / "meta.json", {"systems": SYSTEMS, "pools": POOLS, "reproduction": repro,
                                   "loso_selected": {n: meta[n].get("selected") for n in systems if meta[n]["type"] == "LOSO"},
                                   "cpu_wall_s": round(time.time() - t0, 1)})
    print(f"[ps] done in {time.time() - t0:.0f}s", flush=True)
    return dict(picks=picks, summ=summ, loso=loso, ra=ra, repro=repro, C=C)


if __name__ == "__main__":
    run()
