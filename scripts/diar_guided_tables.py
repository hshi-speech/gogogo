"""Summary tables for results/phase2/diar_guided/results.md (reads the run CSVs; no scoring here).
    .venv/bin/python scripts/diar_guided_tables.py > results/phase2/diar_guided/summary_tables.md
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtasr.ensemble.common import md_table

D = Path(__file__).resolve().parent.parent / "results" / "phase2" / "diar_guided"
R = D / "runs"
RECS = ["20260909-1_D1", "20260909-6_D1", "20260915-6_D1", "20260909-1_R1", "20260909-6_R1", "20260915-6_R1"]


def r2(x):
    return x.round(2)


print("## DER (ORACLE/dev)\n")
d = pd.read_csv(D / "der.csv")
d["dev"] = d.recording.str[-2:]
m = d.groupby(["system", "dev"], sort=False)[["DER", "miss", "FA", "confusion", "ovl_recall", "ovl_precision"]].mean().reset_index()
print(md_table(r2(m)))
print()
d["spk(>=3%)/ref"] = d.n_spk.astype(str) + " (" + d.n_spk_ge3pct.astype(str) + ") / " + d.n_ref_spk.astype(str)
print(md_table(r2(d[["recording", "system", "DER", "miss", "FA", "confusion", "spk(>=3%)/ref", "ovl_recall", "ovl_precision"]])))
print()

print("## LOSO per run (shared params, held-out session = both devices)\n")
rows = []
for run in sorted(p.name for p in R.iterdir() if (p / "loso_cv.csv").exists()):
    l = pd.read_csv(R / run / "loso_cv.csv")
    l.insert(0, "run", run)
    rows.append(l)
L = pd.concat(rows)
L = L[~L.family.str.endswith("+noop") | L.family.str.startswith("ALL")]
cols = ["run", "anchor", "family", "n_configs", "IS_D1", "IS_R1", "LOSO_D1", "LOSO_R1", "LOSO_moves", "LOSO_ORACLE_move_acc_%", "selected"]
L["selected"] = L.selected.str.replace("20260909-1:", "S1:").str.replace("20260909-6:", "S6:").str.replace("20260915-6:", "S15:")
if "IS_best" in L:
    L["IS_D1"] = L["IS_D1"]
print(md_table(r2(L[[c for c in cols if c in L]])))
print()

print("## ORACLE rows per run (in-sample cpCER %)\n")
rows = []
for run in sorted(p.name for p in R.iterdir() if (p / "grid.csv").exists()):
    g = pd.read_csv(R / run / "grid.csv")
    g = g[g.config.isin(["noop", "ORACLE-map", "ORACLE-map-nonovl", "ORACLE-select"])]
    g.insert(0, "run", run)
    rows.append(g[["run", "anchor", "config", "D1_mean", "R1_mean"]])
    ob = pd.read_csv(R / run / "ORACLE_best_of_grid.csv")
    rows.append(pd.DataFrame({"run": run, "anchor": ob.anchor, "config": "ORACLE best-of-grid/rec", "D1_mean": ob.D1_mean, "R1_mean": ob.R1_mean}))
print(md_table(r2(pd.concat(rows))))
print()

print("## Per-recording, key configs\n")
rows = []
for run, anc, cfgs in (("nemotron3__moss__beam2", ("beam2", "best2"), ("noop", "M1-nonovl-s0.5-d0.1-new30s", "M1-all-s0.5-d0.3-new30s", "M2-dom-ovl-m0.1", "M2-dom-all-m0.05", "M3-diar", "M3-diar+c0.05")),
                       ("nemotron3", ("moss", "best"), ("noop", "M1-nonovl-s0.5-d0.1-new30s", "M2-dom-ovl-m0.1", "M3-diar+c0.05")),
                       ("diarizen_v2", ("moss", "best"), ("M1-nonovl-s0.5-d0.1-new30s", "M2-dom-ovl-m0.1", "M2-dom-all-m0.05", "M3-diar+c0.05"))):
    g = pd.read_csv(R / run / "grid.csv")
    g = g[g.anchor.isin(anc) & g.config.isin(cfgs)]
    g.insert(0, "run", run)
    rows.append(g)
G = pd.concat(rows)
print(md_table(r2(G[["run", "anchor", "config"] + RECS + ["D1_mean", "R1_mean", "moves", "moves_anchor_nonovl", "moves_anchor_ovl", "ORACLE_move_acc_%"]])))
print()
