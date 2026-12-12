"""B3 driver: re-attribution systems + scoring + ORACLE analysis -> results/phase2/reattribute/results.{csv,md}"""
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
import pandas as pd
from mtasr.ensemble import reattribute as R, p2score as P
from mtasr.ensemble.common import md_table

df, cv, chg, split_info, cpu = R.run()
pur, cos = R.oracle_analysis()
main_names = [n for n in R.variants() if "-campp" not in n and "-fullemb" not in n]
mv = R.oracle_move_accuracy(main_names)
mvs = mv.groupby("system")[["n_moved", "n_moved_clean_label", "moved_to_correct", "moved_away_from_correct"]].sum().reset_index()
emb_wt = json.loads((R.EMB / "walltime.json").read_text())
cv["delta_vs_MOSS"] = cv["CV_cpCER"] - cv["MOSS"]
chg_p = chg.pivot(index="system", columns="recording", values="n_segments_relabelled").reset_index()

notes = ["Re-attribution only changes speaker labels of MOSS-Transcribe-Diarize segments (text and times unchanged).",
         "", "Default embedder ERes2NetV2 (`eres2netv2_zh`), per-segment embedding = non-overlapped part of the segment "
         "when >= 0.6 s remains, else the whole segment (>= 0.6 s), else no embedding (label kept). Suffix `-fullemb` = "
         "whole-segment embeddings only; `-campp` = CAM++. Centroids from segments whose non-overlapped part >= 1.5 s "
         "(fallback: all embedded segments of that speaker). `-nonovlonly` = only segments with >= 0.6 s of "
         "non-overlapped speech get an embedding (others are never moved); `split+centroid` = vestigial split, then "
         "centroid reassignment. These two families were added after inspecting the first-round results (incl. the "
         "ORACLE move analysis), so their LOSO numbers carry a mild design-level selection bias.", "",
         "Main table lists ALL variants; parameters are honest only through the LOSO table below."]
extra = ["## Leave-one-session-out selection (HONEST; chosen on the other 2 sessions, same device)", "",
         "Per family: choose the family's parameter on 2 sessions; `ANY` chooses among all variants AND the "
         "unchanged MOSS output.", "", md_table(cv), "",
         "## Segments relabelled per recording", "", md_table(chg_p, 0), "",
         "## Vestigial-speaker split details (ERes2NetV2, nonovl-pref)", "", "```", json.dumps(split_info, indent=1), "```", "",
         "## ORACLE analysis (reference-aware; dev only)", "",
         "### MOSS speaker purity vs reference speakers (time overlap)", "", md_table(pur, 1), "",
         "### Same vs different speaker cosine of MOSS segment embeddings (segments with a clean dominant reference "
         "speaker: >= 50 % of the segment, other speakers <= 20 %)", "", md_table(cos, 3), "",
         "### ORACLE move accuracy (default embedder): relabelled segments with a clean reference label; "
         "`moved_to_correct` = new MOSS speaker's dominant ref speaker equals the segment's; "
         "`moved_away_from_correct` = the original label was already right", "", md_table(mvs, 0), "",
         "## Cost", "", f"Embedding extraction (GPU): {json.dumps(emb_wt)}", "",
         f"Re-attribution methods (CPU, all variants x 6 recordings): {cpu:.0f} s (includes writing hyps)."]
P.write_results(df, R.OUT, "Phase 2 B3 — embedding-based speaker re-attribution of MOSS segments", notes, extra_md=extra)
print(cv.to_string())
