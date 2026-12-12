"""ORACLE complementarity of a second system vs MOSS (reference-aware; headroom only, NOT achievable).

Per recording, with the windowing of mtasr.ensemble.complementarity (one window per reference utterance,
each system keeps its own global cpCER speaker mapping):
  ORACLE_best2      : per window pick the system with fewer errors (unassigned bucket: fewer chars)
  ORACLE_best2_ovl  : like best2 but only in windows of OVERLAPPED reference utterances (base elsewhere)
  ORACLE_best2_non  : only in non-overlapped windows
plus the share of overlapped / non-overlapped windows where the second system has strictly fewer errors.

    .venv/bin/python scripts/tagspeech_oracle.py --out results/phase2/tagspeech/oracle.csv \
        --base moss_transcribe_diarize --other tagspeech_asr
"""
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtasr import evaluate as EV  # noqa: E402
from mtasr.ensemble.complementarity import build_windows, system_windows, composite  # noqa: E402
from mtasr.ensemble.common import edit_distance  # noqa: E402
from mtasr.ensemble.p2score import score  # noqa: E402
from mtasr.ensemble.schema import HYPS_ROOT, load_reference, read_jsonl, recordings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="moss_transcribe_diarize")
ap.add_argument("--other", nargs="+", default=["tagspeech_asr"])
a = ap.parse_args()
rows = []
for other in a.other:
    for key in recordings():
        ref_hyps = load_reference(key)
        win = build_windows(ref_hyps)
        sysd = {}
        for s in (a.base, other):
            hyps = read_jsonl(HYPS_ROOT / s / f"{key}.jsonl")
            sc = score(s, key, hyps)
            chars, unas = system_windows(win, hyps, sc["speaker_assignment"])
            errs = [edit_distance(u["chars"], ch) for u, ch in zip(win["utts"], chars)]
            sysd[s] = {"chars": chars, "errs": errs, "unassigned": unas, "cpCER": sc["cpCER"]}
        rec = {"win": win, "sys": sysd}
        ref = [h.to_utterance() for h in ref_hyps]
        ovl = [u["ovl"] for u in win["utts"]]
        eb, eo = sysd[a.base]["errs"], sysd[other]["errs"]
        nun = {s: sum(len(v) for v in sysd[s]["unassigned"].values()) for s in sysd}
        un_best = min(sysd, key=lambda s: (nun[s], s != a.base))
        res = {}
        for name, allow in (("best2", lambda f: True), ("best2_ovl", lambda f: f), ("best2_non", lambda f: not f)):
            choice = [other if (allow(f) and o < b) else a.base for f, b, o in zip(ovl, eb, eo)]
            un = un_best if name == "best2" else a.base
            res[name] = EV.compute_cpcer(ref, composite(rec, choice, un))["cpCER"]
        n_ovl = sum(ovl)
        n_non = len(ovl) - n_ovl
        rows.append({"other": other, "recording": key,
                     "cpCER_base": round(100 * sysd[a.base]["cpCER"], 2),
                     "cpCER_other": round(100 * sysd[other]["cpCER"], 2),
                     "ORACLE_best2": round(100 * res["best2"], 2),
                     "ORACLE_best2_ovl_only": round(100 * res["best2_ovl"], 2),
                     "ORACLE_best2_nonovl_only": round(100 * res["best2_non"], 2),
                     "other_better_ovl_windows_%": round(100 * sum(1 for f, b, o in zip(ovl, eb, eo) if f and o < b) / max(n_ovl, 1), 1),
                     "other_better_nonovl_windows_%": round(100 * sum(1 for f, b, o in zip(ovl, eb, eo) if not f and o < b) / max(n_non, 1), 1),
                     "n_ovl_windows": n_ovl, "n_nonovl_windows": n_non})
        print(rows[-1], flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
