"""Score a list of hyps systems against hyps/reference (Phase 2).
    .venv/bin/python scripts/score_systems.py --out results/phase2/x moss_transcribe_diarize sysA sysB
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtasr.ensemble.p2score import score_systems, write_results

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--title", default="Phase 2 scores")
ap.add_argument("systems", nargs="+")
a = ap.parse_args()
systems = a.systems if "moss_transcribe_diarize" in a.systems else ["moss_transcribe_diarize"] + a.systems
df = score_systems(systems)
t = write_results(df, a.out, a.title)
print(t[t.session.astype(str).str.startswith("MEAN")].to_string())
