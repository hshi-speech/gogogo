"""Build cached acoustic views: python scripts/build_frontend_views.py --views frcrn_se16k ... [--recs ...]"""
import argparse, logging, sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtasr.frontend.views import build, VIEWS  # noqa

RECS = [f"{s}_{d}" for s in ["20260909-1", "20260909-6", "20260915-6"] for d in ["D1", "R1"]]
ap = argparse.ArgumentParser()
ap.add_argument("--views", nargs="+", default=VIEWS)
ap.add_argument("--recs", nargs="+", default=RECS)
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
for v in a.views:
    for r in a.recs:
        s, d = r.rsplit("_", 1)
        try:
            build(v, s, d, force=a.force)
        except Exception:
            logging.error("FAILED %s %s\n%s", v, r, traceback.format_exc())
