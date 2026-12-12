"""Phase 2 final metrics report over a curated, explicit pool of systems (dev only, CPU).

    .venv/bin/python scripts/phase2_final_report.py [--jobs 12] [--force]

Writes results/phase2/final/{results.md, results.csv, coverage.csv, sanity.csv}; per-(system, recording)
scores are cached under results/phase2/final/cache/ keyed by the sha1 of the hypothesis file, the
reference file and SCORER_VERSION (idempotent: a re-run only rescores changed files).

Scoring = mtasr.ensemble.score.score_hyps (meeteval cpWER on normalised characters, S/I/D, DER collar
0.25 overlap scored, CER, CER_ovl/CER_nonovl, tcpCER); > 20 hypothesis speakers -> exact Hungarian cpCER
(mtasr.ensemble.fusion.cpcer_hungarian) as in p2score._score_many.

Speaker-specific coverage (ORACLE diagnostic, uses the reference): for each reference speaker r, with
R_r = union of r's reference intervals and O_r = R_r ∩ union(other reference speakers):
  ovl_cov_mapped  = |O_r ∩ union(hyp segments of the hyp speaker mapped to r by the cpCER permutation)| / |O_r|
  ovl_cov_any     = |O_r ∩ union(all hyp segments)| / |O_r|
  and the same on N_r = R_r \\ O_r (non-overlapped time). A missed reference speaker (no mapped hyp
  speaker) has mapped coverage 0. Speakers with < 0.5 s of overlapped (non-overlapped) time are excluded
  from the overlapped (non-overlapped) mean/min.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mtasr import evaluate as EV  # noqa: E402
from mtasr.textnorm import tokenize  # noqa: E402
from mtasr.ensemble.common import md_table, union, intersect_len  # noqa: E402
from mtasr.ensemble.schema import HYPS_ROOT, SESSIONS, DEVICES, read_jsonl, recordings  # noqa: E402
from mtasr.ensemble.score import score_hyps  # noqa: E402

import logging
logging.disable(logging.WARNING)

SCORER_VERSION = "final-v1"
P2 = ROOT / "results" / "phase2"
OUT = P2 / "final"
CACHE = OUT / "cache"
REF_DIR = HYPS_ROOT / "reference"
MIN_COV_S = 0.5

MOSS = "moss_transcribe_diarize"
BEST = "moss-reattr2__split_A-raw-cos-m0.05"              # round-2 best (adopted until round 4)
R1BEST = "moss-reattr__split+centroid-m0.05-nonovlonly"   # anchor of all round-1c/2 cross-stage ops
HYBRID = "moss-reattr3__split_merge(A_silge0.2_t0.7)_A-m0"
# round 4
R4SYS = "moss-diarg__nemotron3__beam2__M3-diar+c0.05"     # round-4 best (adopted rounds 4-5), anchor of round 6
R4SYS_LOSO = "moss-diarg__nemotron3__beam2__loso-M3"      # LOSO composite, identical labels to R4SYS
R4SYS_ALIAS = "moss-diarg__nemotron3__beam2__M3-diar_c0.05"  # alias dir of R4SYS (checked, not a row)
# round 6
R6SYS = "moss-asrens__cleanrover__rover3w1.5-L1"          # round-6 best (adopted round 6), anchor of round 7
R6SYS_LOSO = "moss-asrens__cleanrover__loso"              # LOSO composite of the 12-config clean-segment ROVER family
ROVER_ALT = "moss-asrens__cleanrover__rover4w2-L2"        # family member chosen in the fold that holds out 20260909-6
NEMOROVER = "moss-asrens__nemorover__loso"                # R6-C LOSO composite (Nemotron-anchored ROVER over MOSS decodes)
CHUNKLINK = "moss-chunk600-nemolink__hung"                # R6-D chunk600 re-linked by Nemotron
CHUNKLINK_C = "moss-chunk600-nemolink__hung+c0.05"
CHUNKLINK_LOSO = "moss-chunk600-nemolink__loso"           # LOSO over {link, link+c0.05} (checked, not a row)
PFBEST = "moss-pf__beam2__M3stream__A-m0__M1__none"       # pipeline factorial in-sample best cell
R6 = "Round 6: ASR-level ensembling on the round-4 system"
# rounds 7-12
R7SYS = "moss-asrens2__ovldom__B-dom80"                   # round-7 best (adopted rounds 7-11), anchor of round 12
R7SYS_LOSO = "moss-asrens2__ovldom__loso"                # LOSO picks dom80 on every fold (checked, not a row)
F3_LOSO = "moss-asrens2__f3__loso"                         # R7-A F3 CER-rank weights, LOSO composite (best R7-A family)
R12SYS = "moss-fefuse__v6-F2-w3"                            # round-12 best (adopted rounds 12-13), anchor of round 14
R12SYS_LOSO = "moss-fefuse__v6-loso-F2"                     # LOSO composite of the v6 F2 family (folds pick w2 / w3 / w3)
R12SYS_W2 = "moss-fefuse__v6-F2-w2"                         # picked on the 20260909-1 fold (checked, not a row)
# rounds 13-18
ADOPT = "moss-r18__compose-insample"                        # adopted best (both tracks, shared config), round 18
ADOPT_LOSO = "moss-r18__compose-loso"                       # composed LOSO (per fold each class's best R18 config)
R14SYS = "moss-r14a__V7-F2-w3"                              # round-14 best (adopted rounds 14-17), anchor of round 18
R14SYS_LOSO = "moss-r14a__loso-F2"                          # LOSO composite (folds pick V7-w3 / V7-w3 / V7b-w3)
R14SYS_V7B = "moss-r14a__V7b-F2-w3"                         # picked on the 20260915-6 fold (checked, not a row)
R17B = "moss-r17b__D7-w3"                                   # R17-B dom80 multi-front-end fusion (tie)
R17B_LOSO = "moss-r17b__loso"                               # D7-w3 on every fold (checked, not a row)
R17A_NEST = "moss-r17a__nested"                             # R17-A nested-greedy search, nested-LOSO composite
R17A_INS = "moss-r17a__insample"                            # R17-A in-sample optimum of the same search
FE2 = "moss-fefuse2__V7A-F2-w4"                             # R13-A resumed: V7 + FireRed-LLM + MOSS-crops voters
FE2_LOSO = "moss-fefuse2__loso-F2-V7A"                      # w4 on every fold (checked, not a row)
PF2ROVER = "moss-pf2__B-rover"                              # R15-B equal-weight pipeline ROVER {P0, P1-FR, P2, P3}
NEMOCASC = "nemo-cascade__fireredasr2"                      # P1: Nemotron segments -> FireRedASR2-AED, no MOSS
R16B = "moss-r16b__loso-P"                                  # R16-B soft attribution posterior, stage-3 LOSO composite
R13 = "Rounds 13-18: richer voters, n-best confusion networks, pipeline fusion"
FE_V8 = "moss-fefuse__v8-F2-w3"                            # + NOTSOFAR CSS voters (8 voters)
FE_V8_LOSO = "moss-fefuse__v8-loso-F2"                     # w3 on every fold (checked, not a row)
FE_F1 = "moss-fefuse__v6-F1-t2"                            # cross-front-end agreement family
FE_F1_LOSO = "moss-fefuse__v6-loso-F1"                     # t2 on every fold (checked, not a row)
FE_DALL = "moss-fefuse__v6-D-all"                          # direct replacement by voter plurality, no MOSS vote
OVLCSS = "moss-ovlcss__direct-strong-fr"                   # R11-B direct replacement from CSS streams
R7 = "Round 7: ASR ensembling extended to dominated overlapped segments"
R11 = "Round 11: CSS re-transcription of strong-overlap segments"
R12 = "Round 12: multi-front-end fusion on overlapped segments"
BEAM2 = "moss__beam2"
PREV = "moss-reattr2-beam2__split_A-raw-cos-m0.05"        # previous best, round 4 step 1
PREV_LOSO = "moss-reattr2-beam2__loso-third"
STREAM = "moss-diarg__nemotron3_stream__beam2__M3-diar_c0.05"
DZEN = "moss-diarg__diarizen_v2__best2__M2-dom-all-m0.05"
CHAIN = "moss-diarg__nemotron3__beam2__M3-then-M1"
CHAIN_LOSO = "moss-diarg__nemotron3__beam2__loso-chain-M3-then-M1"  # scored off-pool for the LOSO column
ORMAP = "moss-diarg__nemotron3__beam2__ORACLE-map"
R4 = "Round 4: beam-2 + diarization-guided relabel"

# ----------------------------------------------------------------------------- curated pool ---
# (system, group, status). status in: baseline / baseline variant / adopted / previous best / round-N best /
# ablation / LOSO composite / in-sample candidate / in-sample neighbour / negative control / negative result /
# variant / tie, not adopted / not adopted / ORACLE
POOL = [
    (MOSS, "Phase 1 baselines", "baseline"),
    ("doverlap-S1-exclusive__sensevoice__none", "Phase 1 baselines", "baseline (best cascade)"),
    ("pyannote_community1_exclusive__paraformer__none", "Phase 1 baselines", "baseline (cascade)"),
    (ADOPT, R13, "adopted"),
    (ADOPT_LOSO, R13, "LOSO composite"),
    (R14SYS, R13, "round-14 system"),
    (R14SYS_LOSO, R13, "LOSO composite"),
    (R17B, R13, "tie, not adopted"),
    (R17A_NEST, R13, "nested-greedy search composite, not adopted"),
    (R17A_INS, R13, "in-sample optimum of the search"),
    (FE2, R13, "not adopted"),
    (PF2ROVER, R13, "negative: equal-weight pipeline ROVER"),
    (NEMOCASC, R13, "MOSS-free fallback: Nemotron segments + FireRed"),
    (R16B, R13, "not adopted"),
    (R12SYS, R12, "round-12 system"),
    (R12SYS_LOSO, R12, "LOSO composite"),
    (FE_V8, R12, "alternative with NOTSOFAR CSS voters; not adopted"),
    (FE_F1, R12, "family member"),
    (FE_DALL, R12, "negative: direct replacement by voter plurality, no MOSS vote"),
    (OVLCSS, R11, "negative: CSS + single-speaker ASR replaces MOSS on strong-overlap segments"),
    (R7SYS, R7, "round-7 system"),
    (F3_LOSO, R7, "not adopted"),
    (R6SYS, R6, "round-6 system"),
    (R6SYS_LOSO, R6, "LOSO composite"),
    (ROVER_ALT, R6, "family member"),
    (NEMOROVER, R6, "null result"),
    (CHUNKLINK, R6, "re-linked chunked decode"),
    (CHUNKLINK_C, R6, "re-linked chunked decode"),
    (R4SYS, R4, "round-4 system (fallback without text steps)"),
    (R4SYS_LOSO, R4, "LOSO composite"),
    (PREV, R4, "previous best, round 4 step 1"),
    (PREV_LOSO, R4, "LOSO composite"),
    ("moss-diarg__nemotron3__best2__loso-M1", R4, "LOSO composite"),
    ("moss-diarg__nemotron3-thr__beam2__loso-ALL", R4, "LOSO composite"),
    (STREAM, R4, "tie, not adopted"),
    (DZEN, R4, "negative result"),
    (CHAIN, R4, "not adopted, failed pre-registered rule"),
    (ORMAP, R4, "ORACLE"),
    (PFBEST, "Pipeline factorial", "in-sample only; factorial-LOSO 32.58 / 32.53"),
    ("moss-reattr__split", "Round 1 ablation", "ablation"),
    ("moss-reattr__centroid-m0.05-nonovlonly", "Round 1 ablation", "ablation"),
    (R1BEST, "Round 1 ablation", "round-1 best"),
    (BEST, "Round 2 best + neighbours", "round-2 best"),
    ("moss-reattr2__split_A-raw-cos-m0.025", "Round 2 best + neighbours", "in-sample neighbour"),
    ("moss-reattr2__split_A-raw-cos-m0", "Round 2 best + neighbours", "in-sample neighbour"),
    ("moss-reattr2__loso-third", "Round 2 best + neighbours", "LOSO composite"),
    (HYBRID, "In-sample-only candidates", "in-sample candidate"),
    ("moss-vens__sel__intra-inter-max", "In-sample-only candidates", "in-sample candidate"),
    ("moss__greedy_conf", "MOSS decoding variants", "variant (= baseline)"),
    ("moss__sampleT0.7_s0", "MOSS decoding variants", "variant"),
    ("moss__sampleT0.7_s1", "MOSS decoding variants", "variant"),
    ("moss__sampleT0.7_s2", "MOSS decoding variants", "variant"),
    ("moss__chunk600", "MOSS decoding variants", "negative control"),
    (BEAM2, "MOSS decoding variants", "baseline variant"),
    ("moss__mbr", "MOSS decoding variants", "variant (MBR, 0 params)"),
    ("moss__fe-wpe10", "Front-ends x MOSS", "variant"),
    ("moss__fe-mossformer2_se48k", "Front-ends x MOSS", "negative control"),
    ("moss__fe-frcrn_se16k", "Front-ends x MOSS", "negative control"),
    ("moss__fe-ss2-linked", "Front-ends x MOSS", "negative control"),
    ("vibevoice_asr-v2", "Other E2E", "negative control"),
    ("tagspeech_asr", "Other E2E", "negative control"),
    ("moss-seg__rover4", "Fusion / local ops", "in-sample candidate"),
    ("moss-seg__rover4-loso", "Fusion / local ops", "LOSO composite"),
    ("lo-dedupe__best__loso+noop", "Fusion / local ops", "LOSO composite"),
    ("lo-ins__best__dovsv__loso+noop", "Fusion / local ops", "LOSO composite"),
    ("lo-all__best__dovsv__loso", "Fusion / local ops", "LOSO composite"),
    ("moss-hf__lex-tl-rzero-loso", "Fusion / local ops", "LOSO composite"),
]
STATUS = {s: st for s, _, st in POOL}
GROUP = {s: g for s, g, _ in POOL}
MOSS_VARIANTS = ["moss__greedy_conf", "moss__sampleT0.7_s0", "moss__sampleT0.7_s1", "moss__sampleT0.7_s2",
                 "moss__chunk600", "moss__beam2", "moss__fe-wpe10", "moss__fe-mossformer2_se48k",
                 "moss__fe-frcrn_se16k", "moss__fe-ss2-linked"]
# anchors of derived systems (for the cross-stage table and notes)
ANCHOR_OF = {"lo-dedupe__best__loso+noop": R1BEST, "lo-ins__best__dovsv__loso+noop": R1BEST,
             "lo-all__best__dovsv__loso": R1BEST, "moss-hf__lex-tl-rzero-loso": R1BEST,
             "moss-vens__sel__intra-inter-max": R1BEST, HYBRID: BEST,
             "moss-seg__rover4": MOSS, "moss-seg__rover4-loso": MOSS}
IN_SAMPLE_ONLY = ("in-sample", "not adopted")   # status prefixes excluded from the 'minus in-sample' ORACLE
# expected macro cpCER (D1, R1) from the ledger; MOSS and ADOPT are asserted, the rest are row checks
EXPECT_ASSERT = {MOSS: (38.72, 37.83), ADOPT: (31.18, 31.41)}
EXPECT_ROW = {ADOPT_LOSO: (31.21, 31.44), R14SYS: (31.27, 31.49), R14SYS_LOSO: (31.29, 31.54),
              R17B: (31.26, 31.50), R17A_NEST: (31.55, 31.77), R17A_INS: (31.19, 31.30), FE2: (31.22, 31.55),
              PF2ROVER: (39.24, 37.68), NEMOCASC: (39.27, 37.35), R16B: (32.80, 31.40),
              R12SYS: (31.30, 31.62), R12SYS_LOSO: (31.43, 31.74), R7SYS: (31.81, 31.99), FE_V8: (31.28, 31.73), FE_F1: (31.44, 31.76),
              FE_DALL: (32.97, 33.39), OVLCSS: (32.78, 32.99), F3_LOSO: (32.28, 32.19), R6SYS: (32.19, 32.13),
              R4SYS: (32.44, 32.33), R6SYS_LOSO: (32.22, 32.22), ROVER_ALT: (32.16, 32.21),
              NEMOROVER: (32.45, 32.29), CHUNKLINK: (37.44, 34.90), CHUNKLINK_C: (34.50, 32.96),
              PFBEST: (32.83, 30.96), BEST: (34.19, 36.46), BEAM2: (38.44, 37.56), PREV: (34.09, 35.84), PREV_LOSO: (34.53, 36.09),
              "moss-diarg__nemotron3__best2__loso-M1": (33.09, 32.27),
              "moss-diarg__nemotron3-thr__beam2__loso-ALL": (32.56, 32.61), STREAM: (32.13, 32.36),
              DZEN: (33.48, 36.38), CHAIN: (32.90, 30.95)}


# ------------------------------------------------------------------------------- LOSO lookup ---
def _csv(path):
    p = P2 / path
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _row(path, **kv):
    for r in _csv(path):
        if all(r.get(k) == v for k, v in kv.items()):
            return r
    return None


def loso_info(own):
    """system -> {dev: (value or None, label)}. own = {(system, dev): macro cpCER} from this run."""
    out = {}
    nopar = "= in-sample (0 tuned params)"
    for s in (MOSS, "moss__greedy_conf", "moss-reattr__split", "moss__mbr", BEAM2):
        out[s] = {d: (own.get((s, d)), nopar) for d in DEVICES}
    for s, _, st in POOL:
        if st == "LOSO composite":
            out[s] = {d: (own.get((s, d)), "own score (LOSO composite)") for d in DEVICES}
        if st == "ORACLE":
            out[s] = {d: (None, "ORACLE (uses the reference)") for d in DEVICES}
    # rounds 13-18
    if (ADOPT_LOSO, "D1") in own:
        out[ADOPT] = {d: (own[(ADOPT_LOSO, d)], f"= {ADOPT_LOSO} (composed LOSO; CD-CN-n3 on the 20260915-6 fold)")
                      for d in DEVICES}
    if (R14SYS_LOSO, "D1") in own:
        out[R14SYS] = {d: (own[(R14SYS_LOSO, d)], f"= {R14SYS_LOSO} (family LOSO; V7b-w3 on the 20260915-6 fold)")
                       for d in DEVICES}
    if (R17B_LOSO, "D1") in own:
        out[R17B] = {d: (own[(R17B_LOSO, d)], f"= {R17B_LOSO} (LOSO picks this config on every fold)")
                     for d in DEVICES}
    if (FE2_LOSO, "D1") in own:
        out[FE2] = {d: (own[(FE2_LOSO, d)], f"= {FE2_LOSO} (LOSO picks this config on every fold)")
                    for d in DEVICES}
    out[R17A_NEST] = {d: (own.get((R17A_NEST, d)), "own score (nested LOSO composite)") for d in DEVICES}
    out[R16B] = {d: (own.get((R16B, d)), "own score (LOSO composite, stage 3)") for d in DEVICES}
    if (R17A_NEST, "D1") in own:
        out[R17A_INS] = {d: (None, f"in-sample only (nested LOSO {own[(R17A_NEST, d)]:.2f})") for d in DEVICES}
    for s in (PF2ROVER, NEMOCASC):
        out[s] = {d: (own.get((s, d)), nopar) for d in DEVICES}
    # rounds 7-12
    if (R12SYS_LOSO, "D1") in own:
        out[R12SYS] = {d: (own[(R12SYS_LOSO, d)], f"= {R12SYS_LOSO} (family LOSO; F2-w2 on the 20260909-1 fold)")
                      for d in DEVICES}
    if (FE_V8_LOSO, "D1") in own:
        out[FE_V8] = {d: (own[(FE_V8_LOSO, d)], f"= {FE_V8_LOSO} (LOSO picks this config on every fold)")
                      for d in DEVICES}
    if (FE_F1_LOSO, "D1") in own:
        out[FE_F1] = {d: (own[(FE_F1_LOSO, d)], f"= {FE_F1_LOSO} (LOSO picks this config on every fold)")
                      for d in DEVICES}
    if (R7SYS_LOSO, "D1") in own:
        out[R7SYS] = {d: (own[(R7SYS_LOSO, d)], f"= {R7SYS_LOSO} (LOSO picks dom80 on every fold)")
                      for d in DEVICES}
    for s in (FE_DALL, OVLCSS):
        out[s] = {d: (own.get((s, d)), nopar) for d in DEVICES}
    # round 6
    if (R6SYS_LOSO, "D1") in own:
        out[R6SYS] = {d: (own[(R6SYS_LOSO, d)], f"= {R6SYS_LOSO} (family LOSO; rover4w2-L2 on the 20260909-6 fold)")
                      for d in DEVICES}
        out[ROVER_ALT] = {d: (own[(R6SYS_LOSO, d)], f"grid member; family LOSO (= {R6SYS_LOSO})") for d in DEVICES}
    if (NEMOROVER, "D1") in own:
        out[NEMOROVER] = {d: (own[(NEMOROVER, d)], "own score (LOSO composite, 36 configs)") for d in DEVICES}
    if (CHUNKLINK_LOSO, "D1") in own:
        out[CHUNKLINK_C] = {d: (own[(CHUNKLINK_LOSO, d)], f"= {CHUNKLINK_LOSO} (picked on every fold)")
                            for d in DEVICES}
        out[CHUNKLINK] = {d: (None, "not selected (LOSO over {link, link+c0.05} picks +c0.05)") for d in DEVICES}
    r = _row("pipeline_factorial/loso.csv", family="FACTORIAL (all 280)")
    if r:
        out[PFBEST] = {d: (None, f"in-sample only (factorial-LOSO {float(r[f'LOSO {d}']):.2f})") for d in DEVICES}
    # round 4
    if (R4SYS_LOSO, "D1") in own:
        out[R4SYS] = {d: (own[(R4SYS_LOSO, d)], f"= {R4SYS_LOSO} (LOSO picks this config on every fold)")
                      for d in DEVICES}
    if (PREV_LOSO, "D1") in own:
        out[PREV] = {d: (own[(PREV_LOSO, d)], f"= {PREV_LOSO} (margin LOSO)") for d in DEVICES}
    r = _row("diar_guided/runs/nemotron3_stream__moss__beam2/loso_cv.csv", anchor="beam2", family="M3")
    if r:
        out[STREAM] = {d: (float(r[f"LOSO_{d}"]), "diar_guided/runs/nemotron3_stream__moss__beam2/loso_cv.csv M3")
                       for d in DEVICES}
    r = _row("diar_guided/runs/diarizen_v2__moss__beam2/loso_cv.csv", anchor="best2", family="M2")
    if r:
        out[DZEN] = {d: (float(r[f"LOSO_{d}"]), "diar_guided/runs/diarizen_v2__moss__beam2/loso_cv.csv best2 M2")
                     for d in DEVICES}
    if (CHAIN_LOSO, "D1") in own:
        out[CHAIN] = {d: (own[(CHAIN_LOSO, d)], f"= {CHAIN_LOSO} (scored here, not a row)") for d in DEVICES}
    r = _row("reattribute/loso_cv.csv", family="centroid-nonovlonly", device="D1")
    r2 = _row("reattribute/loso_cv.csv", family="centroid-nonovlonly", device="R1")
    if r and r2:
        out["moss-reattr__centroid-m0.05-nonovlonly"] = {
            "D1": (float(r["CV_cpCER"]), "reattribute/loso_cv.csv (per-device)"),
            "R1": (float(r2["CV_cpCER"]), "reattribute/loso_cv.csv (per-device)")}
    r = _row("reattribute_sens/loso_cv.csv", family="a: margin, ERes2NetV2")
    if r:
        out[R1BEST] = {d: (float(r[f"LOSO_{d}"]), "reattribute_sens/loso_cv.csv (shared params)") for d in DEVICES}
    r = _row("reattr2/loso_cv.csv", family="third")
    if r:
        out[BEST] = {d: (float(r[f"LOSO_{d}"]), "reattr2/loso_cv.csv family 'third' (margin LOSO)") for d in DEVICES}
        for s in ("moss-reattr2__split_A-raw-cos-m0.025", "moss-reattr2__split_A-raw-cos-m0"):
            out[s] = {d: (float(r[f"LOSO_{d}"]), "grid member; family LOSO (= best's)") for d in DEVICES}
    r = _row("reattr3/loso_cv.csv", family="A:c-hybrid")
    if r:
        out[HYBRID] = {d: (None, f"in-sample only (family LOSO {float(r[f'LOSO_{d}']):.2f})") for d in DEVICES}
    r = _row("moss_variant_ens/loso.csv", loso_family="LOSO:selection-criterion")
    if r:
        out["moss-vens__sel__intra-inter-max"] = {
            d: (None, f"in-sample only (LOSO over criteria {float(r[f'{d}_LOSO']):.2f})") for d in DEVICES}
    if ("moss-seg__rover4-loso", "D1") in own:
        out["moss-seg__rover4"] = {d: (None, f"in-sample only (LOSO {own[('moss-seg__rover4-loso', d)]:.2f})")
                                   for d in DEVICES}
    return out


# ---------------------------------------------------------------------------- per-recording ---
def _sha(p: Path):
    return hashlib.sha1(p.read_bytes()).hexdigest()


def coverage(ref, hyps, assign):
    by_ref = defaultdict(list)
    for u in ref:
        by_ref[u.speaker].append((u.start, u.end))
    by_hyp = defaultdict(list)
    for h in hyps:
        by_hyp[h.speaker].append((h.start, h.end))
    H_any = union([(h.start, h.end) for h in hyps])
    H = {k: union(v) for k, v in by_hyp.items()}
    R = {k: union(v) for k, v in by_ref.items()}
    rows = []
    for r, Rr in R.items():
        others = union([iv for k, v in R.items() if k != r for iv in v])
        O = _inter(Rr, others)
        N = _diff(Rr, others)
        hm = H.get(assign.get(r)) or []
        lo, ln = _len(O), _len(N)
        rows.append(dict(ref_spk=r, hyp_spk=assign.get(r), ref_s=_len(Rr), ovl_s=lo, nonovl_s=ln,
                         ovl_cov_mapped=intersect_len(O, hm) / lo if lo else math.nan,
                         ovl_cov_any=intersect_len(O, H_any) / lo if lo else math.nan,
                         nonovl_cov_mapped=intersect_len(N, hm) / ln if ln else math.nan,
                         nonovl_cov_any=intersect_len(N, H_any) / ln if ln else math.nan))
    return rows


def _len(iv):
    return sum(b - a for a, b in iv)


def _inter(A, B):
    out, i, j = [], 0, 0
    while i < len(A) and j < len(B):
        lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if hi > lo:
            out.append([lo, hi])
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return out


def _diff(A, B):
    out = []
    for a, b in A:
        cur = a
        for x, y in B:
            if y <= cur:
                continue
            if x >= b:
                break
            if x > cur:
                out.append([cur, x])
            cur = max(cur, y)
            if cur >= b:
                break
        if cur < b:
            out.append([cur, b])
    return out


def sanity(hyps):
    """Same-speaker self-overlap (count of segments starting before the speaker's running end, total
    double-covered seconds = sum(dur) - |union|), duplicate (speaker, start, end, text) rows,
    non-positive durations."""
    by = defaultdict(list)
    for h in hyps:
        by[h.speaker].append((h.start, h.end))
    n_ov, sec = 0, 0.0
    for v in by.values():
        v.sort()
        run = -1e9
        for a, b in v:
            if a < run - 1e-6:
                n_ov += 1
            run = max(run, b)
        sec += sum(max(0.0, b - a) for a, b in v) - _len(union(v))
    keys = [(h.speaker, round(h.start, 3), round(h.end, 3), h.text or "") for h in hyps]
    return dict(self_ovl_segs=n_ov, self_ovl_s=round(sec, 3), dup_rows=len(keys) - len(set(keys)),
                nonpos_dur=sum(1 for h in hyps if h.end <= h.start),
                empty_text=sum(1 for h in hyps if not tokenize(h.text or "")))


def score_task(args):
    system, key, force = args
    hp, rp = HYPS_ROOT / system / f"{key}.jsonl", REF_DIR / f"{key}.jsonl"
    fp = f"{SCORER_VERSION}|{_sha(hp)}|{_sha(rp)}"
    cp = CACHE / system / f"{key}.json"
    if cp.exists() and not force:
        try:
            c = json.loads(cp.read_text("utf-8"))
            if c.get("_fp") == fp:
                return c
        except Exception:
            pass
    ref, hyps = read_jsonl(rp), read_jsonl(hp)
    if len({h.speaker for h in hyps}) > 20:
        m = _score_many(ref, hyps)
    else:
        m = score_hyps(ref, hyps)
    m["cp_err"] = m["cpCER_sub"] + m["cpCER_ins"] + m["cpCER_del"]
    m["hyp_chars"] = sum(len(tokenize(h.text or "")) for h in hyps)
    m["cov_rows"] = coverage(ref, hyps, m["speaker_assignment"])
    m["sanity"] = sanity(hyps)
    m.update(system=system, recording=key, session=key.split("_")[0], device=key.split("_")[1], _fp=fp)
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps(m, ensure_ascii=False, default=str), "utf-8")
    return m


def _score_many(ref_h, hyps):
    from mtasr.ensemble.fusion import cpcer_hungarian
    ref = [h.to_utterance() for h in ref_h]
    segs = [h.to_segment() for h in hyps]
    cp = cpcer_hungarian(ref, segs)
    n_ref, n_hyp = len({u.speaker for u in ref}), len({s.speaker for s in segs})
    rc = EV.compute_cer(ref, [])["ref_chars"]
    m = dict(cp, ref_chars=rc, n_ref_spk=n_ref, n_hyp_spk=n_hyp, spk_count_err=n_hyp - n_ref,
             abs_spk_count_err=abs(n_hyp - n_ref), cpcer_backend="hungarian(>20 spk)", tcpCER=math.nan)
    for k in ("sub", "ins", "del"):
        m[f"cpCER_{k}_rate"] = cp[f"cpCER_{k}"] / rc
    m.update({k: v for k, v in EV.compute_cer(ref, segs).items() if k != "ref_chars"})
    m.update(EV.compute_der(ref, segs))
    m.update(EV.compute_cer_overlap(ref, segs))
    return m


# ------------------------------------------------------------------------------- cost lookup ---
COST_NOTE = {
    "moss-reattr__split": "MOSS + ERes2NetV2 seg. embeddings (GPU ~2 min, ≤5 GB) + CPU s",
    "moss-reattr__centroid-m0.05-nonovlonly": "MOSS + ERes2NetV2 seg. embeddings + CPU s",
    R1BEST: "MOSS + ERes2NetV2 seg. embeddings + CPU s",
    BEST: "MOSS + ERes2NetV2 + ERes2Net-aug embeddings (GPU ~2.5 min, ≤3 GB) + CPU s",
    "moss-reattr2__split_A-raw-cos-m0.025": "as round-2 best",
    "moss-reattr2__split_A-raw-cos-m0": "as round-2 best",
    "moss-reattr2__loso-third": "as round-2 best",
    HYBRID: "as round-2 best",
    R4SYS: "MOSS beam-2 (63 GPU-min) + Nemotron-3-Diarization offline (0.2 GPU-min) + ERes2Net-aug emb. + CPU s",
    "moss-diarg__nemotron3__beam2__loso-M3": "as round-4 system",
    R6SYS: "round-4 system + FireRedASR2-AED + Qwen3-ASR-1.7B on its clean segments + CPU char-ROVER",
    R7SYS: "round-6 system + FR/QW on Nemotron-dominated (≥ 80 %) overlapped segments + CPU char-ROVER",
    F3_LOSO: "round-6 system + SenseVoice + SA voter + CPU",
    ADOPT: "round-14 system + FireRed b5n5 / Qwen3 b5n5 n-best decodes on every crop (~+40 GPU-min / 6 rec.) + CPU CN vote",
    ADOPT_LOSO: "as adopted best",
    R14SYS: "round-12 system + VibeVoice-ASR whole-file decode (8B, 22 GPU-min / 6 rec., 19.5 GB) + CPU",
    R14SYS_LOSO: "as round-14 system",
    R17B: "round-14 system + TSE / separation on dom80 segments + FR/QW on 3 views (~11 GPU-min) + CPU",
    R17A_NEST: "round-14 system + all R13-R15 voters (FireRed-LLM, P1 cascade, P2, CSS, Step-Audio-2) + CPU search",
    R17A_INS: "as nested-greedy composite",
    FE2: "round-14 system + FireRed-LLM on 3 views + MOSS on TSE / sep crops + CPU",
    PF2ROVER: "round-14 system + P1 Nemotron cascade + chunk600 re-linked + VibeVoice + CPU",
    NEMOCASC: "Nemotron-3-Diarization offline + FireRedASR2-AED on its segments (no MOSS)",
    R16B: "round-4 system inputs + soft posterior (CPU)",
    R12SYS: "round-7 system + TSE / separation front-ends on overlapped segments + FR/QW on 3 views each + CPU ROVER (~1 min)",
    R12SYS_LOSO: "as round-12 system",
    FE_V8: "as round-12 system + NOTSOFAR-1 single-channel CSS (0.3 GB, ~20 s / rec.) + FR/QW on the CSS streams",
    FE_F1: "as round-12 system",
    FE_DALL: "as round-12 system",
    OVLCSS: "round-7 system + NOTSOFAR-1 CSS + FireRedASR2-AED on the chosen stream",
    R6SYS_LOSO: "as adopted best (+ SenseVoice for the 4-way configs)",
    ROVER_ALT: "as adopted best + SenseVoice",
    NEMOROVER: "round-4 system + 12 further MOSS decodes (seeds / front-end views) + Nemotron + CPU",
    CHUNKLINK: "MOSS chunk600 pass + Nemotron offline + CPU",
    CHUNKLINK_C: "MOSS chunk600 pass + Nemotron offline + ERes2Net-aug emb. + CPU",
    PFBEST: "MOSS beam-2 + Nemotron streaming + ERes2Net-aug emb. + CPU",
    PREV: "MOSS beam-2 (63 GPU-min) + ERes2Net-aug/ERes2NetV2 embeddings + CPU s",
    "moss-reattr2-beam2__loso-third": "as previous best",
    "moss-diarg__nemotron3__best2__loso-M1": "previous best + Nemotron offline + CPU",
    "moss-diarg__nemotron3-thr__beam2__loso-ALL": "as round-4 system (3 posterior thresholds)",
    STREAM: "as round-4 system, Nemotron streaming (9 GPU-min) instead of offline",
    DZEN: "previous best + DiariZen (10 GPU-min, 3 GB) + masked embeddings (16 GPU-min)",
    CHAIN: "as round-4 system + CPU",
    ORMAP: "as round-4 system (uses the reference)",
    "moss-vens__sel__intra-inter-max": "4 MOSS passes (greedy + 3 samples) + embeddings",
    "moss__mbr": "5 MOSS passes + CPU",
    "moss-seg__rover4": "MOSS + 3 segment ASRs (GPU 35 min, Whisper 29 min)",
    "moss-seg__rover4-loso": "MOSS + 3 segment ASRs (GPU 35 min, Whisper 29 min)",
    "lo-dedupe__best__loso+noop": "round-1 best + CPU",
    "lo-ins__best__dovsv__loso+noop": "round-1 best + DOVER-Lap/SenseVoice cascade + CPU",
    "lo-all__best__dovsv__loso": "round-1 best + DOVER-Lap/SenseVoice cascade + CPU",
    "moss-hf__lex-tl-rzero-loso": "round-1 best + CPU",
    "moss__fe-wpe10": "WPE (CPU) + MOSS pass",
    "moss__fe-mossformer2_se48k": "MF2-SE48k (GPU 21 min) + MOSS pass",
    "moss__fe-frcrn_se16k": "FRCRN (GPU 7 min) + MOSS pass",
    "moss__fe-ss2-linked": "MossFormer2 SS + 2 MOSS passes per rec.",
}


def cost(system):
    """(GPU wall minutes summed over the 6 recordings, peak GB) from run_meta, else (None, None)."""
    R = ROOT / "results"
    cands = [R / system / "run_meta.json"]
    for name in (system, f"{system}__e2e"):
        cands += [R / name / k / "run_meta.json" for k in recordings()]
    if system == MOSS:
        cands += [R / "moss_transcribe_diarize__e2e" / k / "run_meta.json" for k in recordings()]
    wall, peak, n = 0.0, 0.0, 0
    p0 = cands[0]
    if p0.exists():
        d = json.loads(p0.read_text("utf-8"))
        for f in (d.get("files") or {}).values():
            wall += f.get("wall_time_s") or 0
            peak = max(peak, f.get("peak_vram_gb") or 0)
            n += 1
    if not n:
        seen = set()
        for p in cands[1:]:
            if p.exists() and p.parent.name not in seen:
                d = json.loads(p.read_text("utf-8"))
                w = d.get("wall_time_s") or d.get("time_total_s")
                if w is None:
                    continue
                seen.add(p.parent.name)
                wall += w
                peak = max(peak, d.get("peak_vram_gb") or 0)
                n += 1
    if not n:
        return None, None, 0
    return wall / 60, (peak or None), n


# ---------------------------------------------------------------------------------- report ----
def pct(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else 100 * x


def nanmean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(v) / len(v) if v else math.nan


def rec_row(m):
    cov = m["cov_rows"]
    ov = [c for c in cov if c["ovl_s"] >= MIN_COV_S]
    nv = [c for c in cov if c["nonovl_s"] >= MIN_COV_S]
    return dict(
        system=m["system"], device=m["device"], session=m["session"], recording=m["recording"],
        cpCER=pct(m["cpCER"]), cp_err=m["cp_err"], ref_chars=m["ref_chars"],
        S=pct(m["cpCER_sub_rate"]), I=pct(m["cpCER_ins_rate"]), D=pct(m["cpCER_del_rate"]),
        DER=pct(m.get("DER")), miss=pct(m.get("miss")), FA=pct(m.get("FA")), conf=pct(m.get("confusion")),
        n_hyp_spk=m["n_hyp_spk"], n_ref_spk=m["n_ref_spk"], spk_err=m["n_hyp_spk"] - m["n_ref_spk"],
        CER=pct(m.get("CER")), CER_ovl=pct(m.get("CER_ovl")), CER_nonovl=pct(m.get("CER_nonovl")),
        tcpCER=pct(m.get("tcpCER")), hyp_ref_char_ratio=m["hyp_chars"] / m["ref_chars"],
        ovl_cov_mapped_mean=pct(nanmean([c["ovl_cov_mapped"] for c in ov])),
        ovl_cov_mapped_min=pct(min((c["ovl_cov_mapped"] for c in ov), default=math.nan)),
        ovl_cov_any_mean=pct(nanmean([c["ovl_cov_any"] for c in ov])),
        ovl_cov_any_min=pct(min((c["ovl_cov_any"] for c in ov), default=math.nan)),
        nonovl_cov_mapped_mean=pct(nanmean([c["nonovl_cov_mapped"] for c in nv])),
        nonovl_cov_mapped_min=pct(min((c["nonovl_cov_mapped"] for c in nv), default=math.nan)),
        nonovl_cov_any_mean=pct(nanmean([c["nonovl_cov_any"] for c in nv])),
        nonovl_cov_any_min=pct(min((c["nonovl_cov_any"] for c in nv), default=math.nan)),
        worst_ovl_spk=min(ov, key=lambda c: c["ovl_cov_mapped"])["ref_spk"] if ov else None,
        **{f"san_{k}": v for k, v in m["sanity"].items()})


AGG_MEAN = ["cpCER", "S", "I", "D", "DER", "miss", "FA", "conf", "n_hyp_spk", "n_ref_spk", "spk_err", "CER",
            "CER_ovl", "CER_nonovl", "tcpCER", "hyp_ref_char_ratio", "ovl_cov_mapped_mean", "ovl_cov_mapped_min",
            "ovl_cov_any_mean", "ovl_cov_any_min", "nonovl_cov_mapped_mean", "nonovl_cov_mapped_min",
            "nonovl_cov_any_mean", "nonovl_cov_any_min"]


def device_agg(rows):
    """rows: the 3 recordings of one (system, device) -> macro means + micro cpCER + MAE spk count."""
    a = {k: nanmean([r[k] for r in rows]) for k in AGG_MEAN}
    a["micro_cpCER"] = 100 * sum(r["cp_err"] for r in rows) / sum(r["ref_chars"] for r in rows)
    a["abs_spk_err"] = nanmean([abs(r["spk_err"]) for r in rows])
    a["n_rec"] = len(rows)
    return a


def f2(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def tbl(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def short(s):
    return (s.replace("moss-reattr2__split_A-raw-cos-", "best-").replace("moss-diarg__", "diarg:")
             .replace("moss-reattr2-beam2__split_A-raw-cos-", "best2-").replace("moss-asrens__", "asrens:").replace("moss-asrens2__", "asrens2:")
             .replace("moss-fefuse__", "fefuse:").replace("moss-fefuse2__", "fefuse2:").replace("moss-r18__", "r18:")
             .replace("moss-r17a__", "r17a:").replace("moss-r17b__", "r17b:").replace("moss-r14a__", "r14a:")
             .replace("moss-r16b__", "r16b:").replace("moss-pf2__", "pf2:"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="ignore the score cache")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)

    present, skipped = [], []
    for s, _, _ in POOL:
        have = [k for k in recordings() if (HYPS_ROOT / s / f"{k}.jsonl").exists()]
        (present if len(have) == 6 else skipped).append(s if len(have) == 6 else (s, len(have)))
    for s, n in skipped:
        print(f"[final] SKIP {s}: {n}/6 recordings present")
    # off-pool systems scored only for checks / the LOSO column (not rows)
    extra = [s for s in (R4SYS_ALIAS, CHAIN_LOSO, CHUNKLINK_LOSO, R7SYS_LOSO, R12SYS_W2, FE_V8_LOSO, FE_F1_LOSO,
                         R14SYS_V7B, R17B_LOSO, FE2_LOSO)
             if all((HYPS_ROOT / s / f"{k}.jsonl").exists() for k in recordings())]
    tasks = [(s, k, a.force) for s in present + extra for k in recordings()]
    with ProcessPoolExecutor(a.jobs) as ex:
        ms_all = list(ex.map(score_task, tasks))
    ms = [m for m in ms_all if m["system"] in set(present)]
    X = {(m["system"], m["recording"]): rec_row(m) for m in ms_all if m["system"] in extra}
    # reference self-check (normalisation / dedup assumptions apply to the reference too)
    ref_san = {k: sanity(read_jsonl(REF_DIR / f"{k}.jsonl")) for k in recordings()}

    rr = [rec_row(m) for m in ms]
    R = {(r["system"], r["recording"]): r for r in rr}
    A = {}
    for s in present:
        for d in DEVICES:
            A[(s, d)] = device_agg([R[(s, f"{x}_{d}")] for x in SESSIONS])

    # ---- consistency checks
    for s in extra:
        for d in DEVICES:
            A[(s, d)] = device_agg([X[(s, f"{x}_{d}")] for x in SESSIONS])
    checks, mismatches = [], []
    for s, (e1, e2) in EXPECT_ASSERT.items():
        g1, g2 = A[(s, "D1")]["cpCER"], A[(s, "R1")]["cpCER"]
        ok = abs(g1 - e1) < 0.005 and abs(g2 - e2) < 0.005
        line = (f"[check] {s}: macro cpCER D1 {g1:.4f} (expect {e1}) R1 {g2:.4f} (expect {e2}) -> "
                f"{'OK' if ok else 'MISMATCH'} (asserted)")
        print(line)
        checks.append(line)
        assert ok, line
    for s, (e1, e2) in EXPECT_ROW.items():
        if s not in present:
            line = f"[check] {s}: not present -> SKIPPED"
        else:
            g1, g2 = A[(s, "D1")]["cpCER"], A[(s, "R1")]["cpCER"]
            ok = abs(g1 - e1) <= 0.01 and abs(g2 - e2) <= 0.01
            line = (f"[check] {s}: macro cpCER D1 {g1:.4f} (expect {e1}) R1 {g2:.4f} (expect {e2}) -> "
                    f"{'OK' if ok else 'MISMATCH'} (row check, tol 0.01)")
            if not ok:
                mismatches.append(line)
        print(line)
        checks.append(line)
    # identity checks, per recording: (system, other, recordings)
    s6 = [k for k in recordings() if k.startswith("20260909-6")]
    s1 = [k for k in recordings() if k.startswith("20260909-1")]
    s15 = [k for k in recordings() if k.startswith("20260915-6")]
    ident = [(R4SYS, R4SYS_LOSO, recordings()), (R4SYS, R4SYS_ALIAS, recordings()),
             (CHUNKLINK_C, CHUNKLINK_LOSO, recordings()),
             (R6SYS, R6SYS_LOSO, [k for k in recordings() if k not in s6]), (ROVER_ALT, R6SYS_LOSO, s6),
             (R7SYS, R7SYS_LOSO, recordings()), (FE_V8, FE_V8_LOSO, recordings()), (FE_F1, FE_F1_LOSO, recordings()),
             (R12SYS, R12SYS_LOSO, [k for k in recordings() if k not in s1]), (R12SYS_W2, R12SYS_LOSO, s1),
             (R14SYS, R14SYS_LOSO, [k for k in recordings() if k not in s15]), (R14SYS_V7B, R14SYS_LOSO, s15),
             (R17B, R17B_LOSO, recordings()), (FE2, FE2_LOSO, recordings()),
             (ADOPT, ADOPT_LOSO, [k for k in recordings() if k not in s15])]
    for sysn, other, keys in ident:
        src = R if other in present else X
        srcs = R if sysn in present else X
        if not all((sysn, k) in srcs for k in keys) or not all((other, k) in src for k in keys):
            line = f"[check] {sysn} vs {other}: not present -> SKIPPED"
            print(line)
            checks.append(line)
            continue
        dmax = max(abs(srcs[(sysn, k)]["cpCER"] - src[(other, k)]["cpCER"]) for k in keys)
        ok = dmax < 1e-9
        scope = "all 6 recordings" if len(keys) == 6 else ", ".join(keys)
        line = (f"[check] {sysn} vs {other} ({scope}): max per-recording |Δ cpCER| = {dmax:.2e} -> "
                f"{'IDENTICAL' if ok else 'DIFFERENT'}")
        print(line)
        checks.append(line)
        assert ok, line
    # the text steps (clean-segment ROVER, dom80 extension, front-end fusion) change text only: speaker labels /
    # times unchanged -> DER and speaker counts identical per recording to their anchor (asserted along the chain)
    for sysn, anc, must in [(R6SYS, R4SYS, True), (R7SYS, R6SYS, True), (R12SYS, R7SYS, True), (R14SYS, R7SYS, True),
                            (ADOPT, R7SYS, True), (ADOPT_LOSO, R7SYS, True), (R17B, R7SYS, False),
                            (R17A_NEST, R7SYS, False), (R17A_INS, R7SYS, False), (FE2, R7SYS, False),
                            (FE_V8, R7SYS, False),
                            (FE_F1, R7SYS, False), (FE_DALL, R7SYS, False), (OVLCSS, R7SYS, False)]:
        if sysn not in present or anc not in present:
            continue
        dder = max(abs(R[(sysn, k)]["DER"] - R[(anc, k)]["DER"]) for k in recordings())
        dspk = max(abs(R[(sysn, k)]["n_hyp_spk"] - R[(anc, k)]["n_hyp_spk"]) for k in recordings())
        ok = dder < 1e-9 and dspk == 0
        line = (f"[check] {sysn} vs {anc}: max per-recording |Δ DER| = {dder:.2e}, |Δ n_hyp_spk| = {dspk} -> "
                f"{'TEXT-ONLY CHANGE' if ok else 'LABELS DIFFER'}" + ("" if must else " (informational)"))
        print(line)
        checks.append(line)
        if must:
            assert ok, line
    # micro vs. macro self-consistency: per recording cp_err / ref_chars == cpCER
    for r in rr:
        assert abs(100 * r["cp_err"] / r["ref_chars"] - r["cpCER"]) < 1e-6, (r["system"], r["recording"])
        assert abs(r["S"] + r["I"] + r["D"] - r["cpCER"]) < 1e-6, (r["system"], r["recording"])
    checks.append("[check] per recording: (S+I+D)/ref_chars == cpCER and cp_err/ref_chars == cpCER for every row: OK")
    print(checks[-1])

    own = {(s, d): A[(s, d)]["cpCER"] for s in present + extra for d in DEVICES}
    L = loso_info(own)

    # ---- CSVs
    cols = list(rr[0].keys())
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["row"] + cols + ["micro_cpCER", "abs_spk_err", "status", "group",
                                                          "LOSO_cpCER", "LOSO_note"])
        w.writeheader()
        for s in present:
            for d in DEVICES:
                for x in SESSIONS:
                    w.writerow({"row": "recording", **R[(s, f"{x}_{d}")], "status": STATUS[s], "group": GROUP[s]})
                ag = A[(s, d)]
                lv, ln = L.get(s, {}).get(d, (None, "—"))
                w.writerow({"row": "device_macro", "system": s, "device": d, "session": "MEAN",
                            **{k: ag[k] for k in AGG_MEAN}, "micro_cpCER": ag["micro_cpCER"],
                            "abs_spk_err": ag["abs_spk_err"], "status": STATUS[s], "group": GROUP[s],
                            "LOSO_cpCER": lv, "LOSO_note": ln})
    with open(OUT / "coverage.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "recording", "ref_spk", "hyp_spk_mapped", "ref_s", "ovl_s", "nonovl_s",
                    "ovl_cov_mapped_%", "ovl_cov_any_%", "nonovl_cov_mapped_%", "nonovl_cov_any_%"])
        for m in ms:
            for c in m["cov_rows"]:
                w.writerow([m["system"], m["recording"], c["ref_spk"], c["hyp_spk"], f"{c['ref_s']:.2f}",
                            f"{c['ovl_s']:.2f}", f"{c['nonovl_s']:.2f}"] +
                           [f2(pct(c[k])) for k in ("ovl_cov_mapped", "ovl_cov_any", "nonovl_cov_mapped",
                                                    "nonovl_cov_any")])
    with open(OUT / "sanity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = ["self_ovl_segs", "self_ovl_s", "dup_rows", "nonpos_dur", "empty_text"]
        w.writerow(["system", "recording"] + keys)
        for k, v in ref_san.items():
            w.writerow(["reference", k] + [v[x] for x in keys])
        for m in ms:
            w.writerow([m["system"], m["recording"]] + [m["sanity"][x] for x in keys])

    # ---- markdown
    md = ["# Phase 2 final metrics — curated pool (dev set, EAR-1, 3 sessions × D1/R1)", "",
          "Generated by `scripts/phase2_final_report.py` (idempotent; per-(system, recording) cache in "
          "`results/phase2/final/cache/`). Scorer: `mtasr.ensemble.score.score_hyps` (meeteval cpWER on "
          "normalised characters; DER collar 0.25, overlap scored). All rates in %. **macro** = unweighted "
          "mean over the 3 sessions (the ledger metric); **micro** = Σ errors / Σ reference chars over the "
          "device's 3 recordings. D1 and R1 are independent tracks. Every number here is on the same 3 dev "
          "sessions that were used for development; the only held-out evidence is leave-one-session-out "
          "(LOSO) parameter selection.", ""]
    hl_idx = len(md)   # headline paragraph inserted here once the ORACLE pool number is known
    md += ["Consistency checks:", ""] + [f"- `{c}`" for c in checks] + [""]
    if mismatches:
        md += ["**Row-check mismatches (> 0.01 pp vs the ledger value; expectation left unchanged):**", ""] + \
              [f"- `{c}`" for c in mismatches] + [""]
    if skipped:
        md += ["**Skipped (not all 6 recordings present at run time):** " +
               ", ".join(f"`{s}` ({n}/6)" for s, n in skipped) + ".", ""]
    md += ["Status legend:", "",
           "- *baseline* / *baseline (cascade)*: Phase 1 systems. *baseline variant*: MOSS with beam-2 decoding "
           "(0 tuned params), the anchor of the round-4 systems.",
           f"- *adopted*: current best, both tracks, one shared config (`{ADOPT}`, round 18): the round-14 system "
           f"`{R14SYS}` with each FireRedASR2-AED / Qwen3-ASR voter's 1-best replaced by its 5-best list (FireRed beam 5, "
           "Qwen3 beam 5) cast as a confusion network: every hypothesis j of a voter's list is star-aligned to the MOSS "
           "characters and votes with weight w_v·π_j (π = posterior within the list), on both text classes — CD (clean "
           "+ dom80, 1,061 segments, MOSS weight 1.5, FR + QW) and S (1,238 overlapped segments, MOSS weight 3, FR / QW × "
           "raw / TSE / sep, VibeVoice 1-best weight 1). Speaker labels and segment times are the round-4 system's. "
           f"*LOSO composite* `{ADOPT_LOSO}`: per fold each class's best of its 5 R18 configs (CN-n5 on both classes "
           "except CD CN-n3 in the fold that holds out 20260915-6).",
           f"- *round-14 system*: adopted rounds 14–17 (`{R14SYS}`): the round-12 rule on S with VibeVoice-ASR as a "
           "7th voter (weight 1; abstains where no same-speaker VibeVoice segment exists, 43 % of S), MOSS weight 3.",
           f"- *round-12 system*: adopted rounds 12–13 (`{R12SYS}`, round 12: the round-7 system "
           f"`{R7SYS}` plus cross-front-end fusion on the remaining overlapped segments ≥ 1 s (1,238 extracted "
           "segments): FireRedASR2-AED and Qwen3-ASR each transcribe three views of the segment (raw crop, target-speaker "
           "extraction, separation), all six outputs are star-aligned to the MOSS characters, and a weighted character "
           "ROVER with MOSS weight 3 against six weight-1 voters decides each slot / gap (ties → MOSS); speaker labels "
           "and segment times are unchanged).",
           "- *tie, not adopted* (round 17): R17-B multi-front-end fusion also on dom80 (D7-w3; LOSO picks it on every "
           "fold); formally within the rule but in-sample −0.005 / +0.01 vs the round-14 system, so a null effect.",
           "- *nested-greedy search composite, not adopted* / *in-sample optimum of the search*: R17-A, a greedy search "
           "over voters, weights, anchors and ops on the full R13–R15 voter pool. The nested-LOSO composite is worse than "
           "the round-14 system on both tracks; the in-sample optimum of the same search (searched on all 6 recordings) "
           "shows the search's selection bias (+0.36 / +0.47 pp).",
           "- *not adopted* (rounds 13 / 16): R13-A resumed on the V7 base, `V7A-F2-w4` (+ FireRed-LLM × 3 and MOSS on "
           "TSE / sep crops; LOSO picks w4 on every fold; R1 misses its target by 0.01); R16-B soft attribution "
           "posterior, stage-3 LOSO composite (labels of the round-4 stage, no text steps; compare with the round-4 "
           "system; fails D1 and the per-recording guard).",
           "- *negative: equal-weight pipeline ROVER*: R15-B, char-ROVER over complete pipelines {round-14 system, "
           "Nemotron-segmented FireRed cascade, chunk600 re-linked, VibeVoice} on Nemotron segments, no anchor "
           "privilege (0 tuned params).",
           "- *MOSS-free fallback: Nemotron segments + FireRed*: R15 P1, every Nemotron-3-Diarization RTTM segment "
           "≥ 0.6 s cropped (pad 0.2 s) and transcribed by FireRedASR2-AED; speaker = Nemotron label; no MOSS and no "
           "tuned params. On par with MOSS greedy (worse D1, better R1).",
           f"- *round-7 system*: adopted rounds 7–11 (`{R7SYS}`): the round-6 rule also applied to overlapped "
           "segments on which a single Nemotron speaker is active on ≥ 80 % of the frames.",
           f"- *round-6 system*: adopted round 6 (`{R6SYS}`): the round-4 system plus a clean-segment character ROVER: "
           "on segments that overlap no other segment and last ≥ 1 s, a MOSS character is replaced only where "
           "FireRedASR2-AED and Qwen3-ASR-1.7B both align a different character (or a deletion/insertion) against it.",
           "- *alternative with NOTSOFAR CSS voters; not adopted*: the same F2-w3 rule with 8 voters (+ FR / QW on "
           "NOTSOFAR-1 single-channel CSS streams). Lower D1 and equal R1, but it makes 20260915-6_R1 worse "
           "(+0.26 pp vs the round-7 system, against +0.01 for the v6 family), so the CSS-free run was adopted in round 12.",
           "- *family member* (round 12): F1-t2 cross-front-end agreement (a non-MOSS option is applied iff ≥ 2 of 3 FR "
           "views and ≥ 2 of 3 QW views give it); LOSO picks it on every fold; within 0.02 pp of the round-12 family.",
           "- *negative: …*: direct replacement of MOSS's text on the overlapped set without a MOSS vote — by the "
           "plurality ROVER of the six voters (D-all), or by single-speaker ASR on a NOTSOFAR CSS stream on "
           "strong-overlap segments (R11-B). Both are parameter-free and worse on every recording.",
           "- *not adopted* (round 7): R7-A F3, CER-rank voter weights, LOSO composite; it misses the pre-registered "
           "rule (D1 over the bar, one recording +0.31 pp).",
           "- *round-4 system (fallback without text steps)*: adopted rounds 4–5: MOSS beam-2 "
           "decode → speaker count and split/merge driven by Nemotron-3-Diarization activity (M3, replaces the "
           "heuristic vestigial split) → ERes2Net-aug centroid re-attribution of non-overlapped segments, margin "
           "0.05. It needs no extra ASR models; every later system keeps its labels and times.",
           "- *family member* (round 6): another config of the round-6 system's 12-config ROVER family (here the one the LOSO "
           "fold that holds out 20260909-6 selects); its LOSO column is the family's LOSO score.",
           "- *null result*: R6-C, Nemotron-anchored per-speaker character ROVER across 13 MOSS decodes (LOSO "
           "composite over 36 configs): within ±0.05 pp of the round-4 system, not adopted.",
           "- *re-linked chunked decode*: R6-D, MOSS chunk600 decode with per-chunk speakers linked onto Nemotron "
           "speakers by Hungarian co-occurrence (± the adopted centroid step). It fixes chunked MOSS's speaker "
           "linking but stays behind the round-4 system; not adopted.",
           "- *in-sample only; factorial-LOSO …*: the in-sample best cell of the 280-cell pipeline factorial; the "
           "factorial's own LOSO estimate (32.58 / 32.53) is worse than the round-4 system, so it was not adopted.",
           "- *previous best, round 4 step 1*: re-attribution (split + ERes2Net-aug centroid, m0.05) on the beam-2 "
           "decode; it was the best before the Nemotron M3 step. *round-2 best* / *round-1 best*: earlier adopted "
           "systems, kept for the ablation.",
           "- *LOSO composite*: for each held-out session, the config chosen on the other two sessions, so its own "
           "score is a LOSO number.",
           "- *in-sample candidate/neighbour*: parameters or design picked on these sessions (no held-out evidence).",
           "- *tie, not adopted*: within noise of the adopted best (better on one track, worse on the other) and "
           "not preferred. *not adopted, failed pre-registered rule*: better on one track, but it fails the "
           "pre-registered acceptance rule, so it is not a result.",
           "- *negative result* / *negative control*: tested and worse than its anchor or the adopted best.",
           "- *variant*: decode or front-end variants of MOSS.",
           "- *ORACLE*: uses the reference (here, reference-aware speaker mapping on the round-4 labels). It is headroom, never a "
           "result, and it is excluded from the ORACLE selection pools in section (d).",
           "",
           "Coverage = speaker-specific overlap coverage (mapped speaker, see section f).", ""]

    def headline(d):
        hdr = ["system", "status", "macro cpCER", "micro cpCER", "LOSO cpCER", "S", "I", "D", "DER",
               "spk err (mean |·|)", "n_hyp/n_ref", "ovl cov mapped (mean / min)", "hyp/ref chars"]
        rows = []
        for s in present:
            ag = A[(s, d)]
            lv, ln = L.get(s, {}).get(d, (None, "—"))
            if lv is not None:
                lstr = f2(lv) + (" †" if "0 tuned" in ln else (" ‡" if "grid member" in ln else ""))
            else:
                lstr = ln if ln != "—" else "—"
            spk = " ".join(f"{R[(s, f'{x}_{d}')]['spk_err']:+d}" for x in SESSIONS)
            nh = "/".join(str(R[(s, f'{x}_{d}')]['n_hyp_spk']) for x in SESSIONS)
            nr = "/".join(str(R[(s, f'{x}_{d}')]['n_ref_spk']) for x in SESSIONS)
            name = f"**`{s}`**" if s == ADOPT else f"`{s}`"
            rows.append([name, STATUS[s], f2(ag["cpCER"]), f2(ag["micro_cpCER"]), lstr, f2(ag["S"]), f2(ag["I"]),
                         f2(ag["D"]), f2(ag["DER"]), f"{spk} ({ag['abs_spk_err']:.2f})", f"{nh} / {nr}",
                         f"{f2(ag['ovl_cov_mapped_mean'], 1)} / {f2(ag['ovl_cov_mapped_min'], 1)}",
                         f2(ag["hyp_ref_char_ratio"], 3)])
        return tbl(hdr, rows)

    md += ["## (a) Headline per device", "",
           "LOSO cpCER: † = parameter-free system (LOSO = in-sample); ‡ = member of a LOSO-selected grid, the "
           "value is the family's LOSO score (round-2 grid: the round-2 best's; round-6 ROVER grid: "
           "`moss-asrens__cleanrover__loso`); LOSO composites show their own score. Sources: `reattribute/loso_cv.csv`, `reattribute_sens/loso_cv.csv`, `reattr2/loso_cv.csv`, "
           "`reattr3/loso_cv.csv`, `moss_variant_ens/loso.csv`, `diar_guided/runs/*/loso_cv.csv`, "
           "`pipeline_factorial/loso.csv`; the round-4, -6, -7, -12, -14 and -18 systems (and R17-B, R13-A V7A) take the "
           "score of their LOSO-composite hyps dir; R17-A in-sample takes the nested composite's. spk err = n_hyp − n_ref per session "
           "(20260909-1, 20260909-6, 20260915-6), mean absolute in brackets.", ""]
    for d in DEVICES:
        md += [f"### {d}", "", headline(d), ""]

    # (a2) full detail table
    md += ["### Detail (macro means): DER components, CER split, tcpCER, coverage", ""]
    hdr = ["device", "system", "DER", "miss", "FA", "conf", "CER", "CER_ovl", "CER_nonovl", "tcpCER",
           "ovl cov any (mean/min)", "non-ovl cov mapped (mean/min)", "non-ovl cov any (mean/min)"]
    rows = []
    for d in DEVICES:
        for s in present:
            ag = A[(s, d)]
            rows.append([d, f"`{s}`", f2(ag["DER"]), f2(ag["miss"]), f2(ag["FA"]), f2(ag["conf"]), f2(ag["CER"]),
                         f2(ag["CER_ovl"]), f2(ag["CER_nonovl"]), f2(ag["tcpCER"]),
                         f"{f2(ag['ovl_cov_any_mean'], 1)} / {f2(ag['ovl_cov_any_min'], 1)}",
                         f"{f2(ag['nonovl_cov_mapped_mean'], 1)} / {f2(ag['nonovl_cov_mapped_min'], 1)}",
                         f"{f2(ag['nonovl_cov_any_mean'], 1)} / {f2(ag['nonovl_cov_any_min'], 1)}"])
    md += [tbl(hdr, rows), ""]

    # (b) per-stage ablation
    stages = [(MOSS, "MOSS greedy (frozen)"), ("moss-reattr__split", "+ vestigial split (ERes2NetV2)"),
              (R1BEST, "+ centroid re-attr., ERes2NetV2, m0.05, non-ovl"),
              (BEST, "centroid with ERes2Net-aug instead (round-2 best)")]
    stages4 = [(MOSS, "MOSS greedy (frozen)"), (BEAM2, "MOSS beam-2 decode"),
               (PREV, "+ split + centroid ERes2Net-aug m0.05 (round 4 step 1)"),
               (R4SYS, "Nemotron M3 split/merge instead of the vestigial split, + centroid m0.05 (round-4 system)"),
               (R6SYS, "+ clean-segment char-ROVER, FireRedASR2-AED + Qwen3-ASR, ≥ 1 s (round-6 system)"),
               (R7SYS, "+ same rule on Nemotron-dominated (≥ 80 %) overlapped segments (round-7 system)"),
               (R12SYS, "+ multi-front-end fusion (raw / TSE / sep × FR / QW, MOSS weight 3) on the other overlapped segments (round-12 system)"),
               (R14SYS, "+ VibeVoice-ASR as a 7th voter on the overlapped segments (round-14 system)"),
               (ADOPT, "+ 5-best confusion networks for the FR / QW voters on CD and S (adopted)")]
    side = [("moss-reattr__centroid-m0.05-nonovlonly", "side: centroid only (no split), ERes2NetV2")]
    md += ["## (b) Per-stage ablation (cpCER per recording; Δ = vs previous stage, pp)", "",
           "Two chains: rounds 1–2 (greedy decode) and rounds 4–18 (beam-2 decode). The round-4 system keeps "
           "step 1's centroid step but replaces its heuristic vestigial split with the Nemotron-driven speaker-count "
           "split/merge (M3), so its Δ vs step 1 is a swap, not an added stage. The last five stages are text-only "
           "(labels and times of the round-4 system): clean-segment ROVER (round 6), its extension to dominated "
           "overlapped segments (round 7), multi-front-end fusion on the remaining overlapped segments (round 12), "
           "VibeVoice as a 7th voter (round 14) and 5-best confusion networks for the FR / QW voters (round 18).", ""]
    hdr = ["stage", "system"] + [f"{x}_{d}" for d in DEVICES for x in SESSIONS] + \
          ["D1 macro", "D1 micro", "R1 macro", "R1 micro"]
    rows, prev = [], None
    for s, lab in stages + side + [("__reset__", "")] + stages4:
        if s == "__reset__":
            prev = None
            continue
        if s not in present:
            continue
        ref_s = MOSS if s in dict(side) else prev
        cells = []
        for d in DEVICES:
            for x in SESSIONS:
                v = R[(s, f"{x}_{d}")]["cpCER"]
                c = f2(v)
                if ref_s:
                    c += f" ({v - R[(ref_s, f'{x}_{d}')]['cpCER']:+.2f})"
                cells.append(c)
        ag = [A[(s, d)] for d in DEVICES]
        tail = []
        for d, g in zip(DEVICES, ag):
            for k in ("cpCER", "micro_cpCER"):
                c = f2(g[k])
                if ref_s:
                    c += f" ({g[k] - A[(ref_s, d)][k]:+.2f})"
                tail.append(c)
        rows.append([lab, f"`{s}`"] + cells + tail)
        if s not in dict(side):
            prev = s
    md += [tbl(hdr, rows), "", "Side row Δ is vs MOSS.", ""]
    # S/I/D/DER/coverage per stage
    hdr = ["stage", "device", "S", "I", "D", "DER", "conf", "spk err", "ovl cov mapped mean/min",
           "non-ovl cov mapped mean/min"]
    rows = []
    for s, lab in stages + side + stages4[1:]:
        if s not in present:
            continue
        for d in DEVICES:
            g = A[(s, d)]
            rows.append([lab, d, f2(g["S"]), f2(g["I"]), f2(g["D"]), f2(g["DER"]), f2(g["conf"]),
                         f2(g["abs_spk_err"]), f"{f2(g['ovl_cov_mapped_mean'], 1)} / {f2(g['ovl_cov_mapped_min'], 1)}",
                         f"{f2(g['nonovl_cov_mapped_mean'], 1)} / {f2(g['nonovl_cov_mapped_min'], 1)}"])
    md += [tbl(hdr, rows), ""]

    # (c) cross-stage combinations
    combos = [("lo-dedupe__best__loso+noop", "echo-DEDUPE (LOSO+noop)"),
              ("lo-ins__best__dovsv__loso+noop", "INSERT from DOVER-Lap+SenseVoice (LOSO+noop)"),
              ("lo-all__best__dovsv__loso", "DEDUPE→REASSIGN→INSERT [dovsv] (LOSO+noop per op)"),
              ("moss-hf__lex-tl-rzero-loso", "homophone correction (LOSO)"),
              ("moss-vens__sel__intra-inter-max", "variant selection, intra−inter (in-sample)"),
              (HYBRID, "hybrid split→gated merge→centroid m0 (in-sample)")]
    md += ["## (c) Cross-stage combinations", "",
           f"**Note:** the local-ops, homophone and variant-selection hyps were built on the round-1 best "
           f"`{R1BEST}` (ERes2NetV2 centroids), not on the round-2 best; their Δ is therefore vs that "
           f"anchor. Only the hybrid merge (R3-A) is built on the ERes2Net-aug pipeline. No hyps exist for these "
           f"ops on top of `{BEST}`, of the round-4 system `{R4SYS}` or of the adopted best `{ADOPT}`. Round-4 "
           f"combinations (Nemotron relabel on the step-1 best, M3→M1 chain, streaming Nemotron) and the round-6 "
           f"ASR-level ensembles (all built on `{R4SYS}`) and the round-7–18 text steps (built on `{R6SYS}` / "
           f"`{R7SYS}` / `{R12SYS}` / `{R14SYS}`) are rows of section (a).", ""]
    hdr = ["combination", "system", "anchor", "D1 macro (Δ)", "D1 micro (Δ)", "R1 macro (Δ)", "R1 micro (Δ)",
           "LOSO D1 / R1", "per-rec Δ D1", "per-rec Δ R1"]
    rows = []
    for s, lab in combos:
        if s not in present:
            rows.append([lab, f"`{s}`", "—", "not present"] + ["—"] * 6)
            continue
        an = ANCHOR_OF[s]
        c = []
        for d in DEVICES:
            for k in ("cpCER", "micro_cpCER"):
                c.append(f"{f2(A[(s, d)][k])} ({A[(s, d)][k] - A[(an, d)][k]:+.2f})")
        lv = [L.get(s, {}).get(d, (None, "—")) for d in DEVICES]
        ls = " / ".join(f2(v) if v is not None else n for v, n in lv)
        prd = [" ".join(f"{R[(s, f'{x}_{d}')]['cpCER'] - R[(an, f'{x}_{d}')]['cpCER']:+.2f}" for x in SESSIONS)
               for d in DEVICES]
        rows.append([lab, f"`{s}`", f"`{an}`"] + c + [ls] + prd)
    md += [tbl(hdr, rows), ""]

    # (d) ORACLE
    def oracle_select(systems, label):
        systems = [s for s in systems if s in present]
        res = {}
        for d in DEVICES:
            picks = []
            for x in SESSIONS:
                k = f"{x}_{d}"
                best = min(systems, key=lambda s: (R[(s, k)]["cpCER"], systems.index(s)))
                picks.append((x, best, R[(best, k)]))
            mac = nanmean([p[2]["cpCER"] for p in picks])
            mic = 100 * sum(p[2]["cp_err"] for p in picks) / sum(p[2]["ref_chars"] for p in picks)
            res[d] = (mac, mic, picks)
        return res

    pool_all = [s for s in present if STATUS[s] != "ORACLE"]   # reference-aware rows never enter a pool
    o_rows, o_res = [], {}
    for label, systems in [
        (f"ORACLE best-per-recording over the whole pool ({len(pool_all)} systems, ORACLE rows excluded)", pool_all),
        ("ORACLE best-per-recording over the pool minus in-sample candidates/neighbours and the not-adopted chain",
         [s for s in pool_all if not STATUS[s].startswith(IN_SAMPLE_ONLY)]),
        ("ORACLE best-of-MOSS-variants (raw MOSS, no re-attribution: " + ", ".join(
            s.replace("moss__", "") for s in MOSS_VARIANTS if s in present) + ")", MOSS_VARIANTS),
        ("ORACLE best-of-MOSS-variants + adopted best", MOSS_VARIANTS + [ADOPT]),
        ("ORACLE pairwise adopted best + round-14 system (recording level)", [ADOPT, R14SYS]),
        ("ORACLE pairwise adopted best + round-12 system (recording level)", [ADOPT, R12SYS]),
        ("ORACLE pairwise adopted best + v8 CSS alternative (recording level)", [ADOPT, FE_V8]),
        ("ORACLE pairwise adopted best + round-7 system (recording level)", [ADOPT, R7SYS]),
        ("ORACLE pairwise adopted best + round-6 system (recording level)", [ADOPT, R6SYS]),
        ("ORACLE pairwise adopted best + round-4 system (recording level)", [ADOPT, R4SYS]),
        ("ORACLE pairwise adopted best + round-2 best (recording level)", [ADOPT, BEST]),
        ("ORACLE pairwise adopted best + previous best (round 4 step 1)", [ADOPT, PREV]),
        ("ORACLE pairwise adopted best + MOSS-free fallback (recording level)", [ADOPT, NEMOCASC]),
        ("ORACLE pairwise adopted best + equal-weight pipeline ROVER (recording level)", [ADOPT, PF2ROVER]),
        ("ORACLE pairwise adopted best + VibeVoice v2 (recording level)", [ADOPT, "vibevoice_asr-v2"]),
        ("ORACLE pairwise adopted best + TagSpeech (recording level)", [ADOPT, "tagspeech_asr"]),
    ]:
        r = oracle_select(systems, label)
        o_res[label.split(" (")[0]] = r
        o_rows.append([label] + [f"{f2(r[d][0])} / {f2(r[d][1])}" for d in DEVICES] +
                      ["; ".join(f"{x}: {short(p)}" for x, p, _ in r[d][2]) for d in DEVICES])
    if ORMAP in present:
        o_rows.append([f"ORACLE reference-aware speaker mapping on the round-4 system's Nemotron labels (`{ORMAP}`)"] +
                      [f"{f2(A[(ORMAP, d)]['cpCER'])} / {f2(A[(ORMAP, d)]['micro_cpCER'])}" for d in DEVICES] +
                      ["—", "—"])
    md += ["## (d) ORACLE headroom (reference-aware selection — NOT achievable results)", "",
           f"Adopted best for comparison: D1 {f2(A[(ADOPT, 'D1')]['cpCER'])} / {f2(A[(ADOPT, 'D1')]['micro_cpCER'])}, "
           f"R1 {f2(A[(ADOPT, 'R1')]['cpCER'])} / {f2(A[(ADOPT, 'R1')]['micro_cpCER'])} (macro / micro); round-14 system "
           f"D1 {f2(A[(R14SYS, 'D1')]['cpCER'])}, R1 {f2(A[(R14SYS, 'R1')]['cpCER'])}; round-12 system "
           f"D1 {f2(A[(R12SYS, 'D1')]['cpCER'])}, R1 {f2(A[(R12SYS, 'R1')]['cpCER'])}; round-7 system "
           f"D1 {f2(A[(R7SYS, 'D1')]['cpCER'])}, R1 {f2(A[(R7SYS, 'R1')]['cpCER'])}; round-6 system "
           f"D1 {f2(A[(R6SYS, 'D1')]['cpCER'])}, R1 {f2(A[(R6SYS, 'R1')]['cpCER'])}; round-4 system "
           f"D1 {f2(A[(R4SYS, 'D1')]['cpCER'])}, R1 {f2(A[(R4SYS, 'R1')]['cpCER'])}; round-2 best "
           f"D1 {f2(A[(BEST, 'D1')]['cpCER'])}, R1 {f2(A[(BEST, 'R1')]['cpCER'])}. Picks list the session and the "
           "chosen system (abbreviated).", "",
           tbl(["ORACLE (computed here from the pool scores)", "D1 macro / micro", "R1 macro / micro",
                "D1 picks", "R1 picks"], o_rows), ""]
    whole = o_res["ORACLE best-per-recording over the whole pool"]

    # ---- headline paragraph (top of the report)
    def spk_str(sysn, d, key):
        return "/".join(str(R[(sysn, f"{x}_{d}")][key]) for x in SESSIONS)
    nh = {d: spk_str(ADOPT, d, "n_hyp_spk") for d in DEVICES}
    nr = {d: spk_str(ADOPT, d, "n_ref_spk") for d in DEVICES}
    all4 = all(R[(ADOPT, k)]["n_hyp_spk"] == 4 for k in recordings())
    spk_txt = ("4 hypothesis speakers on every recording" if all4 else
               "hypothesis speakers " + ", ".join(f"{d} {nh[d]}" for d in DEVICES))
    def ga(s_, d):
        return A[(s_, d)]["cpCER"]
    def gl(s_, d):
        return L.get(s_, {}).get(d, (None, ""))[0]
    def gc(s_, d):
        return A[(s_, d)]["CER"]
    def gm(s_, d):
        return A[(s_, d)]["micro_cpCER"]
    def dd(a_, b_, f=ga):
        return f"{f(a_, 'D1') - f(b_, 'D1'):+.2f} / {f(a_, 'R1') - f(b_, 'R1'):+.2f}"
    hrows = []
    for s_, lab in [(ADOPT, "adopted"), (R14SYS, "round-14 system"), (R12SYS, "round-12 system"),
                    (R7SYS, "round-7 system"), (R6SYS, "round-6 system"),
                    (R4SYS, "round-4 system (fallback without text steps)"), (MOSS, "baseline (MOSS greedy)"),
                    (NEMOCASC, "MOSS-free fallback (Nemotron segments + FireRed)")]:
        hrows.append([("**" if s_ == ADOPT else "") + f"`{s_}`" + ("**" if s_ == ADOPT else ""), lab,
                      f"{f2(ga(s_, 'D1'))} / {f2(ga(s_, 'R1'))}", f"{f2(gm(s_, 'D1'))} / {f2(gm(s_, 'R1'))}",
                      f"{f2(gl(s_, 'D1'))} / {f2(gl(s_, 'R1'))}", f"{f2(A[(s_, 'D1')]['DER'])} / {f2(A[(s_, 'R1')]['DER'])}",
                      f"{f2(gc(s_, 'D1'))} / {f2(gc(s_, 'R1'))}", dd(s_, MOSS)])
    hrows.append([f"ORACLE best-per-recording over the whole pool ({len(pool_all)} systems)", "ORACLE (headroom)",
                  f"{f2(whole['D1'][0])} / {f2(whole['R1'][0])}", f"{f2(whole['D1'][1])} / {f2(whole['R1'][1])}",
                  "—", "—", "—", f"{whole['D1'][0] - ga(MOSS, 'D1'):+.2f} / {whole['R1'][0] - ga(MOSS, 'R1'):+.2f}"])
    htbl = tbl(["system", "status", "macro cpCER D1 / R1", "micro cpCER D1 / R1", "LOSO cpCER D1 / R1",
                "DER D1 / R1", "speaker-agnostic CER D1 / R1", "Δ macro vs MOSS (pp)"], hrows)
    worst = max(((k, R[(ADOPT, k)]["cpCER"] - R[(R14SYS, k)]["cpCER"]) for k in recordings()), key=lambda t: t[1])
    worst_l = max(((k, R[(ADOPT_LOSO, k)]["cpCER"] - R[(R14SYS_LOSO, k)]["cpCER"]) for k in recordings()),
                  key=lambda t: t[1])
    head = ["## Headline", "", htbl, "",
            f"**Adopted best (both tracks, one shared config): `{ADOPT}`** — macro cpCER **D1 "
            f"{f2(ga(ADOPT, 'D1'))} / R1 {f2(ga(ADOPT, 'R1'))}** (micro {f2(gm(ADOPT, 'D1'))} / {f2(gm(ADOPT, 'R1'))}; "
            f"LOSO {f2(gl(ADOPT, 'D1'))} / {f2(gl(ADOPT, 'R1'))} = the composed LOSO `{ADOPT_LOSO}`: per fold each "
            f"class's best R18 config, CN-n5 on both classes except CD CN-n3 in the fold that holds out 20260915-6). It "
            f"is the round-14 system `{R14SYS}` with the FireRedASR2-AED and Qwen3-ASR voters' 1-best replaced by their "
            f"5-best lists, voting as confusion networks (posterior-weighted) on the clean + dom80 class (MOSS weight "
            f"1.5) and on the overlapped class (MOSS weight 3, three front-end views each, VibeVoice 1-best). All text "
            f"steps since round 4 keep labels and times, so DER (collar 0.25, overlap scored) is the round-4 system's, "
            f"D1 {f2(A[(ADOPT, 'D1')]['DER'])} / R1 {f2(A[(ADOPT, 'R1')]['DER'])}, identical per recording to "
            f"`{R7SYS}` (checked; speaker counts too); {spk_txt} (reference {nr['D1']}). Speaker-agnostic CER "
            f"D1 {f2(gc(ADOPT, 'D1'))} / R1 {f2(gc(ADOPT, 'R1'))} (round-14 {f2(gc(R14SYS, 'D1'))} / "
            f"{f2(gc(R14SYS, 'R1'))}, round-12 {f2(gc(R12SYS, 'D1'))} / {f2(gc(R12SYS, 'R1'))}, round-4 = MOSS beam-2 "
            f"text {f2(gc(R4SYS, 'D1'))} / {f2(gc(R4SYS, 'R1'))}). Gains in macro cpCER: vs the round-14 system "
            f"{dd(ADOPT, R14SYS)} pp in-sample ({dd(ADOPT, R14SYS, gl)} pp LOSO); vs the round-12 system `{R12SYS}` "
            f"{dd(ADOPT, R12SYS)} pp; vs the round-7 system {dd(ADOPT, R7SYS)} pp; vs the round-4 system `{R4SYS}` "
            f"(the fallback without text steps) {dd(ADOPT, R4SYS)} pp; vs MOSS greedy {dd(ADOPT, MOSS)} pp. Worst "
            f"recording vs the round-14 system: {worst[0]} {worst[1]:+.2f} pp in-sample (per recording: " + ", ".join(
                f"{k} {R[(ADOPT, k)]['cpCER'] - R[(R14SYS, k)]['cpCER']:+.2f}" for k in recordings()) +
            f"); LOSO vs LOSO worst {worst_l[0]} {worst_l[1]:+.2f} pp. The round-14 and round-18 gains are each "
            "≤ 0.13 pp per track, of the order of the fold noise, and rest on three sessions; the round-18 step costs "
            "two extra beam decodes per crop (about +40 GPU-min over the 6 dev recordings).",
            "",
            f"MOSS-free fallback `{NEMOCASC}` (Nemotron-3-Diarization segments ≥ 0.6 s, each transcribed by "
            f"FireRedASR2-AED; 0 tuned params): D1 {f2(ga(NEMOCASC, 'D1'))} / R1 {f2(ga(NEMOCASC, 'R1'))} "
            f"({dd(NEMOCASC, MOSS)} pp vs MOSS greedy), DER {f2(A[(NEMOCASC, 'D1')]['DER'])} / "
            f"{f2(A[(NEMOCASC, 'R1')]['DER'])}.",
            "",
            f"ORACLE best-per-recording over the whole pool ({len(pool_all)} systems, recomputed with the round-7–18 "
            f"rows; ORACLE rows excluded): D1 {f2(whole['D1'][0])} / R1 {f2(whole['R1'][0])} macro "
            f"({f2(whole['D1'][1])} / {f2(whole['R1'][1])} micro). Reference-aware mapping on the round-4 system's "
            f"Nemotron labels (`{ORMAP}`): D1 {f2(ga(ORMAP, 'D1')) if ORMAP in present else '—'} / R1 "
            f"{f2(ga(ORMAP, 'R1')) if ORMAP in present else '—'}. ORACLE numbers are headroom, not results.",
            "",
            f"Not adopted in rounds 13–18: R17-B dom80 multi-front-end fusion `{R17B}` (tie: {f2(ga(R17B, 'D1'))} / "
            f"{f2(ga(R17B, 'R1'))}, LOSO identical), the R17-A nested-greedy fusion search (nested LOSO "
            f"{f2(ga(R17A_NEST, 'D1'))} / {f2(ga(R17A_NEST, 'R1'))}; its in-sample optimum {f2(ga(R17A_INS, 'D1'))} / "
            f"{f2(ga(R17A_INS, 'R1'))} measures the search's selection bias), R13-A resumed `{FE2}` "
            f"({f2(ga(FE2, 'D1'))} / {f2(ga(FE2, 'R1'))}, LOSO identical, R1 misses by 0.01), the R16-B soft "
            f"attribution posterior at stage 3 `{R16B}` (LOSO {f2(ga(R16B, 'D1'))} / {f2(ga(R16B, 'R1'))} vs the "
            f"round-4 system's {f2(ga(R4SYS, 'D1'))} / {f2(ga(R4SYS, 'R1'))}), and the equal-weight pipeline ROVER "
            f"`{PF2ROVER}` ({f2(ga(PF2ROVER, 'D1'))} / {f2(ga(PF2ROVER, 'R1'))}, negative). "
            f"Not adopted in rounds 7–12: the 8-voter run with NOTSOFAR CSS voters `{FE_V8}` ({f2(ga(FE_V8, 'D1'))} / "
            f"{f2(ga(FE_V8, 'R1'))}, LOSO identical; lower D1 but 20260915-6_R1 "
            f"{R[(FE_V8, '20260915-6_R1')]['cpCER'] - R[(R7SYS, '20260915-6_R1')]['cpCER']:+.2f} pp vs the round-7 system), "
            f"the F1 agreement family `{FE_F1}` ({f2(ga(FE_F1, 'D1'))} / {f2(ga(FE_F1, 'R1'))}), R7-A F3 CER-rank weights "
            f"(LOSO {f2(ga(F3_LOSO, 'D1'))} / {f2(ga(F3_LOSO, 'R1'))}), and two direct replacements of MOSS's "
            f"overlapped-segment text without a MOSS vote, both negative: voter plurality `{FE_DALL}` "
            f"({f2(ga(FE_DALL, 'D1'))} / {f2(ga(FE_DALL, 'R1'))}) and CSS + single-speaker ASR on strong-overlap segments "
            f"`{OVLCSS}` ({f2(ga(OVLCSS, 'D1'))} / {f2(ga(OVLCSS, 'R1'))}). Round 6: R6-C Nemotron-anchored ROVER "
            f"across MOSS decodes (null result, LOSO {f2(ga(NEMOROVER, 'D1'))} / {f2(ga(NEMOROVER, 'R1'))}) and R6-D "
            f"chunk600 re-linked by Nemotron ({f2(ga(CHUNKLINK, 'D1'))} / {f2(ga(CHUNKLINK, 'R1'))}; with the centroid "
            f"step {f2(ga(CHUNKLINK_C, 'D1'))} / {f2(ga(CHUNKLINK_C, 'R1'))}). Earlier: the pipeline factorial's "
            f"in-sample best cell ({f2(ga(PFBEST, 'D1'))} / {f2(ga(PFBEST, 'R1'))} in-sample, factorial-LOSO "
            "32.58 / 32.53), the Nemotron streaming M3 (tie: "
            f"{f2(ga(STREAM, 'D1'))} / {f2(ga(STREAM, 'R1'))}), the pre-registered chain M3→M1 (in-sample "
            f"{f2(ga(CHAIN, 'D1'))} / {f2(ga(CHAIN, 'R1'))}, LOSO "
            f"{f2(L.get(CHAIN, {}).get('D1', (None, ''))[0])} / {f2(L.get(CHAIN, {}).get('R1', (None, ''))[0])}, "
            "fails the rule), and DiariZen-guided systems (best "
            f"{f2(ga(DZEN, 'D1'))} / {f2(ga(DZEN, 'R1'))}, negative).", ""]
    for i, line in enumerate(head):
        md.insert(hl_idx + i, line)
    for line in head[2:]:
        for sub in line.split("\n"):
            if sub:
                print("[headline] " + sub)
    # existing CSVs
    ext = []
    tp = _csv("tagspeech/oracle_pairwise_vs_anchor.csv")
    if tp:
        for d in DEVICES:
            rws = [r for r in tp if r["recording"].endswith(d)]
            ext.append([f"window-level ORACLE best-of-2: round-1 best + TagSpeech ({d})",
                        f2(nanmean([float(r["cpCER_base"]) for r in rws])),
                        f2(nanmean([float(r["ORACLE_best2"]) for r in rws])),
                        "tagspeech/oracle_pairwise_vs_anchor.csv"])
    me = _csv("moss_variant_ens/results.csv")
    for pool in ("p4", "p6"):
        sysn = f"ORACLE__best-of-pool-{pool}"
        for d in DEVICES:
            rws = [r for r in me if r.get("system") == sysn and r.get("device") == d and r.get("session") in SESSIONS]
            if len(rws) == 3:
                ext.append([f"ORACLE best-of re-attributed MOSS variants ({pool}, round-1 re-attribution) ({d})",
                            f2(A[(R1BEST, d)]["cpCER"]),
                            f2(nanmean([float(r["cpCER"]) for r in rws])), "moss_variant_ens/results.csv"])
    lo = _csv("local_ops/summary.csv")
    md += ["Existing ORACLE numbers reused from earlier experiments (finer-grained selection):", "",
           tbl(["ORACLE", "anchor macro", "ORACLE macro", "source"], ext) if ext else "(none found)", "",
           "Other reported ORACLE ceilings (ledger): per-segment best-of-4 segment ASR on MOSS segments 34.87 / "
           "35.28 (R1-B2); perfect-gate INSERT on the round-1 best ≥ 34.56 / ≥ 36.23 (R1c-L1); VibeVoice v2 "
           "ORACLE INSERT 34.69 / 36.57 (R2-B); same-pinyin substitution fix 33.43 (D1, R2-C); MOSS forced "
           "decoding ≈ 0 (R2-D).", ""]

    # (e) cost
    hdr = ["system", "GPU wall min (sum over 6 rec., from run_meta)", "peak GB", "note"]
    rows = []
    for s in present:
        w, p, n = cost(s)
        rows.append([f"`{s}`", f2(w, 1) + (f" ({n} rec.)" if n and n != 6 else "") if w is not None else "n/a",
                     f2(p, 1) if p else "n/a", COST_NOTE.get(s, "")])
    md += ["## (e) Cost", "", "Wall time is as logged (several MOSS runs shared the GPU 2–3 ways, so they are "
           "upper bounds); derived systems inherit their inputs' cost (note column).", "", tbl(hdr, rows), ""]

    # (f) coverage detail for MOSS vs best
    md += ["## (f) Speaker-specific overlap coverage — adopted best, round-4 system and round-2 best vs MOSS "
           "(ORACLE diagnostic)", "",
           "Per reference speaker: share of its overlapped (other reference speaker also active) / non-overlapped "
           "reference time that is covered by hypothesis segments of the hypothesis speaker it is mapped to under "
           "the cpCER permutation (mapped) or by any hypothesis segment (any). Mean over reference speakers with "
           f"≥ {MIN_COV_S} s in that region, and the minimum (worst-covered speaker). Per-speaker rows: `coverage.csv`.", ""]
    hdr = ["recording", "system", "ovl mapped mean", "ovl mapped min (spk)", "ovl any mean", "ovl any min",
           "non-ovl mapped mean", "non-ovl mapped min", "non-ovl any mean"]
    rows = []
    for d in DEVICES:
        for x in SESSIONS:
            for s in (MOSS, BEST, R4SYS, ADOPT):
                r = R[(s, f"{x}_{d}")]
                rows.append([f"{x}_{d}", f"`{s}`", f2(r["ovl_cov_mapped_mean"], 1),
                             f"{f2(r['ovl_cov_mapped_min'], 1)} ({r['worst_ovl_spk']})", f2(r["ovl_cov_any_mean"], 1),
                             f2(r["ovl_cov_any_min"], 1), f2(r["nonovl_cov_mapped_mean"], 1),
                             f2(r["nonovl_cov_mapped_min"], 1), f2(r["nonovl_cov_any_mean"], 1)])
        for s in (MOSS, BEST, R4SYS, ADOPT):
            g = A[(s, d)]
            rows.append([f"**{d} mean**", f"`{s}`", f2(g["ovl_cov_mapped_mean"], 1), f2(g["ovl_cov_mapped_min"], 1),
                         f2(g["ovl_cov_any_mean"], 1), f2(g["ovl_cov_any_min"], 1), f2(g["nonovl_cov_mapped_mean"], 1),
                         f2(g["nonovl_cov_mapped_min"], 1), f2(g["nonovl_cov_any_mean"], 1)])
    md += [tbl(hdr, rows), ""]

    # (g) sanity
    md += ["## (g) Scoring sanity: self-overlap and duplicates", "",
           "Same-speaker self-overlap = segments of one speaker that start before that speaker's previous "
           "segment ended (count) and the doubly-covered time (s). meeteval cpWER concatenates each speaker's "
           "segments by start time, so self-overlap does not change cpCER, but it inflates speaker time for DER "
           "(pyannote merges it) and coverage is computed on unions. Duplicate rows = identical (speaker, start, "
           "end, text). Full table: `sanity.csv`.", ""]
    hdr = ["system", "self-ovl segs (6 rec.)", "self-ovl s", "dup rows", "non-positive dur", "empty-text segs"]
    rows = [["reference", sum(v["self_ovl_segs"] for v in ref_san.values()),
             f2(sum(v["self_ovl_s"] for v in ref_san.values()), 1), sum(v["dup_rows"] for v in ref_san.values()),
             sum(v["nonpos_dur"] for v in ref_san.values()), sum(v["empty_text"] for v in ref_san.values())]]
    for s in present:
        ss = [R[(s, k)] for k in recordings()]
        rows.append([f"`{s}`", sum(r["san_self_ovl_segs"] for r in ss), f2(sum(r["san_self_ovl_s"] for r in ss), 1),
                     sum(r["san_dup_rows"] for r in ss), sum(r["san_nonpos_dur"] for r in ss),
                     sum(r["san_empty_text"] for r in ss)])
    md += [tbl(hdr, rows), ""]

    md += ["## (h) Consistency notes (checked against EXPERIMENT_LEDGER.md when this script was written)", "",
           "- All in-sample cpCER values in section (a) reproduce the ledger to 0.01 pp. The two asserted anchors "
           "are listed at the top.",
           "- Ledger row R1-B3c (`moss-reattr__centroid-m0.05-nonovlonly`) gives R1 = 36.89 (−0.94). That is the "
           "per-device LOSO value. The in-sample R1 score is 36.49 (−1.34). For D1, in-sample and LOSO coincide "
           "(36.85).",
           "- Two LOSO protocols exist for the round-1 best: per-device (ledger R1-B3d: 34.71 / 36.97) and "
           "parameters shared across D1/R1 (R1b-T1: 34.79 / 36.64). This report uses the shared protocol "
           "throughout, which is the protocol used for the round-2 best (34.73 / 36.59).",
           "- The local-ops, homophone and variant-selection composites were built on the round-1 anchor, and so "
           "was the tagspeech window-level ORACLE (its `cpCER_base` = round-1 best). These are not combinations "
           "with the round-2 or the adopted best. See section (c).",
           f"- Round 4: the round-4 system `{R4SYS}` has the same labels as its alias dir `{R4SYS_ALIAS}` and as "
           f"its LOSO composite `{R4SYS_LOSO}` (LOSO picks this config on every fold), checked per recording at "
           "the top.",
           f"- Round 6: `{R6SYS_LOSO}` equals `{R6SYS}` on sessions 20260909-1 and 20260915-6 and `{ROVER_ALT}` on "
           f"20260909-6, and `{CHUNKLINK_C}` equals `{CHUNKLINK_LOSO}` (picked on every fold), checked per recording "
           f"at the top. The round-6 system has the round-4 system's DER and speaker counts on every recording "
           "(text-only change), also checked at the top. Expected values come from `asr_ens/results.md` and "
           "`asr_ens/scored/results.md` (official scorer) and `pipeline_factorial/results.md`.",
           f"- Rounds 7–12: `{R7SYS}` equals its LOSO composite `{R7SYS_LOSO}`, `{FE_V8}` equals `{FE_V8_LOSO}` and "
           f"`{FE_F1}` equals `{FE_F1_LOSO}` on all 6 recordings; the round-12 system `{R12SYS}` equals its family's LOSO "
           f"composite `{R12SYS_LOSO}` on 20260909-6 and 20260915-6, and `{R12SYS_W2}` on 20260909-1 (the fold that "
           "picks w2). DER and speaker counts are identical per recording along the chain round-4 → round-6 → "
           "round-7 → round-12 (text-only steps). All checked at the top. Expected values come from "
           "`asr_ens2/results.md`, `css_sc/results.md`, `fe_fusion/results.md` and `best_check_r12/results.md`.",
           f"- Rounds 13–18: the adopted `{ADOPT}` equals its composed LOSO `{ADOPT_LOSO}` on 20260909-1 and 20260909-6 "
           f"(the 20260915-6 fold picks CD CN-n3); the round-14 system `{R14SYS}` equals its LOSO composite "
           f"`{R14SYS_LOSO}` on 20260909-1 and 20260909-6 and `{R14SYS_V7B}` on 20260915-6; `{R17B}` equals "
           f"`{R17B_LOSO}` and `{FE2}` equals `{FE2_LOSO}` on all 6 recordings. DER and speaker counts of the "
           f"round-14 system, the adopted best and its LOSO composite are identical per recording to the round-7 "
           f"system `{R7SYS}` (text-only steps, asserted). Expected values come from `r14/results.md`, "
           "`fe_fusion2/results.md`, `pipeline_fusion/results.md`, `r16/results.md`, `r17/results.md` and "
           "`r18/scored/results.md`.",
           "- Same-speaker self-overlap: MOSS itself emits 129 such segments (43 s) over the 6 recordings. Centroid "
           "re-attribution raises this to 173–197, because a segment can be moved onto a speaker who is already "
           "speaking at that time. cpCER is unaffected, since meeteval concatenates each speaker's segments by start "
           "time. tcpCER gets meeteval 'word order contradicts segment order' warnings. `moss__fe-ss2-linked` has "
           "786 s of self-overlap and 4 exact duplicate rows (the same speaker on both separated streams), and "
           "`tagspeech_asr` has 181 s and 1 duplicate. Both inflate their insertions. No duplicates and no "
           "self-overlap in the reference.", ""]
    # per-recording appendix
    md += ["## Appendix: per-recording cpCER / S / I / D / DER / spk err", ""]
    hdr = ["system"] + [f"{x}_{d}" for d in DEVICES for x in SESSIONS]
    rows = []
    for s in present:
        rows.append([f"`{s}`"] + [f"{f2(R[(s, f'{x}_{d}')]['cpCER'])} ({f2(R[(s, f'{x}_{d}')]['S'], 1)}/"
                                  f"{f2(R[(s, f'{x}_{d}')]['I'], 1)}/{f2(R[(s, f'{x}_{d}')]['D'], 1)}; "
                                  f"DER {f2(R[(s, f'{x}_{d}')]['DER'], 1)}; {R[(s, f'{x}_{d}')]['spk_err']:+d})"
                                  for d in DEVICES for x in SESSIONS])
    md += ["cell = cpCER (S/I/D; DER; n_hyp − n_ref)", "", tbl(hdr, rows), ""]
    (OUT / "results.md").write_text("\n".join(md) + "\n", "utf-8")
    print(f"[final] {len(present)} systems scored, {len(skipped)} skipped; wrote {OUT}/results.md")


if __name__ == "__main__":
    main()
