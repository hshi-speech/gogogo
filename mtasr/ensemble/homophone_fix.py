"""Phase 2: reference-free, homophone-constrained text post-correction of a system's JSONL.

Edits are substitutions among same-pinyin Chinese characters only (pypinyin: toneless `lazy_pinyin`
or tone-sensitive TONE3), never insertions/deletions, never in segments with <= 1 normalised char.
Inference uses only the hypothesis text of the SAME recording (one device), pypinyin and jieba's
built-in dictionary. References are read only for scoring and the ORACLE edit-precision columns.

Mechanisms
  lex   (a) jieba (HMM off) segmentation of every CJK run; spans of whole tokens of 2..N chars whose
        dictionary frequency is 0 (spec) [extension: < cand_freq / R] are replaced by the most
        frequent same-pinyin dictionary word if its frequency > f. Longest spans first, no overlap.
  cons  (b) vocabulary consistency within the recording: jieba (HMM on) tokens of 2-3 chars; a token
        is replaced by a same-pinyin spelling that occurs >= k times as often in the same recording's
        transcript (counted as jieba tokens, or as raw substrings in `ngram` mode).

    .venv/bin/python -m mtasr.ensemble.homophone_fix grid        # all configs, both systems, LOSO
    .venv/bin/python -m mtasr.ensemble.homophone_fix apply --system S --config lex-tl-f1000-n3-rzero --out NAME
"""
from __future__ import annotations

import argparse
import math
import pickle
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from ..textnorm import normalize, strip_tags
from .schema import HYPS_ROOT, RESULTS_ROOT, SESSIONS, DEVICES, read_jsonl, write_jsonl, recordings, split_recording

BEST = "moss-reattr__split+centroid-m0.05-nonovlonly"
MOSS = "moss_transcribe_diarize"
PREFIX = {BEST: "moss-hf", MOSS: "moss-hf-base"}
OUT = RESULTS_ROOT / "phase2" / "homophone"
CACHE = RESULTS_ROOT / "phase2" / "cache" / "homophone"
CJK = re.compile(r"[一-鿿]+")


def _is_cjk(s):
    return all("一" <= c <= "鿿" for c in s)


# ------------------------------------------------------------------------------ text helpers ----
def set_norm_chars(h, mapping):
    """Return Hyp with normalised char positions {ci: newchar} replaced, editing the raw text in place
    when each affected raw char maps to exactly one normalised char (always true for CJK)."""
    text = h.text or ""
    if strip_tags(text) == text:
        raw = list(text)
        pos, k = {}, 0
        for p, ch in enumerate(raw):
            n = normalize(ch)
            if len(n) == 1:
                pos[k] = p
            k += len(n)
        if all(ci in pos for ci in mapping):
            for ci, c in mapping.items():
                raw[pos[ci]] = c
            return h.replace(text="".join(raw))
    toks = list(normalize(text))
    for ci, c in mapping.items():
        toks[ci] = c
    return h.replace(text="".join(toks))


# ----------------------------------------------------------------------------------- pinyin ----
@lru_cache(maxsize=200000)
def pykey(s: str, tone: bool):
    from pypinyin import lazy_pinyin, pinyin, Style
    if tone:
        return tuple(x[0] for x in pinyin(s, style=Style.TONE3, neutral_tone_with_five=True))
    return tuple(lazy_pinyin(s))


_JIEBA = None
_INDEX = {}


def jieba_dt():
    global _JIEBA
    if _JIEBA is None:
        import logging
        import warnings
        warnings.filterwarnings("ignore")
        import jieba
        jieba.setLogLevel(logging.WARNING)
        jieba.initialize()
        _JIEBA = jieba
    return _JIEBA


def freq(w):
    return jieba_dt().dt.FREQ.get(w, 0)


def lex_index(tone: bool):
    """{pinyin key: [(word, freq), ...] sorted by freq desc} over jieba dictionary words of 2-4 CJK chars."""
    if tone in _INDEX:
        return _INDEX[tone]
    p = CACHE / f"lex_index_{'tone' if tone else 'toneless'}.pkl"
    if p.exists():
        _INDEX[tone] = pickle.loads(p.read_bytes())
        return _INDEX[tone]
    J = jieba_dt()
    idx = defaultdict(list)
    for w, f in J.dt.FREQ.items():
        if f > 0 and 2 <= len(w) <= 4 and _is_cjk(w):
            idx[pykey(w, tone)].append((w, f))
    idx = {k: sorted(v, key=lambda x: -x[1]) for k, v in idx.items()}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(idx))
    _INDEX[tone] = idx
    return idx


# -------------------------------------------------------------------------------- mechanisms ----
def parse_config(cfg: str) -> dict:
    """lex-{tl|t}-f{F}-n{N}-r{zero|R}  |  cons-{tl|t}-k{K}-{token|ngram}  |  noop"""
    if cfg == "noop":
        return dict(mech="noop")
    parts = cfg.split("-")
    d = dict(mech=parts[0], tone=parts[1] == "t")
    for p in parts[2:]:
        if p in ("token", "ngram"):
            d["mode"] = p
        elif p[0] == "f":
            d["f"] = float(p[1:])
        elif p[0] == "n":
            d["n"] = int(p[1:])
        elif p[0] == "r":
            d["r"] = None if p[1:] == "zero" else float(p[1:])
        elif p[0] == "k":
            d["k"] = float(p[1:])
    return d


def lex_run(run: str, c: dict):
    """Edit one CJK run with mechanism (a). Returns new run string."""
    J = jieba_dt()
    idx = lex_index(c["tone"])
    toks = J.lcut(run, HMM=False)
    bounds = [0]
    for t in toks:
        bounds.append(bounds[-1] + len(t))
    spans = [(i, j) for a, i in enumerate(bounds) for j in bounds[a + 1:] if 2 <= j - i <= c["n"]]
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    out = list(run)
    taken = [False] * len(run)
    for i, j in spans:
        if any(taken[i:j]):
            continue
        ng = run[i:j]
        fng = freq(ng)
        if c.get("r") is None:
            if fng > 0:
                continue
        cands = idx.get(pykey(ng, c["tone"]), [])
        best = next(((w, f) for w, f in cands if w != ng), None)
        if best is None or best[1] <= c["f"]:
            continue
        if c.get("r") is not None and not (fng * c["r"] < best[1]):
            continue
        for q in range(i, j):
            out[q] = best[0][q - i]
            taken[q] = True
    return "".join(out)


def cons_counts(hyps, c):
    J = jieba_dt()
    cnt = Counter()
    for h in hyps:
        for run in CJK.findall(h.text or ""):
            if c["mode"] == "ngram":
                for L in (2, 3):
                    for i in range(len(run) - L + 1):
                        cnt[run[i:i + L]] += 1
            else:
                for t in J.lcut(run, HMM=True):
                    if 2 <= len(t) <= 3:
                        cnt[t] += 1
    groups = defaultdict(set)
    for w in cnt:
        groups[pykey(w, c["tone"])].add(w)
    return cnt, groups


def cons_run(run, c, cnt, groups):
    J = jieba_dt()
    out = []
    for t in J.lcut(run, HMM=True):
        if 2 <= len(t) <= 3 and _is_cjk(t):
            own = max(cnt.get(t, 0), 1)
            vs = [v for v in groups.get(pykey(t, c["tone"]), ()) if v != t and len(v) == len(t)]
            if vs:
                v = max(vs, key=lambda x: (cnt[x], x))
                if cnt[v] >= c["k"] * own:
                    t = v
        out.append(t)
    return "".join(out)


def apply_config(hyps, cfg):
    """Returns (new_hyps, edits) where edits = [(seg_idx, ci, old, new)] in normalised char positions."""
    c = parse_config(cfg)
    if c["mech"] == "noop":
        return list(hyps), []
    if c["mech"] == "cons":
        cnt, groups = cons_counts(hyps, c)
    out, edits = [], []
    for si, h in enumerate(hyps):
        text = h.text or ""
        if len(normalize(text)) <= 1:
            out.append(h)
            continue
        if c["mech"] == "lex":
            new = CJK.sub(lambda m: lex_run(m.group(0), c), text)
        else:
            new = CJK.sub(lambda m: cons_run(m.group(0), c, cnt, groups), text)
        if new != text:
            a, b = normalize(text), normalize(new)
            assert len(a) == len(b), (text, new)
            for ci, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    edits.append((si, ci, x, y))
            h = h.replace(text=new)
        out.append(h)
    return out, edits


# ---------------------------------------------------------------------------------- configs ----
F_GRID = [100000, 30000, 10000, 3000, 1000, 300, 100, 30]
N_GRID = [2, 3, 4]
R_GRID = ["zero", "100", "10"]
K_GRID = [10, 6, 4, 3, 2]


def grid_configs():
    """Ordered from conservative to aggressive within each family (LOSO ties -> first)."""
    fam = {}
    for tone in ("tl", "t"):
        for r in R_GRID:
            fam[f"lex-{tone}-r{r}"] = [f"lex-{tone}-f{f}-n{n}-r{r}" for n in N_GRID for f in F_GRID]
        for mode in ("token", "ngram"):
            fam[f"cons-{tone}-{mode}"] = [f"cons-{tone}-k{k}-{mode}" for k in K_GRID]
    # families used for the reported LOSO (spec = r zero only for lex; extension families separate)
    return fam


def _task(args):
    system, key, cfg = args
    from . import p2score as P
    hyps = read_jsonl(HYPS_ROOT / system / f"{key}.jsonl")
    new, edits = apply_config(hyps, cfg)
    try:
        m = P.score(f"hf:{cfg}", key, new, fast=True)
    except FileNotFoundError:  # concurrent writers of the same cache file (identical outputs)
        m = P.score(f"hf:{cfg}", key, new, fast=True)
    pr = edit_precision(system, key, edits)
    return dict(system=system, recording=key, config=cfg, cpCER=100 * m["cpCER"], n_edits=len(edits),
                **{f"or_{k}": pr.get(k, 0) for k in PREC_KEYS})


def loso(gs, configs):
    """gs[(cfg, session)] = mean cpCER over the session's two devices. Parameters chosen on the other two
    sessions (4 recordings, both devices) and applied to both devices of the held-out session."""
    sel = {}
    for s in SESSIONS:
        tr = [t for t in SESSIONS if t != s]
        sel[s] = min(configs, key=lambda c: (sum(gs[(c, t)] for t in tr), configs.index(c)))
    return sel


# ------------------------------------------------------------------------------- precision ----
PREC_KEYS = ("fixed", "broke", "wrong2wrong", "on_ins", "unaligned")


@lru_cache(maxsize=None)
def _orig_alignment(system, key):
    from .error_budget import align
    from .schema import load_reference
    al = align(load_reference(key), read_jsonl(HYPS_ROOT / system / f"{key}.jsonl"))
    return {(o["h"]["seg"], o["h"]["ci"]): (o["op"], o["r"]["c"] if o["r"] else None)
            for o in al["ops"] if o["h"] is not None}


def edit_precision(system, key, edits):
    """ORACLE (reference-aware): classify each edited normalised char via the cpCER alignment of the
    ORIGINAL hyp: fixed (S -> now equals the ref char), broke (was a correct char), wrong2wrong (S, still
    wrong), on_ins (char was an insertion), unaligned."""
    if not edits:
        return Counter()
    where = _orig_alignment(system, key)
    res = Counter()
    for si, ci, x, y in edits:
        o = where.get((si, ci))
        if o is None:
            res["unaligned"] += 1
        elif o[0] == "C":
            res["broke"] += 1
        elif o[0] == "S":
            res["fixed" if o[1] == y else "wrong2wrong"] += 1
        else:
            res["on_ins"] += 1
    return res


# --------------------------------------------------------------------------------- driver ----
def write_system(system, name, cfg_by_session, label):
    """Write hyps/<name>/<rec>.jsonl with the config for each session; returns per-rec edit stats."""
    stats = []
    for key in recordings():
        sess, dev = split_recording(key)
        cfg = cfg_by_session[sess]
        hyps = read_jsonl(HYPS_ROOT / system / f"{key}.jsonl")
        new, edits = apply_config(hyps, cfg)
        new = [h.replace(system=name, provenance={"anchor": system, "method": "homophone_fix",
                                                  "config": cfg, "selection": label,
                                                  "orig_text": h0.text if h0.text != h.text else None})
               for h, h0 in zip(new, hyps)]
        write_jsonl(new, HYPS_ROOT / name / f"{key}.jsonl")
        pr = edit_precision(system, key, edits)
        stats.append(dict(system=name, anchor=system, recording=key, config=cfg, selection=label,
                          n_edits=len(edits), n_edited_segments=len({e[0] for e in edits}),
                          **{f"or_{k}": pr.get(k, 0) for k in PREC_KEYS},
                          examples="; ".join(f"{x}->{y}" for _, _, x, y in edits[:15])))
    return stats


def grid(jobs=24):
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    lex_index(False), lex_index(True)
    fams = grid_configs()
    allcfg = ["noop"] + [c for v in fams.values() for c in v]
    tasks = [(s, k, c) for s in (BEST, MOSS) for k in recordings() for c in allcfg]
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_task, tasks, chunksize=8))
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "grid.csv", index=False)
    return g


# Families reported in the main table. lex r=zero is the specified mechanism (a); r10/r100 relax
# "n-gram frequency 0" to "n-gram frequency < candidate/R" (extension, reported separately).
MAIN_FAMS = ["lex-tl-rzero", "lex-t-rzero", "cons-tl-token", "cons-t-token", "cons-tl-ngram", "cons-t-ngram"]
EXT_FAMS = ["lex-tl-r100", "lex-t-r100", "lex-tl-r10", "lex-t-r10"]
# fixed representative active configs (written as hyps so their edits can be inspected; NOT selected
# on the data: the most edits at <= ~0.2 pp in-sample cost for each mechanism)
REPR = ["lex-tl-f10000-n2-rzero", "lex-t-f1000-n2-rzero", "cons-tl-k3-token", "cons-t-k2-token"]


def summarize(g):
    import pandas as pd
    from . import p2score as P
    fams = grid_configs()
    g = g.copy()
    g["session"] = g.recording.str.split("_").str[0]
    g["device"] = g.recording.str.split("_").str[1]
    loso_rows, written, stats = [], [], []
    for system in (BEST, MOSS):
        gg = g[g.system == system]
        piv = gg.groupby(["config", "session"]).cpCER.mean().to_dict()
        per = gg.set_index(["config", "recording"]).cpCER.to_dict()
        fam_list = [(f, fams[f]) for f in MAIN_FAMS + EXT_FAMS] + [
            ("lex-ANY (all lex configs incl. extensions)", [c for f, v in fams.items() if f.startswith("lex") for c in v]),
            ("cons-ANY", [c for f, v in fams.items() if f.startswith("cons") for c in v])]
        for fam, cfgs in fam_list:
            cfgs = ["noop"] + cfgs
            ins = min(cfgs, key=lambda c: (sum(piv[(c, s)] for s in SESSIONS), cfgs.index(c)))
            ned = gg.groupby("config").n_edits.sum()
            act = [c for c in cfgs if c != "noop" and ned.get(c, 0) > 0]
            ins_act = min(act, key=lambda c: (sum(piv[(c, s)] for s in SESSIONS), act.index(c)))
            sel = loso(piv, cfgs)
            row = dict(system=system, family=fam, insample_cfg=ins, best_active_cfg=ins_act)
            for d in DEVICES:
                row[f"noop_{d}"] = sum(per[("noop", f"{s}_{d}")] for s in SESSIONS) / 3
                row[f"insample_{d}"] = sum(per[(ins, f"{s}_{d}")] for s in SESSIONS) / 3
                row[f"best_active_{d}"] = sum(per[(ins_act, f"{s}_{d}")] for s in SESSIONS) / 3
                row[f"LOSO_{d}"] = sum(per[(sel[s], f"{s}_{d}")] for s in SESSIONS) / 3
            row["best_active_edits"] = int(gg[gg.config == ins_act].n_edits.sum())
            row["LOSO_selected"] = "; ".join(f"{s}:{sel[s]}" for s in SESSIONS)
            loso_rows.append(row)
            if fam in MAIN_FAMS[:4]:
                pre = PREFIX[system]
                name = f"{pre}__{fam}-loso"
                stats += write_system(system, name, sel, "LOSO")
                written.append(name)
        for cfg in REPR:
            name = f"{PREFIX[system]}__{cfg}"
            stats += write_system(system, name, {s: cfg for s in SESSIONS}, "fixed representative")
            written.append(name)
    L = pd.DataFrame(loso_rows)
    L.to_csv(OUT / "loso.csv", index=False)
    S = pd.DataFrame(stats)
    S.to_csv(OUT / "edits.csv", index=False)
    full = []
    for anchor_sys, pre in ((BEST, "moss-hf"), (MOSS, "moss-hf-base")):
        rows = P.score_systems([anchor_sys] + [w for w in written if w.startswith(pre + "__")])
        full.append(rows.assign(anchor=anchor_sys))
    df = pd.concat(full, ignore_index=True)
    return g, L, S, df


def _precision_table(g):
    import pandas as pd
    a = g.groupby(["system", "config"])[["n_edits"] + [f"or_{k}" for k in PREC_KEYS]].sum().reset_index()
    noop = g[g.config == "noop"].groupby("system").cpCER.mean()
    m = g.groupby(["system", "config"]).cpCER.mean().reset_index()
    a = a.merge(m, on=["system", "config"])
    a["d_cpCER_mean6"] = a.cpCER - a.system.map(noop)
    a["precision_ORACLE"] = a.or_fixed / a.n_edits.where(a.n_edits > 0)
    a["net_chars"] = a.or_fixed - a.or_broke
    return a


def _diagnosis():
    """Where do the same-pinyin substitutions of the best anchor sit w.r.t. jieba's dictionary?"""
    from .error_budget import align, sub_class
    from .schema import load_reference
    J = jieba_dt()
    c = Counter()
    for key in recordings():
        hyps = read_jsonl(HYPS_ROOT / BEST / f"{key}.jsonl")
        for o in align(load_reference(key), hyps)["ops"]:
            if o["op"] == "S" and sub_class(o["r"]["c"], o["h"]["c"]).startswith("hom"):
                t = normalize(hyps[o["h"]["seg"]].text or "")
                ci, p = o["h"]["ci"], 0
                for tok in J.lcut(t, HMM=False):
                    if p <= ci < p + len(tok):
                        break
                    p += len(tok)
                c["in_multichar_dict_word" if len(tok) > 1 else "single_char_token"] += 1
    n = sum(c.values())
    return (f"Of the {n} same-pinyin substitutions of the best anchor (6 recordings), "
            f"{c['in_multichar_dict_word']} ({100 * c['in_multichar_dict_word'] / n:.0f}%) sit inside a multi-char "
            f"jieba dictionary word in the hypothesis (e.g. 拉基 for 垃圾, freq 4 in jieba; invisible to an OOV test) and "
            f"{c['single_char_token']} ({100 * c['single_char_token'] / n:.0f}%) are single-char tokens (他/她, 那/哪, "
            f"的/得, 吗/嘛, 包/爆, 买/卖: the wrong character is itself a valid word, so only syntax/semantics can "
            f"decide). Conversely, OOV 2-char spans in casual speech are mostly word-boundary bigrams (小的, 个加, 是先) "
            f"that are correct text: the lexicon rule turns them into frequent dictionary words (晓得, 各家, 事先) and "
            f"its ORACLE precision is 0-2%.")


def report(g, L, S, df):
    import pandas as pd
    from . import p2score as P
    from .common import md_table
    bud = pd.read_csv(OUT / "error_budget.csv")
    bud_m = pd.read_csv(OUT / "error_budget__moss_transcribe_diarize.csv") if (OUT / "error_budget__moss_transcribe_diarize.csv").exists() else None
    prec = _precision_table(g)
    prec.to_csv(OUT / "precision_by_config.csv", index=False)
    # results.csv: full metrics per recording + MEAN for every written system, both anchors
    tabs = []
    for anchor_sys in (BEST, MOSS):
        d = df[df.anchor == anchor_sys].drop(columns="anchor")
        for dev in DEVICES:
            t = P.device_table(d, dev, baseline=anchor_sys).assign(device=dev, anchor=anchor_sys)
            t = t.rename(columns={"d_cpCER_vs_moss": "d_cpCER_vs_anchor"})
            tabs.append(t)
    R = pd.concat(tabs, ignore_index=True)
    E = S.groupby(["system", "recording"])[["n_edits"] + [f"or_{k}" for k in PREC_KEYS]].sum().reset_index()
    E["session"] = E.recording.str.split("_").str[0]
    E["device"] = E.recording.str.split("_").str[1]
    R = R.merge(E.drop(columns="recording"), on=["system", "session", "device"], how="left")
    cer = df.copy()
    cer["recording"] = cer.session + "_" + cer.device
    R = R.merge(cer[["system", "session", "device", "CER"]].assign(CER=lambda x: 100 * x.CER),
                on=["system", "session", "device"], how="left")
    for dev in DEVICES:  # MEAN rows: CER / edits
        for sysn in R.system.unique():
            msk = (R.system == sysn) & (R.device == dev)
            mean_msk = msk & R.session.astype(str).str.startswith("MEAN")
            R.loc[mean_msk, "CER"] = R.loc[msk & ~mean_msk, "CER"].mean()
            for k in ["n_edits"] + [f"or_{k}" for k in PREC_KEYS]:
                R.loc[mean_msk, k] = R.loc[msk & ~mean_msk, k].sum()
    R.to_csv(OUT / "results.csv", index=False)

    C = ["recording", "cpCER", "sub_hom", "sub_hom_tone", "sub_inifin", "sub_other", "del_paired",
         "ins_paired", "del_unp", "ins_unp", "sum_check", "ORACLE_hom_cpCER", "ORACLE_hom_tone_cpCER"]
    def ovl_tab(b):
        rows = []
        for _, r in b.iterrows():
            for reg in ("ovl", "nonovl"):
                rows.append(dict(recording=r.recording, region=reg,
                                 **{c: r[f"{c}_{reg}"] for c in ["sub_hom", "sub_hom_tone", "sub_inifin", "sub_other",
                                                                 "del_paired", "ins_paired", "del_unp", "ins_unp"]}))
        return pd.DataFrame(rows)
    lines = ["# Phase 2 — homophone error budget and homophone-constrained correction", "",
             "CPU only, cached hypotheses. **Part 1 is a reference-aware dev analysis** (error budget and ORACLE "
             "ceilings). Part 2 is reference-free at inference: edits use only the same recording's hypothesis text "
             "(one device), pypinyin and jieba's built-in dictionary; references are used only for scoring, LOSO "
             "selection and the ORACLE precision columns. Code: `mtasr/ensemble/error_budget.py`, "
             "`mtasr/ensemble/homophone_fix.py`.", "",
             "## Part 1 — error budget of the current best (`moss-reattr__split+centroid-m0.05-nonovlonly`), DEV ANALYSIS WITH REFERENCE", "",
             "Method: meeteval cpCER speaker assignment (scorer's `compute_cpcer`), then a per-pair Levenshtein "
             "character alignment (rapidfuzz editops; total errors = cpCER errors exactly, `sum_check`; the S/I/D split "
             "can differ from meeteval's by tie-breaking). All numbers in percentage points of reference chars. "
             "`sub_hom` = same toneless pinyin (pypinyin default single-char reading), `sub_hom_tone` = the subset that "
             "also has the same tone (included in `sub_hom`), `sub_inifin` = same non-empty initial or same final but "
             "not same syllable, `sub_other` = rest. `del/ins_paired` = deletion run on reference speaker A matched "
             "(rapidfuzz partial-ratio >= 80, >= 2 chars, +-3 s) to an insertion run on a hypothesis speaker other "
             "than A's assigned one (= speaker-attribution error); `_unp` = the rest. Overlap: reference chars by their "
             "utterance's overlap flag (same definition as CER_ovl); inserted chars by their (uniformly spread) time "
             "inside the union of overlapped reference utterances.", "",
             "### Per recording + MEAN (total = ovl + nonovl)", "", md_table(bud[C]), "",
             "### Overlap vs non-overlap split", "", md_table(ovl_tab(bud)), "",
             "### Convention cases (counts per recording; MEAN rows = mean count)", "",
             md_table(bud[["recording", "sub_ta_pp", "sub_er_ha", "del_er", "ins_er", "del_ha", "ins_ha", "sub_hom_anyreading"]]), "",
             "`sub_ta_pp` = 他/她/它 confusions (pp); `sub_er_ha` = substitutions involving 儿 or 哈 (count); "
             "`sub_hom_anyreading` = same-pinyin when any heteronym reading counts (pp, upper variant of `sub_hom`).", "",
             "**ORACLE homophone-only corrector**: `ORACLE_hom_cpCER` = cpCER after replacing every same-pinyin "
             "substituted character by the reference character and re-scoring (toneless); `ORACLE_hom_tone_cpCER` "
             "the tone-sensitive version. NOT achievable; an upper bound for any homophone corrector.", ""]
    if bud_m is not None:
        lines += ["### Same budget on the MOSS baseline (for reference)", "", md_table(bud_m[C]), ""]
    for dev in DEVICES:
        sp = pd.read_csv(OUT / f"sub_pairs_{dev}.csv").head(30)
        lines += [f"### Top-30 substitution pairs, {dev} (summed over the 3 sessions; ref -> hyp)", "", md_table(sp), ""]
    lines += ["## Part 2 — reference-free homophone-constrained correction", "",
              "Configs: `lex-{tl|t}-f{F}-n{N}-r{zero|R}` = mechanism (a), toneless (tl) or tone-sensitive (t) pinyin, "
              "candidate dictionary frequency > F, spans of whole jieba tokens of 2..N chars, n-gram frequency must be "
              "0 (`rzero` = as specified) or < candidate/R (`r100`, `r10` = extension). "
              "`cons-{tl|t}-k{K}-{token|ngram}` = mechanism (b): a 2-3-char jieba token is replaced by a same-pinyin "
              "spelling occurring >= K times as often in the same recording's transcript. Single-character segments are "
              "never edited. Grid: F in {1e5,3e4,1e4,3e3,1e3,300,100,30}, N in {2,3,4}, K in {10,6,4,3,2}.", "",
              "LOSO: for each held-out session the config with the lowest mean cpCER over the other two sessions "
              "(both devices, parameters shared across D1/R1) is applied to both devices of the held-out session; "
              "the no-op is in every grid and wins ties (conservative). In-sample = best config on all 6 recordings.", "",
              "### In-sample / LOSO per family (cpCER MEAN, %)", "",
              md_table(L.drop(columns=["LOSO_selected"])), "",
              "LOSO selections: " + "; ".join(f"`{r.system.split('__')[0][:12]}/{r.family}`: {r.LOSO_selected}"
                                               for r in L.itertuples() if r.family in MAIN_FAMS), "",
              "### Edits and ORACLE precision per config (both devices, all 3 sessions summed; d_cpCER = mean over 6 recordings vs no-op)", "",
              "`or_fixed` = edited char now equals the reference char; `or_broke` = edited char was correct before; "
              "`or_wrong2wrong` = was a substitution and is still wrong; `or_on_ins` = edited char was an insertion. "
              "precision_ORACLE = fixed / edits.", "",
              md_table(prec[prec.n_edits > 0].sort_values(["system", "config"]), 3), "",
              "### Written systems: cpCER, CER, CER_nonovl, S/I/D per recording + MEAN", "",
              "`*-loso` = LOSO composite (config per held-out session); the four fixed representative configs "
              "(" + ", ".join(f"`{c}`" for c in REPR) + ") are written so their edits can be inspected "
              "(per-segment `provenance.orig_text`); they were picked as illustrative operating points, not as results. "
              "MEAN rows: n_edits and or_* are SUMS over the 3 sessions of that device.", ""]
    show = ["system", "session", "cpCER", "d_cpCER_vs_anchor", "CER", "CER_nonovl", "cpCER_sub_rate", "cpCER_ins_rate",
            "cpCER_del_rate", "n_edits", "or_fixed", "or_broke", "or_wrong2wrong", "or_on_ins"]
    for anchor_sys in (BEST, MOSS):
        for dev in DEVICES:
            t = R[(R.anchor == anchor_sys) & (R.device == dev)]
            lines += [f"#### anchor `{anchor_sys}`, {dev}", "", md_table(t[show]), ""]
    ex = S[S.selection == "fixed representative"].copy()
    lines += ["### Example edits (first 15 per recording, fixed representative configs, best anchor)", "",
              md_table(ex[ex.anchor == BEST][["system", "recording", "n_edits", "or_fixed", "or_broke", "examples"]]), ""]
    lines += ["## Diagnosis (ORACLE, reference-aware)", "", _diagnosis(), ""]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", "utf-8")
    print(f"[homophone] wrote {OUT/'results.md'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "summarize", "apply"])
    ap.add_argument("--system", default=BEST)
    ap.add_argument("--config")
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args(argv)
    if a.cmd == "apply":
        name = a.out or f"{PREFIX.get(a.system, 'hf')}__{a.config}"
        st = write_system(a.system, name, {s: a.config for s in SESSIONS}, "manual")
        for r in st:
            print(r)
        return
    if a.cmd == "grid":
        g = grid(a.jobs)
    else:
        import pandas as pd
        g = pd.read_csv(OUT / "grid.csv")
    report(*summarize(g))


if __name__ == "__main__":
    main()
