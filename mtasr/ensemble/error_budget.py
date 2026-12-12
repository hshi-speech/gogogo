"""Phase 2 dev analysis (REFERENCE-AWARE): cpCER error budget of a system.

For every recording the cpCER speaker assignment of meeteval (the scorer's `compute_cpcer`) is reused;
each assigned (ref speaker, hyp speaker) pair is then aligned at the character level with a
Levenshtein alignment (rapidfuzz editops; same distance as meeteval, ties may differ in S/I/D split),
unassigned reference speakers count as all-deleted, unassigned hypothesis speakers as all-inserted.

Categories (all in % of reference chars):
  sub_hom   same toneless pinyin (default single-char reading); sub_hom_tone = subset with same tone
  sub_inifin same initial (non-empty) or same final only;  sub_other  everything else
  del_paired / ins_paired  deletion run on ref speaker A and insertion run on hyp speaker B != hyp(A)
            within +-3 s with rapidfuzz partial-ratio >= 80 and >= 2 matched chars (attribution error)
  del_unp / ins_unp  the rest (missing speech / hallucinated or extra text)
Each split into ovl / nonovl: ref chars by their utterance's overlap flag (mtasr.evaluate.overlap_flags,
same as CER_ovl); hyp-only chars (insertions) by the time of the char (spread uniformly over the
segment) inside the union of overlapped reference utterances.

    .venv/bin/python -m mtasr.ensemble.error_budget [--system NAME] [--out DIR]
"""
from __future__ import annotations

import argparse
import bisect
from collections import Counter
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .. import evaluate as EV
from ..textnorm import tokenize
from .schema import HYPS_ROOT, RESULTS_ROOT, read_jsonl, load_reference, recordings, split_recording

BEST = "moss-reattr__split+centroid-m0.05-nonovlonly"
MOSS = "moss_transcribe_diarize"
OUT = RESULTS_ROOT / "phase2" / "homophone"
PAIR_WIN = 3.0
PAIR_SIM = 80.0
PAIR_MIN = 2


# ------------------------------------------------------------------------------------ pinyin ----
@lru_cache(maxsize=None)
def py_char(c: str):
    """(toneless, tone3, initial, final) of a single char, default context-free reading."""
    from pypinyin import lazy_pinyin, pinyin, Style
    if not ("一" <= c <= "鿿"):
        return (c, c, "", "")
    t = lazy_pinyin(c)[0]
    t3 = pinyin(c, style=Style.TONE3, neutral_tone_with_five=True)[0][0]
    ini = pinyin(c, style=Style.INITIALS, strict=False)[0][0]
    fin = pinyin(c, style=Style.FINALS, strict=False)[0][0]
    return (t, t3, ini, fin)


@lru_cache(maxsize=None)
def py_any(c: str):
    from pypinyin import lazy_pinyin, pinyin, Style
    if not ("一" <= c <= "鿿"):
        return frozenset([c])
    return frozenset(pinyin(c, style=Style.NORMAL, heteronym=True)[0])


def sub_class(r: str, h: str) -> str:
    pr, ph = py_char(r), py_char(h)
    if pr[0] == ph[0] and "一" <= r <= "鿿" and "一" <= h <= "鿿":
        return "hom_sametone" if pr[1] == ph[1] else "hom_difftone"
    if (pr[2] and pr[2] == ph[2]) or (pr[3] and pr[3] == ph[3]):
        return "inifin"
    return "other"


# --------------------------------------------------------------------------------- alignment ----
def _region(ref):
    flags = EV.overlap_flags(ref)
    reg = EV._union([(u.start, u.end) for u, f in zip(ref, flags) if f])
    starts = [a for a, _ in reg]

    def inside(t):
        i = bisect.bisect_right(starts, t) - 1
        return i >= 0 and reg[i][0] <= t <= reg[i][1]
    return flags, inside


def char_streams(hyps, ref_flags=None, inside=None):
    """{speaker: [dict(seg, ci, t, c, ovl)]} in the scorer's per-speaker order (stable sort by start)."""
    out = {}
    order = sorted(range(len(hyps)), key=lambda i: hyps[i].start)
    for i in order:
        h = hyps[i]
        toks = tokenize(h.text or "")
        n = len(toks)
        for ci, c in enumerate(toks):
            t = h.start + (ci + 0.5) * (h.end - h.start) / n
            ovl = ref_flags[i] if ref_flags is not None else (inside(t) if inside else False)
            out.setdefault(h.speaker, []).append(dict(seg=i, ci=ci, t=t, c=c, ovl=bool(ovl)))
    return out


def align(ref_hyps, hyps):
    """Character alignment under the cpCER assignment.
    Returns dict(ops=[...], assign, ref_chars, cp) where each op is
    dict(op in {C,S,D,I}, r=refchar-record|None, h=hypchar-record|None, rspk, hspk)."""
    ref = [h.to_utterance() for h in ref_hyps]
    segs = [h.to_segment() for h in hyps]
    cp = EV.compute_cpcer(ref, segs)
    assign = cp["speaker_assignment"]
    flags, inside = _region(ref)
    R = char_streams(ref_hyps, ref_flags=flags)
    H = char_streams(hyps, inside=inside)
    ops = []
    used_h = set()
    for rs, hs in assign.items():
        rc = R.get(rs, [])
        if hs is None or hs not in H:
            ops += [dict(op="D", r=x, h=None, rspk=rs, hspk=None) for x in rc]
            continue
        used_h.add(hs)
        hc = H[hs]
        a = "".join(x["c"] for x in rc)
        b = "".join(x["c"] for x in hc)
        eo = Levenshtein.editops(a, b)
        i = j = 0
        for tag, si, dj in list(eo) + [("end", len(a), len(b))]:
            while i < si and j < dj:
                ops.append(dict(op="C", r=rc[i], h=hc[j], rspk=rs, hspk=hs))
                i += 1
                j += 1
            if tag == "replace":
                ops.append(dict(op="S", r=rc[i], h=hc[j], rspk=rs, hspk=hs)); i += 1; j += 1
            elif tag == "delete":
                ops.append(dict(op="D", r=rc[i], h=None, rspk=rs, hspk=hs)); i += 1
            elif tag == "insert":
                ops.append(dict(op="I", r=None, h=hc[j], rspk=rs, hspk=hs)); j += 1
    for hs, hc in H.items():
        if hs not in used_h:
            ops += [dict(op="I", r=None, h=x, rspk=None, hspk=hs) for x in hc]
    nref = sum(len(v) for v in R.values())
    return dict(ops=ops, assign=assign, ref_chars=nref, cp=cp)


# ------------------------------------------------------------------------- paired insertions ----
def _runs(ops, kind):
    """Contiguous runs of D (per ref speaker / utterance) or I (per hyp speaker / segment) ops."""
    runs, cur, key = [], [], None
    for k, o in enumerate(ops):
        if o["op"] == kind:
            x = o["r"] if kind == "D" else o["h"]
            spk = o["rspk"] if kind == "D" else o["hspk"]
            kk = (spk, x["seg"])
            if cur and kk == key and k == cur[-1] + 1:
                cur.append(k)
            else:
                if cur:
                    runs.append(cur)
                cur, key = [k], kk
        else:
            if cur:
                runs.append(cur)
            cur, key = [], None
    if cur:
        runs.append(cur)
    return runs


def mark_paired(al):
    """Sets op['paired']=True on D and I ops that form cross-speaker attribution pairs."""
    ops, assign = al["ops"], al["assign"]
    for o in ops:
        o["paired"] = False
    druns = _runs(ops, "D")
    iruns = _runs(ops, "I")
    irun_info = []
    for run in iruns:
        xs = [ops[k]["h"] for k in run]
        irun_info.append(dict(idx=run, spk=ops[run[0]]["hspk"], t0=xs[0]["t"], t1=xs[-1]["t"],
                              chars=[x["c"] for x in xs], used=[False] * len(run)))
    irun_info.sort(key=lambda r: r["t0"])
    i_t0 = [r["t0"] for r in irun_info]
    druns.sort(key=lambda r: -len(r))
    for run in druns:
        if len(run) < PAIR_MIN:
            continue
        xs = [ops[k]["r"] for k in run]
        rs = ops[run[0]]["rspk"]
        own_h = assign.get(rs)
        t0, t1 = xs[0]["t"] - PAIR_WIN, xs[-1]["t"] + PAIR_WIN
        dused = [False] * len(run)
        lo = bisect.bisect_left(i_t0, t0 - 120)  # runs are short; generous lower bound
        cands = [r for r in irun_info[lo:] if r["t0"] <= t1 and r["t1"] >= t0 and r["spk"] != own_h]
        cands.sort(key=lambda r: abs((r["t0"] + r["t1"]) / 2 - (xs[0]["t"] + xs[-1]["t"]) / 2))
        changed = True
        while changed:
            changed = False
            for c in cands:
                d = "".join("\x01" if u else x["c"] for x, u in zip(xs, dused))
                s = "".join("\x02" if u else ch for ch, u in zip(c["chars"], c["used"]))
                if d.count("\x01") > len(d) - PAIR_MIN or s.count("\x02") > len(s) - PAIR_MIN:
                    continue
                al2 = _partial(d, s)
                if al2 is None:
                    continue
                (ds, de, ss, se) = al2
                for k in range(ds, de):
                    if not dused[k]:
                        dused[k] = True
                        ops[run[k]]["paired"] = True
                for k in range(ss, se):
                    if not c["used"][k]:
                        c["used"][k] = True
                        ops[c["idx"][k]]["paired"] = True
                changed = True
    return al


def _partial(d, s):
    """Best local match between d (deleted) and s (inserted); returns (d_start, d_end, s_start, s_end)
    if the partial-ratio similarity >= PAIR_SIM and both sides have >= PAIR_MIN real chars."""
    if len(d) <= len(s):
        r = fuzz.partial_ratio_alignment(d, s, score_cutoff=PAIR_SIM)
        if r is None:
            return None
        ds, de, ss, se = r.src_start, r.src_end, r.dest_start, r.dest_end
    else:
        r = fuzz.partial_ratio_alignment(s, d, score_cutoff=PAIR_SIM)
        if r is None:
            return None
        ss, se, ds, de = r.src_start, r.src_end, r.dest_start, r.dest_end
    real_d = sum(ch != "\x01" for ch in d[ds:de])
    real_s = sum(ch != "\x02" for ch in s[ss:se])
    if real_d < PAIR_MIN or real_s < PAIR_MIN:
        return None
    return ds, de, ss, se


# ----------------------------------------------------------------------------------- budget ----
CATS = ["sub_hom", "sub_hom_tone", "sub_inifin", "sub_other", "del_paired", "ins_paired", "del_unp", "ins_unp"]


def budget(al):
    mark_paired(al)
    cnt = Counter()
    subs = Counter()
    for o in al["ops"]:
        if o["op"] == "C":
            continue
        ovl = (o["r"] or o["h"])["ovl"]
        reg = "ovl" if ovl else "nonovl"
        if o["op"] == "S":
            k = sub_class(o["r"]["c"], o["h"]["c"])
            subs[(o["r"]["c"], o["h"]["c"])] += 1
            if k.startswith("hom"):
                cnt[("sub_hom", reg)] += 1
                if k == "hom_sametone":
                    cnt[("sub_hom_tone", reg)] += 1
            else:
                cnt[("sub_" + k, reg)] += 1
        elif o["op"] == "D":
            cnt[("del_paired" if o["paired"] else "del_unp", reg)] += 1
        else:
            cnt[("ins_paired" if o["paired"] else "ins_unp", reg)] += 1
    return cnt, subs


def oracle_fix(hyps, al, tone=False):
    """ORACLE: replace every same-pinyin substituted hyp char by the reference char; returns new hyps."""
    from .homophone_fix import set_norm_chars
    fixes = {}
    for o in al["ops"]:
        if o["op"] == "S":
            k = sub_class(o["r"]["c"], o["h"]["c"])
            if k == "hom_sametone" or (k == "hom_difftone" and not tone):
                fixes.setdefault(o["h"]["seg"], {})[o["h"]["ci"]] = o["r"]["c"]
    out = list(hyps)
    for si, m in fixes.items():
        out[si] = set_norm_chars(hyps[si], m)
    return out, sum(len(m) for m in fixes.values())


def run(system=BEST, out=OUT, tag=None):
    import pandas as pd
    from .common import md_table
    tag = tag or system
    out.mkdir(parents=True, exist_ok=True)
    rows, pair_rows = [], {"D1": Counter(), "R1": Counter()}
    for key in recordings():
        sess, dev = split_recording(key)
        ref = load_reference(key)
        hyps = read_jsonl(HYPS_ROOT / system / f"{key}.jsonl")
        al = align(ref, hyps)
        cnt, subs = budget(al)
        pair_rows[dev].update(subs)
        n = al["ref_chars"]
        cp = al["cp"]
        row = dict(system=tag, recording=key, session=sess, device=dev, ref_chars=n,
                   cpCER=100 * cp["cpCER"])
        tot_err = 0
        for c in CATS:
            for reg in ("ovl", "nonovl"):
                row[f"{c}_{reg}"] = 100 * cnt[(c, reg)] / n
            row[c] = row[f"{c}_ovl"] + row[f"{c}_nonovl"]
            if c != "sub_hom_tone":
                tot_err += cnt[(c, "ovl")] + cnt[(c, "nonovl")]
        row["sum_check"] = 100 * tot_err / n
        row["n_S"] = sum(1 for o in al["ops"] if o["op"] == "S")
        row["n_D"] = sum(1 for o in al["ops"] if o["op"] == "D")
        row["n_I"] = sum(1 for o in al["ops"] if o["op"] == "I")
        row["sub_hom_anyreading"] = 100 * sum(
            1 for o in al["ops"] if o["op"] == "S" and o["r"]["c"] != o["h"]["c"]
            and py_any(o["r"]["c"]) & py_any(o["h"]["c"]) and "一" <= o["r"]["c"] <= "鿿"
            and "一" <= o["h"]["c"] <= "鿿") / n
        # convention cases
        tata = sum(v for (r, h), v in subs.items() if r in "他她它" and h in "他她它")
        row["sub_ta_pp"] = 100 * tata / n
        er = Counter()
        for o in al["ops"]:
            for side, op in (("r", "D"), ("h", "I")):
                if o["op"] == op and o[side]["c"] in "儿哈":
                    er[(o[side]["c"], op)] += 1
        row["del_er"], row["ins_er"], row["del_ha"], row["ins_ha"] = (
            er[("儿", "D")], er[("儿", "I")], er[("哈", "D")], er[("哈", "I")])
        row["sub_er_ha"] = sum(v for (r, h), v in subs.items() if r in "儿哈" or h in "儿哈")
        # ORACLE homophone ceiling (re-scored)
        refu = [h.to_utterance() for h in ref]
        for tone in (False, True):
            fixed, nfix = oracle_fix(hyps, al, tone=tone)
            c2 = EV.compute_cpcer(refu, [h.to_segment() for h in fixed])
            row[f"ORACLE_hom{'_tone' if tone else ''}_cpCER"] = 100 * c2["cpCER"]
            row[f"ORACLE_hom{'_tone' if tone else ''}_nfix"] = nfix
        rows.append(row)
        print(f"[budget] {tag} {key} cpCER {row['cpCER']:.2f} sum {row['sum_check']:.2f} "
              f"ORACLE-hom {row['ORACLE_hom_cpCER']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    means = []
    for dev in ("D1", "R1"):
        g = df[df.device == dev]
        m = {c: g[c].mean() for c in df.columns if c not in ("system", "recording", "session", "device")}
        m.update(system=tag, recording=f"MEAN {dev}", session="MEAN", device=dev)
        means.append(m)
    df = pd.concat([df, pd.DataFrame(means)], ignore_index=True)
    for dev in ("D1", "R1"):
        top = pair_rows[dev].most_common()
        prs = pd.DataFrame([dict(ref=r, hyp=h, count=v, cls=sub_class(r, h),
                                 ref_py=py_char(r)[1], hyp_py=py_char(h)[1]) for (r, h), v in top])
        prs.to_csv(out / f"sub_pairs_{dev}{'' if system == BEST else '__' + tag}.csv", index=False)
    return df, pair_rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default=BEST)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    df, _ = run(a.system, Path(a.out))
    df.to_csv(Path(a.out) / f"error_budget{'' if a.system == BEST else '__' + a.system}.csv", index=False)


if __name__ == "__main__":
    main()
