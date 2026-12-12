"""Post-diarization enhancement with speech separation (SS) or target speaker extraction (TSE).

Both strategies run AFTER diarization + segment post-processing and BEFORE ASR, on the
16 kHz mixture loaded once as an array.

overlap_ss  For every diarised segment (owner o): SS on the segment (+-margin) -> K streams,
            CAM++-embed the streams; primary = stream closest to enrollment[o]. Each other
            ("secondary") stream that carries enough speech/energy is attributed to another
            known speaker (max cosine >= tau_known; with beat_owner also > cosine to the
            owner, as in the tse strategy), stashed as "unattributed" (max cosine to
            all known < tau_new and to owner < tau_known) or discarded (ambiguous).
            Unattributed streams are clustered (agglomerative, cosine, threshold 1-tau_known);
            clusters with >= new_min_dur seconds become SPK_new_k.
tse         For every diarised segment and every hypothesised speaker p: extract p from the
            segment with the TSE backend; p != owner is kept if it has enough speech/energy and
            cos(stream, enrollment[p]) >= tau_known and > cos(stream, enrollment[owner]).

New segments get the same time span as the diarised segment they came from, are deduped
(same speaker, overlap > 50 % of the shorter one -> keep the longer; ties keep the
original diarised segment) and are ASR'd on the separated / extracted audio. The owner's
text comes from the original mixture by default (primary_source="mixture") or from the
primary / extracted stream (primary_source="separated").
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .segments import Segment, sort_segments
from .speaker.embedding import SpeakerEmbedder, build_enrollments, cosine

log = logging.getLogger("mtasr")
SR = 16000

DEFAULTS = dict(primary_source="mixture", new_speakers=True, tau_known=0.35, tau_new=0.25,
                min_active_s=0.5, min_rms_ratio=0.1, new_min_dur=10.0, margin=0.25, beat_owner=False,
                vad_rel_db=-35.0, enroll_max_s=30.0, enroll_margin=0.3,
                # tse_overlap only (see _apply_tse_overlap)
                tse_primary="mixture", overlap_source="pyannote_community1__paraformer__none",
                min_ovl_s=0.5, ovl_merge_gap=0.25, tse_discriminative=False)


def active_seconds(x: np.ndarray, ref_peak_db: float, rel_db: float = -35.0, sr: int = SR) -> float:
    """Simple energy VAD: 25 ms frames, 10 ms hop; a frame is active if its level is within
    |rel_db| dB of ``ref_peak_db`` (the loudest frame of the mixture segment)."""
    fl, hop = int(0.025 * sr), int(0.010 * sr)
    if len(x) < fl:
        return 0.0
    n = 1 + (len(x) - fl) // hop
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    db = 10 * np.log10((x[idx] ** 2).mean(axis=1) + 1e-12)
    return float((db > ref_peak_db + rel_db).sum() * hop / sr)


def frame_peak_db(x: np.ndarray, sr: int = SR) -> float:
    fl, hop = int(0.025 * sr), int(0.010 * sr)
    if len(x) < fl:
        return 10 * np.log10((x ** 2).mean() + 1e-12) if len(x) else -120.0
    n = 1 + (len(x) - fl) // hop
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    return float(10 * np.log10((x[idx] ** 2).mean(axis=1) + 1e-12).max())


def rms(x):
    return float(np.sqrt((np.asarray(x, dtype=np.float64) ** 2).mean() + 1e-12))


@dataclass
class Cand:
    """A hypothesis segment to ASR: time span, speaker, audio (None -> cut from mixture)."""
    start: float
    end: float
    speaker: str
    audio: Optional[np.ndarray] = None
    origin: str = "diar"  # diar | secondary | new | tse
    emb: Optional[np.ndarray] = None
    text: str = ""

    @property
    def dur(self):
        return self.end - self.start


def dedupe(cands: List[Cand]):
    """Same speaker, overlap > 50 % of the shorter -> keep the longer (ties keep 'diar')."""
    by = {}
    for c in cands:
        by.setdefault(c.speaker, []).append(c)
    keep, removed = [], 0
    for spk, lst in by.items():
        lst = sorted(lst, key=lambda c: (-(c.dur), c.origin != "diar"))
        kept = []
        for c in lst:
            dup = False
            for k in kept:
                ov = min(c.end, k.end) - max(c.start, k.start)
                if ov > 0.5 * min(c.dur, k.dur):
                    dup = True
                    break
            if dup:
                removed += 1
            else:
                kept.append(c)
        keep += kept
    return keep, removed


class Enhancer:
    """strategy in {overlap_ss, tse}. ``backend`` is a Separator (overlap_ss) or TSE (tse)."""

    def __init__(self, strategy: str, backend, embedder: Optional[SpeakerEmbedder] = None, **cfg):
        assert strategy in ("overlap_ss", "tse", "tse_overlap"), strategy
        self.strategy = strategy
        self.backend = backend
        self.cfg = dict(DEFAULTS)
        self.cfg.update({k: v for k, v in cfg.items() if v is not None})
        self.embedder = embedder or getattr(backend, "embedder", None) or SpeakerEmbedder()

    # ------------------------------------------------------------------ helpers
    def _cut(self, wav, s, margin):
        a = max(0, int(round((s.start - margin) * SR)))
        b = min(len(wav), int(round((s.end + margin) * SR)))
        i0 = int(round(s.start * SR)) - a
        i1 = i0 + (min(len(wav), int(round(s.end * SR))) - int(round(s.start * SR)))
        return wav[a:b], i0, i1

    def _secondary_ok(self, q, mix_seg, peak_db, stats):
        act = active_seconds(q, peak_db, self.cfg["vad_rel_db"])
        rr = rms(q) / rms(mix_seg)
        if act < self.cfg["min_active_s"] or rr < self.cfg["min_rms_ratio"]:
            stats["discarded_low_energy"] += 1
            return False
        return True

    # ------------------------------------------------------------------ main
    def set_context(self, **kw):
        """Per-file context from the pipeline (file_id, audio path); used by tse_overlap."""
        self.ctx = dict(kw)

    def apply(self, wav: np.ndarray, merged: List[Segment], to_asr: List[Segment], asr):
        if self.strategy == "tse_overlap":
            return self._apply_tse_overlap(wav, merged, to_asr, asr)
        c = self.cfg
        t0 = time.time()
        enroll, einfo = build_enrollments(wav, merged, self.embedder, max_total_s=c["enroll_max_s"],
                                          margin=c["enroll_margin"])
        spks = sorted(enroll)
        stats = dict(n_segments=len(to_asr), n_secondary=0, discarded_low_energy=0, attributed=0,
                     unattributed=0, discarded_ambiguous=0, new_speaker_members=0,
                     dropped_small_cluster=0, dedupe_removed=0, kept_secondary_segments=0,
                     same_stream_as_owner=0)
        attributed_to = {}
        cands: List[Cand] = []
        unattributed: List[Cand] = []
        if self.strategy == "overlap_ss":
            self._overlap_ss(wav, to_asr, enroll, spks, cands, unattributed, stats, attributed_to)
        else:
            self._tse(wav, to_asr, enroll, einfo, spks, cands, stats, attributed_to)
        new_spk_info = []
        if unattributed:
            if c["new_speakers"]:
                new_spk_info = self._cluster_new(unattributed, cands, stats)
            else:
                stats["dropped_new_speakers_off"] = len(unattributed)
        t_enh = time.time() - t0

        cands, stats["dedupe_removed"] = dedupe(cands)
        stats["kept_secondary_segments"] = sum(1 for x in cands if x.origin != "diar")
        # ASR
        t0 = time.time()
        arrays, idx = [], []
        for i, x in enumerate(cands):
            a = x.audio if x.audio is not None else wav[int(round(x.start * SR)):int(round(x.end * SR))]
            if len(a) >= int(0.1 * SR):
                arrays.append(np.ascontiguousarray(a, dtype=np.float32))
                idx.append(i)
        texts = asr.transcribe_arrays(arrays) if arrays else []
        for i, t in zip(idx, texts):
            cands[i].text = (t or "").strip()
        t_asr = time.time() - t0
        asr_segs = [Segment(x.start, x.end, x.speaker, x.text) for x in cands]
        added = [Segment(x.start, x.end, x.speaker) for x in cands if x.origin != "diar"]
        elog = dict(strategy=self.strategy, backend=getattr(self.backend, "name", str(self.backend)),
                    cfg={k: v for k, v in c.items()}, counts=stats,
                    attributed_per_speaker=attributed_to,
                    enrollment=einfo["speakers"], enrollment_cosine=einfo["cosine_matrix"],
                    new_speakers=new_spk_info,
                    time_enhance_s=round(t_enh, 2), time_asr_s=round(t_asr, 2))
        return sort_segments(asr_segs), added, elog

    # ------------------------------------------------------------------ overlap_ss
    def _overlap_ss(self, wav, to_asr, enroll, spks, cands, unattributed, stats, attributed_to):
        c = self.cfg
        for s in to_asr:
            o = s.speaker
            seg, i0, i1 = self._cut(wav, s, c["margin"])
            mix_core = seg[i0:i1]
            if len(seg) < int(0.3 * SR) or o not in enroll:
                cands.append(Cand(s.start, s.end, o))
                continue
            streams = self.backend.separate_array(seg)
            E = self.embedder.embed(list(streams))
            c_own = cosine(E, enroll[o][None])[:, 0]
            prim = int(np.argmax(c_own))
            cands.append(Cand(s.start, s.end, o, audio=streams[prim][i0:i1].copy()
                              if c["primary_source"] == "separated" else None))
            peak = frame_peak_db(mix_core)
            for q in range(len(streams)):
                if q == prim:
                    continue
                stats["n_secondary"] += 1
                aq = streams[q][i0:i1]
                if not self._secondary_ok(aq, mix_core, peak, stats):
                    continue
                others = [p for p in spks if p != o]
                if others:
                    cs = cosine(E[q][None], np.stack([enroll[p] for p in others]))[0]
                    j = int(np.argmax(cs))
                    c_known, p_best = float(cs[j]), others[j]
                else:
                    c_known, p_best = -1.0, None
                if c_known >= c["tau_known"] and (not c["beat_owner"] or c_known > c_own[q]):
                    stats["attributed"] += 1
                    attributed_to[p_best] = attributed_to.get(p_best, 0) + 1
                    cands.append(Cand(s.start, s.end, p_best, audio=aq.copy(), origin="secondary"))
                elif c_known < c["tau_new"] and c_own[q] < c["tau_known"]:
                    stats["unattributed"] += 1
                    unattributed.append(Cand(s.start, s.end, "?", audio=aq.copy(), origin="new", emb=E[q]))
                else:
                    stats["discarded_ambiguous"] += 1

    def _cluster_new(self, unattributed, cands, stats):
        c = self.cfg
        if len(unattributed) == 1:
            labels = np.array([0])
        else:
            from sklearn.cluster import AgglomerativeClustering
            X = np.stack([u.emb for u in unattributed])
            labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                             distance_threshold=1 - c["tau_known"]).fit_predict(X)
        info, k = [], 0
        for lab in sorted(set(labels.tolist())):
            mem = [u for u, l in zip(unattributed, labels) if l == lab]
            tot = sum(m.dur for m in mem)
            if tot >= c["new_min_dur"]:
                k += 1
                name = f"SPK_new_{k}"
                for m in mem:
                    m.speaker = name
                    cands.append(m)
                stats["new_speaker_members"] += len(mem)
                info.append(dict(speaker=name, n_segments=len(mem), total_s=round(tot, 2)))
            else:
                stats["dropped_small_cluster"] += len(mem)
        return info

    # ------------------------------------------------------------------ tse
    def _tse(self, wav, to_asr, enroll, einfo, spks, cands, stats, attributed_to):
        c = self.cfg
        use_wav = getattr(self.backend, "enroll_kind", "embedding") == "wav"
        enr_in = einfo["enroll_audio"] if use_wav else enroll
        for s in to_asr:
            o = s.speaker
            seg, i0, i1 = self._cut(wav, s, c["margin"])
            mix_core = seg[i0:i1]
            if len(seg) < int(0.3 * SR) or o not in enroll:
                cands.append(Cand(s.start, s.end, o))
                continue
            outs = self.backend.extract_many(seg, {p: enr_in[p] for p in spks})
            cands.append(Cand(s.start, s.end, o, audio=outs[o][i0:i1].copy()
                              if c["primary_source"] == "separated" else None))
            peak = frame_peak_db(mix_core)
            others = [p for p in spks if p != o]
            cores = [outs[p][i0:i1] for p in others]
            if not others:
                continue
            E = self.embedder.embed(cores)
            for p, aq, e in zip(others, cores, E):
                stats["n_secondary"] += 1
                if np.shares_memory(outs[p], outs[o]):
                    stats["same_stream_as_owner"] += 1  # ss_select picked the owner's stream
                    continue
                if not self._secondary_ok(aq, mix_core, peak, stats):
                    continue
                cp, co = cosine(e, enroll[p]), cosine(e, enroll[o])
                if cp >= c["tau_known"] and cp > co:
                    stats["attributed"] += 1
                    attributed_to[p] = attributed_to.get(p, 0) + 1
                    cands.append(Cand(s.start, s.end, p, audio=aq.copy(), origin="tse"))
                else:
                    stats["discarded_ambiguous"] += 1

    # ------------------------------------------------------------------ tse_overlap
    def _apply_tse_overlap(self, wav, merged, to_asr, asr):
        """TSE only inside overlap regions, with enrollments taken outside them.

        merged / to_asr  = segments of an *exclusive* diarizer (one speaker per instant).
        overlap regions  = frames (10 ms) where the overlap-aware RTTM ``overlap_source``
                           (a cached run name -> results/<run>/<file_id>/diarization.rttm, or an
                           .rttm path) has >= 2 speakers; regions closer than ovl_merge_gap are
                           merged, regions shorter than min_ovl_s are skipped. Its speakers are
                           mapped onto the exclusive speakers by Hungarian on temporal overlap.
        enrollment       = per exclusive speaker, up to enroll_max_s of its segments that do not
                           touch any overlap region (longest first; if < 5 s, region-free pieces
                           >= 1 s of its other segments are added), embedded with self.embedder.
        per region       = for every mapped speaker active there (>= 30 % of the region),
                           extract it from region +- margin; keep the core if
                           cos(embed(core), enroll) >= tau_known, RMS ratio >= min_rms_ratio and
                           active speech >= min_active_s (and, with tse_discriminative, cosine to
                           its own enrollment > cosine to every other active speaker's enrollment).
        tse_primary      = "mixture": exclusive segments are transcribed from the mixture
                           unchanged; kept extractions of the non-owner speakers (owner = the
                           exclusive speaker covering most of the region) become new segments.
                           "extracted": for every kept speaker (owner included) the region is
                           cut out of its exclusive segments and replaced by the extracted core.
        """
        from pathlib import Path
        from scipy.optimize import linear_sum_assignment
        from .data import PROJECT_ROOT
        from .pipeline import read_rttm
        c = self.cfg
        t0 = time.time()
        fid = getattr(self, "ctx", {}).get("file_id")
        src = str(c["overlap_source"])
        rttm = Path(src) if src.endswith(".rttm") else PROJECT_ROOT / "results" / src / str(fid) / "diarization.rttm"
        if not rttm.exists():
            raise FileNotFoundError(f"tse_overlap: overlap-aware rttm not found: {rttm}")
        osegs = read_rttm(rttm)
        hop = 0.01
        nf = int(np.ceil(len(wav) / SR / hop)) + 1

        def act_matrix(segs, names):
            M = np.zeros((len(names), nf), bool)
            for s in segs:
                M[names.index(s.speaker), int(s.start / hop):int(np.ceil(s.end / hop))] = True
            return M
        ospk = sorted({s.speaker for s in osegs})
        espk = sorted({s.speaker for s in merged})
        A, X = act_matrix(osegs, ospk), act_matrix(merged, espk)
        ov_mat = np.array([[float((A[i] & X[j]).sum()) * hop for j in range(len(espk))]
                           for i in range(len(ospk))]) if ospk and espk else np.zeros((0, 0))
        omap = {}
        if ov_mat.size:
            r, k = linear_sum_assignment(-ov_mat)
            omap = {ospk[i]: espk[j] for i, j in zip(r, k) if ov_mat[i, j] > 0}
        # overlap regions
        ov = A.sum(0) >= 2 if len(ospk) else np.zeros(nf, bool)
        d = np.diff(np.concatenate([[0], ov.astype(np.int8), [0]]))
        regions = [[a * hop, b * hop] for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]
        mreg = []
        for a, b in regions:
            if mreg and a - mreg[-1][1] < c["ovl_merge_gap"]:
                mreg[-1][1] = b
            else:
                mreg.append([a, b])
        regions = mreg

        def touches(s0, s1):
            return any(a < s1 and b > s0 for a, b in regions)

        # enrollments outside overlap regions
        enroll_audio, einfo_spk = {}, {}
        for p in espk:
            mine = sorted([s for s in merged if s.speaker == p], key=lambda s: -s.dur)
            clean = [s for s in mine if not touches(s.start, s.end)]
            pieces, tot = [], 0.0

            def add(s0, s1):
                nonlocal tot
                a = wav[int(s0 * SR):int(s1 * SR)]
                room = c["enroll_max_s"] - tot
                if room <= 0 or len(a) == 0:
                    return
                a = a[:int(room * SR)]
                pieces.append(a)
                tot += len(a) / SR
            for s in clean:
                add(s.start, s.end)
            n_pieces = 0
            if tot < 5.0:  # fallback: region-free pieces of the other segments
                for s in mine:
                    if s in clean:
                        continue
                    cur = s.start
                    for a, b in sorted(regions):
                        if b <= cur or a >= s.end:
                            continue
                        if a - cur >= 1.0:
                            add(cur, a); n_pieces += 1
                        cur = max(cur, b)
                    if s.end - cur >= 1.0:
                        add(cur, s.end); n_pieces += 1
            enroll_audio[p] = np.concatenate(pieces) if pieces else np.zeros(SR, np.float32)
            einfo_spk[p] = dict(enroll_s=round(tot, 2), n_clean_segments=len(clean), n_segments=len(mine),
                                n_fallback_pieces=n_pieces)
        E_en = self.embedder.embed([enroll_audio[p] for p in espk]) if espk else np.zeros((0, 192))
        enroll = {p: E_en[i] for i, p in enumerate(espk)}
        cm = cosine(E_en, E_en) if espk else np.zeros((0, 0))
        cmat = {a: {b: round(float(cm[i, j]), 3) for j, b in enumerate(espk)} for i, a in enumerate(espk)}
        log.info("tse_overlap %s: %d overlap regions, enroll %s, cosine %s", fid, len(regions), einfo_spk, cmat)

        use_wav = getattr(self.backend, "enroll_kind", "embedding") == "wav"
        stats = dict(n_segments=len(to_asr), overlap_regions=len(regions),
                     overlap_regions_s=round(sum(b - a for a, b in regions), 2),
                     regions_skipped_short=0, regions_skipped_lt2_mapped=0, regions_processed=0,
                     extractions_attempted=0, extractions_kept=0, kept_owner=0, kept_non_owner=0,
                     rejected_low_cosine=0, rejected_low_rms=0, rejected_low_active=0,
                     rejected_same_stream=0, rejected_no_enrollment=0, rejected_not_discriminative=0,
                     dedupe_removed=0,
                     kept_secondary_segments=0)
        cos_kept, cos_rej = [], []
        attributed_to = {}
        kept = {}  # p -> list of (a, b, audio)
        owner_of = {}
        for ri, (a, b) in enumerate(regions):
            if b - a < c["min_ovl_s"]:
                stats["regions_skipped_short"] += 1
                continue
            fa, fb = int(round(a / hop)), int(round(b / hop))
            frac = A[:, fa:fb].mean(axis=1) if fb > fa else np.zeros(len(ospk))
            act = [omap[ospk[i]] for i in range(len(ospk)) if frac[i] >= 0.3 and ospk[i] in omap]
            act = sorted(set(act))
            if len(act) < 2:
                stats["regions_skipped_lt2_mapped"] += 1
                continue
            stats["regions_processed"] += 1
            cov = X[:, fa:fb].sum(axis=1)
            owner = espk[int(np.argmax(cov))] if cov.max() > 0 else None
            owner_of[ri] = owner
            reg = Segment(a, b, "")
            seg, i0, i1 = self._cut(wav, reg, c["margin"])
            mix_core = seg[i0:i1]
            peak = frame_peak_db(mix_core)
            enr_in = {p: (enroll_audio[p] if use_wav else enroll[p]) for p in act}
            outs = self.backend.extract_many(seg, enr_in)
            cores = [outs[p][i0:i1] for p in act]
            E = self.embedder.embed(cores)
            res = []
            for p, aq, e in zip(act, cores, E):
                stats["extractions_attempted"] += 1
                cp = cosine(e, enroll[p])
                ok = True
                if active_seconds(aq, peak, c["vad_rel_db"]) < c["min_active_s"]:
                    stats["rejected_low_active"] += 1; ok = False
                elif rms(aq) / rms(mix_core) < c["min_rms_ratio"]:
                    stats["rejected_low_rms"] += 1; ok = False
                elif cp < c["tau_known"]:
                    stats["rejected_low_cosine"] += 1; ok = False
                elif c["tse_discriminative"] and any(cosine(e, enroll[q]) >= cp for q in act if q != p):
                    stats["rejected_not_discriminative"] += 1; ok = False
                (cos_kept if ok else cos_rej).append(round(float(cp), 3))
                res.append((p, aq, cp, ok))
            # ss_select may hand the same stream to two speakers: keep the higher cosine
            for x in range(len(res)):
                for y in range(len(res)):
                    if x != y and res[x][3] and res[y][3] and np.shares_memory(outs[res[x][0]], outs[res[y][0]]) \
                            and res[x][2] < res[y][2]:
                        res[x] = (res[x][0], res[x][1], res[x][2], False)
                        stats["rejected_same_stream"] += 1
            for p, aq, cp, ok in res:
                if not ok:
                    continue
                stats["extractions_kept"] += 1
                stats["kept_owner" if p == owner else "kept_non_owner"] += 1
                attributed_to[p] = attributed_to.get(p, 0) + 1
                kept.setdefault(p, []).append((a, b, aq.copy(), p == owner))
        t_enh = time.time() - t0

        cands: List[Cand] = []
        if c["tse_primary"] == "extracted":
            for s in to_asr:
                cuts = sorted((a, b) for a, b, _, _ in kept.get(s.speaker, []) if a < s.end and b > s.start)
                cur = s.start
                for a, b in cuts:
                    if a - cur >= 0.2:
                        cands.append(Cand(cur, a, s.speaker))
                    cur = max(cur, b)
                if s.end - cur >= 0.2:
                    cands.append(Cand(cur, s.end, s.speaker))
            for p, lst in kept.items():
                for a, b, aq, is_owner in lst:
                    cands.append(Cand(a, b, p, audio=aq, origin="tse"))
        else:
            cands = [Cand(s.start, s.end, s.speaker) for s in to_asr]
            for p, lst in kept.items():
                for a, b, aq, is_owner in lst:
                    if not is_owner:
                        cands.append(Cand(a, b, p, audio=aq, origin="tse"))
        cands, stats["dedupe_removed"] = dedupe(cands)
        stats["kept_secondary_segments"] = sum(1 for x in cands if x.origin != "diar")

        t1 = time.time()
        arrays, idx = [], []
        for i, x in enumerate(cands):
            a = x.audio if x.audio is not None else wav[int(round(x.start * SR)):int(round(x.end * SR))]
            if len(a) >= int(0.1 * SR):
                arrays.append(np.ascontiguousarray(a, dtype=np.float32))
                idx.append(i)
        texts = asr.transcribe_arrays(arrays) if arrays else []
        for i, t in zip(idx, texts):
            cands[i].text = (t or "").strip()
        t_asr = time.time() - t1
        asr_segs = [Segment(x.start, x.end, x.speaker, x.text) for x in cands]
        added = [Segment(x.start, x.end, x.speaker) for x in cands if x.origin != "diar"]
        elog = dict(strategy=self.strategy, backend=getattr(self.backend, "name", str(self.backend)),
                    embedder=getattr(self.embedder, "name", type(self.embedder).__name__),
                    cfg={k: v for k, v in c.items()}, overlap_rttm=str(rttm), counts=stats,
                    overlap_speaker_map_internal_labels=omap,
                    cosine_kept=dict(n=len(cos_kept), mean=round(float(np.mean(cos_kept)), 3) if cos_kept else None),
                    cosine_rejected=dict(n=len(cos_rej), mean=round(float(np.mean(cos_rej)), 3) if cos_rej else None),
                    attributed_per_speaker=attributed_to, enrollment=einfo_spk, enrollment_cosine=cmat,
                    new_speakers=[], time_enhance_s=round(t_enh, 2), time_asr_s=round(t_asr, 2))
        return sort_segments(asr_segs), added, elog
