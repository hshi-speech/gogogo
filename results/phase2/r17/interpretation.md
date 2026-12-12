# Summary

- **R17-A (nested-greedy search): nested LOSO D1 31.55 / R1 31.77 vs 31.29 / 31.54 → NOT ADOPTED** (worst recording +0.78). The in-sample optimum is 31.19 / 31.30, so the search's selection bias is +0.36 / +0.47 pp. The control (adopted voters only) gives nested 31.81 / 31.86, and its in-sample optimum is the adopted configuration itself.
- **R17-B (dom80 multi-front-end fusion): family LOSO D1 31.26 / R1 31.50 (D7-w3 chosen in every fold) → formally ADOPT-eligible** (≤ 31.29 / 31.54, worst recording +0.15), but **the gain is nil**. In-sample D7-w3 vs the adopted system is −0.005 (D1) / +0.012 (R1). Three recordings are better (−0.15, −0.08, −0.05) and three worse (+0.12, +0.15, +0.03). The rule passes only because the adopted LOSO figure carries its own 0.02 / 0.05 selection cost. On dom80 the change precision rises (0.62 vs 0.59 with plain Levenshtein; net −157 vs −126 characters), but that does not show up in cpCER. Recommendation: do not replace the adopted system for a null effect that costs about 11 extra GPU-minutes and two more separation passes. If it is adopted, it is a tie-level change.

## Interpretation — R17-A

- **Nested LOSO of the full-pool search: D1 31.55 / R1 31.77** (vs adopted 31.29 / 31.54) — worse on both tracks;
  worst recording +0.78 (20260909-1_R1) → **NOT ADOPTED**. The in-sample optimum (search on all 6 recordings) is
  31.19 / 31.30, so the **selection bias of the search is +0.36 / +0.47 pp** — larger than the in-sample gain it finds
  (−0.08 / −0.19). The control (adopted 7 + 2 voters, weights / anchor / ops only) is worse still: nested 31.81 / 31.86,
  in-sample optimum = the adopted configuration itself.
- **Do the folds agree?** No. Holding out 20260909-6 (training on 20260909-1 + 20260915-6) the search finds no
  acceptable move at all; the other two folds share only "add P1-FR (Nemotron-segmented FireRed cascade) to S at
  weight 2" and "drop QW-raw on S", and differ in everything else (fold 0909-1 also adds FL and P1-FR on the clean
  class; fold 0915-6 adds P2 and P1-QW on S). Anchor weights and op sets never move in any fold; FL on S, the MOSS
  crops, CSS, Step-Audio-2 and every dom80 voter except the adopted two are never chosen.
- **Where the nested loss comes from.** The fold that holds out 20260909-1 learns clean-class moves (C: FL = 1,
  P1-FR = 1) on 20260909-6 + 20260915-6, where MOSS's lead over the external ASRs is small (or negative); applied to
  20260909-1, where MOSS leads by 6–8 pp on clean speech, those moves alone cost +0.72 / +0.81 (the S moves of that
  fold are −0.05 / −0.02 there). The fold holding out 20260915-6 learns S moves that cost +0.19 / +0.05 on the held-out
  session. Same mechanism as R6-B / F26 / F33: how much an extra voter is worth depends on the session's MOSS-vs-ASR
  quality gap, and two training sessions cannot predict the third.
- **Is the adopted configuration a local optimum?** In the control space yes, strictly: on all 6 recordings none of the
  34 single moves is acceptable (best: VV weight 2 on S, +0.03). In the full space it is a near-optimum: 1 of 76
  single moves is acceptable on all 6 recordings (add P1-FR on S, −0.05 composite), the next best (P1-FR weight 2,
  VibeVoice on clean) trade one device for the other. The in-sample search stops after 3 moves (P1-FR + P1-QW on S,
  QW-raw out; −0.08 / −0.19) — a configuration close to R15's `S-V7+P1-w3`, which already failed LOSO.

## Interpretation — R17-B

- The crop voters are weaker on dom80 than the adopted pad-0.2 raw voters: FR 28.6 / 29.5 / 30.2 (raw / tse / sep) vs
  27.7 (pad 0.2), against MOSS at 25.3. VibeVoice reaches 52.2 where it covers. As on S, agreement is what is precise. With plain
  Levenshtein (F34), precision by support is 0.43 at 4 voters, 0.55 at 5 and 0.65–0.66 at 6–7. VibeVoice agreement raises
  precision at most support levels (k6 = 2: 0.25 → 0.40; 5: 0.57 → 0.70). This repeats the R14-A independence effect.
- At the system level, the more precise dom80 text (D7-w3: 642 characters changed, net −157, versus the adopted rover3:
  710 changed, net −126) moves cpCER by only about ±0.15 per recording, with no consistent sign. dom80 holds only about 12.4 k
  reference characters. The adopted two-voter rover is already at precision 0.59 there, so a better-gated vote adds
  about 30 net corrected characters over all 6 recordings. That is below the attribution noise of cpCER.
- w2 configurations change about 1,000 characters at precision 0.55–0.56 and lose (+0.1 pp). The anchor weight has to stay at 3, the same
  as on S.
