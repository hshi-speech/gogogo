# R17 — nested-greedy fusion search (A) and multi-front-end fusion on dom80 (B)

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


## R17-A — nested-greedy search over the fusion space

Fast scorer (drives the search only): exact Hungarian cpCER; vs `p2score` on 6 systems × 6 recordings, max |diff| 7.1e-15 pp (`verify_fast_scorer.json`). Adopted configuration rebuilt by `r17` = `moss-r14a__V7-F2-w3` on every segment (0 mismatches). All numbers below are `p2score` (meeteval) scores of the written hyps.

### Voter pools and coverage (reference-free)

| cls | voter | n_segs | covered | coverage | excluded |
|---|---|---|---|---|---|
| C | FR | 584 | 584 | 1.00 | - |
| C | QW | 584 | 584 | 1.00 | - |
| C | FL | 584 | 584 | 1.00 | - |
| C | SA | 584 | 584 | 1.00 | - |
| C | VV | 584 | 423 | 0.72 | - |
| C | P1_FR | 584 | 518 | 0.89 | - |
| C | P1_QW | 584 | 518 | 0.89 | - |
| C | P2 | 584 | 534 | 0.91 | - |
| D | FR | 477 | 477 | 1.00 | - |
| D | QW | 477 | 477 | 1.00 | - |
| D | FL | 477 | 477 | 1.00 | - |
| D | VV | 477 | 366 | 0.77 | - |
| D | P1_FR | 477 | 447 | 0.94 | - |
| D | P1_QW | 477 | 447 | 0.94 | - |
| D | P2 | 477 | 434 | 0.91 | - |
| S | FR_raw | 1238 | 1238 | 1.00 | - |
| S | FR_tse | 1238 | 1238 | 1.00 | - |
| S | FR_sep | 1238 | 1238 | 1.00 | - |
| S | QW_raw | 1238 | 1238 | 1.00 | - |
| S | QW_tse | 1238 | 1238 | 1.00 | - |
| S | QW_sep | 1238 | 1238 | 1.00 | - |
| S | VV | 1238 | 707 | 0.57 | - |
| S | FL_raw | 1238 | 1238 | 1.00 | - |
| S | FL_tse | 1238 | 1238 | 1.00 | - |
| S | FL_sep | 1238 | 1238 | 1.00 | - |
| S | MO_tse | 1238 | 1238 | 1.00 | - |
| S | MO_sep | 1238 | 1238 | 1.00 | - |
| S | P2 | 1238 | 1029 | 0.83 | - |
| S | CSS_FR | 1238 | 1238 | 1.00 | - |
| S | CSS_QW | 1238 | 1238 | 1.00 | - |
| S | P1_FR | 1238 | 990 | 0.80 | - |
| S | P1_QW | 1238 | 990 | 0.80 | - |

### Search — full pool (17 / 8 / 7 voters on S / C / D)

Fold: held out **20260909-1**, trained on 20260909-6 + 20260915-6

| step | move | J | D1 | R1 | dJ | n_cand | n_ok |
|---|---|---|---|---|---|---|---|
| 0 | start (adopted) | 33.183 | 32.745 | 33.621 | 0.000 | 0 | 0 |
| 1 | C:FL=1 | 32.993 | 32.578 | 33.408 | -0.190 | 76 | 11 |
| 2 | S:P1_FR=2 | 32.890 | 32.556 | 33.224 | -0.103 | 76 | 5 |
| 3 | S:QW_raw=0 | 32.840 | 32.531 | 33.148 | -0.050 | 76 | 4 |
| 4 | C:P1_FR=1 | 32.802 | 32.488 | 33.116 | -0.038 | 76 | 1 |

Fold: held out **20260909-6**, trained on 20260909-1 + 20260915-6

| step | move | J | D1 | R1 | dJ | n_cand | n_ok |
|---|---|---|---|---|---|---|---|
| 0 | start (adopted) | 22.300 | 23.510 | 21.091 | 0.000 | 0 | 0 |

Fold: held out **20260915-6**, trained on 20260909-1 + 20260909-6

| step | move | J | D1 | R1 | dJ | n_cand | n_ok |
|---|---|---|---|---|---|---|---|
| 0 | start (adopted) | 38.654 | 37.544 | 39.764 | 0.000 | 0 | 0 |
| 1 | S:P1_FR=2 | 38.561 | 37.469 | 39.654 | -0.093 | 76 | 5 |
| 2 | S:P2=1 | 38.445 | 37.309 | 39.580 | -0.117 | 76 | 7 |
| 3 | S:P1_QW=1 | 38.410 | 37.275 | 39.546 | -0.034 | 76 | 1 |
| 4 | S:QW_raw=0 | 38.381 | 37.268 | 39.493 | -0.030 | 76 | 1 |
| 5 | S:P1_QW=2 | 38.340 | 37.214 | 39.466 | -0.041 | 76 | 1 |

In-sample search (all 6 recordings):

| step | move | J | D1 | R1 | dJ | n_cand | n_ok |
|---|---|---|---|---|---|---|---|
| 0 | start (adopted) | 31.379 | 31.266 | 31.492 | 0.000 | 0 | 0 |
| 1 | S:P1_FR=1 | 31.325 | 31.204 | 31.447 | -0.054 | 76 | 1 |
| 2 | S:QW_raw=0 | 31.266 | 31.196 | 31.336 | -0.059 | 76 | 2 |
| 3 | S:P1_QW=1 | 31.243 | 31.191 | 31.296 | -0.023 | 76 | 1 |

Final configurations (weights; bold = differs from adopted somewhere):

| class | item | adopted | fold 0909-1 held out | fold 0909-6 held out | fold 0915-6 held out | in-sample (all 3) |
|---|---|---|---|---|---|---|
| C | anchor | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| C | ops | full | full | full | full | full |
| C | FR | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| C | QW | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| C | **FL** | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| C | SA | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | VV | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | **P1_FR** | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| C | P1_QW | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C | P2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | anchor | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| D | ops | full | full | full | full | full |
| D | FR | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| D | QW | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| D | FL | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | VV | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | P1_FR | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | P1_QW | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| D | P2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S | anchor | 3.00 | 3.00 | 3.00 | 3.00 | 3.00 |
| S | ops | full | full | full | full | full |
| S | FR_raw | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | FR_tse | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | FR_sep | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | **QW_raw** | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| S | QW_tse | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | QW_sep | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | VV | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | FL_raw | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S | FL_tse | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S | FL_sep | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S | MO_tse | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S | MO_sep | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S | **P2** | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| S | CSS_FR | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S | CSS_QW | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S | **P1_FR** | 0.00 | 2.00 | 0.00 | 2.00 | 1.00 |
| S | **P1_QW** | 0.00 | 0.00 | 0.00 | 2.00 | 1.00 |

Scores (cpCER %, Δ vs adopted per recording; S/I/D = mean sub / ins / del rates):

| system | hyps | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adopted | moss-r14a__V7-F2-w3 | 31.27 | 31.49 | 28.31 (+0.00) | 27.23 (+0.00) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 0.00 | 13.91/4.66/12.69 | 15.53/4.11/11.86 |
| nested LOSO (honest) | moss-r17a__nested | 31.55 | 31.77 | 28.97 (+0.66) | 28.02 (+0.78) | 46.78 (+0.00) | 52.29 (+0.00) | 18.90 (+0.19) | 15.00 (+0.05) | 0.78 | 14.14/4.54/12.87 | 15.82/4.04/11.91 |
| in-sample optimum | moss-r17a__insample | 31.19 | 31.30 | 28.24 (-0.07) | 27.18 (-0.05) | 46.53 (-0.25) | 51.79 (-0.50) | 18.79 (+0.08) | 14.92 (-0.03) | 0.08 | 13.87/4.55/12.77 | 15.35/3.96/11.98 |
| fold-20260909-1 config on all | moss-r17a__fold-20260909-1 | 31.32 | 31.42 | 28.97 (+0.66) | 28.02 (+0.78) | 46.04 (-0.74) | 51.42 (-0.87) | 18.93 (+0.22) | 14.81 (-0.14) | 0.78 | 14.23/4.30/12.79 | 15.54/3.93/11.95 |
| fold-20260909-6 config on all | moss-r17a__fold-20260909-6 | 31.27 | 31.49 | 28.31 (+0.00) | 27.23 (+0.00) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 0.00 | 13.91/4.66/12.69 | 15.53/4.11/11.86 |
| fold-20260915-6 config on all | moss-r17a__fold-20260915-6 | 31.11 | 31.31 | 28.08 (-0.23) | 27.14 (-0.09) | 46.34 (-0.44) | 51.79 (-0.50) | 18.90 (+0.19) | 15.00 (+0.05) | 0.19 | 13.86/4.35/12.90 | 15.30/3.92/12.08 |

- **Nested LOSO full: D1 31.55 / R1 31.77** vs rule 31.29 / 31.54; worst recording +0.78 → **NOT ADOPTED**
- In-sample optimum: D1 31.19 / R1 31.30; selection bias of the search (nested − in-sample): D1 +0.36 / R1 +0.47 pp

Local-optimum check of the adopted configuration on all 6 recordings: 1 of 76 single moves are acceptable under the search rule. Ten best single moves (in-sample, Δ vs adopted):

| move | dJ | dD1 | dR1 |
|---|---|---|---|
| S:P1_FR=1 | -0.054 | -0.063 | -0.045 |
| S:P1_FR=2 | -0.036 | 0.003 | -0.074 |
| C:VV=1 | -0.030 | 0.004 | -0.065 |
| S:P1_QW=1 | -0.012 | -0.004 | -0.020 |
| S:P2=1 | -0.009 | 0.005 | -0.022 |
| C:FL=1 | 0.004 | 0.026 | -0.018 |
| S:FL_raw=1 | 0.004 | -0.029 | 0.038 |
| S:CSS_FR=1 | 0.010 | -0.006 | 0.025 |
| S:FL_tse=1 | 0.012 | -0.036 | 0.059 |
| S:P1_QW=2 | 0.026 | 0.072 | -0.019 |

### Search — control: adopted 7 voters on S, FR + QW on C / D (weights, anchor, ops only)

Fold: held out **20260909-1**, trained on 20260909-6 + 20260915-6

| step | move | J | D1 | R1 | dJ | n_cand | n_ok |
|---|---|---|---|---|---|---|---|
| 0 | start (adopted) | 33.183 | 32.745 | 33.621 | 0.000 | 0 | 0 |
| 1 | C:FR=2 | 33.127 | 32.705 | 33.548 | -0.056 | 34 | 1 |

Fold: held out **20260909-6**, trained on 20260909-1 + 20260915-6

| step | move | J | D1 | R1 | dJ | n_cand | n_ok |
|---|---|---|---|---|---|---|---|
| 0 | start (adopted) | 22.300 | 23.510 | 21.091 | 0.000 | 0 | 0 |

Fold: held out **20260915-6**, trained on 20260909-1 + 20260909-6

| step | move | J | D1 | R1 | dJ | n_cand | n_ok |
|---|---|---|---|---|---|---|---|
| 0 | start (adopted) | 38.654 | 37.544 | 39.764 | 0.000 | 0 | 0 |

In-sample search (all 6 recordings):

| step | move | J | D1 | R1 | dJ | n_cand | n_ok |
|---|---|---|---|---|---|---|---|
| 0 | start (adopted) | 31.379 | 31.266 | 31.492 | 0.000 | 0 | 0 |

Final configurations (weights; bold = differs from adopted somewhere):

| class | item | adopted | fold 0909-1 held out | fold 0909-6 held out | fold 0915-6 held out | in-sample (all 3) |
|---|---|---|---|---|---|---|
| C | anchor | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| C | ops | full | full | full | full | full |
| C | **FR** | 1.00 | 2.00 | 1.00 | 1.00 | 1.00 |
| C | QW | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| D | anchor | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| D | ops | full | full | full | full | full |
| D | FR | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| D | QW | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | anchor | 3.00 | 3.00 | 3.00 | 3.00 | 3.00 |
| S | ops | full | full | full | full | full |
| S | FR_raw | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | FR_tse | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | FR_sep | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | QW_raw | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | QW_tse | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | QW_sep | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S | VV | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Scores (cpCER %, Δ vs adopted per recording; S/I/D = mean sub / ins / del rates):

| system | hyps | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adopted | moss-r14a__V7-F2-w3 | 31.27 | 31.49 | 28.31 (+0.00) | 27.23 (+0.00) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 0.00 | 13.91/4.66/12.69 | 15.53/4.11/11.86 |
| nested LOSO (honest) | moss-r17a__ctl-nested | 31.81 | 31.86 | 29.93 (+1.62) | 28.34 (+1.10) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 1.62 | 14.48/4.62/12.70 | 15.93/4.06/11.87 |
| in-sample optimum | moss-r17a__ctl-insample | 31.27 | 31.49 | 28.31 (+0.00) | 27.23 (+0.00) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 0.00 | 13.91/4.66/12.69 | 15.53/4.11/11.86 |
| fold-20260909-1 config on all | moss-r17a__ctl-fold-20260909-1 | 31.78 | 31.81 | 29.93 (+1.62) | 28.34 (+1.10) | 46.71 (-0.07) | 52.12 (-0.18) | 18.70 (-0.01) | 14.98 (+0.03) | 1.62 | 14.61/4.54/12.63 | 15.92/4.06/11.83 |
| fold-20260909-6 config on all | moss-r17a__ctl-fold-20260909-6 | 31.27 | 31.49 | 28.31 (+0.00) | 27.23 (+0.00) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 0.00 | 13.91/4.66/12.69 | 15.53/4.11/11.86 |
| fold-20260915-6 config on all | moss-r17a__ctl-fold-20260915-6 | 31.27 | 31.49 | 28.31 (+0.00) | 27.23 (+0.00) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 0.00 | 13.91/4.66/12.69 | 15.53/4.11/11.86 |

- **Nested LOSO ctl: D1 31.81 / R1 31.86** vs rule 31.29 / 31.54; worst recording +1.62 → **NOT ADOPTED**
- In-sample optimum: D1 31.27 / R1 31.49; selection bias of the search (nested − in-sample): D1 +0.54 / R1 +0.37 pp

Local-optimum check of the adopted configuration on all 6 recordings: 0 of 34 single moves are acceptable under the search rule. Ten best single moves (in-sample, Δ vs adopted):

| move | dJ | dD1 | dR1 |
|---|---|---|---|
| S:VV=2 | 0.034 | 0.055 | 0.013 |
| S:FR_sep=2 | 0.043 | 0.018 | 0.067 |
| S:QW_raw=0 | 0.048 | 0.103 | -0.006 |
| S:QW_tse=0 | 0.055 | 0.085 | 0.025 |
| S:QW_sep=0 | 0.056 | 0.086 | 0.027 |
| S:FR_raw=0 | 0.058 | 0.066 | 0.050 |
| S:FR_tse=0 | 0.065 | 0.091 | 0.039 |
| S:anchor=4 | 0.075 | 0.110 | 0.040 |
| S:FR_raw=2 | 0.078 | 0.024 | 0.132 |
| S:FR_sep=0 | 0.078 | 0.062 | 0.094 |

## R17-B — multi-front-end fusion extended to dom80

Extraction (WeSep TSE + MossFormer2 on the dom80 crops):

| recording | n_dom80 | n_extracted | wall_s | tse_s | sep_s | peak_gb_tse | peak_gb_sep | audio_s |
|---|---|---|---|---|---|---|---|---|
| 20260909-1_D1 | 66 | 66 | 38.30 | 4.60 | 21.30 | 1.28 | 1.62 | 280.70 |
| 20260909-1_R1 | 77 | 77 | 36.00 | 7.60 | 14.50 | 1.28 | 1.68 | 352.20 |
| 20260909-6_D1 | 87 | 87 | 45.00 | 6.90 | 25.10 | 1.28 | 1.78 | 294.70 |
| 20260909-6_R1 | 103 | 103 | 26.60 | 4.40 | 12.50 | 1.28 | 1.76 | 375.60 |
| 20260915-6_D1 | 76 | 74 | 40.20 | 7.30 | 22.50 | 1.28 | 1.94 | 689.80 |
| 20260915-6_R1 | 68 | 68 | 41.30 | 7.60 | 23.60 | 1.28 | 2.03 | 717.10 |

### Dev (ORACLE): segment CER on dom80 vs the own-speaker reference in [start, end] (%; voters on the segments where they do not abstain; VV only where covered)

| subset | n_seg | ref chars | MOSS | FR_pad0.2 (adopted) | QW_pad0.2 (adopted) | adopted D text | FR_raw | FR_tse | FR_sep | QW_raw | QW_tse | QW_sep | VV | cfg:D6-w2 | cfg:D6-w3 | cfg:D7-w2 | cfg:D7-w3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all D | 477 | 12445 | 25.30 | 27.70 | 28.70 | 24.30 | 28.60 | 29.50 | 30.20 | 29.50 | 30.10 | 30.80 | 52.20 | 24.40 | 24.10 | 24.30 | 24.00 |
| VV-covered | 366 | 11621 | 22.30 | 24.40 | 25.80 | 21.30 | 25.10 | 25.80 | 26.20 | 26.20 | 26.70 | 26.90 | 52.20 | 21.50 | 21.30 | 21.40 | 21.20 |
| 0909-1_D1 | 66 | 1163 | 26.10 | 34.20 | 35.90 | 24.50 | 33.70 | 36.00 | 38.50 | 35.60 | 38.30 | 38.70 | 53.70 | 26.00 | 25.30 | 25.30 | 24.90 |
| 0909-1_R1 | 77 | 1449 | 25.30 | 36.90 | 34.60 | 25.20 | 35.80 | 36.60 | 35.30 | 36.10 | 37.10 | 34.30 | 53.50 | 25.30 | 24.30 | 24.90 | 24.20 |
| 0909-6_D1 | 87 | 1036 | 48.80 | 51.60 | 50.60 | 46.80 | 51.90 | 53.30 | 59.20 | 54.90 | 55.90 | 61.10 | 67.10 | 47.00 | 45.80 | 46.70 | 46.10 |
| 0909-6_R1 | 103 | 1240 | 48.50 | 50.20 | 50.60 | 46.90 | 52.90 | 53.60 | 57.40 | 53.30 | 54.30 | 56.90 | 64.00 | 47.30 | 47.20 | 47.20 | 47.00 |
| 0915-6_D1 | 76 | 3704 | 21.70 | 20.90 | 23.40 | 20.20 | 23.20 | 24.00 | 21.90 | 23.20 | 23.90 | 23.70 | 53.40 | 19.90 | 20.00 | 20.20 | 19.80 |
| 0915-6_R1 | 68 | 3853 | 14.60 | 15.20 | 16.50 | 14.40 | 15.50 | 15.80 | 17.20 | 16.60 | 16.20 | 17.40 | 44.90 | 14.50 | 14.50 | 14.40 | 14.30 |

### Dev (ORACLE): precision of the top non-MOSS option by voter support (plain Levenshtein on [start, end], F34; prec = (changed − net) / (2·changed), net < 0 = fewer errors)

| support k (of ≤ 7) | ==k prec | ==k changed | ==k net | >=k prec | >=k changed | >=k net | sub prec | del prec | ins prec |
|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 0.12 | 4650.00 | 3559.00 | 0.21 | 7467.00 | 4345.00 | 0.13 | 0.18 | 0.06 |
| 2.00 | 0.26 | 1310.00 | 640.00 | 0.37 | 3140.00 | 806.00 | 0.27 | 0.28 | 0.19 |
| 3.00 | 0.36 | 801.00 | 218.00 | 0.46 | 1866.00 | 137.00 | 0.35 | 0.43 | 0.29 |
| 4.00 | 0.43 | 422.00 | 56.00 | 0.54 | 1066.00 | -83.00 | 0.41 | 0.51 | 0.34 |
| 5.00 | 0.55 | 270.00 | -28.00 | 0.61 | 644.00 | -141.00 | 0.54 | 0.60 | 0.46 |
| 6.00 | 0.66 | 270.00 | -84.00 | 0.65 | 374.00 | -114.00 | 0.67 | 0.65 | 0.61 |
| 7.00 | 0.65 | 104.00 | -31.00 | 0.65 | 104.00 | -31.00 | 0.73 | 0.57 | 0.75 |

Precision by crop-voter support × VibeVoice agreement (pooled; changed chars in brackets):

| k6 (crop voters) | VV agrees | VV not in support |
|---|---|---|
| 0 | 0.095 (3539) | - |
| 1 | 0.294 (102) | 0.195 (1166) |
| 2 | 0.399 (154) | 0.254 (1211) |
| 3 | 0.420 (119) | 0.358 (651) |
| 4 | 0.517 (89) | 0.439 (303) |
| 5 | 0.703 (64) | 0.569 (181) |
| 6 | 0.649 (104) | 0.638 (206) |

Per-config change precision vs MOSS on dom80 (plain Levenshtein; the adopted rover3 text for comparison):

| config | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | pooled | changed | net |
|---|---|---|---|---|---|---|---|---|---|
| adopted D (rover3w1.5) | 0.60 | 0.51 | 0.60 | 0.58 | 0.65 | 0.54 | 0.59 | 710 | -126 |
| cfg:D6-w2 | 0.51 | 0.50 | 0.56 | 0.55 | 0.64 | 0.52 | 0.55 | 1006 | -109 |
| cfg:D6-w3 | 0.55 | 0.58 | 0.67 | 0.57 | 0.68 | 0.52 | 0.60 | 705 | -141 |
| cfg:D7-w2 | 0.53 | 0.52 | 0.57 | 0.56 | 0.61 | 0.53 | 0.56 | 1013 | -118 |
| cfg:D7-w3 | 0.57 | 0.60 | 0.67 | 0.58 | 0.71 | 0.56 | 0.62 | 642 | -157 |

### Systems (cpCER %, Δ vs adopted per recording)

| system | hyps | D1 | R1 | 0909-1_D1 | 0909-1_R1 | 0909-6_D1 | 0909-6_R1 | 0915-6_D1 | 0915-6_R1 | worst Δ | S/I/D D1 | S/I/D R1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adopted | moss-r14a__V7-F2-w3 | 31.27 | 31.49 | 28.31 (+0.00) | 27.23 (+0.00) | 46.78 (+0.00) | 52.29 (+0.00) | 18.71 (+0.00) | 14.95 (+0.00) | 0.00 | 13.91/4.66/12.69 | 15.53/4.11/11.86 |
| in-sample D6-w2 | moss-r17b__D6-w2 | 31.38 | 31.61 | 28.58 (+0.27) | 27.27 (+0.04) | 46.87 (+0.10) | 52.49 (+0.19) | 18.68 (-0.03) | 15.07 (+0.13) | 0.27 | 13.93/4.68/12.76 | 15.45/4.17/11.99 |
| in-sample D6-w3 | moss-r17b__D6-w3 | 31.30 | 31.53 | 28.50 (+0.19) | 27.09 (-0.15) | 46.68 (-0.10) | 52.46 (+0.16) | 18.71 (+0.00) | 15.03 (+0.08) | 0.19 | 13.93/4.66/12.71 | 15.49/4.17/11.87 |
| in-sample D7-w2 | moss-r17b__D7-w2 | 31.40 | 31.56 | 28.52 (+0.21) | 27.21 (-0.03) | 46.78 (+0.00) | 52.46 (+0.16) | 18.91 (+0.20) | 15.00 (+0.05) | 0.21 | 13.93/4.63/12.85 | 15.37/4.16/12.02 |
| in-sample D7-w3 | moss-r17b__D7-w3 | 31.26 | 31.50 | 28.43 (+0.12) | 27.09 (-0.15) | 46.70 (-0.08) | 52.44 (+0.15) | 18.66 (-0.05) | 14.98 (+0.03) | 0.15 | 13.89/4.67/12.70 | 15.46/4.15/11.89 |
| family LOSO | moss-r17b__loso | 31.26 | 31.50 | 28.43 (+0.12) | 27.09 (-0.15) | 46.70 (-0.08) | 52.44 (+0.15) | 18.66 (-0.05) | 14.98 (+0.03) | 0.15 | 13.89/4.67/12.70 | 15.46/4.15/11.89 |

- **Family LOSO: D1 31.26 / R1 31.50** vs rule 31.29 / 31.54; worst recording +0.15; fold picks {'20260909-1': 'D7-w3', '20260909-6': 'D7-w3', '20260915-6': 'D7-w3'} → **ADOPT-eligible**

GPU: 42 processes, 11.2 GPU-minutes (process wall), peak 5.8 GB (`gpu_runs.jsonl`). R17-A is CPU only.

## Pre-registration (verbatim, written before any number)


Written 2026-12-12 15:45, before any R17 search score, dom80 voter CER, precision or system score existed. Numbers
computed before writing: voter coverage per class (reference-free, below), the reproduction check of the adopted
configuration (0 segment mismatches vs `hyps/moss-r14a__V7-F2-w3` on all 6 recordings) and the fast-scorer
verification (below). Known beforehand: all ledger rows up to R16 (in particular R12-A, R14-A, R15 — P1 voters on S
gave 31.25 in-sample but failed LOSO; FireRedASR2-LLM as an extra clean voter failed, F30). R13-A (fe_fusion2, another
agent, FL / MOSS-crop voters on S) results were not seen.

**Adopted best** `hyps/moss-r14a__V7-F2-w3`: D1 31.27 / R1 31.49 in-sample, LOSO **31.29 / 31.54**; per recording
D1 28.31 / 46.78 / 18.71, R1 27.23 / 52.29 / 14.95. **Adoption rule**: honest (nested / family-LOSO) composite ≤ 31.29
(D1) and ≤ 31.54 (R1), and no recording of that composite worse than the adopted best by > 0.3 pp.
Protocol: D1 and R1 independent tracks, never combined at inference; one parameter set shared by both devices;
LOSO = hold out one session (both devices), select on the other 4 recordings by the mean of the D1 mean and the R1
mean. References only in dev rows, in the fold-internal search objective (training recordings only) and in the scorer.
No training. Code `mtasr/ensemble/r17.py` (library reuse, nothing modified). No family / search space is extended after
results are seen.

## Classes, base text, voters

Classes per recording (as `pipeline_fusion.classes`): **C** = clean anchor segments ≥ 1 s (584), **D** = overlapped
segments ≥ 1 s with one Nemotron speaker alone on ≥ 80 % of frames (477), **S** = remaining overlapped segments ≥ 1 s
with extracted crops (1,238). Base = MOSS characters of the round-4 anchor
`moss-diarg__nemotron3__beam2__M3-diar+c0.05` (identical to the B-dom80 text on S). Labels / times never change.
Fusion = `asr_ens.vote(base, [(fill, ins, w_v)], w_anchor, k_min = 1, sub_only)` with every present voter of weight
w_v > 0 star-aligned to the base (`asr_ens.align`); a voter abstains on a segment where it has no text (FR / QW on C / D:
missing = empty text, as in the adopted rule; they are complete anyway). Ops: `full` = substitutions + agreed
insertions / deletions (sub_only = False, adopted), `sub` = substitutions only (sub_only = True).

Voter pools (coverage = share of the class's segments where the voter does not abstain; all caches complete, no
voter excluded — MOSS-crop and FireRed-LLM tse/sep caches finished 15:40):

| class | voters (coverage) |
|---|---|
| C (8) | FR-raw 1.00, QW-raw 1.00, FL-raw 1.00 (FireRedASR2-LLM, pad 0.2), SA 1.00 (Step-Audio-2-mini), VV 0.72 (VibeVoice v2, Nemotron-mapped), P1-FR 0.89, P1-QW 0.89 (Nemotron-segmented cascade), P2 0.91 (chunk600-nemolink MOSS) |
| D (7) | FR 1.00, QW 1.00, FL 1.00, VV 0.77, P1-FR 0.94, P1-QW 0.94, P2 0.91 |
| S (17) | FR × {raw, tse, sep} 1.00, QW × {raw, tse, sep} 1.00, VV 0.57 (r14 mapping), FL × {raw, tse, sep} 1.00, MO × {tse, sep} 1.00 (MOSS re-decoding the crops), P2 0.83, CSS-FR 1.00, CSS-QW 1.00, P1-FR 0.80, P1-QW 0.80 |

## R17-A — nested-greedy search

Configuration = per class: a weight w_v ∈ {0, 1, 2} for every voter of the class pool, anchor weight
w_a ∈ {1.5, 2, 3, 4}, ops ∈ {full, sub}. Start = adopted configuration (C, D: FR = QW = 1, others 0, w_a 1.5, full;
S: FR/QW × raw/tse/sep = VV = 1, others 0, w_a 3, full). **Move** = change one voter weight, or one class's anchor
weight, or one class's op set (76 single moves per step). **Objective** on a set of training recordings:
J = (mean D1 cpCER + mean R1 cpCER) / 2. **Search** (steepest-descent greedy, forward and backward by construction
since weights can go up or down): at each step evaluate every single move; a move is acceptable if it lowers J by
≥ 0.02 pp and does not raise the D1 mean or the R1 mean; take the acceptable move with the lowest J (ties → move
order: class C, D, S; within a class voters in pool order with weights 0, 1, 2, then anchor weights in grid order,
then ops); stop when no move is acceptable or after 40 accepted moves.

- **Nested LOSO (the honest number)**: for each held-out session s, run the search on the 4 recordings of the other
  two sessions, apply the fold's final configuration to both recordings of s; the 6 held-out outputs form
  `hyps/moss-r17a__nested`. This is the estimate compared with the rule.
- **In-sample optimum**: the same search on all 6 recordings → `hyps/moss-r17a__insample`. Selection bias of the search
  = in-sample score − nested score (per device). If the nested estimate passes the rule, the deployable system is the
  in-sample configuration (the search applied to all data), quoted with the nested estimate.
- **Control**: the identical procedure with the pool restricted to the 7 adopted voters on S and FR / QW on C / D
  (weights, anchor weights and ops only) → `hyps/moss-r17a__ctl-nested`, `hyps/moss-r17a__ctl-insample`.
- Search objective via a fast exact cpCER (Hungarian over Levenshtein with unassigned options, as
  `fusion.cpcer_hungarian`); verified before this document was written against `p2score` (meeteval cpWER) on 6
  systems × 6 recordings (adopted, v6, B-dom80, round-4, pf2 S-V7+P1-w3, r16a N-k4): max |diff| 7e-15 pp
  (`results/phase2/r17/verify_fast_scorer.json`). All reported numbers re-scored with `p2score` /
  `scripts/score_systems.py` (`results/phase2/r17/scored/`).
- Reported: trajectory per fold (move, J, D1, R1, number of acceptable moves), per-fold and in-sample configurations,
  nested composite D1 / R1 with per-recording numbers and S / I / D, control, selection bias, whether the adopted
  configuration is a local optimum (number of acceptable first moves on all 6 recordings), voter groups the folds agree on.

## R17-B — multi-front-end fusion on the dom80 class

D (477 segments): crops ± 0.3 s (`ovl_retx._crop_bounds`), WeSep BSRNN TSE with the segment's own speaker's
enrolment (`ovl_tse.enrol_segments`, ≤ 40 s, `_tse_long` windows) and MossFormer2 two-speaker separation with the
stream chosen by ERes2Net-aug cosine to the enrolment (gain-matched), exactly the `ovl_retx.cmd_extract` code path on
the new set (`results/phase2/r17/audio_dom80/`); FireRedASR2-AED and Qwen3-ASR on raw / tse / sep
(`results/phase2/r17/asr_dom80/<v>/<model>/`); VibeVoice v2 mapped as in R14-A / R15 (`pipeline_fusion.pipe_cand('P3')`,
abstains where uncovered). Segments whose speaker has no enrolment: tse / sep voters abstain.

**Family (fixed, 4 configs, tie order as listed)**: `D6-w2`, `D6-w3`, `D7-w2`, `D7-w3` — D text = `asr_ens.vote(MOSS,
voters weight 1, w_a ∈ {2, 3}, k_min 1, full ops)` over the 6 crop voters (D6) or 6 + VibeVoice (D7); C and S exactly
as adopted (rover3w1.5-L1, V7-F2-w3). Hyps `hyps/moss-r17b__<cfg>`, family LOSO composite `hyps/moss-r17b__loso`
(`clean_seg_asr.loso_shared`). No dev gate (dev reported descriptively).
**Dev (ORACLE)**: per-voter segment CER on D vs the own-speaker reference in [start, end] (`pipeline_fusion.oracle_own(k,
0)`); precision of the top non-MOSS option by voter support k (`fe_fusion.top_edits`) and of each config's change,
precision = (changed − net) / (2·changed) with **plain Levenshtein** on [start, end] (F34; not the semi-global measure),
plus the cpCER-implied change vs the adopted system. Verdict: family LOSO vs the adoption rule, per recording.


