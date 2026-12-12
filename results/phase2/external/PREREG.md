# External validation on new far-field Chinese meeting sessions: pre-registration

Written 2026-12-12, before any pipeline run on the external data and before the per-session tie-breaks were computed.
Known at writing time: archive listings, audio durations and channel counts (ffprobe), and per-session reference
speaker counts and character shares (needed to apply the "most / fewest speakers" rule the task prescribes).

## Data

* **AISHELL-4 test** (OpenSLR 111, `test.tar.gz`, CC BY-SA 4.0): 20 sessions, 8-channel far-field FLAC at 16 kHz.
  There are 5–7 speakers per test session (the corpus overall has 4–8). Every session is 36.6–39.9 min long.
* **AliMeeting Test far** (OpenSLR 119, `Test_Ali.tar.gz` → `Test_Ali_far`, CC BY-SA 4.0): 20 sessions, 8-channel
  far-field WAV at 16 kHz, 30.3–34.8 min long, 2–4 speakers.
* Input is **channel 0** of the array only (single channel, `ffmpeg -af pan=mono|c0=c0`, 16 kHz s16 WAV).

## Selection rule (fixed)

**AISHELL-4:** all sessions are > 35 min, so each selected session is **cut to its first 30 min** (audio and
reference); see the cut rule below. Selection:
1. Sort by the number of reference speakers (tiers with text), descending. The maximum is 7, which holds for
   L_R004S01C01, L_R004S02C01, L_R004S03C01 and L_R004S06C01.
2. Tie-break: the number of reference speakers with ≥ 1 % of the characters inside the 30-min cut, descending.
3. Then the share of the smallest of those speakers, descending (balanced sessions first, which is the cleaner
   counting test).
4. Then the session name, ascending.

Take the first 3.

**AliMeeting:** keep only sessions whose channel-0 audio is ≤ **32 min (1920 s)**. This is stricter than the task's
35 min. Above 1920 s the packaged pipeline does not decode the file whole but uses its chunked long-recording
fallback (`moss.long_fallback.long_audio_limit_s`), and that would confound the test of the validated path. Selection:
1. Sort by the number of reference speakers, ascending.
2. Then by duration, ascending.

Take the first 3. Because only two 2-speaker sessions are ≤ 1920 s (R8009_M8024, 1854 s; R8009_M8027, 1881 s; the
other six are 1923–2065 s), the third session is the shortest 3-speaker session. That covers both 2 and 3 speakers.

**Cut rule (AISHELL-4):** t_cut is the latest instant in [1740 s, 1800 s] at which no reference utterance of any
speaker is active. If no such instant exists, t_cut = 1800 s and any utterance that straddles it is dropped. Audio is
cut to [0, t_cut]. The reference keeps the utterances with end ≤ t_cut.

## Reference conversion (fixed)

* TextGrid tiers become speakers. Empty intervals are dropped (as `mtasr.data.parse_textgrid` does). Output is
  `<rec>.jsonl` in the project schema (as `hyps/reference`), with raw text kept apart from the markup removal below.
* AISHELL-4 markup `<sil> <$> <#> <-> <%> <_>` (non-lexical event / pause / restart markers) and the `&` delimiters
  around them are removed **before** writing the reference. If they were left in, the project normaliser
  (`mtasr.textnorm.normalize`: NFKC, lowercase, keep Unicode letters and digits only) would turn `<sil>` into the
  letters `s i l`. Utterances that are empty after this are dropped.
* Everything else is left to the project normaliser, unchanged: punctuation dropped, Latin letters lowercased, no
  numeral conversion, fillers (嗯, 呃, 啊 ...) kept as transcribed. The dev references use the same conventions
  (fillers transcribed, numerals almost always written in Chinese characters).

## Runs (fixed)

For each of the 6 recordings, run `scripts/run_best_system.sh` with the default `configs/best_system.yaml` as found at
start time (recorded in `config_used.json`):
* full (round-14 system)
* `--no-vibevoice` (round 12)
* `--no-fusion` (round 7)
* `--no-text-steps` (round 4)

All runs use `--score --ref-dir <converted refs>`. The fallbacks reuse the full run's cached stage outputs (the work
dir is copied, so stages are not recomputed). MOSS beam 2 alone (`hyps`-equivalent `moss/` stage output) is scored as
well, as the round-0 anchor.

## Questions and what counts as an answer

1. **Speaker counting.** The Nemotron count, MOSS count and final count are compared with the true count (all
   reference speakers, and reference speakers with ≥ 1 % of the characters).
   * "Correct" means final count = true count.
   * M3 "merges wrongly" when the final count is below the number of ≥ 1 %-share reference speakers and a merge was
     applied.
   * M3 "splits wrongly" when a split creates a speaker whose cp-assignment is a false alarm, or whose dominant
     reference speaker is already the dominant speaker of another output speaker.
2. **Ablation ordering.** cpCER(round 4) ≥ cpCER(round 7) ≥ cpCER(round 12) ≥ cpCER(round 14), checked per recording
   and on the mean over the 6 recordings and per corpus. A step "holds" if it improves the mean and at least 4 of the
   6 recordings. Each step is also checked against MOSS beam 2 → round 4.
3. **Health flags.** List the flags per recording. A flag is called "informative" when it coincides with a measured
   problem (count error, or a step that worsens cpCER by > 0.3 pp on that recording).
4. **Absolute level vs dev.** Compare with dev D1 31.27 / R1 31.49 (MOSS alone 38.72 / 37.83), and give the relative
   gain over MOSS, since the relative gain is the quantity expected to transfer. Training-data exposure of each model
   to AISHELL-4 / AliMeeting is looked up in the model cards and reports.

Budget: ≤ 2.5 GPU-hours. GPU stages wait for free memory (the pipeline's own waits, plus ≥ 16 GB free before each run).
