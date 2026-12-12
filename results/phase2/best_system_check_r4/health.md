# Health diagnostics (reference-free, informational only: outputs are never changed by these flags)

dev baseline: `configs/best_system_health_dev.json`

## 20260909-1_D1  (output system moss-diarg__nemotron3__beam2__M3-diar+c0.05)

**flags:** none

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1602 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.8395 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit |  |  |  |  |
| n_speakers_moss | 4 | 4.167 | 4 – 5 |  |
| n_speakers_final | 4 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 4 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | none |  |  |  |
| m3_segments_moved | 0 | 27.33 | 0 – 133 |  |
| centroid_moves | 12 | 39.17 | 0 – 111 |  |
| m3_detail | none |  |  |  |
| m3_merges | [] |  |  |  |
| n_segments | 478 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1510 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1403 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.8761 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 7262 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0.5 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.00036 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 2 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 3 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean |  | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean |  | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 |  | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 |  | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion |  | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion |  | 0.03339 | 0.01119 – 0.05237 |  |
| chars_total_moss | 7262 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.7 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0004 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 581.3 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.3629 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.9 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0031 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 11.1 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0069 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.4 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0002 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.total | 598.4 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.3736 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260909-1_R1  (output system moss-diarg__nemotron3__beam2__M3-diar+c0.05)

**flags:** none

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1599 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.8341 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit |  |  |  |  |
| n_speakers_moss | 4 | 4.167 | 4 – 5 |  |
| n_speakers_final | 4 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 4 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | split |  |  |  |
| m3_segments_moved | 20 | 27.33 | 0 – 133 |  |
| centroid_moves | 6 | 39.17 | 0 – 111 |  |
| m3_detail | split x1 (diar) |  |  |  |
| m3_merges | [] |  |  |  |
| n_segments | 482 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1570 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1447 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.9052 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 7222 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 2.15 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.00149 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 2 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 3 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 6 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean |  | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean |  | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 |  | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 |  | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion |  | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion |  | 0.03339 | 0.01119 – 0.05237 |  |
| chars_total_moss | 7222 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.7 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0004 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 536.9 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.3358 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.7 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0029 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 12 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0075 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.total | 554.8 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.347 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260909-6_D1  (output system moss-diarg__nemotron3__beam2__M3-diar+c0.05)

**flags:** none

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1549 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.3379 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit |  |  |  |  |
| n_speakers_moss | 4 | 4.167 | 4 – 5 |  |
| n_speakers_final | 4 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 4 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | split |  |  |  |
| m3_segments_moved | 133 | 27.33 | 0 – 133 |  |
| centroid_moves | 106 | 39.17 | 0 – 111 |  |
| m3_detail | split x1 (diar) |  |  |  |
| m3_merges | [] |  |  |  |
| n_segments | 943 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1482 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1273 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.8217 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 6760 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 19.01 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.01493 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 31 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 11 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean |  | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean |  | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 |  | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 |  | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion |  | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion |  | 0.03339 | 0.01119 – 0.05237 |  |
| chars_total_moss | 6760 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.7 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0005 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 911.3 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.5882 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.8 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0031 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 10.7 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0069 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.total | 928 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.5989 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260909-6_R1  (output system moss-diarg__nemotron3__beam2__M3-diar+c0.05)

**flags:** none

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1547 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.401 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit |  |  |  |  |
| n_speakers_moss | 4 | 4.167 | 4 – 5 |  |
| n_speakers_final | 4 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 4 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | none |  |  |  |
| m3_segments_moved | 0 | 27.33 | 0 – 133 |  |
| centroid_moves | 111 | 39.17 | 0 – 111 |  |
| m3_detail | none |  |  |  |
| m3_merges | [] |  |  |  |
| n_segments | 899 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1574 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1326 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.8574 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 6632 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 19.02 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.01434 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 1 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 21 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 14 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean |  | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean |  | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 |  | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 |  | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion |  | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion |  | 0.03339 | 0.01119 – 0.05237 |  |
| chars_total_moss | 6632 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.6 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0004 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 860.8 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.5564 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.9 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0032 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 13.3 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0086 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.4 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.total | 879.9 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.5688 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260915-6_D1  (output system moss-diarg__nemotron3__beam2__M3-diar+c0.05)

**flags:** none

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1559 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.8172 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit |  |  |  |  |
| n_speakers_moss | 4 | 4.167 | 4 – 5 |  |
| n_speakers_final | 4 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 4 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | none |  |  |  |
| m3_segments_moved | 0 | 27.33 | 0 – 133 |  |
| centroid_moves | 0 | 39.17 | 0 – 111 |  |
| m3_detail | none |  |  |  |
| m3_merges | [] |  |  |  |
| n_segments | 366 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1612 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1490 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.9559 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 8704 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 21 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean |  | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean |  | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 |  | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 |  | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion |  | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion |  | 0.03339 | 0.01119 – 0.05237 |  |
| chars_total_moss | 8704 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.5 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0003 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 451.7 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.2898 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.6 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.003 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 11.6 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0074 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.total | 468.9 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.3008 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260915-6_R1  (output system moss-diarg__nemotron3__beam2__M3-diar+c0.05)

**flags:** INFO: Nemotron (4) vs MOSS (5) speaker count differ by 1; WARNING: M3 merged MOSS speaker S05 holding 4.0 % of the characters into S03 (centroid cos 0.8236)

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1559 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.7273 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit |  |  |  |  |
| n_speakers_moss | 5 | 4.167 | 4 – 5 |  |
| n_speakers_final | 4 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 4 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 1 | 0.1667 | 0 – 1 |  |
| m3_action | merge |  |  |  |
| m3_segments_moved | 11 | 27.33 | 0 – 133 |  |
| centroid_moves | 0 | 39.17 | 0 – 111 |  |
| m3_detail | merge ['S05'] |  |  |  |
| m3_merges | [{'speaker': 'S05', 'into': 'S03', 'centroid_cos': 0.8236, 'char_share': 0.0404, 'same_voice': True, 'stray': False, 'merged': True}] |  |  |  |
| n_segments | 347 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1602 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1493 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.9573 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 8935 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0.3 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.0002 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 21 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 1 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean |  | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean |  | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 |  | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 |  | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion |  | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion |  | 0.03339 | 0.01119 – 0.05237 |  |
| chars_total_moss | 8935 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.7 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0004 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 442.4 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.2837 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.7 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.003 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 10.5 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0067 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.4 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.total | 458.7 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.2942 | 0.6208 | 0.4766 – 0.8018 |  |

