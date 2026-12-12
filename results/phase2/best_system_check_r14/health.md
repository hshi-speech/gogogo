# Health diagnostics (reference-free, informational only: outputs are never changed by these flags)

dev baseline: `configs/best_system_health_dev.json`

## 20260909-1_D1  (output system moss-r14a__V7-F2-w3)

**flags:** WARNING: frac_chars_changed_step4_clean = 0.03401 outside dev range [0.00862, 0.0274]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1602 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.8395 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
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
| chars_total | 7122 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0.5 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.00036 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 2 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 1 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 247 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.03401 | 0.01443 | 0.00862 – 0.0274 | **outside** |
| chars_changed_step4_dom80 | 94 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.01294 | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion | 226 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.03112 | 0.03339 | 0.01119 – 0.05237 |  |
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
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 168.2 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.105 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 0 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.5 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0003 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 767.8 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.4794 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260909-1_R1  (output system moss-r14a__V7-F2-w3)

**flags:** none

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1599 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.8341 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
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
| chars_total | 7108 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 2.15 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.00149 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 2 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 3 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 4 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 173 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.02395 | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 | 96 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.01329 | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion | 241 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.03337 | 0.03339 | 0.01119 – 0.05237 |  |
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
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 134.7 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.0842 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 0 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.6 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0004 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 690.7 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.432 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260909-6_D1  (output system moss-r14a__V7-F2-w3)

**flags:** none

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1549 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.3379 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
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
| chars_total | 6638 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 19.01 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.01493 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 30 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 14 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 123 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.0182 | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 | 109 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.01612 | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion | 331 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.04896 | 0.03339 | 0.01119 – 0.05237 |  |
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
| wall_s.speakers | 0.6 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0004 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 158.3 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.1022 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 0 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.6 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0004 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 1088 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.702 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260909-6_R1  (output system moss-r14a__V7-F2-w3)

**flags:** WARNING: frac_chars_changed_step4_dom80 = 0.01779 outside dev range [0.00996, 0.01631]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1547 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.401 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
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
| chars_total | 6573 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 19.02 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.01434 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 1 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 18 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 14 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 81 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.01221 | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 | 118 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.01779 | 0.01206 | 0.00996 – 0.01631 | **outside** |
| chars_changed_step5_fusion | 320 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.04825 | 0.03339 | 0.01119 – 0.05237 |  |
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
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 402.5 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.2602 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 0 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.6 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0004 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 1284 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.8297 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260915-6_D1  (output system moss-r14a__V7-F2-w3)

**flags:** WARNING: frac_chars_changed_step4_dom80 = 0.02091 outside dev range [0.00996, 0.01631]; FALLBACK/DEGRADATION: fe_extract: no usable enrolment for ['S04'] (10 segments keep the MOSS text)

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1559 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.8172 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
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
| chars_total | 8604 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 21 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 111 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.01275 | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 | 182 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.02091 | 0.01206 | 0.00996 – 0.01631 | **outside** |
| chars_changed_step5_fusion | 123 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.01413 | 0.03339 | 0.01119 – 0.05237 |  |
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
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 60.3 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.0387 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 0 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.5 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0003 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 530.3 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.3402 | 0.6208 | 0.4766 – 0.8018 |  |

## 20260915-6_R1  (output system moss-r14a__V7-F2-w3)

**flags:** INFO: Nemotron (4) vs MOSS (5) speaker count differ by 1; WARNING: M3 merged MOSS speaker S05 holding 4.0 % of the characters into S03 (centroid cos 0.8236); INFO: frac_chars_changed_step5_fusion = 0.01041 outside dev range [0.01119, 0.05237]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1559 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.7273 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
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
| chars_total | 8784 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0.3 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.0002 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 21 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 1 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 101 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.0113 | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 | 111 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.01242 | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion | 93 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.01041 | 0.03339 | 0.01119 – 0.05237 | **outside** |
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
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 50.3 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.0323 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 0 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.6 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0004 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 510.3 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.3273 | 0.6208 | 0.4766 – 0.8018 |  |

