# Health diagnostics (reference-free, informational only: outputs are never changed by these flags)

dev baseline: `configs/best_system_health_dev.json`

## A4-L-R004S01C01  (output system moss-r14a__V7-F2-w3)

**flags:** INFO: Nemotron (6) vs MOSS (7) speaker count differ by 1; WARNING: M3 merged S07 into S03 although their centroids are dissimilar (cos 0.3866; merged as stray-sized 1.49 %); INFO: frac_chars_changed_step4_dom80 = 0.00869 outside dev range [0.00996, 0.01631]; INFO: frac_chars_changed_step5_fusion = 0.00244 outside dev range [0.01119, 0.05237]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1800 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.6957 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 7 | 4.167 | 4 – 5 |  |
| n_speakers_final | 6 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 6 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 1 | 0.1667 | 0 – 1 |  |
| m3_action | merge |  |  |  |
| m3_segments_moved | 6 | 27.33 | 0 – 133 |  |
| centroid_moves | 2 | 39.17 | 0 – 111 |  |
| m3_detail | merge ['S07'] |  |  |  |
| m3_merges | [{'speaker': 'S07', 'into': 'S03', 'centroid_cos': 0.3866, 'char_share': 0.0149, 'same_voice': False, 'stray': True, 'merged': True}] |  |  |  |
| n_segments | 248 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1719 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1663 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.9243 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 7330 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0.16 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.0001 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 13 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 152 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.02063 | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 | 64 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.00869 | 0.01206 | 0.00996 – 0.01631 | **outside** |
| chars_changed_step5_fusion | 18 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.00244 | 0.03339 | 0.01119 – 0.05237 | **outside** |
| chars_total_moss | 7368 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.2 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0001 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 520.6 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.2893 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 5.1 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0028 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 17.1 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0095 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 21 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.0117 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 263.2 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0.1462 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.4 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0002 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 828.7 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.4605 | 0.6208 | 0.4766 – 0.8018 |  |

## A4-L-R004S02C01  (output system moss-r14a__V7-F2-w3)

**flags:** INFO: Nemotron (7) vs MOSS (6) speaker count differ by 1; INFO: frac_chars_changed_step4_clean = 0.00604 outside dev range [0.00862, 0.0274]; INFO: frac_chars_changed_step4_dom80 = 0.00911 outside dev range [0.00996, 0.01631]; INFO: frac_chars_changed_step5_fusion = 0.00417 outside dev range [0.01119, 0.05237]; FALLBACK/DEGRADATION: embed: DEGRADED: embedding batch reduced to 2 after OOM above the module cap (embeddings unchanged)

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1795 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.8387 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 6 | 4.167 | 4 – 5 |  |
| n_speakers_final | 6 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 7 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 1 | 0.1667 | 0 – 1 |  |
| m3_action | none |  |  |  |
| m3_segments_moved | 0 | 27.33 | 0 – 133 |  |
| centroid_moves | 2 | 39.17 | 0 – 111 |  |
| m3_detail | none |  |  |  |
| m3_merges | [] |  |  |  |
| n_segments | 306 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1814 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1705 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.9499 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 9085 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0.09 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 5e-05 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 9 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 55 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.00604 | 0.01443 | 0.00862 – 0.0274 | **outside** |
| chars_changed_step4_dom80 | 83 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.00911 | 0.01206 | 0.00996 – 0.01631 | **outside** |
| chars_changed_step5_fusion | 38 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.00417 | 0.03339 | 0.01119 – 0.05237 | **outside** |
| chars_total_moss | 9110 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.2 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0001 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 692.8 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.386 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 5.1 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0028 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 29.7 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0165 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 101.4 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0565 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.3 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0002 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 35.9 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.02 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 104.5 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0582 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 324.3 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0.1807 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.5 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0003 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 1295 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.7217 | 0.6208 | 0.4766 – 0.8018 |  |

## A4-L-R004S06C01  (output system moss-r14a__V7-F2-w3)

**flags:** WARNING: Nemotron (6) vs MOSS (8) speaker count differ by 2; INFO: merge guard kept MOSS speaker S03 (14.0 %, centroid cos 0.5534 to S08) although Nemotron has no channel for it; INFO: frac_chars_changed_step4_dom80 = 0.00164 outside dev range [0.00996, 0.01631]; INFO: frac_chars_changed_step5_fusion = 0.00016 outside dev range [0.01119, 0.05237]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1797 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.25 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 8 | 4.167 | 4 – 5 |  |
| n_speakers_final | 7 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 6 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 2 | 0.1667 | 0 – 1 |  |
| m3_action | merge |  |  |  |
| m3_segments_moved | 24 | 27.33 | 0 – 133 |  |
| centroid_moves | 24 | 39.17 | 0 – 111 |  |
| m3_detail | merge ['S03'] |  |  |  |
| m3_merges | [{'speaker': 'S03', 'into': 'S08', 'centroid_cos': 0.5534, 'char_share': 0.1402, 'same_voice': False, 'stray': False, 'merged': False}] |  |  |  |
| n_segments | 179 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1628 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1623 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.903 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 6102 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 0 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 116 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.01898 | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 | 10 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.00164 | 0.01206 | 0.00996 – 0.01631 | **outside** |
| chars_changed_step5_fusion | 1 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.00016 | 0.03339 | 0.01119 – 0.05237 | **outside** |
| chars_total_moss | 6112 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.2 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0001 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 503 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.2799 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.9 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0027 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 19.7 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.011 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 10.8 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.006 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 225.8 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0.1256 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.5 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0003 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 766 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.4262 | 0.6208 | 0.4766 – 0.8018 |  |

## ALI-R8008-M8017  (output system moss-r14a__V7-F2-w3)

**flags:** INFO: frac_chars_changed_step4_dom80 = 0.00152 outside dev range [0.00996, 0.01631]; INFO: frac_chars_changed_step5_fusion = 0.00556 outside dev range [0.01119, 0.05237]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1820 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.7544 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 3 | 4.167 | 4 – 5 |  |
| n_speakers_final | 3 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 3 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | none |  |  |  |
| m3_segments_moved | 0 | 27.33 | 0 – 133 |  |
| centroid_moves | 0 | 39.17 | 0 – 111 |  |
| m3_detail | none |  |  |  |
| m3_merges | [] |  |  |  |
| n_segments | 307 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1633 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1585 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.8707 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 7889 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 1 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 77 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.00973 | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 | 12 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.00152 | 0.01206 | 0.00996 – 0.01631 | **outside** |
| chars_changed_step5_fusion | 44 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.00556 | 0.03339 | 0.01119 – 0.05237 | **outside** |
| chars_total_moss | 7912 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.2 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0001 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 645.4 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.3546 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.9 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0027 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 26 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0143 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.3 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0002 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 26.3 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.0145 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 250.8 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0.1378 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.5 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0003 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 955.3 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.5249 | 0.6208 | 0.4766 – 0.8018 |  |

## ALI-R8009-M8024  (output system moss-r14a__V7-F2-w3)

**flags:** INFO: frac_chars_changed_step4_clean = 0.0072 outside dev range [0.00862, 0.0274]; INFO: frac_chars_changed_step4_dom80 = 0.00177 outside dev range [0.00996, 0.01631]; INFO: frac_chars_changed_step5_fusion = 0.00164 outside dev range [0.01119, 0.05237]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1854 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.8913 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 2 | 4.167 | 4 – 5 |  |
| n_speakers_final | 2 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 2 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | none |  |  |  |
| m3_segments_moved | 0 | 27.33 | 0 – 133 |  |
| centroid_moves | 0 | 39.17 | 0 – 111 |  |
| m3_detail | none |  |  |  |
| m3_merges | [] |  |  |  |
| n_segments | 342 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1641 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1606 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.8663 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 7907 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 0 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 57 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.0072 | 0.01443 | 0.00862 – 0.0274 | **outside** |
| chars_changed_step4_dom80 | 14 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.00177 | 0.01206 | 0.00996 – 0.01631 | **outside** |
| chars_changed_step5_fusion | 13 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.00164 | 0.03339 | 0.01119 – 0.05237 | **outside** |
| chars_total_moss | 7912 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.2 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0001 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 710.7 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.3832 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.9 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0026 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 21.9 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0118 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.5 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 21.1 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.0114 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 188.7 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0.1018 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.5 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0003 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 949.1 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.5118 | 0.6208 | 0.4766 – 0.8018 |  |

## ALI-R8009-M8027  (output system moss-r14a__V7-F2-w3)

**flags:** INFO: frac_chars_changed_step4_clean = 0.00823 outside dev range [0.00862, 0.0274]; INFO: frac_chars_changed_step4_dom80 = 0.00082 outside dev range [0.00996, 0.01631]; INFO: frac_chars_changed_step5_fusion = 0.00233 outside dev range [0.01119, 0.05237]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1881 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.8276 |  |  |  |
| audio_input_channels | 1 | 1 | 1 – 1 |  |
| audio_min_interchannel_corr |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 2 | 4.167 | 4 – 5 |  |
| n_speakers_final | 2 | 4 | 4 – 4 |  |
| n_speakers_nemotron | 2 | 4 | 4 – 4 |  |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | none |  |  |  |
| m3_segments_moved | 0 | 27.33 | 0 – 133 |  |
| centroid_moves | 0 | 39.17 | 0 – 111 |  |
| m3_detail | none |  |  |  |
| m3_merges | [] |  |  |  |
| n_segments | 387 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1689 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1648 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.8758 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 7281 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 0 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 2 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 60 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.00823 | 0.01443 | 0.00862 – 0.0274 | **outside** |
| chars_changed_step4_dom80 | 6 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.00082 | 0.01206 | 0.00996 – 0.01631 | **outside** |
| chars_changed_step5_fusion | 17 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.00233 | 0.03339 | 0.01119 – 0.05237 | **outside** |
| chars_total_moss | 7286 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.2 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0001 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 680.3 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.3616 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 5.1 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0027 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 32.6 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0173 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.6 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0003 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.2 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 39.7 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.0211 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.vibevoice | 178.8 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0.095 | 0 | 0 – 0 |  |
| wall_s.fusion | 0.5 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0003 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 938.4 | 972.5 | 743 – 1240 |  |
| rtf.total | 0.4988 | 0.6208 | 0.4766 – 0.8018 |  |

