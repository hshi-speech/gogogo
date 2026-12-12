# Health diagnostics (reference-free, informational only: outputs are never changed by these flags)

dev baseline: `configs/best_system_health_dev.json`

## 20260909-6_R1  (output system moss-r18__compose-insample)

**flags:** rtf.total = 1.8125 > 2x dev max 0.8018

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 1547 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | False |  |  |  |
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
| m3_merges |  |  |  |  |
| n_segments | 899 | 585.8 | 347 – 943 |  |
| speech_s_sum | 1574 | 1558 | 1482 – 1612 |  |
| speech_s_union | 1326 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.8574 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 6537 | 7471 | 6537 – 8802 |  |
| self_overlap_s | 19.02 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.01434 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 1 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 19 | 15.83 | 1 – 30 |  |
| n_echo_overlapping_other_speaker | 15 | 6.167 | 0 – 15 |  |
| chars_changed_step4_clean | 58 | 107.2 | 58 – 199 |  |
| frac_chars_changed_step4_clean | 0.00875 | 0.01443 | 0.00862 – 0.0274 |  |
| chars_changed_step4_dom80 | 86 | 91.83 | 75 – 142 |  |
| frac_chars_changed_step4_dom80 | 0.01297 | 0.01206 | 0.00996 – 0.01631 |  |
| chars_changed_step5_fusion | 325 | 239.5 | 100 – 354 |  |
| frac_chars_changed_step5_fusion | 0.049 | 0.03339 | 0.01119 – 0.05237 |  |
| chars_total_moss | 6632 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.5 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0003 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 865.9 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.5597 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.7 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.003 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 13.7 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0089 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.3 | 0.3167 | 0.3 – 0.4 |  |
| rtf.speakers | 0.0002 | 0.0002167 | 0.0002 – 0.0003 |  |
| wall_s.asr_seg | 0.1 | 0.1 | 0.1 – 0.1 |  |
| rtf.asr_seg | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.text_rover | 0.1 | 0.1167 | 0.1 – 0.2 |  |
| rtf.text_rover | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 112.9 | 70.1 | 41.8 – 118.5 |  |
| rtf.fe_extract | 0.073 | 0.04478 | 0.0267 – 0.0766 |  |
| wall_s.fe_asr | 0.1 | 0.1 | 0.1 – 0.1 |  |
| rtf.fe_asr | 0.0001 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.asr_nbest | 1131 | 253.3 | 215.7 – 376.7 |  |
| rtf.asr_nbest | 0.731 | 0.1615 | 0.1392 – 0.2416 |  |
| wall_s.vibevoice | 673.9 | 0 | 0 – 0 |  |
| rtf.vibevoice | 0.4356 | 0 | 0 – 0 |  |
| wall_s.fusion | 1 | 0.85 | 0.7 – 1.1 |  |
| rtf.fusion | 0.0006 | 0.0005333 | 0.0004 – 0.0007 |  |
| wall_s.total | 2804 | 972.5 | 743 – 1240 |  |
| rtf.total | 1.812 | 0.6208 | 0.4766 – 0.8018 |  |

