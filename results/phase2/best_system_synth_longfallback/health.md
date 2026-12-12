# Health diagnostics (reference-free, informational only: outputs are never changed by these flags)

dev baseline: `configs/best_system_health_dev.json`

## three_sessions_9min  (output system moss-r14a__V7-F2-w3)

**flags:** LONG-RECORDING FALLBACK USED (chunked MOSS + Nemotron linking; ~2 pp worse on dev); n_speakers_nemotron = 5 outside dev range [4, 4]; n_speakers_final = 5 outside dev range [4, 4]; self_overlap_frac = 0.02019 outside dev range [0, 0.01493]; frac_chars_changed_step4_dom80 = 0.00777 outside dev range [0.01242, 0.02091]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 540 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.6308 | 0.6595 | 0.3379 – 0.8395 |  |
| moss_long_fallback_used | True |  |  |  |
| moss_whole_file_hit_token_limit |  |  |  |  |
| n_speakers_moss | 5 | 4.167 | 4 – 5 |  |
| n_speakers_final | 5 | 4 | 4 – 4 | **outside** |
| n_speakers_nemotron | 5 | 4 | 4 – 4 | **outside** |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | none |  |  |  |
| m3_segments_moved | 0 | 27.33 | 0 – 133 |  |
| centroid_moves | 20 | 39.17 | 0 – 111 |  |
| m3_detail | none |  |  |  |
| n_segments | 204 | 585.8 | 347 – 943 |  |
| speech_s_sum | 530 | 1558 | 1482 – 1612 |  |
| speech_s_union | 482.8 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.8941 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 2641 | 7472 | 6573 – 8784 |  |
| self_overlap_s | 9.75 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.02019 | 0.00522 | 0 – 0.01493 | **outside** |
| n_empty_text | 1 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 5 | 15.83 | 2 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 5.667 | 0 – 14 |  |
| chars_changed_step4_clean | 52 | 139.3 | 81 – 247 |  |
| frac_chars_changed_step4_clean | 0.01924 | 0.01874 | 0.0113 – 0.03401 |  |
| chars_changed_step4_dom80 | 21 | 118.3 | 94 – 182 |  |
| frac_chars_changed_step4_dom80 | 0.00777 | 0.01558 | 0.01242 – 0.02091 | **outside** |
| chars_changed_step5_fusion | 83 | 222.3 | 93 – 331 |  |
| frac_chars_changed_step5_fusion | 0.03071 | 0.03104 | 0.01041 – 0.04896 |  |
| chars_total_moss | 2703 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.2 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0004 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 56 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.1037 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.2 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0078 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0.3 | 0 | 0 – 0 |  |
| rtf.moss_link | 0.0006 | 0 | 0 – 0 |  |
| wall_s.embed | 9.5 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0176 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.3 | 0.3167 | 0.2 – 0.4 |  |
| rtf.speakers | 0.0006 | 0.0002167 | 0.0001 – 0.0003 |  |
| wall_s.asr_seg | 37.7 | 48.63 | 39.5 – 63.2 |  |
| rtf.asr_seg | 0.0698 | 0.031 | 0.0255 – 0.0405 |  |
| wall_s.text_rover | 0.1 | 0.1 | 0.1 – 0.1 |  |
| rtf.text_rover | 0.0002 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 21.2 | 44.7 | 28.6 – 63.1 |  |
| rtf.fe_extract | 0.0393 | 0.0285 | 0.0183 – 0.0408 |  |
| wall_s.fe_asr | 66.7 | 81.35 | 73 – 91.9 |  |
| rtf.fe_asr | 0.1235 | 0.05187 | 0.0468 – 0.0594 |  |
| wall_s.vibevoice | 70.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.vibevoice | 0.13 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fusion | 0.3 | 0.5 | 0.4 – 0.6 |  |
| rtf.fusion | 0.0006 | 0.0003167 | 0.0003 – 0.0004 |  |
| wall_s.total | 266.7 | 823.4 | 627.4 – 1101 |  |
| rtf.total | 0.4939 | 0.5256 | 0.4024 – 0.7109 |  |

