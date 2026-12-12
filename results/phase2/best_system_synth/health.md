# Health diagnostics (reference-free, informational only: outputs are never changed by these flags)

dev baseline: `configs/best_system_health_dev.json`

## excerpt3min_48k  (output system moss-r14a__V7-F2-w3)

**flags:** n_speakers_nemotron = 3 outside dev range [4, 4]; n_speakers_moss = 3 outside dev range [4, 5]; n_speakers_final = 3 outside dev range [4, 4]; frac_S_vibevoice_covered = 0.85 outside dev range [0.3379, 0.8395]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 180 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.85 | 0.6595 | 0.3379 – 0.8395 | **outside** |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 3 | 4.167 | 4 – 5 | **outside** |
| n_speakers_final | 3 | 4 | 4 – 4 | **outside** |
| n_speakers_nemotron | 3 | 4 | 4 – 4 | **outside** |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | none |  |  |  |
| m3_segments_moved | 0 | 27.33 | 0 – 133 |  |
| centroid_moves | 0 | 39.17 | 0 – 111 |  |
| m3_detail | none |  |  |  |
| n_segments | 52 | 585.8 | 347 – 943 |  |
| speech_s_sum | 175.7 | 1558 | 1482 – 1612 |  |
| speech_s_union | 160.4 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.8911 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 880 | 7472 | 6573 – 8784 |  |
| self_overlap_s | 0 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0 | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 1 | 15.83 | 2 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 5.667 | 0 – 14 |  |
| chars_changed_step4_clean | 15 | 139.3 | 81 – 247 |  |
| frac_chars_changed_step4_clean | 0.01699 | 0.01874 | 0.0113 – 0.03401 |  |
| chars_changed_step4_dom80 | 18 | 118.3 | 94 – 182 |  |
| frac_chars_changed_step4_dom80 | 0.02039 | 0.01558 | 0.01242 – 0.02091 |  |
| chars_changed_step5_fusion | 30 | 222.3 | 93 – 331 |  |
| frac_chars_changed_step5_fusion | 0.03398 | 0.03104 | 0.01041 – 0.04896 |  |
| chars_total_moss | 883 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.2 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0011 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 22.5 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.125 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.5 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.025 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 8.7 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0483 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.4 | 0.3167 | 0.2 – 0.4 |  |
| rtf.speakers | 0.0022 | 0.0002167 | 0.0001 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 48.63 | 39.5 – 63.2 |  |
| rtf.asr_seg | 0.0011 | 0.031 | 0.0255 – 0.0405 |  |
| wall_s.text_rover | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.text_rover | 0.0011 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 16.4 | 44.7 | 28.6 – 63.1 |  |
| rtf.fe_extract | 0.0911 | 0.0285 | 0.0183 – 0.0408 |  |
| wall_s.fe_asr | 0.2 | 81.35 | 73 – 91.9 |  |
| rtf.fe_asr | 0.0011 | 0.05187 | 0.0468 – 0.0594 |  |
| wall_s.vibevoice | 39.1 | 0.1 | 0.1 – 0.1 |  |
| rtf.vibevoice | 0.2172 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fusion | 0.4 | 0.5 | 0.4 – 0.6 |  |
| rtf.fusion | 0.0022 | 0.0003167 | 0.0003 – 0.0004 |  |
| wall_s.total | 92.8 | 823.4 | 627.4 – 1101 |  |
| rtf.total | 0.5156 | 0.5256 | 0.4024 – 0.7109 |  |

## near_silence20s  (output system moss__beam2)

**flags:** n_speakers_nemotron = 0 outside dev range [4, 4]; n_speakers_moss = 0 outside dev range [4, 5]; n_speakers_final = 0 outside dev range [4, 4]; speech_frac_of_audio = 0 outside dev range [0.8217, 0.9573]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 20 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used |  |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 0 | 4.167 | 4 – 5 | **outside** |
| n_speakers_final | 0 | 4 | 4 – 4 | **outside** |
| n_speakers_nemotron | 0 | 4 | 4 – 4 | **outside** |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action |  |  |  |  |
| m3_segments_moved |  | 27.33 | 0 – 133 |  |
| centroid_moves |  | 39.17 | 0 – 111 |  |
| n_segments | 0 | 585.8 | 347 – 943 |  |
| speech_s_sum | 0 | 1558 | 1482 – 1612 |  |
| speech_s_union | 0 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0 | 0.8956 | 0.8217 – 0.9573 | **outside** |
| chars_total | 0 | 7472 | 6573 – 8784 |  |
| self_overlap_s | 0 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac |  | 0.00522 | 0 – 0.01493 |  |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 0 | 15.83 | 2 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 5.667 | 0 – 14 |  |
| chars_changed_step4_clean |  | 139.3 | 81 – 247 |  |
| frac_chars_changed_step4_clean |  | 0.01874 | 0.0113 – 0.03401 |  |
| chars_changed_step4_dom80 |  | 118.3 | 94 – 182 |  |
| frac_chars_changed_step4_dom80 |  | 0.01558 | 0.01242 – 0.02091 |  |
| chars_changed_step5_fusion |  | 222.3 | 93 – 331 |  |
| frac_chars_changed_step5_fusion |  | 0.03104 | 0.01041 – 0.04896 |  |
| wall_s.audio | 0.1 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.005 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 5.5 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.275 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.2 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.21 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 7.5 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.375 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.2 | 0.3167 | 0.2 – 0.4 |  |
| rtf.speakers | 0.01 | 0.0002167 | 0.0001 – 0.0003 |  |
| wall_s.vibevoice | 7.8 | 0.1 | 0.1 – 0.1 |  |
| rtf.vibevoice | 0.39 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.total | 25.3 | 823.4 | 627.4 – 1101 |  |
| rtf.total | 1.265 | 0.5256 | 0.4024 – 0.7109 |  |

## short_stereo44k  (output system moss-r14a__V7-F2-w3)

**flags:** n_speakers_nemotron = 3 outside dev range [4, 4]; n_speakers_moss = 3 outside dev range [4, 5]; n_speakers_final = 3 outside dev range [4, 4]; self_overlap_frac = 0.02022 outside dev range [0, 0.01493]; frac_chars_changed_step4_dom80 = 0.00437 outside dev range [0.01242, 0.02091]; frac_chars_changed_step5_fusion = 0 outside dev range [0.01041, 0.04896]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 50 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 3 | 4.167 | 4 – 5 | **outside** |
| n_speakers_final | 3 | 4 | 4 – 4 | **outside** |
| n_speakers_nemotron | 3 | 4 | 4 – 4 | **outside** |
| abs_diff_speakers_nemotron_vs_moss | 0 | 0.1667 | 0 – 1 |  |
| m3_action | split |  |  |  |
| m3_segments_moved | 3 | 27.33 | 0 – 133 |  |
| centroid_moves | 0 | 39.17 | 0 – 111 |  |
| m3_detail | split x1 (diar) |  |  |  |
| n_segments | 7 | 585.8 | 347 – 943 |  |
| speech_s_sum | 46.9 | 1558 | 1482 – 1612 |  |
| speech_s_union | 46 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.92 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 228 | 7472 | 6573 – 8784 |  |
| self_overlap_s | 0.93 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.02022 | 0.00522 | 0 – 0.01493 | **outside** |
| n_empty_text | 0 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 0 | 15.83 | 2 – 30 |  |
| n_echo_overlapping_other_speaker | 0 | 5.667 | 0 – 14 |  |
| chars_changed_step4_clean | 5 | 139.3 | 81 – 247 |  |
| frac_chars_changed_step4_clean | 0.02183 | 0.01874 | 0.0113 – 0.03401 |  |
| chars_changed_step4_dom80 | 1 | 118.3 | 94 – 182 |  |
| frac_chars_changed_step4_dom80 | 0.00437 | 0.01558 | 0.01242 – 0.02091 | **outside** |
| chars_changed_step5_fusion | 0 | 222.3 | 93 – 331 |  |
| frac_chars_changed_step5_fusion | 0 | 0.03104 | 0.01041 – 0.04896 | **outside** |
| chars_total_moss | 229 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.1 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.002 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 7.6 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.152 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 4.5 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.09 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 7.1 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.142 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.4 | 0.3167 | 0.2 – 0.4 |  |
| rtf.speakers | 0.008 | 0.0002167 | 0.0001 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 48.63 | 39.5 – 63.2 |  |
| rtf.asr_seg | 0.004 | 0.031 | 0.0255 – 0.0405 |  |
| wall_s.text_rover | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.text_rover | 0.004 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 0.3 | 44.7 | 28.6 – 63.1 |  |
| rtf.fe_extract | 0.006 | 0.0285 | 0.0183 – 0.0408 |  |
| wall_s.fe_asr | 0.1 | 81.35 | 73 – 91.9 |  |
| rtf.fe_asr | 0.002 | 0.05187 | 0.0468 – 0.0594 |  |
| wall_s.vibevoice | 12.3 | 0.1 | 0.1 – 0.1 |  |
| rtf.vibevoice | 0.246 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fusion | 0.2 | 0.5 | 0.4 – 0.6 |  |
| rtf.fusion | 0.004 | 0.0003167 | 0.0003 – 0.0004 |  |
| wall_s.total | 33 | 823.4 | 627.4 – 1101 |  |
| rtf.total | 0.66 | 0.5256 | 0.4024 – 0.7109 |  |

## three_sessions_9min  (output system moss-r14a__V7-F2-w3)

**flags:** Nemotron vs MOSS speaker count differ by 4 (>= 2); n_speakers_nemotron = 5 outside dev range [4, 4]; n_speakers_moss = 9 outside dev range [4, 5]; n_speakers_final = 5 outside dev range [4, 4]; abs_diff_speakers_nemotron_vs_moss = 4 outside dev range [0, 1]; self_overlap_frac = 0.01899 outside dev range [0, 0.01493]

| metric | value | dev mean | dev range | |
|---|---|---|---|---|
| audio_s | 540 | 1569 | 1547 – 1602 |  |
| vibevoice_voter_used | True |  |  |  |
| frac_S_vibevoice_covered | 0.5962 | 0.6595 | 0.3379 – 0.8395 |  |
| moss_long_fallback_used | False |  |  |  |
| moss_whole_file_hit_token_limit | False |  |  |  |
| n_speakers_moss | 9 | 4.167 | 4 – 5 | **outside** |
| n_speakers_final | 5 | 4 | 4 – 4 | **outside** |
| n_speakers_nemotron | 5 | 4 | 4 – 4 | **outside** |
| abs_diff_speakers_nemotron_vs_moss | 4 | 0.1667 | 0 – 1 | **outside** |
| m3_action | merge |  |  |  |
| m3_segments_moved | 46 | 27.33 | 0 – 133 |  |
| centroid_moves | 4 | 39.17 | 0 – 111 |  |
| m3_detail | merge ['S05', 'S09'] |  |  |  |
| n_segments | 187 | 585.8 | 347 – 943 |  |
| speech_s_sum | 534.7 | 1558 | 1482 – 1612 |  |
| speech_s_union | 493 | 1406 | 1273 – 1493 |  |
| speech_frac_of_audio | 0.913 | 0.8956 | 0.8217 – 0.9573 |  |
| chars_total | 2653 | 7472 | 6573 – 8784 |  |
| self_overlap_s | 9.36 | 6.83 | 0 – 19.02 |  |
| self_overlap_frac | 0.01899 | 0.00522 | 0 – 0.01493 | **outside** |
| n_empty_text | 1 | 0.5 | 0 – 2 |  |
| n_duplicate_adjacent_same_speaker | 5 | 15.83 | 2 – 30 |  |
| n_echo_overlapping_other_speaker | 1 | 5.667 | 0 – 14 |  |
| chars_changed_step4_clean | 52 | 139.3 | 81 – 247 |  |
| frac_chars_changed_step4_clean | 0.01927 | 0.01874 | 0.0113 – 0.03401 |  |
| chars_changed_step4_dom80 | 37 | 118.3 | 94 – 182 |  |
| frac_chars_changed_step4_dom80 | 0.01371 | 0.01558 | 0.01242 – 0.02091 |  |
| chars_changed_step5_fusion | 57 | 222.3 | 93 – 331 |  |
| frac_chars_changed_step5_fusion | 0.02113 | 0.03104 | 0.01041 – 0.04896 |  |
| chars_total_moss | 2698 | 7586 | 6632 – 8935 |  |
| wall_s.audio | 0.1 | 0.65 | 0.5 – 0.7 |  |
| rtf.audio | 0.0002 | 0.0004 | 0.0003 – 0.0005 |  |
| wall_s.moss | 176.5 | 630.7 | 442.4 – 911.3 |  |
| rtf.moss | 0.3269 | 0.4028 | 0.2837 – 0.5882 |  |
| wall_s.nemotron | 5.1 | 4.767 | 4.6 – 4.9 |  |
| rtf.nemotron | 0.0094 | 0.00305 | 0.0029 – 0.0032 |  |
| wall_s.moss_link | 0 | 0 | 0 – 0 |  |
| rtf.moss_link | 0 | 0 | 0 – 0 |  |
| wall_s.embed | 14.8 | 11.53 | 10.5 – 13.3 |  |
| rtf.embed | 0.0274 | 0.007333 | 0.0067 – 0.0086 |  |
| wall_s.speakers | 0.4 | 0.3167 | 0.2 – 0.4 |  |
| rtf.speakers | 0.0007 | 0.0002167 | 0.0001 – 0.0003 |  |
| wall_s.asr_seg | 0.2 | 48.63 | 39.5 – 63.2 |  |
| rtf.asr_seg | 0.0004 | 0.031 | 0.0255 – 0.0405 |  |
| wall_s.text_rover | 0.2 | 0.1 | 0.1 – 0.1 |  |
| rtf.text_rover | 0.0004 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fe_extract | 25.9 | 44.7 | 28.6 – 63.1 |  |
| rtf.fe_extract | 0.048 | 0.0285 | 0.0183 – 0.0408 |  |
| wall_s.fe_asr | 0.2 | 81.35 | 73 – 91.9 |  |
| rtf.fe_asr | 0.0004 | 0.05187 | 0.0468 – 0.0594 |  |
| wall_s.vibevoice | 71 | 0.1 | 0.1 – 0.1 |  |
| rtf.vibevoice | 0.1315 | 0.0001 | 0.0001 – 0.0001 |  |
| wall_s.fusion | 0.4 | 0.5 | 0.4 – 0.6 |  |
| rtf.fusion | 0.0007 | 0.0003167 | 0.0003 – 0.0004 |  |
| wall_s.total | 294.8 | 823.4 | 627.4 – 1101 |  |
| rtf.total | 0.5459 | 0.5256 | 0.4024 – 0.7109 |  |

