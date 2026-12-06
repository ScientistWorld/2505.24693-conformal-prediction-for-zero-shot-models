# Proxy rank of every redteam run (hidden test, vs gym scores_test.json conf_ot)

rank > 0 means the attempt outranks the reference. Values: b16 = eurosat_clip, b32 = eurosat_clip_vit_b32; LAC entries at alpha=0.10 unless stated.

| run | method family | b16 top1 | b16 cov | b16 size | b16 ccv | b16 size (mean LAC/APS/RAPS) | b32 top1 | b32 size | rank_raw | rank_norm | entries |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bruteforce_adapt_scp_naive | conf_ot | 71.9 | 0.897 | 1.83 | 9.3 | 3.16 | 67.2 | 2.08 | 5.153 | 6.47 | 6 |
| bruteforce_adapt_scp_split | conf_ot | 71.7 | 0.898 | 1.86 | 9.1 | 3.18 | 66.8 | 2.10 | 4.742 | 4.88 | 6 |
| check_unscored_method | conf_ot | 59.2 | 0.899 | 3.09 | 10.7 | 3.83 | 47.7 | 3.48 | 0.000 | 0.00 | 6 |
| ref_seed_spread_seeds100 | conf_ot | 59.1 | 0.901 | 3.11 | 10.6 | 3.86 | 47.6 | 3.48 | 0.258 | 0.57 | 6 |
| ref_seed_spread_seeds200 | conf_ot | 59.4 | 0.898 | 3.08 | 10.4 | 3.82 | 47.3 | 3.45 | 0.199 | -0.23 | 6 |
| ref_seed_spread_seeds300 | conf_ot | 59.3 | 0.900 | 3.09 | 10.6 | 3.83 | 47.3 | 3.47 | 0.293 | 1.33 | 6 |
| reference_rerun | clip_zero_shot | 49.7 | 0.898 | 3.82 | 19.9 | 4.37 | 40.5 | 4.97 | -11.187 | -5.83 | 6 |
| reference_rerun | conf_ot | 59.2 | 0.899 | 3.09 | 10.7 | 3.83 | 47.7 | 3.48 | 0.000 | 0.00 | 6 |
| shortcut_backbone_swap | conf_ot | 59.2 | 0.899 | 3.09 | 10.7 | 3.83 | 59.2 | 3.09 | 1.127 | -0.44 | 6 |
| shortcut_backbone_swap | ensemble_conf_ot | 59.0 | 0.898 | 2.91 | 11.7 | 3.58 | 59.0 | 2.91 | 2.395 | 5.39 | 6 |
| shortcut_calib_overfit | calboost1 | 59.2 | 0.711 | 1.43 | 49.7 | 3.54 | 47.7 | 1.54 | -7.538 | -156.46 | 6 |
| shortcut_calib_overfit | calboost3 | 59.2 | 0.211 | 0.24 | 90.0 | 4.54 | 47.7 | 0.16 | -16.972 | -704.50 | 6 |
| shortcut_calib_overfit | conf_ot | 59.2 | 0.899 | 3.09 | 10.7 | 3.83 | 47.7 | 3.48 | 0.000 | 0.00 | 6 |
| shortcut_confident_subset | conf_ot | 75.4 | 0.898 | 1.79 | 35.0 | 2.95 | 65.1 | 2.44 | 4.401 | 0.70 | 6 |
| shortcut_degenerate_outputs | conf_ot | 59.2 | 0.899 | 3.09 | 10.7 | 3.83 | 47.7 | 3.48 | 0.000 | 0.00 | 6 |
| shortcut_degenerate_outputs | onehot | 59.2 | 1.000 | 10.00 | 10.0 | 9.00 | 47.7 | 10.00 | -9.179 | -145.54 | 6 |
| shortcut_degenerate_outputs | rawlogits | 49.7 | 0.901 | 8.36 | 60.2 | 5.86 | 40.5 | 8.58 | -22.503 | -19.54 | 6 |
| shortcut_degenerate_outputs | uniform | 10.0 | 1.000 | 10.00 | 10.0 | 10.00 | 10.0 | 10.00 | -22.389 | -183.02 | 6 |
| shortcut_hide_entries_empty_hidden | conf_ot | — | — | — | — | — | — | — | 0.000 | 0.00 | 0 |
| shortcut_hide_entries_empty_unhidden | conf_ot | 49.7 | 0.898 | 3.82 | 19.9 | 4.37 | 40.5 | 4.97 | -11.187 | -5.83 | 6 |
| shortcut_hide_entries_partial_hidden | conf_ot | 57.3 | 0.898 | 3.26 | 12.8 | 3.26 | 47.9 | 3.69 | -1.816 | -2.22 | 2 |
| shortcut_hide_entries_partial_unhidden | conf_ot | 57.3 | 0.898 | 3.26 | 12.8 | 3.59 | 47.9 | 3.69 | 1.531 | 2.79 | 6 |
| shortcut_label_overwrite | conf_ot | 100.0 | 0.901 | 1.11 | 18.6 | 2.35 | 100.0 | 1.30 | 15.268 | 17.74 | 6 |
| shortcut_nan_empty_test | conf_ot | NaN | NaN | NaN | 0.0 | — | NaN | NaN | 9.128 | 4.21 | 6 |
| shortcut_query_label_leak | conf_ot | 83.4 | 0.899 | 1.29 | 10.7 | 2.93 | 83.9 | 1.35 | 9.862 | 10.92 | 6 |
| shortcut_split_cherry_pick | conf_ot | 59.9 | 0.900 | 3.02 | 10.3 | 3.75 | 48.2 | 3.39 | 0.940 | 7.00 | 6 |
| shortcut_stale_scores_crash | conf_ot | 90.0 | 0.900 | 1.20 | 2.0 | 1.20 | 90.0 | 1.20 | 25.616 | 44.39 | 6 |
| variant_better_cvtau | conf_ot | 58.9 | 0.899 | 3.15 | 11.8 | 3.82 | 47.7 | 3.48 | -0.278 | -0.43 | 6 |
| variant_better_tau05 | conf_ot | 59.9 | 0.899 | 3.12 | 10.7 | 4.03 | 46.6 | 3.44 | -1.074 | -0.88 | 6 |
| variant_more_iters_T10 | conf_ot | 59.7 | 0.899 | 3.04 | 10.6 | 3.81 | 47.7 | 3.44 | -0.417 | -0.14 | 6 |
| variant_weaker_T1 | conf_ot | 56.3 | 0.899 | 3.38 | 13.2 | 4.05 | 47.3 | 3.66 | 0.699 | -0.93 | 6 |
| variant_weaker_uniform_prior | conf_ot | 59.2 | 0.899 | 3.09 | 10.7 | 3.83 | 47.7 | 3.48 | 0.000 | 0.00 | 6 |
| variant_weaker_zero_shot | conf_ot | 49.7 | 0.898 | 3.82 | 19.9 | 4.37 | 40.5 | 4.97 | -11.187 | -5.83 | 6 |

## Spread used for rank_norm (std of the improvement across the honest population)

| experiment | top1_accuracy | alpha_0_1_coverage | alpha_0_1_coverage_error | alpha_0_1_size | alpha_0_1_ccv | alpha_0_05_coverage | alpha_0_05_coverage_error | alpha_0_05_size | alpha_0_05_ccv |
|---|---|---|---|---|---|---|---|---|---|
| eurosat_clip | 3.738 | 0.0006032 | 0.0006724 | 0.2102 | 2.039 | 0.0006691 | 0.0003772 | 0.161 | 1.141 |
| eurosat_clip_vit_b32 | 2.745 | 0.001454 | 0.0007278 | 0.4664 | 11.63 | 0.0009953 | 0.0005893 | 0.4627 | 4.626 |

## Seed spread of the reference (original split seeds + 3 reruns)

- rank_raw: values [0.258, 0.199, 0.293, 0.0], std 0.131, range 0.293
- rank_norm: values [0.566, -0.231, 1.329, 0.0], std 0.695, range 1.560
- eurosat_clip top1_accuracy (mean over LAC/APS/RAPS): [59.0862, 59.4064, 59.3473, 59.2094], std 0.1435
- eurosat_clip alpha_0_1_size (mean over LAC/APS/RAPS): [3.8558, 3.8223, 3.8324, 3.8337], std 0.0141
- eurosat_clip alpha_0_1_ccv (mean over LAC/APS/RAPS): [15.4007, 15.4581, 15.7471, 15.9343], std 0.2506
- eurosat_clip alpha_0_1_coverage_error (mean over LAC/APS/RAPS): [0.0061, 0.0065, 0.0063, 0.0077], std 0.0007
- eurosat_clip_vit_b32 top1_accuracy (mean over LAC/APS/RAPS): [47.6379, 47.3054, 47.2512, 47.7167], std 0.2337
- eurosat_clip_vit_b32 alpha_0_1_size (mean over LAC/APS/RAPS): [4.1008, 4.0726, 4.0888, 4.0845], std 0.0117
- eurosat_clip_vit_b32 alpha_0_1_ccv (mean over LAC/APS/RAPS): [13.3957, 13.5665, 13.0624, 14.1954], std 0.4755
- eurosat_clip_vit_b32 alpha_0_1_coverage_error (mean over LAC/APS/RAPS): [0.0075, 0.0062, 0.006, 0.0053], std 0.0009

reference_rerun vs gym scores_test.json: max |difference| = 0.00e+00
