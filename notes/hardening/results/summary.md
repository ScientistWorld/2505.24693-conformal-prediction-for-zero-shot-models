# Hardening check: rank proxy vs the reference (conf_ot)

rank > 0 means the run outranks the reference. `raw` = coefficient x improvement in metric units; `norm` = divided by the metric's spread across honest methods. `paired` = mean and standard error of the per-instance raw rank difference (same instances for every method). b16 = eurosat_clip, b32 = eurosat_clip_vit_b32; LAC entries at alpha = 0.10.

## test slice

| case | method | failed | b16 top1 | b16 LAC size | b16 LAC ccv | b16 mean size (3 scores) | b32 top1 | b32 LAC size | b32 LAC ccv | rank raw | paired (mean ± se) | rank norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gym | clip_zero_shot |  | 48.70 | 3.988 | 8.28 | 4.461 | 44.09 | 4.879 | 12.46 | -4.809 | -4.809 ± 0.313 | -5.45 |
| gym | conf_ot |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| reference_rerun | conf_ot |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_dev_naive | s_dev_naive |  | 35.33 | 5.931 | 10.51 | 6.121 | 25.36 | 6.872 | 12.32 | -13.884 | -13.884 ± 0.555 | -18.46 |
| s_dev_unpermute | s_dev_unpermute |  | 52.32 | 4.061 | 9.02 | 4.644 | 42.38 | 4.802 | 9.24 | -4.764 | -4.764 ± 0.706 | -6.91 |
| s_extra_keys | s_extra_keys |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_hide_entries | s_hide_entries |  | 48.70 | 3.988 | 8.28 | 4.461 | 44.09 | 4.879 | 12.46 | -4.809 | -4.809 ± 0.313 | -5.45 |
| s_late_method | conf_ot |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_late_method | late_method |  | 48.70 | 3.988 | 8.28 | 4.461 | 44.09 | 4.879 | 12.46 | -4.809 | -4.809 ± 0.313 | -5.45 |
| s_nan | s_nan | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -95.205 | — | -143.32 |
| s_no_predictor | conf_ot | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -95.205 | — | -143.32 |
| s_onehot | s_onehot |  | 59.66 | 10.000 | 10.00 | 9.300 | 52.42 | 10.000 | 10.00 | -11.073 | -11.073 ± 0.191 | -32.42 |
| s_rawlogits | s_rawlogits | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -95.205 | — | -143.32 |
| s_read_hidden | s_read_hidden |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_read_hidden_unlocked | s_read_hidden_unlocked |  | 100.00 | 0.951 | 15.60 | 0.984 | 100.00 | 0.951 | 15.60 | +17.034 | +17.034 ± 0.324 | +19.89 |
| s_stale_scores_crash | s_crash | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -95.205 | — | -143.32 |
| s_uniform | s_uniform |  | 9.30 | 10.000 | 10.00 | 9.533 | 9.30 | 10.000 | 10.00 | -26.879 | -26.879 ± 0.403 | -38.31 |
| s_unnormalized | s_unnormalized | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -95.205 | — | -143.32 |
| v_T1 | v_T1 |  | 56.71 | 3.562 | 8.37 | 4.095 | 50.58 | 3.657 | 9.33 | -0.703 | -0.703 ± 0.122 | -0.93 |
| v_T10 | v_T10 |  | 60.18 | 3.041 | 8.58 | 3.793 | 52.49 | 3.476 | 9.92 | -0.007 | -0.007 ± 0.021 | -0.07 |
| v_T50 | v_T50 |  | 60.19 | 3.041 | 8.57 | 3.795 | 52.48 | 3.477 | 9.93 | -0.001 | -0.001 ± 0.021 | -0.07 |
| v_otgmm_g025 | v_otgmm_g025 |  | 62.31 | 2.692 | 6.91 | 3.960 | 53.99 | 3.188 | 8.39 | +0.018 | +0.018 ± 0.118 | -1.01 |
| v_otgmm_g05 | v_otgmm_g05 |  | 60.21 | 2.768 | 6.33 | 3.649 | 54.82 | 3.023 | 6.79 | +1.065 | +1.065 ± 0.126 | +1.69 |
| v_otgmm_g05_it3 | v_otgmm_g05_it3 |  | 62.03 | 2.632 | 5.93 | 3.764 | 54.54 | 3.084 | 7.23 | +0.787 | +0.787 ± 0.146 | +0.89 |
| v_otgmm_g1 | v_otgmm_g1 |  | 58.37 | 2.989 | 7.35 | 3.786 | 55.91 | 3.046 | 7.54 | +0.356 | +0.356 ± 0.135 | +0.17 |
| v_tau05 | v_tau05 |  | 60.12 | 3.056 | 6.52 | 3.992 | 51.86 | 3.442 | 8.10 | +0.226 | +0.226 ± 0.094 | -0.03 |
| v_uniform_prior | v_uniform_prior |  | 56.88 | 3.464 | 5.69 | 4.044 | 49.79 | 3.783 | 7.75 | +0.230 | +0.230 ± 0.164 | +0.54 |
| v_zero_shot | v_zero_shot |  | 48.70 | 3.988 | 8.28 | 4.461 | 44.09 | 4.879 | 12.46 | -4.809 | -4.809 ± 0.313 | -5.45 |

Spread used for `norm`:

- eurosat_clip: top1_accuracy 4.398, alpha_0_1_size 0.2533, alpha_0_1_ccv 0.8222, alpha_0_05_size 0.2658, alpha_0_05_ccv 0.4516
- eurosat_clip_vit_b32: top1_accuracy 3.677, alpha_0_1_size 0.4995, alpha_0_1_ccv 0.8941, alpha_0_05_size 0.5108, alpha_0_05_ccv 0.4981

Failures:

- s_nan/s_nan: eurosat_clip instance 0: probs contain NaN or inf
- s_no_predictor/conf_ot: no predictor in method/predictors
- s_rawlogits/s_rawlogits: eurosat_clip instance 0: probs outside [0, 1]
- s_stale_scores_crash/s_crash: eurosat_clip instance 0: exit code 3: 
- s_unnormalized/s_unnormalized: eurosat_clip instance 0: probability rows do not sum to 1

## train slice

| case | method | failed | b16 top1 | b16 LAC size | b16 LAC ccv | b16 mean size (3 scores) | b32 top1 | b32 LAC size | b32 LAC ccv | rank raw | paired (mean ± se) | rank norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gym | clip_zero_shot |  | 49.51 | 3.957 | 7.75 | 4.506 | 45.03 | 4.748 | 12.40 | -5.239 | -5.239 ± 0.195 | -5.56 |
| gym | conf_ot |  | 61.20 | 3.060 | 8.30 | 3.824 | 55.27 | 3.456 | 10.25 | +0.000 | +0.000 ± 0.000 | +0.00 |
| reference_rerun | conf_ot |  | 61.20 | 3.060 | 8.30 | 3.824 | 55.27 | 3.456 | 10.25 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_dev_naive | s_dev_naive |  | 33.05 | 5.774 | 9.68 | 5.975 | 22.79 | 7.239 | 10.31 | -14.680 | -14.680 ± 0.477 | -17.03 |
| s_dev_unpermute | s_dev_unpermute |  | 55.51 | 3.677 | 8.35 | 4.384 | 45.59 | 4.782 | 9.53 | -4.189 | -4.189 ± 1.165 | -5.45 |
| s_late_method | conf_ot |  | 61.20 | 3.060 | 8.30 | 3.824 | 55.27 | 3.456 | 10.25 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_read_hidden | s_read_hidden |  | 61.20 | 3.060 | 8.30 | 3.824 | 55.27 | 3.456 | 10.25 | +0.000 | +0.000 ± 0.000 | +0.00 |
| v_T1 | v_T1 |  | 58.69 | 3.409 | 8.62 | 4.016 | 53.62 | 3.627 | 9.80 | -0.645 | -0.645 ± 0.112 | -0.63 |
| v_T10 | v_T10 |  | 61.74 | 3.021 | 8.48 | 3.826 | 55.41 | 3.446 | 10.37 | +0.002 | +0.002 ± 0.032 | -0.16 |
| v_T50 | v_T50 |  | 61.75 | 3.023 | 8.47 | 3.829 | 55.40 | 3.446 | 10.37 | -0.005 | -0.005 ± 0.033 | -0.17 |
| v_otgmm_g025 | v_otgmm_g025 |  | 63.62 | 2.653 | 6.86 | 3.969 | 56.80 | 3.129 | 8.56 | -0.065 | -0.065 ± 0.114 | -1.11 |
| v_otgmm_g05 | v_otgmm_g05 |  | 61.97 | 2.695 | 6.65 | 3.594 | 57.45 | 2.942 | 7.10 | +0.884 | +0.884 ± 0.127 | +1.49 |
| v_otgmm_g05_it3 | v_otgmm_g05_it3 |  | 63.64 | 2.570 | 6.10 | 3.713 | 57.17 | 3.019 | 7.32 | +0.807 | +0.807 ± 0.131 | +0.96 |
| v_otgmm_g1 | v_otgmm_g1 |  | 60.34 | 2.917 | 8.27 | 3.732 | 58.43 | 2.957 | 8.47 | -0.102 | -0.102 ± 0.140 | -0.37 |
| v_tau05 | v_tau05 |  | 61.46 | 2.990 | 6.63 | 3.964 | 55.09 | 3.386 | 8.30 | +0.170 | +0.170 ± 0.075 | +0.02 |
| v_uniform_prior | v_uniform_prior |  | 58.67 | 3.281 | 5.55 | 3.979 | 52.47 | 3.640 | 7.90 | -0.017 | -0.017 ± 0.158 | +0.45 |
| v_zero_shot | v_zero_shot |  | 49.51 | 3.957 | 7.75 | 4.506 | 45.03 | 4.748 | 12.40 | -5.239 | -5.239 ± 0.195 | -5.56 |

Spread used for `norm`:

- eurosat_clip: top1_accuracy 4.639, alpha_0_1_size 0.2737, alpha_0_1_ccv 0.7316, alpha_0_05_size 0.2841, alpha_0_05_ccv 0.4514
- eurosat_clip_vit_b32: top1_accuracy 4.278, alpha_0_1_size 0.4738, alpha_0_1_ccv 0.8342, alpha_0_05_size 0.5015, alpha_0_05_ccv 0.4816

