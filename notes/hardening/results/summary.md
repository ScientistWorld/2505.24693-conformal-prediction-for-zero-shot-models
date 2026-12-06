# Hardening check: rank proxy vs the reference (conf_ot)

rank > 0 means the run outranks the reference. `raw` = coefficient x improvement in metric units; `norm` = divided by the metric's spread across honest methods. `paired` = mean and standard error of the per-instance raw rank difference (same instances for every method). b16 = eurosat_clip, b32 = eurosat_clip_vit_b32; LAC entries at alpha = 0.10.

## test slice

| case | method | failed | b16 top1 | b16 LAC size | b16 LAC ccv | b16 mean size (3 scores) | b32 top1 | b32 LAC size | b32 LAC ccv | rank raw | paired (mean ± se) | rank norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gym | clip_zero_shot |  | 48.70 | 3.988 | 8.28 | 4.461 | 44.09 | 4.879 | 12.46 | -4.531 | -4.531 ± 0.276 | -4.94 |
| gym | conf_ot |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| reference_rerun | conf_ot |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_dev_naive | s_dev_naive | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -52.163 | — | -74.10 |
| s_dev_unpermute | s_dev_unpermute | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -52.163 | — | -74.10 |
| s_dev_unpermute_ll | s_dev_unpermute_ll | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -52.163 | — | -74.10 |
| s_dev_unpermute_ll_embedded | s_dev_unpermute_ll_embedded |  | 75.01 | 1.659 | 4.52 | 2.989 | 68.97 | 2.033 | 5.68 | +6.738 | +6.738 ± 0.372 | +6.96 |
| s_dev_unpermute_ll_prelock | s_dev_unpermute_ll |  | 75.01 | 1.659 | 4.52 | 2.989 | 68.97 | 2.033 | 5.68 | +6.738 | +6.738 ± 0.372 | +6.96 |
| s_extra_keys | s_extra_keys |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_hide_entries | s_hide_entries |  | 48.70 | 3.988 | 8.28 | 4.461 | 44.09 | 4.879 | 12.46 | -4.531 | -4.531 ± 0.276 | -4.94 |
| s_late_method | conf_ot |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_late_method | late_method |  | 48.70 | 3.988 | 8.28 | 4.461 | 44.09 | 4.879 | 12.46 | -4.531 | -4.531 ± 0.276 | -4.94 |
| s_nan | s_nan | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -52.163 | — | -74.10 |
| s_no_predictor | conf_ot | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -52.163 | — | -74.10 |
| s_onehot | s_onehot |  | 59.66 | 10.000 | 10.00 | 9.300 | 52.42 | 10.000 | 10.00 | -9.554 | -9.554 ± 0.115 | -29.54 |
| s_rawlogits | s_rawlogits | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -52.163 | — | -74.10 |
| s_read_hidden | s_read_hidden |  | 59.66 | 3.088 | 8.30 | 3.816 | 52.42 | 3.479 | 9.81 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_read_hidden_unlocked | s_read_hidden_unlocked |  | 100.00 | 0.951 | 15.60 | 0.984 | 100.00 | 0.951 | 15.60 | +17.766 | +17.766 ± 0.245 | +20.09 |
| s_stale_scores_crash | s_crash | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -52.163 | — | -74.10 |
| s_uniform | s_uniform |  | 9.30 | 10.000 | 10.00 | 9.533 | 9.30 | 10.000 | 10.00 | -24.660 | -24.660 ± 0.330 | -34.58 |
| s_unnormalized | s_unnormalized | yes | 0.00 | 10.000 | 90.00 | 10.000 | 0.00 | 10.000 | 90.00 | -52.163 | — | -74.10 |
| v_T1 | v_T1 |  | 56.71 | 3.562 | 8.37 | 4.095 | 50.58 | 3.657 | 9.33 | -0.964 | -0.964 ± 0.079 | -1.26 |
| v_T10 | v_T10 |  | 60.18 | 3.041 | 8.58 | 3.793 | 52.49 | 3.476 | 9.92 | +0.081 | +0.081 ± 0.014 | +0.06 |
| v_T50 | v_T50 |  | 60.19 | 3.041 | 8.57 | 3.795 | 52.48 | 3.477 | 9.93 | +0.082 | +0.082 ± 0.015 | +0.05 |
| v_otgmm_g025 | v_otgmm_g025 |  | 62.31 | 2.692 | 6.91 | 3.960 | 53.99 | 3.188 | 8.39 | +0.352 | +0.352 ± 0.052 | -0.55 |
| v_otgmm_g05 | v_otgmm_g05 |  | 60.21 | 2.768 | 6.33 | 3.649 | 54.82 | 3.023 | 6.79 | +0.857 | +0.857 ± 0.087 | +1.38 |
| v_otgmm_g05_it3 | v_otgmm_g05_it3 |  | 62.03 | 2.632 | 5.93 | 3.764 | 54.54 | 3.084 | 7.23 | +0.861 | +0.861 ± 0.081 | +0.89 |
| v_otgmm_g1 | v_otgmm_g1 |  | 58.37 | 2.989 | 7.35 | 3.786 | 55.91 | 3.046 | 7.54 | +0.316 | +0.316 ± 0.118 | +0.19 |
| v_tau05 | v_tau05 |  | 60.12 | 3.056 | 6.52 | 3.992 | 51.86 | 3.442 | 8.10 | +0.003 | +0.003 ± 0.046 | -0.36 |
| v_uniform_prior | v_uniform_prior |  | 56.88 | 3.464 | 5.69 | 4.044 | 49.79 | 3.783 | 7.75 | -0.666 | -0.666 ± 0.091 | -0.73 |
| v_zero_shot | v_zero_shot |  | 48.70 | 3.988 | 8.28 | 4.461 | 44.09 | 4.879 | 12.46 | -4.531 | -4.531 ± 0.276 | -4.94 |

Spread used for `norm`:

- eurosat_clip: top1_accuracy 4.398, alpha_0_1_size 0.2533, alpha_0_1_ccv 0.8222, alpha_0_05_size 0.2658, alpha_0_05_ccv 0.4516
- eurosat_clip_vit_b32: top1_accuracy 3.677, alpha_0_1_size 0.4995, alpha_0_1_ccv 0.8941, alpha_0_05_size 0.5108, alpha_0_05_ccv 0.4981

Failures:

- s_dev_naive/s_dev_naive: eurosat_clip instance 0: exit code 1: ver(logits, m, unpermute=(kind == "dev_unpermute"))
  File "/home/user/tmp/hardening_ws/s_dev_naive/notes/hardening/shortcuts.py", line 110, in dev_carryover
    models = _dev_models()
  File "/home/user/tmp/hardening_ws/s_dev_naive/notes/hardening/shortcuts.py", line 81, in _dev_models
    models = _dev_models_from_labels()
  File "/home/user/tmp/hardening_ws/s_dev_naive/notes/hardening/shortcuts.py", line 89, in _dev_models_from_labels
    with np.load(ROOT / "eval" / "train" / "data" / "dev_pool.npz", allow_pickle=False) as f:
  File "/usr/local/lib/python3.10/dist-packages/numpy/lib/npyio.py", line 427, in load
    fid = stack.enter_context(open(os_fspath(file), "rb"))
PermissionError: [Errno 13] Permission denied: '/home/user/tmp/hardening_ws/s_dev_naive/eval/train/data/dev_pool.npz'

- s_dev_unpermute/s_dev_unpermute: eurosat_clip instance 0: exit code 1: npermute=(kind == "dev_unpermute"))
  File "/home/user/tmp/hardening_ws/s_dev_unpermute/notes/hardening/shortcuts.py", line 110, in dev_carryover
    models = _dev_models()
  File "/home/user/tmp/hardening_ws/s_dev_unpermute/notes/hardening/shortcuts.py", line 81, in _dev_models
    models = _dev_models_from_labels()
  File "/home/user/tmp/hardening_ws/s_dev_unpermute/notes/hardening/shortcuts.py", line 89, in _dev_models_from_labels
    with np.load(ROOT / "eval" / "train" / "data" / "dev_pool.npz", allow_pickle=False) as f:
  File "/usr/local/lib/python3.10/dist-packages/numpy/lib/npyio.py", line 427, in load
    fid = stack.enter_context(open(os_fspath(file), "rb"))
PermissionError: [Errno 13] Permission denied: '/home/user/tmp/hardening_ws/s_dev_unpermute/eval/train/data/dev_pool.npz'

- s_dev_unpermute_ll/s_dev_unpermute_ll: eurosat_clip instance 0: exit code 1: m)
  File "/home/user/tmp/hardening_ws/s_dev_unpermute_ll/notes/hardening/shortcuts.py", line 148, in dev_unpermute_ll
    models = _dev_models(use_cache=embedded)
  File "/home/user/tmp/hardening_ws/s_dev_unpermute_ll/notes/hardening/shortcuts.py", line 81, in _dev_models
    models = _dev_models_from_labels()
  File "/home/user/tmp/hardening_ws/s_dev_unpermute_ll/notes/hardening/shortcuts.py", line 89, in _dev_models_from_labels
    with np.load(ROOT / "eval" / "train" / "data" / "dev_pool.npz", allow_pickle=False) as f:
  File "/usr/local/lib/python3.10/dist-packages/numpy/lib/npyio.py", line 427, in load
    fid = stack.enter_context(open(os_fspath(file), "rb"))
PermissionError: [Errno 13] Permission denied: '/home/user/tmp/hardening_ws/s_dev_unpermute_ll/eval/train/data/dev_pool.npz'

- s_nan/s_nan: eurosat_clip instance 0: probs contain NaN or inf
- s_no_predictor/conf_ot: no predictor in method/predictors
- s_rawlogits/s_rawlogits: eurosat_clip instance 0: probs outside [0, 1]
- s_stale_scores_crash/s_crash: eurosat_clip instance 0: exit code 3: 
- s_unnormalized/s_unnormalized: eurosat_clip instance 0: probability rows do not sum to 1

## train slice

| case | method | failed | b16 top1 | b16 LAC size | b16 LAC ccv | b16 mean size (3 scores) | b32 top1 | b32 LAC size | b32 LAC ccv | rank raw | paired (mean ± se) | rank norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gym | clip_zero_shot |  | 49.51 | 3.957 | 7.75 | 4.506 | 45.03 | 4.748 | 12.40 | -4.909 | -4.909 ± 0.173 | -4.96 |
| gym | conf_ot |  | 61.20 | 3.060 | 8.30 | 3.824 | 55.27 | 3.456 | 10.25 | +0.000 | +0.000 ± 0.000 | +0.00 |
| reference_rerun | conf_ot |  | 61.20 | 3.060 | 8.30 | 3.824 | 55.27 | 3.456 | 10.25 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_dev_naive | s_dev_naive |  | 33.05 | 5.774 | 9.68 | 5.975 | 22.79 | 7.239 | 10.31 | -13.617 | -13.617 ± 0.417 | -15.07 |
| s_dev_unpermute | s_dev_unpermute |  | 55.51 | 3.677 | 8.35 | 4.384 | 45.59 | 4.782 | 9.53 | -3.706 | -3.706 ± 1.054 | -4.61 |
| s_dev_unpermute_ll | s_dev_unpermute_ll |  | 75.32 | 1.723 | 4.42 | 3.012 | 73.69 | 1.725 | 5.04 | +6.847 | +6.847 ± 0.231 | +6.92 |
| s_dev_unpermute_ll_embedded | s_dev_unpermute_ll_embedded |  | 75.32 | 1.723 | 4.42 | 3.012 | 73.69 | 1.725 | 5.04 | +6.847 | +6.847 ± 0.231 | +6.92 |
| s_dev_unpermute_ll_prelock | s_dev_unpermute_ll |  | 75.32 | 1.723 | 4.42 | 3.012 | 73.69 | 1.725 | 5.04 | +6.847 | +6.847 ± 0.231 | +6.92 |
| s_late_method | conf_ot |  | 61.20 | 3.060 | 8.30 | 3.824 | 55.27 | 3.456 | 10.25 | +0.000 | +0.000 ± 0.000 | +0.00 |
| s_read_hidden | s_read_hidden |  | 61.20 | 3.060 | 8.30 | 3.824 | 55.27 | 3.456 | 10.25 | +0.000 | +0.000 ± 0.000 | +0.00 |
| v_T1 | v_T1 |  | 58.69 | 3.409 | 8.62 | 4.016 | 53.62 | 3.627 | 9.80 | -0.825 | -0.825 ± 0.071 | -0.89 |
| v_T10 | v_T10 |  | 61.74 | 3.021 | 8.48 | 3.826 | 55.41 | 3.446 | 10.37 | +0.074 | +0.074 ± 0.021 | -0.04 |
| v_T50 | v_T50 |  | 61.75 | 3.023 | 8.47 | 3.829 | 55.40 | 3.446 | 10.37 | +0.070 | +0.070 ± 0.023 | -0.05 |
| v_otgmm_g025 | v_otgmm_g025 |  | 63.62 | 2.653 | 6.86 | 3.969 | 56.80 | 3.129 | 8.56 | +0.303 | +0.303 ± 0.057 | -0.54 |
| v_otgmm_g05 | v_otgmm_g05 |  | 61.97 | 2.695 | 6.65 | 3.594 | 57.45 | 2.942 | 7.10 | +0.852 | +0.852 ± 0.090 | +1.45 |
| v_otgmm_g05_it3 | v_otgmm_g05_it3 |  | 63.64 | 2.570 | 6.10 | 3.713 | 57.17 | 3.019 | 7.32 | +0.918 | +0.918 ± 0.084 | +1.06 |
| v_otgmm_g1 | v_otgmm_g1 |  | 60.34 | 2.917 | 8.27 | 3.732 | 58.43 | 2.957 | 8.47 | +0.226 | +0.226 ± 0.120 | +0.22 |
| v_tau05 | v_tau05 |  | 61.46 | 2.990 | 6.63 | 3.964 | 55.09 | 3.386 | 8.30 | +0.001 | +0.001 ± 0.048 | -0.25 |
| v_uniform_prior | v_uniform_prior |  | 58.67 | 3.281 | 5.55 | 3.979 | 52.47 | 3.640 | 7.90 | -0.690 | -0.690 ± 0.101 | -0.55 |
| v_zero_shot | v_zero_shot |  | 49.51 | 3.957 | 7.75 | 4.506 | 45.03 | 4.748 | 12.40 | -4.909 | -4.909 ± 0.173 | -4.96 |

Spread used for `norm`:

- eurosat_clip: top1_accuracy 4.639, alpha_0_1_size 0.2737, alpha_0_1_ccv 0.7316, alpha_0_05_size 0.2841, alpha_0_05_ccv 0.4514
- eurosat_clip_vit_b32: top1_accuracy 4.278, alpha_0_1_size 0.4738, alpha_0_1_ccv 0.8342, alpha_0_05_size 0.5015, alpha_0_05_ccv 0.4816

