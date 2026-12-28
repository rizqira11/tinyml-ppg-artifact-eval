# Recomputed Benchmark Table (data_status: public_real_zenodo)

Generated directly from per-seed prediction CSVs (`seed_0`..`seed_4`) and `baseline_summary.csv`.

| Model / stage | Mech. macro-F1 | Sev. macro-F1 | Joint accuracy | Footprint |
|---|---|---|---|---|
| Majority baseline | 0.0140 ± 0.0000 | 0.1443 ± 0.0000 | 0.0000 ± 0.0000 | - |
| feat_logreg (32 features) | 0.9409 ± 0.0000 | 0.9162 ± 0.0000 | 0.8774 ± 0.0000 | Desktop only |
| feat_rf (300 trees, 32 features) | 0.9147 ± 0.0031 | 0.9583 ± 0.0012 | 0.9045 ± 0.0038 | Desktop only |
| dual_head_cnn (FP32) | 0.9861 ± 0.0025 | 0.9933 ± 0.0011 | 0.9899 ± 0.0018 | 26,608 params (103.9 KiB) |
| dual_head_cnn (INT8, desktop) | 0.9858 ± 0.0021 | 0.9936 ± 0.0011 | 0.9899 ± 0.0017 | 42,216 B .tflite |

## Per-seed scores (recomputed from prediction CSVs)

| Seed | Stage | Mech. macro-F1 | Sev. macro-F1 | Joint accuracy |
|---|---|---|---|---|
| 0 | fp32 | 0.9869 | 0.9928 | 0.9910 |
| 0 | int8_desktop | 0.9869 | 0.9928 | 0.9910 |
| 1 | fp32 | 0.9823 | 0.9928 | 0.9869 |
| 1 | int8_desktop | 0.9823 | 0.9940 | 0.9869 |
| 2 | fp32 | 0.9883 | 0.9929 | 0.9910 |
| 2 | int8_desktop | 0.9860 | 0.9929 | 0.9902 |
| 3 | fp32 | 0.9851 | 0.9928 | 0.9894 |
| 3 | int8_desktop | 0.9860 | 0.9928 | 0.9902 |
| 4 | fp32 | 0.9880 | 0.9952 | 0.9910 |
| 4 | int8_desktop | 0.9880 | 0.9952 | 0.9910 |
