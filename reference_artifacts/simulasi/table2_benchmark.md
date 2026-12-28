# Recomputed Benchmark Table (data_status: SIMULASI_DATA_SINTETIS)

Generated directly from per-seed prediction CSVs (`seed_0`..`seed_4`) and `baseline_summary.csv`.

| Model / stage | Mech. macro-F1 | Sev. macro-F1 | Joint accuracy | Footprint |
|---|---|---|---|---|
| Majority baseline | 0.0128 ± 0.0000 | 0.1000 ± 0.0000 | 0.0208 ± 0.0000 | - |
| feat_logreg (32 features) | 0.8469 ± 0.0000 | 0.4426 ± 0.0000 | 0.3733 ± 0.0000 | Desktop only |
| feat_rf (300 trees, 32 features) | 0.7896 ± 0.0080 | 0.6613 ± 0.0119 | 0.5424 ± 0.0112 | Desktop only |
| dual_head_cnn (FP32) | 0.9039 ± 0.0261 | 0.6868 ± 0.0653 | 0.6271 ± 0.0713 | 26,608 params (103.9 KiB) |
| dual_head_cnn (INT8, desktop) | 0.8942 ± 0.0289 | 0.6842 ± 0.0592 | 0.6146 ± 0.0623 | 42,216 B .tflite |

## Per-seed scores (recomputed from prediction CSVs)

| Seed | Stage | Mech. macro-F1 | Sev. macro-F1 | Joint accuracy |
|---|---|---|---|---|
| 0 | fp32 | 0.9148 | 0.7231 | 0.6580 |
| 0 | int8_desktop | 0.8755 | 0.7132 | 0.6198 |
| 1 | fp32 | 0.8603 | 0.6178 | 0.5347 |
| 1 | int8_desktop | 0.8541 | 0.6184 | 0.5365 |
| 2 | fp32 | 0.8999 | 0.6136 | 0.5677 |
| 2 | int8_desktop | 0.9024 | 0.6220 | 0.5677 |
| 3 | fp32 | 0.9231 | 0.7357 | 0.6858 |
| 3 | int8_desktop | 0.9237 | 0.7290 | 0.6719 |
| 4 | fp32 | 0.9217 | 0.7436 | 0.6892 |
| 4 | int8_desktop | 0.9152 | 0.7387 | 0.6771 |
