# Consistency Audit Report

Specification: input 2x1280, 12 mechanisms + 4 severities.

**ALL CHECKS PASSED**

| Status | Check | Detail |
|---|---|---|
| PASS | dataset: subject split disjointness | Disjoint subjects: train=70, val=15, test=15 |
| PASS | fp32: class count | mechanism=12, severity=4 (config 12+4) |
| PASS | fp32: label bounds | y_mech=[0, 11], y_sev=[0, 3], pred_mech=[0, 11], pred_sev=[0, 3] |
| PASS | int8 desktop: class count | mechanism=12, severity=4 (config 12+4) |
| PASS | int8 desktop: label bounds | y_mech=[0, 11], y_sev=[0, 3], pred_mech=[0, 11], pred_sev=[0, 3] |
| PASS | fp32: model input shape | [1280, 2] (config 2x1280) |
| PASS | fp32 vs int8: sample_id alignment | n=1223 |
| PASS | fp32 vs int8: ground-truth labels match per sample_id | all (y_mech, y_sev) identical |
| PASS | arena_log: input dims | 1x1280x2 (config 1x1280x2) |
| PASS | arena_log: output mechanism dims | 1x12 |
| PASS | arena_log: output severity dims | 1x4 |
| PASS | arena_log: cpu_hz readable | 25000000 |
| PASS | firmware_replay: class count | mechanism=12, severity=4 (config 12+4) |
| PASS | firmware_replay: label bounds | y_mech=[0, 11], y_sev=[0, 3], pred_mech=[0, 11], pred_sev=[0, 3] |
| PASS | firmware vs int8 desktop: sample_id alignment | n=1223 |
| PASS | firmware vs int8 desktop: ground-truth labels match | all (y_mech, y_sev) identical |
| PASS | firmware vs int8 desktop: per-head agreement >= 99% (joint >= 98%) | mech=1223/1223 (1.0000), sev=1223/1223 (1.0000), joint=1223/1223 (1.0000) |
| PASS | latency_per_stage: platform = mcu | ['mcu'] |
| PASS | linker_summary: arena_used RAM <= reserved RAM (no double-count) | used_est=53904 B <= reserved=61912 B |
| PASS | Flash fits on MCU | 152364 / 4194304 B |
| PASS | RAM fits on MCU | 70104 / 4194304 B |
| PASS | per-seed files: all 5 seeds present | found=5/5 |
| PASS | seeds_summary: matches recomputed 5 seeds | n=[5], commit=f869ae4 |

## Numbers for the manuscript

| Quantity | Value | Source |
|---|---|---|
| FP32 macro-F1 mechanism / severity | 0.9869 / 0.9928 | `test_predictions_fp32.csv` |
| FP32 accuracy mechanism / severity | 0.9910 / 0.9951 | `test_predictions_fp32.csv` |
| INT8 desktop macro-F1 mechanism / severity | 0.9869 / 0.9928 | `test_predictions_int8_desktop.csv` |
| INT8 desktop accuracy mechanism / severity | 0.9910 / 0.9951 | `test_predictions_int8_desktop.csv` |
| Arena used (MCU) | 24760 B | `arena_log.txt` |
| Model flatbuffer size | 42216 B | `arena_log.txt` |
| MCU vs INT8 desktop agreement (mech / sev / joint) | 1.0000 / 1.0000 / 1.0000 (1223/1223) | `firmware_replay.csv` |
| MCU vs desktop INT8 output diff (mech max/mean, sev max/mean, bit-exact windows) | mech=8/0.0054 LSB, sev=3/0.0051 LSB, exact=1191/1223 | `firmware_replay.csv vs test_predictions_int8_desktop.csv` |
| MCU macro-F1 mechanism / severity | 0.9869 / 0.9928 | `firmware_replay.csv` |
| Latency feedback median / p95 / SD (ms) [median cycles] | 0.000 / 0.001 / 0.0004 [0 cyc] | `latency_per_stage.csv` |
| Latency invoke median / p95 / SD (ms) [median cycles] | 12.001 / 12.977 / 0.3377 [300,037 cyc] | `latency_per_stage.csv` |
| Latency postprocess median / p95 / SD (ms) [median cycles] | 0.000 / 0.002 / 0.0008 [0 cyc] | `latency_per_stage.csv` |
| Latency preprocess median / p95 / SD (ms) [median cycles] | 0.945 / 1.000 / 0.3340 [23,625 cyc] | `latency_per_stage.csv` |
| Total compute latency median / p95 / SD (ms) [median cycles] | 13.000 / 13.352 / 0.3942 [325,000 cyc] (n=200) | `latency_per_stage.csv` |
| Flash used | 152364 B | `linker.map` |
| RAM (arena_used + static + reserved stack) | 53904 B (ram_arena_used_plus_static_and_reserved_stack_bytes) | `linker.map + arena_log.txt` |
| RAM reserved (configured arena + static + reserved stack) | 61912 B | `linker.map` |
| fp32 mech_macro_f1 (mean ± SD, 5 seeds) | 0.9861 ± 0.0025 | `seeds_summary.csv` |
| fp32 sev_macro_f1 (mean ± SD, 5 seeds) | 0.9933 ± 0.0011 | `seeds_summary.csv` |
| fp32 joint_accuracy (mean ± SD, 5 seeds) | 0.9899 ± 0.0018 | `seeds_summary.csv` |
| int8_desktop mech_macro_f1 (mean ± SD, 5 seeds) | 0.9858 ± 0.0021 | `seeds_summary.csv` |
| int8_desktop sev_macro_f1 (mean ± SD, 5 seeds) | 0.9936 ± 0.0011 | `seeds_summary.csv` |
| int8_desktop joint_accuracy (mean ± SD, 5 seeds) | 0.9899 ± 0.0017 | `seeds_summary.csv` |
| Baseline majority mech_macro_f1 | 0.0140 ± 0.0000 | `baseline_summary.csv` |
| Baseline majority sev_macro_f1 | 0.1443 ± 0.0000 | `baseline_summary.csv` |
| Baseline majority joint_accuracy | 0.0000 ± 0.0000 | `baseline_summary.csv` |
| Baseline feat_logreg mech_macro_f1 | 0.9409 ± 0.0000 | `baseline_summary.csv` |
| Baseline feat_logreg sev_macro_f1 | 0.9162 ± 0.0000 | `baseline_summary.csv` |
| Baseline feat_logreg joint_accuracy | 0.8774 ± 0.0000 | `baseline_summary.csv` |
| Baseline feat_rf mech_macro_f1 | 0.9147 ± 0.0031 | `baseline_summary.csv` |
| Baseline feat_rf sev_macro_f1 | 0.9583 ± 0.0012 | `baseline_summary.csv` |
| Baseline feat_rf joint_accuracy | 0.9045 ± 0.0038 | `baseline_summary.csv` |
