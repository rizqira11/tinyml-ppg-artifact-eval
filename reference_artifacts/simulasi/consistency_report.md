# Consistency Audit Report

> **data_status: SIMULASI_DATA_SINTETIS.** The values below verify software execution on synthetic data and must not be cited as clinical experimental results.

Specification: input 2x1280, 12 mechanisms + 4 severities.

**ALL CHECKS PASSED**

| Status | Check | Detail |
|---|---|---|
| PASS | dataset: subject split disjointness | Disjoint subjects: train=28, val=6, test=6 |
| PASS | fp32: class count | mechanism=12, severity=4 (config 12+4) |
| PASS | fp32: label bounds | y_mech=[0, 11], y_sev=[0, 3], pred_mech=[0, 11], pred_sev=[0, 3] |
| PASS | int8 desktop: class count | mechanism=12, severity=4 (config 12+4) |
| PASS | int8 desktop: label bounds | y_mech=[0, 11], y_sev=[0, 3], pred_mech=[0, 11], pred_sev=[0, 3] |
| PASS | fp32: model input shape | [1280, 2] (config 2x1280) |
| PASS | fp32 vs int8: sample_id alignment | n=576 |
| PASS | fp32 vs int8: ground-truth labels match per sample_id | all (y_mech, y_sev) identical |
| PASS | arena_log: input dims | 1x1280x2 (config 1x1280x2) |
| PASS | arena_log: output mechanism dims | 1x12 |
| PASS | arena_log: output severity dims | 1x4 |
| PASS | arena_log: cpu_hz readable | 25000000 |
| PASS | firmware_replay: class count | mechanism=12, severity=4 (config 12+4) |
| PASS | firmware_replay: label bounds | y_mech=[0, 11], y_sev=[0, 3], pred_mech=[0, 11], pred_sev=[0, 3] |
| PASS | firmware vs int8 desktop: sample_id alignment | n=576 |
| PASS | firmware vs int8 desktop: ground-truth labels match | all (y_mech, y_sev) identical |
| PASS | firmware vs int8 desktop: per-head agreement >= 99% (joint >= 98%) | mech=572/576 (0.9931), sev=571/576 (0.9913), joint=567/576 (0.9844) |
| PASS | latency_per_stage: platform = mcu | ['mcu'] |
| PASS | linker_summary: arena_used RAM <= reserved RAM (no double-count) | used_est=53904 B <= reserved=61912 B |
| PASS | Flash fits on MCU | 152364 / 4194304 B |
| PASS | RAM fits on MCU | 70104 / 4194304 B |
| PASS | per-seed files: all 5 seeds present | found=5/5 |
| PASS | seeds_summary: matches recomputed 5 seeds | n=[5], commit=f869ae4 |

## Numbers for the manuscript

| Quantity | Value | Source |
|---|---|---|
| FP32 macro-F1 mechanism / severity | 0.9148 / 0.7231 | `test_predictions_fp32.csv` |
| FP32 accuracy mechanism / severity | 0.9149 / 0.7240 | `test_predictions_fp32.csv` |
| INT8 desktop macro-F1 mechanism / severity | 0.8755 / 0.7132 | `test_predictions_int8_desktop.csv` |
| INT8 desktop accuracy mechanism / severity | 0.8767 / 0.7153 | `test_predictions_int8_desktop.csv` |
| Arena used (MCU) | 24760 B | `arena_log.txt` |
| Model flatbuffer size | 42216 B | `arena_log.txt` |
| MCU vs INT8 desktop agreement (mech / sev / joint) | 0.9931 / 0.9913 / 0.9844 (567/576) | `firmware_replay.csv` |
| MCU vs desktop INT8 output diff (mech max/mean, sev max/mean, bit-exact windows) | mech=10/0.1312 LSB, sev=13/0.4401 LSB, exact=340/576 | `firmware_replay.csv vs test_predictions_int8_desktop.csv` |
| MCU macro-F1 mechanism / severity | 0.8737 / 0.7077 | `firmware_replay.csv` |
| Latency feedback median / p95 / SD (ms) [median cycles] | 0.000 / 0.001 / 0.0005 [0 cyc] | `latency_per_stage.csv` |
| Latency invoke median / p95 / SD (ms) [median cycles] | 17.000 / 22.584 / 3.0402 [425,000 cyc] | `latency_per_stage.csv` |
| Latency postprocess median / p95 / SD (ms) [median cycles] | 0.000 / 0.007 / 0.0037 [0 cyc] | `latency_per_stage.csv` |
| Latency preprocess median / p95 / SD (ms) [median cycles] | 1.022 / 1.764 / 0.3195 [25,561 cyc] | `latency_per_stage.csv` |
| Total compute latency median / p95 / SD (ms) [median cycles] | 18.000 / 24.064 / 3.1553 [450,000 cyc] (n=200) | `latency_per_stage.csv` |
| Flash used | 152364 B | `linker.map` |
| RAM (arena_used + static + reserved stack) | 53904 B (ram_arena_used_plus_static_and_reserved_stack_bytes) | `linker.map + arena_log.txt` |
| RAM reserved (configured arena + static + reserved stack) | 61912 B | `linker.map` |
| fp32 mech_macro_f1 (mean ± SD, 5 seeds) | 0.9039 ± 0.0261 | `seeds_summary.csv` |
| fp32 sev_macro_f1 (mean ± SD, 5 seeds) | 0.6868 ± 0.0653 | `seeds_summary.csv` |
| fp32 joint_accuracy (mean ± SD, 5 seeds) | 0.6271 ± 0.0713 | `seeds_summary.csv` |
| int8_desktop mech_macro_f1 (mean ± SD, 5 seeds) | 0.8942 ± 0.0289 | `seeds_summary.csv` |
| int8_desktop sev_macro_f1 (mean ± SD, 5 seeds) | 0.6842 ± 0.0592 | `seeds_summary.csv` |
| int8_desktop joint_accuracy (mean ± SD, 5 seeds) | 0.6146 ± 0.0623 | `seeds_summary.csv` |
| Baseline majority mech_macro_f1 | 0.0128 ± 0.0000 | `baseline_summary.csv` |
| Baseline majority sev_macro_f1 | 0.1000 ± 0.0000 | `baseline_summary.csv` |
| Baseline majority joint_accuracy | 0.0208 ± 0.0000 | `baseline_summary.csv` |
| Baseline feat_logreg mech_macro_f1 | 0.8469 ± 0.0000 | `baseline_summary.csv` |
| Baseline feat_logreg sev_macro_f1 | 0.4426 ± 0.0000 | `baseline_summary.csv` |
| Baseline feat_logreg joint_accuracy | 0.3733 ± 0.0000 | `baseline_summary.csv` |
| Baseline feat_rf mech_macro_f1 | 0.7896 ± 0.0080 | `baseline_summary.csv` |
| Baseline feat_rf sev_macro_f1 | 0.6613 ± 0.0119 | `baseline_summary.csv` |
| Baseline feat_rf joint_accuracy | 0.5424 ± 0.0112 | `baseline_summary.csv` |
