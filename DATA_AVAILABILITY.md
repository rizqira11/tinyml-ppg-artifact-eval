# Data and Code Availability Statement

## Distinction between datasets referenced in the manuscript

Two distinct human-subject PPG corpora collected by the authors at Universitas Airlangga, Surabaya, Indonesia under the institutional ethics approval umbrella (`KEPK/128/EA/2026`) are referenced in the accompanying SoftwareX article, governed by distinct informed-consent clauses:

1. **Public 100-participant upper-arm PPG + accelerometry corpus (Ref. [10], Zenodo DOI: `10.5281/zenodo.24738593`).**
   - **Title:** *A multimodal upper-arm photoplethysmography and accelerometry dataset across darker skin phototypes* (Ramadhan, Akbar, & Samopa, 2026).
   - **Contents:** De-identified single-channel optical PPG (~135 Hz) and synchronized triaxial accelerometry recordings from 100 healthy adult volunteers (`P001`–`P100` in `all_signals.parquet`; summarized as `S001`–`S100` in repository documentation) collected with a Polar OH1 upper-arm armband across 12 standardized artifact conditions (`AL, BD, FE, FS, FT, PC, PS, RN, ST, SW, TS, WK`), released on Zenodo as `all_signals.parquet`, `annotations_clean.csv`, and `participants.csv`.
   - **Hierarchical Head-2 label note:** For Example 2 in `tinyml_eval`, the 4 motion-intensity classes (`Non-motion`, `Motion_light`, `Motion_moderate`, `Motion_heavy`) are deterministic coarse groupings of the 12 standardized conditions (not an independent severity annotation).
   - **Access & permitted use:** Publicly available under CC BY 4.0 because participating healthy volunteers provided written informed consent explicitly permitting public release of de-identified sensor waveforms. Loaded directly from `all_signals.parquet` via `prepare_zenodo_ppg.py --parquet /path/to/all_signals.parquet` (`config_ZENODO_PPG.json`, `data_status: public_real_zenodo`).

2. **Access-restricted dual-channel clinical PPG artifact recordings (`KEPK/128/EA/2026`).**
   - **Contents:** Separate dual-wavelength raw PPG windows (`2 x 1280` samples at 128 Hz) annotated with 12 physical artifact mechanisms and 4 ordinal severity grades (`0..3`) collected for the authors' doctoral clinical study.
   - **Access & permitted use:** Not publicly available because the written informed consent for this clinical cohort restricts raw-signal access to the principal investigator and academic supervisors only. Cannot be shared without an ethics amendment and participant re-consent. To allow reviewers and external users to exercise the dual-channel 12x4 schema without access to these restricted recordings, `tinyml_eval` includes a deterministic, watermarked synthetic generator (`simulate_dataset.py`, seed 1234, `data_status: SIMULASI_DATA_SINTETIS`).

## Code and reference artifact availability

All training, full-integer INT8 quantization, classical baseline, linker-map auditing, consistency checking, automated test suite (20 pytest tests + GitHub Actions CI), embedded TFLite Micro firmware targets, and complete reference artifacts (including per-seed predictions, summary CSVs, `linker.map`, `linker_summary.json`, `arena_log.txt`, `firmware_replay.csv`, `consistency_report.md`, and `table2_benchmark.md`) are publicly available under the MIT license at:

- Repository: `https://github.com/rizqira11/tinyml-ppg-artifact-eval`
- Release version: `v1.1.0` (`https://github.com/rizqira11/tinyml-ppg-artifact-eval/releases/tag/v1.1.0`)
