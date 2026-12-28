# tinyml_eval (v1.1.0)

**An auditable end-to-end pipeline for training, full-integer INT8 quantization, embedded TFLite Micro UART replay, linker-map memory auditing, and automated consistency verification of wearable PPG artifact classifiers.**

Every metric reported in a manuscript is generated as a provenance-stamped evidence file (`# pipeline_version`, `# data_status`, `# generated_utc`, `# host`, `# machine`, `# git_commit`) and verified automatically by `check_consistency.py`.

## Key Features

- **Strict schema & subject-leakage enforcement (`common.py`):** Validates exact `(N, C, L)` tensor dimensions and both lower/upper label bounds (`0 <= y < N_classes`). Raises a hard `ValueError` whenever any participant ID appears in more than one split (`train`, `val`, `test`).
- **Deterministic multi-seed training & Keras-3 INT8 export (`train.py`, `run_seeds.py`, `convert_int8.py`):** Fits z-score normalization statistics on the training split only, exports via SavedModel for TensorFlow 2.16.2 / Keras 3.3.3 compatibility, records both dequantized probabilities (`p_*`) and quantized INT8 post-softmax output scores (`q_*`), and emits C++ firmware headers (`model_data.cc/.h`, `model_params.h`) plus host-side `test_vectors.bin`.
- **Two complete, buildable embedded firmware targets (`firmware/targets/`):**
  - `firmware/targets/cortexm_mps2/`: Bare-metal ARM Cortex-M3 (`arm-none-eabi-gcc -O2 -Wl,-Map=linker.map`) with CMSDK UART0, SysTick, DWT->CYCCNT cycle counter (on physical silicon), and TFLite Micro `MicroInterpreter`, runnable under QEMU (`qemu-system-arm -M mps2-an385`) via `host_replay.py --port socket://127.0.0.1:4321`.
  - `firmware/targets/esp32/`: PlatformIO/Arduino firmware for physical ESP32-C3 (RISC-V) and ESP32-WROOM-32 (Xtensa) boards using `esp_cpu_get_cycle_count()`, Serial UART, and LEDC PWM actuator hooks.
- **Double-count-free GNU `ld` linker-map auditing (`parse_linker_map.py`):** Detects `tensor_arena` across `.bss.tensor_arena` (`-fdata-sections`), plain `.bss` symbol placement, and custom RAM sections; refuses to silently double-count if `tensor_arena` is absent while `--arena-log` is supplied; clearly distinguishes static linker stack/heap reservations from runtime `arena_used_bytes()`.
- **Automated 23-check consistency gate & benchmark table generator (`check_consistency.py`):** Covers all 11 original check domains expanded into 23 granular checks (class counts, lower/upper label bounds, per-`sample_id` ground-truth identity across files, subject-split disjointness with explicit `UNCHECKED` status when absent, per-seed file completeness, per-head desktop-to-MCU argmax parity and quantized INT8 output-score LSB differences, logging-path validation, and SRAM invariants). Automatically regenerates `table2_benchmark.md` (populating Table 3 and per-seed scores) from per-seed prediction CSVs and exits with non-zero status on any `FAIL` or `MISSING` check.
- **Automated test suite & CI (`tests/`, `.github/workflows/ci.yml`):** 20 `pytest` unit, integration, and deliberate-failure tests covering schema mismatch, negative labels, subject leakage, `.bss` vs `.bss.tensor_arena` parsing, missing arena refusal, missing per-seed files, low MCU agreement, and public Zenodo `all_signals.parquet` loading.

## Quick Start (Python Host Pipeline)

Tested with **Python 3.12** and pinned dependencies in `requirements.txt`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

### Mode 1: Deterministic Synthetic Smoke Test (`SIMULASI_DATA_SINTETIS`)

```bash
export TINYML_CONFIG=config_SIMULASI.json
python simulate_dataset.py              # generates data/SIMULASI_dataset.npz (seed 1234)
python run_seeds.py                     # 5 seeds (0..4): FP32 + full-INT8 desktop + firmware headers
python baselines.py                     # majority, feat_logreg, feat_rf on identical splits
python check_consistency.py --allow-missing
```

### Mode 2: Public 100-Participant Wearable PPG + ACC Corpus (`public_real_zenodo`)

Download `all_signals.parquet` from the public CC BY 4.0 Zenodo archive ([DOI: 10.5281/zenodo.24738593](https://doi.org/10.5281/zenodo.24738593)) and build strictly subject-disjoint splits (`P001–P070` train, `P071–P085` val, `P086–P100` test):

```bash
export TINYML_CONFIG=config_ZENODO_PPG.json
python prepare_zenodo_ppg.py --parquet /path/to/all_signals.parquet
python run_seeds.py
python baselines.py
python check_consistency.py --allow-missing
```

## Embedded Firmware Build & Emulated ARM Cortex-M3 Verification (23/23 PASS)

### ARM Cortex-M3 (`MPS2-AN385`) Build & QEMU Functional Verification

Requires `arm-none-eabi-gcc` and `qemu-system-arm`, plus a standalone TensorFlow Lite Micro tree generated via `create_tflm_tree.py`:

```bash
cd firmware/targets/cortexm_mps2
make TFLM_DIR=/path/to/tflm_tree GEN_DIR=../../../results_SIMULASI/firmware_generated
cp build/linker.map ../../../results_SIMULASI/mcu/linker.map

# Start Cortex-M3 firmware with UART0 exposed on TCP port 4321
qemu-system-arm -M mps2-an385 -display none -monitor none \
  -chardev socket,id=uart0,host=127.0.0.1,port=4321,server=on,wait=off \
  -serial chardev:uart0 \
  -kernel build/tinyml_eval_mps2.elf &

# Run full UART info, INT8 replay, and benchmark-command logging verification
cd ../../..
TINYML_CONFIG=config_SIMULASI.json python host_replay.py --port socket://127.0.0.1:4321 --info --replay --bench 200
python parse_linker_map.py results_SIMULASI/mcu/linker.map --arena-log results_SIMULASI/mcu/arena_log.txt
TINYML_CONFIG=config_SIMULASI.json python check_consistency.py
```

> **Important emulation note:** QEMU (`mps2-an385`) is **not** cycle-accurate and does not implement the ARM Cortex-M `DWT->CYCCNT` hardware counter. Emulated runs verify the compiled bare-metal ELF binary, GNU `ld` linker-map memory accounting, TFLM `arena_used_bytes()`, binary UART replay protocol, benchmark command logging path, and desktop-to-TFLM quantized INT8 parity; timer values recorded under QEMU are **not** valid Cortex-M3 silicon latencies. Measuring physical hardware latency requires flashing physical silicon (e.g., an ARM Cortex-M board with `DWT->CYCCNT` or the physical ESP32 target below).

### Physical ESP32-C3 / ESP32-WROOM-32 Build (PlatformIO)

```bash
cd firmware/targets/esp32
pio run -e esp32-c3 -t upload       # or -e esp32-wroom-32
cp .pio/build/esp32-c3/linker.map ../../../results_SIMULASI/mcu/linker.map
cd ../../..
TINYML_CONFIG=config_SIMULASI.json python host_replay.py --port /dev/cu.usbmodemXXXX --baud 921600 --info --replay --bench 200
python parse_linker_map.py results_SIMULASI/mcu/linker.map --arena-log results_SIMULASI/mcu/arena_log.txt
TINYML_CONFIG=config_SIMULASI.json python check_consistency.py
```

## Released Reference Artifacts (`reference_artifacts/`)

Complete auditable outputs for both `simulasi/` and `zenodo_ppg/` are committed under `reference_artifacts/`:
- Per-seed FP32 and desktop INT8 prediction CSVs (`seed_0/`–`seed_4/`)
- Multi-seed and classical baseline summary CSVs (`seeds_results.csv`, `seeds_summary.csv`, `baseline_results.csv`, `baseline_summary.csv`)
- Embedded artifacts (`mcu/arena_log.txt`, `mcu/firmware_replay.csv`, `mcu/latency_per_stage.csv`, `mcu/linker.map`, `mcu/linker_summary.json`)
- Automated audit reports (`consistency_report.md`, `table2_benchmark.md` including full per-seed FP32/INT8 scores)

## License & Citation

Released under the MIT License ([LICENSE](LICENSE)). Citation metadata is provided in [CITATION.cff](CITATION.cff). Data access boundaries and ethics approvals are documented in [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).
