# tinyml_eval: pipeline bukti model dua-head (2×1280 → 12 mekanisme + 4 severity)

Pipeline ini **menghasilkan** file bukti dari data, model dan MCU yang sebenarnya.
Tidak ada angka hasil yang ditulis tangan. Setiap file membawa header
`# data_status / generated_utc / host / git_commit`.

## Status data

Repositori ini **hanya berisi kode**. Data rekaman partisipan tidak disertakan dan tidak dapat
dibagikan sesuai informed consent (lihat [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)).
Untuk mencoba pipeline tanpa data asli, gunakan dataset sintetis:

```bash
export TINYML_CONFIG=config_SIMULASI.json
python simulate_dataset.py      # data/SIMULASI_dataset.npz (seed 1234)
python run_seeds.py && python baselines.py && python check_consistency.py
```

Semua output simulasi masuk ke `results_SIMULASI/`, berlabel `SIMULASI_DATA_SINTETIS`,
dan **bukan hasil penelitian**. `export_submission.py` membuat CSV prediksi test set dan
metadata partisipan dalam format pengumpulan.

Lisensi: MIT ([LICENSE](LICENSE)). Sitasi: [CITATION.cff](CITATION.cff).

## Peta file bukti

| File yang diminta | Dihasilkan oleh | Lokasi |
|---|---|---|
| `test_predictions_fp32.csv` | `train.py --seed k` | `results/seed_k/` |
| `test_predictions_int8_desktop.csv` | `convert_int8.py --seed k` | `results/seed_k/` |
| `model_int8.tflite` | `convert_int8.py --seed k` | `results/seed_k/` |
| `firmware_replay.csv` | firmware + `host_replay.py --replay` | `results/mcu/` |
| `latency_per_stage.csv` (MCU) | firmware + `host_replay.py --bench 200` | `results/mcu/` |
| `arena_log.txt` | firmware + `host_replay.py --info` | `results/mcu/` |
| `linker.map` | build firmware dengan `-Wl,-Map=linker.map` | salin ke `results/mcu/` |
| hasil 5 seed | `run_seeds.py` | `results/seeds_results.csv`, `seeds_summary.csv` |
| hasil baseline | `baselines.py` | `results/baseline_results.csv`, `baseline_summary.csv` |
| konfigurasi feedback firmware | diisi manual (keputusan desain) | `firmware/feedback_config.h` |
| ringkasan + cek | `check_consistency.py` | `results/consistency_report.md` |

Latensi desktop ditulis terpisah ke `results/seed_k/latency_desktop.csv` dengan `platform=desktop`,
supaya tidak tertukar lagi dengan latensi MCU.

## Format data

`data/dataset.npz` dengan kunci untuk `s ∈ {train, val, test}`:

- `X_s`: float32 `(N, 2, 1280)`. `load_dataset` **menolak** bentuk lain (mis. `256×3`).
- `y_mech_s`: int `0..11`, `y_sev_s`: int `0..3`
- opsional `id_s`, `subject_s` (dipakai untuk cek kebocoran subjek antar-split)

## Urutan kerja

```bash
pip install -r requirements.txt
python run_seeds.py                     # latih + INT8 untuk seed 0..4
python baselines.py
```

Firmware (TFLite Micro, Cortex-M):

1. Salin `firmware/` ke proyek papan. `convert_int8.py` sudah mengisi `firmware/generated/` dari `main_seed`.
2. Implementasikan UART/aktuator di `platform_cortexm.cc` (fungsi `weak`).
3. Isi `feedback_config.h` sesuai Bab 3, hapus `#error`.
4. Build dengan `-O2` (catat flag dan versi toolchain) dan `-Wl,-Map=linker.map`, flash ke papan.
5. Isi bagian `mcu` di `config.json`, lalu:

```bash
python host_replay.py --info --replay --bench 200
cp <build>/linker.map results/mcu/
python parse_linker_map.py results/mcu/linker.map --arena-log results/mcu/arena_log.txt
python check_consistency.py
```

Kutip angka untuk naskah dari tabel "Angka untuk naskah" di `results/consistency_report.md`.

## Catatan pengukuran

- **Latensi**: tahap `preprocess`, `invoke`, `postprocess`, `feedback` diukur dengan `DWT->CYCCNT`.
  Waktu mengisi jendela 1280 sampel ditentukan oleh frekuensi sampling, bukan oleh komputasi;
  laporkan terpisah (1280 / fs).
- **RAM**: `tensor_arena` statis berada di `.bss`. Jangan jumlahkan `peak arena + .data + .bss`
  begitu saja, karena arena akan terhitung dua kali. `parse_linker_map.py` mengurangi arena dari
  `.bss` saat menghitung "statis tanpa arena" dan melaporkan RAM puncak (arena terpakai) dan RAM
  reservasi (arena dikonfigurasi) secara terpisah.
- **Arena**: turunkan `ARENA_BYTES` sampai `AllocateTensors` gagal, lalu beri margin; nilai
  `arena_used_bytes()` dari firmware adalah angka yang dikutip.
- **Stack**: angka linker (`_Min_Stack_Size`) adalah reservasi, bukan pemakaian puncak.
