"""Bicara dengan firmware eval_main.cc lewat UART dan simpan bukti on-device.

    pip install pyserial
    python host_replay.py --info               -> results/mcu/arena_log.txt
    python host_replay.py --replay             -> results/mcu/firmware_replay.csv
    python host_replay.py --bench 200          -> results/mcu/latency_per_stage.csv
    python host_replay.py --info --replay --bench 200   (semuanya)

Port dan baud dari config.json ("mcu"). Test vector dari firmware/generated/ (convert_int8.py).
"""
import argparse
import csv
import os
import struct
import sys

import numpy as np

from common import ROOT, load_config, provenance, read_csv_rows, results_dir

STAGES = ("preprocess", "invoke", "postprocess", "feedback")


def open_port(cfg):
    import serial
    s = serial.Serial(cfg["mcu"]["serial_port"], cfg["mcu"]["baud"], timeout=30)
    s.reset_input_buffer()
    return s


def readline(s):
    line = s.readline().decode(errors="replace").strip()
    if not line:
        sys.exit("Timeout membaca dari MCU.")
    if line.startswith("ERR"):
        sys.exit(f"Firmware melapor: {line}")
    return line


def cmd_info(s, out, cfg):
    s.write(b"I")
    lines = []
    while True:
        line = readline(s)
        if line.startswith("ARENA"):
            lines.append(line)
            if line == "ARENA,end":
                break
    with open(os.path.join(out, "arena_log.txt"), "w") as f:
        for k, v in provenance({"mcu": cfg["mcu"]["name"], "port": cfg["mcu"]["serial_port"]}).items():
            f.write(f"# {k}: {v}\n")
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def cpu_hz_from_arena(out):
    with open(os.path.join(out, "arena_log.txt")) as f:
        for line in f:
            if line.startswith("ARENA,cpu_hz,"):
                return int(line.split(",")[2])
    sys.exit("Jalankan --info dulu (cpu_hz diambil dari firmware, bukan dari config).")


def cmd_replay(s, out, cfg):
    gen = os.path.join(ROOT, cfg.get("firmware_generated_dir", "firmware/generated"))
    L, C = cfg["input_length"], cfg["input_channels"]
    X = np.fromfile(os.path.join(gen, "test_vectors.bin"), dtype="<f4").reshape(-1, L, C)
    _, _, idx_rows = read_csv_rows(os.path.join(gen, "test_vectors_index.csv"))
    sample_ids = [r[0] for r in idx_rows]
    assert len(sample_ids) == len(X)

    # label diambil dari prediksi int8 desktop seed utama (urutan sampel sama)
    pred_path = os.path.join(results_dir(cfg, f"seed_{cfg['main_seed']}"), "test_predictions_int8_desktop.csv")
    _, hdr, prow = read_csv_rows(pred_path)
    labels = {r[0]: (r[hdr.index("y_mech")], r[hdr.index("y_sev")]) for r in prow}

    hz = cpu_hz_from_arena(out)
    nm, ns = cfg["n_mechanism"], cfg["n_severity"]
    header = (["sample_id", "y_mech", "y_sev", "pred_mech", "pred_sev"]
              + [f"q_mech_{i}" for i in range(nm)] + [f"q_sev_{i}" for i in range(ns)]
              + [f"cycles_{st}" for st in STAGES] + ["us_total"])
    with open(os.path.join(out, "firmware_replay.csv"), "w", newline="") as f:
        for k, v in provenance({"stage": "int8_mcu_tflm", "mcu": cfg["mcu"]["name"], "cpu_hz": hz,
                                "n_samples": len(X)}).items():
            f.write(f"# {k}: {v}\n")
        w = csv.writer(f)
        w.writerow(header)
        for i, x in enumerate(X):
            s.write(b"R" + struct.pack("<I", i) + x.astype("<f4").tobytes())
            line = readline(s)
            p = line.split(",")
            if p[0] != "PRED" or int(p[1]) != i:
                sys.exit(f"Balasan tak terduga untuk sampel {i}: {line}")
            body = p[2:]
            if len(body) != 2 + nm + ns + len(STAGES):
                sys.exit(f"Jumlah kolom {len(body)} tidak cocok dengan {nm}+{ns} kelas: {line}")
            cyc = [int(v) for v in body[-len(STAGES):]]
            w.writerow([sample_ids[i], *labels[sample_ids[i]], *body, f"{sum(cyc) / hz * 1e6:.1f}"])
            if i % 100 == 0:
                print(f"{i}/{len(X)}")


def cmd_bench(s, out, cfg, runs):
    hz = cpu_hz_from_arena(out)
    s.write(b"B" + struct.pack("<I", runs))
    rows = []
    while True:
        line = readline(s)
        if line == "LAT,end":
            break
        if line.startswith("LAT,"):
            _, r, *cyc = line.split(",")
            for st, c in zip(STAGES, cyc):
                rows.append(["mcu", cfg["mcu"]["name"], hz, int(r), st, int(c), f"{int(c) / hz * 1e6:.2f}"])
    with open(os.path.join(out, "latency_per_stage.csv"), "w", newline="") as f:
        for k, v in provenance({"note": "Diukur dengan DWT->CYCCNT di MCU", "runs": runs}).items():
            f.write(f"# {k}: {v}\n")
        w = csv.writer(f)
        w.writerow(["platform", "mcu", "cpu_hz", "run", "stage", "cycles", "us"])
        w.writerows(rows)
    print(f"{len(rows)} baris latensi ditulis.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--bench", type=int, default=0, metavar="N_RUNS")
    args = ap.parse_args()
    cfg = load_config()
    out = results_dir(cfg, "mcu")
    s = open_port(cfg)
    if args.info:
        cmd_info(s, out, cfg)
    if args.replay:
        cmd_replay(s, out, cfg)
    if args.bench:
        cmd_bench(s, out, cfg, args.bench)


if __name__ == "__main__":
    main()
