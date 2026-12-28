"""Host-to-target UART driver for eval_main.cc: captures on-device evidence files.

    python host_replay.py --info                        -> <results_dir>/mcu/arena_log.txt
    python host_replay.py --replay                      -> <results_dir>/mcu/firmware_replay.csv
    python host_replay.py --bench 200                   -> <results_dir>/mcu/latency_per_stage.csv
    python host_replay.py --info --replay --bench 200   (all three)

Supports both physical serial ports (e.g. /dev/tty.usbmodem..., COM3) and pyserial URLs
such as socket://127.0.0.1:4321 for QEMU ARM Cortex-M emulation.
"""
import argparse
import csv
import os
import struct
import sys
import time

import numpy as np

from common import load_config, read_csv_rows, resolve_path, results_dir, write_provenance

STAGES = ("preprocess", "invoke", "postprocess", "feedback")


def open_port(port, baud, timeout=60):
    import serial
    if "://" in port:
        s = serial.serial_for_url(port, baudrate=baud, timeout=timeout)
    else:
        s = serial.Serial(port, baud, timeout=timeout)
    time.sleep(0.2)
    try:
        s.reset_input_buffer()
    except Exception:
        pass
    return s


def readline(s):
    while True:
        raw = s.readline()
        if not raw:
            sys.exit("Timeout reading from MCU target.")
        line = raw.decode(errors="replace").strip()
        if not line or line == "READY":
            continue
        if line.startswith("ERR"):
            sys.exit(f"Firmware reported error: {line}")
        return line


def cmd_info(s, out, cfg, port):
    s.write(b"I")
    s.flush()
    lines = []
    while True:
        line = readline(s)
        if line.startswith("ARENA"):
            lines.append(line)
            if line == "ARENA,end":
                break
    with open(os.path.join(out, "arena_log.txt"), "w", encoding="utf-8") as f:
        write_provenance(f, {"mcu": cfg["mcu"]["name"], "port": port})
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def cpu_hz_from_arena(out):
    with open(os.path.join(out, "arena_log.txt"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("ARENA,cpu_hz,"):
                return int(line.split(",")[2])
    sys.exit("Run --info first (cpu_hz is read from firmware arena_log.txt, never from config).")


def cmd_replay(s, out, cfg):
    gen = resolve_path(cfg.get("firmware_generated_dir", "firmware/generated"))
    L, C = cfg["input_length"], cfg["input_channels"]
    X = np.fromfile(os.path.join(gen, "test_vectors.bin"), dtype="<f4").reshape(-1, L, C)
    _, _, idx_rows = read_csv_rows(os.path.join(gen, "test_vectors_index.csv"))
    sample_ids = [r[0] for r in idx_rows]
    assert len(sample_ids) == len(X)

    pred_path = os.path.join(results_dir(cfg, f"seed_{cfg['main_seed']}"), "test_predictions_int8_desktop.csv")
    _, hdr, prow = read_csv_rows(pred_path)
    labels = {r[hdr.index("sample_id")]: (r[hdr.index("y_mech")], r[hdr.index("y_sev")]) for r in prow}

    hz = cpu_hz_from_arena(out)
    nm, ns = cfg["n_mechanism"], cfg["n_severity"]
    header = (
        ["sample_id", "y_mech", "y_sev", "pred_mech", "pred_sev"]
        + [f"q_mech_{i}" for i in range(nm)]
        + [f"q_sev_{i}" for i in range(ns)]
        + [f"cycles_{st}" for st in STAGES]
        + ["us_total"]
    )
    with open(os.path.join(out, "firmware_replay.csv"), "w", newline="", encoding="utf-8") as f:
        write_provenance(
            f,
            {"stage": "int8_mcu_tflm", "mcu": cfg["mcu"]["name"], "cpu_hz": hz, "n_samples": len(X)},
        )
        w = csv.writer(f)
        w.writerow(header)
        for i, x in enumerate(X):
            payload = b"R" + struct.pack("<I", i) + x.astype("<f4").tobytes()
            s.write(payload)
            s.flush()
            line = readline(s)
            while not line.startswith("PRED,"):
                line = readline(s)
            p = line.split(",")
            if p[0] != "PRED" or int(p[1]) != i:
                sys.exit(f"Unexpected reply for sample {i}: {line}")
            body = p[2:]
            if len(body) != 2 + nm + ns + len(STAGES):
                sys.exit(f"Column count {len(body)} does not match {nm}+{ns} classes: {line}")
            cyc = [int(v) for v in body[-len(STAGES) :]]
            w.writerow([sample_ids[i], *labels[sample_ids[i]], *body, f"{sum(cyc) / hz * 1e6:.1f}"])
            if i % 100 == 0 or i == len(X) - 1:
                print(f"Replay {i + 1}/{len(X)}")


def cmd_bench(s, out, cfg, runs):
    hz = cpu_hz_from_arena(out)
    s.write(b"B" + struct.pack("<I", runs))
    s.flush()
    rows = []
    while True:
        line = readline(s)
        if line == "LAT,end":
            break
        if line.startswith("LAT,"):
            _, r, *cyc = line.split(",")
            for st, c in zip(STAGES, cyc):
                rows.append(["mcu", cfg["mcu"]["name"], hz, int(r), st, int(c), f"{int(c) / hz * 1e6:.2f}"])
    with open(os.path.join(out, "latency_per_stage.csv"), "w", newline="", encoding="utf-8") as f:
        write_provenance(f, {"note": "Measured with on-device cycle counter", "mcu": cfg["mcu"]["name"], "runs": runs})
        w = csv.writer(f)
        w.writerow(["platform", "mcu", "cpu_hz", "run", "stage", "cycles", "us"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} latency rows.")


def main():
    ap = argparse.ArgumentParser(description="Drive eval_main.cc over UART to record on-device evidence.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--port", default=None, help="Override serial port or pyserial URL (e.g. socket://127.0.0.1:4321)")
    ap.add_argument("--baud", type=int, default=None, help="Override baud rate")
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--bench", type=int, default=0, metavar="N_RUNS")
    args = ap.parse_args()

    cfg = load_config(args.config)
    port = args.port or cfg["mcu"]["serial_port"]
    baud = args.baud or cfg["mcu"]["baud"]
    out = results_dir(cfg, "mcu")
    s = open_port(port, baud)
    try:
        if args.info:
            cmd_info(s, out, cfg, port)
        if args.replay:
            cmd_replay(s, out, cfg)
        if args.bench:
            cmd_bench(s, out, cfg, args.bench)
    finally:
        s.close()


if __name__ == "__main__":
    main()
