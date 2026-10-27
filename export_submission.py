"""Ekspor CSV prediksi test set + tabel metadata partisipan dalam format pengumpulan.

    TINYML_CONFIG=config_SIMULASI.json python export_submission.py [--stage fp32|int8_desktop] [--seed 0]

Kolom prediksi: participant_id, window_id, true_mech, pred_mech, true_sev, pred_sev, data_status
Output di <results_dir>/submission/. Jika data_status bukan "real", nama file diberi awalan
SIMULASI_ dan kolom data_status ikut ditulis agar status data tidak hilang saat file dibagikan.
"""
import argparse
import csv
import os
from collections import Counter

import numpy as np

from common import load_config, read_csv_rows, results_dir

STAGE_FILE = {"fp32": "test_predictions_fp32.csv", "int8_desktop": "test_predictions_int8_desktop.csv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGE_FILE, default="fp32")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg["main_seed"] if args.seed is None else args.seed
    status = cfg.get("data_status", "unknown")
    simulated = status != "real"
    prefix = "SIMULASI_" if simulated else ""
    pid = (lambda s: f"SIM_P{int(s):02d}") if simulated else (lambda s: str(s))

    _, hdr, rows = read_csv_rows(os.path.join(results_dir(cfg, f"seed_{seed}"), STAGE_FILE[args.stage]))
    col = {h: i for i, h in enumerate(hdr)}
    mech, sev = cfg["mechanism_names"], cfg["severity_names"]
    out = results_dir(cfg, "submission")

    pred_path = os.path.join(out, f"{prefix}test_predictions_{args.stage}_seed{seed}.csv")
    with open(pred_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant_id", "window_id", "true_mech", "pred_mech", "true_sev", "pred_sev", "data_status"])
        for r in rows:
            w.writerow([pid(r[col["subject_id"]]), r[col["sample_id"]],
                        mech[int(r[col["y_mech"]])], mech[int(r[col["pred_mech"]])],
                        sev[int(r[col["y_sev"]])], sev[int(r[col["pred_sev"]])], status])

    n_test = Counter(int(r[col["subject_id"]]) for r in rows)
    meta_path = os.path.join(out, f"{prefix}participant_metadata.csv")
    if simulated:
        # Hanya parameter yang benar-benar dipakai generator. Tidak ada usia, jenis kelamin,
        # Fitzpatrick, dsb., karena subjek simulasi tidak memilikinya.
        from simulate_dataset import GENERATOR_SEED, SPLIT, make_subjects
        subjects = make_subjects(np.random.default_rng(GENERATOR_SEED))
        split_of = {s: name for name, subs in SPLIT.items() for s in subs}
        with open(meta_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["participant_id", "split", "n_windows_test", "hr_bpm_sim", "pulse_width_s_sim",
                        "dicrotic_ratio_sim", "ch2_lag_s_sim", "amplitude_sim", "baseline_sim", "data_status"])
            for s, p in enumerate(subjects):
                w.writerow([pid(s), split_of[s], n_test.get(s, 0), f"{p['hr']:.1f}", f"{p['w']:.4f}",
                            f"{p['dic']:.3f}", f"{p['lag']:.4f}", f"{p['amp']:.3f}", f"{p['base']:.3f}", status])
    else:
        meta_path = None
        print("Data asli: metadata partisipan harus diambil dari lembar pendaftaran subjek, bukan dibuat skrip ini.")

    print("Ditulis:", pred_path)
    if meta_path:
        print("Ditulis:", meta_path)


if __name__ == "__main__":
    main()
