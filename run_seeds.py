"""Jalankan train.py + convert_int8.py untuk semua seed lalu rangkum.

    python run_seeds.py            # latih ulang semua seed
    python run_seeds.py --summarize-only

Output:
  results/seeds_results.csv   satu baris per (seed, tahap)
  results/seeds_summary.csv   mean, std, min, max per metrik dan tahap
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

from common import ROOT, load_config, provenance, results_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config()

    if not args.summarize_only:
        for s in cfg["seeds"]:
            for script in ("train.py", "convert_int8.py"):
                subprocess.run([sys.executable, os.path.join(ROOT, script), "--seed", str(s)], check=True)

    rows = []
    for s in cfg["seeds"]:
        for stage, fn in (("fp32", "metrics_fp32.json"), ("int8_desktop", "metrics_int8_desktop.json")):
            p = os.path.join(results_dir(cfg, f"seed_{s}"), fn)
            if not os.path.exists(p):
                sys.exit(f"Hilang: {p}. Jalankan tanpa --summarize-only.")
            with open(p) as f:
                m = json.load(f)
            rows.append({"seed": s, "stage": stage, **m})

    keys = list(dict.fromkeys(k for r in rows for k in r if k not in ("seed", "stage")))
    base = results_dir(cfg)
    with open(os.path.join(base, "seeds_results.csv"), "w", newline="") as f:
        for k, v in provenance({"seeds": cfg["seeds"]}).items():
            f.write(f"# {k}: {v}\n")
        w = csv.DictWriter(f, fieldnames=["seed", "stage"] + keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(base, "seeds_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "metric", "n", "mean", "std_sample", "min", "max"])
        for stage in ("fp32", "int8_desktop"):
            for k in keys:
                v = np.array([r[k] for r in rows if r["stage"] == stage and k in r], dtype=float)
                if v.size == 0:  # mis. params hanya ada di fp32, tflite_bytes hanya di int8
                    continue
                w.writerow([stage, k, len(v), f"{v.mean():.4f}", f"{v.std(ddof=1):.4f}",
                            f"{v.min():.4f}", f"{v.max():.4f}"])
    print(f"Ditulis: {base}/seeds_results.csv, seeds_summary.csv")


if __name__ == "__main__":
    main()
