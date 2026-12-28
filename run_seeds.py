"""Run train.py and convert_int8.py across all configured seeds and aggregate results.

    python run_seeds.py [--summarize-only] [--config config_SIMULASI.json]

Outputs in <results_dir>/:
  seeds_results.csv   one row per (seed, stage), provenance-stamped
  seeds_summary.csv   mean, sample SD, min, max per (stage, metric), provenance-stamped
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

from common import ROOT, load_config, results_dir, write_provenance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    if not args.summarize_only:
        for s in cfg["seeds"]:
            for script in ("train.py", "convert_int8.py"):
                cmd = [sys.executable, os.path.join(ROOT, script), "--seed", str(s)]
                if args.config:
                    cmd += ["--config", args.config]
                subprocess.run(cmd, check=True)

    rows = []
    for s in cfg["seeds"]:
        for stage, fn in (("fp32", "metrics_fp32.json"), ("int8_desktop", "metrics_int8_desktop.json")):
            p = os.path.join(results_dir(cfg, f"seed_{s}"), fn)
            if not os.path.exists(p):
                sys.exit(f"Missing: {p}. Run without --summarize-only.")
            with open(p, encoding="utf-8") as f:
                m = json.load(f)
            rows.append({"seed": s, "stage": stage, **m})

    keys = list(dict.fromkeys(k for r in rows for k in r if k not in ("seed", "stage")))
    base = results_dir(cfg)
    meta = {"seeds": cfg["seeds"], "dataset_path": cfg["dataset_path"]}

    with open(os.path.join(base, "seeds_results.csv"), "w", newline="", encoding="utf-8") as f:
        write_provenance(f, meta)
        w = csv.DictWriter(f, fieldnames=["seed", "stage"] + keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(base, "seeds_summary.csv"), "w", newline="", encoding="utf-8") as f:
        write_provenance(f, {**meta, "source_file": "seeds_results.csv"})
        w = csv.writer(f)
        w.writerow(["stage", "metric", "n", "mean", "std_sample", "min", "max"])
        for stage in ("fp32", "int8_desktop"):
            for k in keys:
                v = np.array([r[k] for r in rows if r["stage"] == stage and k in r], dtype=float)
                if v.size == 0:
                    continue
                sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
                w.writerow([stage, k, len(v), f"{v.mean():.4f}", f"{sd:.4f}", f"{v.min():.4f}", f"{v.max():.4f}"])
    print(f"Wrote: {base}/seeds_results.csv, seeds_summary.csv")


if __name__ == "__main__":
    main()
