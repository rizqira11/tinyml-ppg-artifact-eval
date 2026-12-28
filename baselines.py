"""Evaluate classical baselines on the exact same train/test splits as the dual-head CNN.

    python baselines.py [--config config_SIMULASI.json]

Baselines:
  majority      most frequent training class (lower bound)
  feat_logreg   32 per-channel statistical + FFT-band features + logistic regression
  feat_rf       32 per-channel statistical + FFT-band features + random forest (300 trees)

Outputs in <results_dir>/:
  baseline_results.csv   per-seed rows, provenance-stamped
  baseline_summary.csv   mean and sample SD across seeds, provenance-stamped
"""
import argparse
import csv
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import head_metrics, load_config, load_dataset, results_dir, write_provenance


def features(X):
    """Extract 16 time-domain + 16 spectral features across two channels (32 total for C=2)."""
    f = [
        X.mean(1),
        X.std(1),
        X.min(1),
        X.max(1),
        np.percentile(X, 25, axis=1),
        np.percentile(X, 75, axis=1),
        np.abs(np.diff(X, axis=1)).mean(1),
        ((X[:, 1:] * X[:, :-1]) < 0).mean(1),
    ]
    spec = np.abs(np.fft.rfft(X - X.mean(1, keepdims=True), axis=1))
    bands = np.array_split(spec, 8, axis=1)
    f += [b.mean(1) for b in bands]
    return np.concatenate(f, axis=1)


def make(name, seed):
    if name == "feat_logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    if name == "feat_rf":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = load_dataset(cfg)
    Ftr, Fte = features(d["train"]["X"]), features(d["test"]["X"])
    te = d["test"]
    rows = []
    for seed in cfg["seeds"]:
        pm = np.full(len(te["y_mech"]), np.bincount(d["train"]["y_mech"]).argmax())
        ps = np.full(len(te["y_sev"]), np.bincount(d["train"]["y_sev"]).argmax())
        rows.append({"baseline": "majority", "seed": seed, **head_metrics(cfg, te["y_mech"], pm, te["y_sev"], ps)})
        for name in ("feat_logreg", "feat_rf"):
            pm = make(name, seed).fit(Ftr, d["train"]["y_mech"]).predict(Fte)
            ps = make(name, seed).fit(Ftr, d["train"]["y_sev"]).predict(Fte)
            rows.append({"baseline": name, "seed": seed, **head_metrics(cfg, te["y_mech"], pm, te["y_sev"], ps)})
            print(name, seed, f"mech_f1={rows[-1]['mech_macro_f1']:.4f}", f"sev_f1={rows[-1]['sev_macro_f1']:.4f}")

    base = results_dir(cfg)
    keys = [k for k in rows[0] if k not in ("baseline", "seed")]
    meta = {"n_features": Ftr.shape[1], "seeds": cfg["seeds"], "dataset_path": cfg["dataset_path"]}

    with open(os.path.join(base, "baseline_results.csv"), "w", newline="", encoding="utf-8") as f:
        write_provenance(f, meta)
        w = csv.DictWriter(f, fieldnames=["baseline", "seed"] + keys)
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(base, "baseline_summary.csv"), "w", newline="", encoding="utf-8") as f:
        write_provenance(f, {**meta, "source_file": "baseline_results.csv"})
        w = csv.writer(f)
        w.writerow(["baseline", "metric", "n", "mean", "std_sample"])
        for b in ("majority", "feat_logreg", "feat_rf"):
            for k in keys:
                v = np.array([r[k] for r in rows if r["baseline"] == b], dtype=float)
                sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
                w.writerow([b, k, len(v), f"{v.mean():.4f}", f"{sd:.4f}"])
    print(f"Wrote: {base}/baseline_results.csv, baseline_summary.csv")


if __name__ == "__main__":
    main()
