"""Baseline pada split test yang sama dengan model utama, untuk semua seed.

    python baselines.py

Baseline:
  majority      kelas terbanyak di train (batas bawah)
  feat_logreg   fitur statistik per kanal + regresi logistik
  feat_rf       fitur statistik per kanal + random forest
Tiap head (mechanism, severity) dilatih terpisah.

Output: results/baseline_results.csv, results/baseline_summary.csv
"""
import csv
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import head_metrics, load_config, load_dataset, provenance, results_dir


def features(X):
    """X: (N, L, C) -> fitur statistik + spektral sederhana per kanal."""
    f = [X.mean(1), X.std(1), X.min(1), X.max(1),
         np.percentile(X, 25, axis=1), np.percentile(X, 75, axis=1),
         np.abs(np.diff(X, axis=1)).mean(1),                     # rata-rata variasi
         ((X[:, 1:] * X[:, :-1]) < 0).mean(1)]                   # zero-crossing rate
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
    cfg = load_config()
    d = load_dataset(cfg)
    Ftr, Fte = features(d["train"]["X"]), features(d["test"]["X"])
    te = d["test"]
    rows = []
    for seed in cfg["seeds"]:
        # majority
        pm = np.full(len(te["y_mech"]), np.bincount(d["train"]["y_mech"]).argmax())
        ps = np.full(len(te["y_sev"]), np.bincount(d["train"]["y_sev"]).argmax())
        rows.append({"baseline": "majority", "seed": seed,
                     **head_metrics(cfg, te["y_mech"], pm, te["y_sev"], ps)})
        for name in ("feat_logreg", "feat_rf"):
            pm = make(name, seed).fit(Ftr, d["train"]["y_mech"]).predict(Fte)
            ps = make(name, seed).fit(Ftr, d["train"]["y_sev"]).predict(Fte)
            rows.append({"baseline": name, "seed": seed,
                         **head_metrics(cfg, te["y_mech"], pm, te["y_sev"], ps)})
            print(name, seed, rows[-1]["mech_macro_f1"], rows[-1]["sev_macro_f1"])

    base = results_dir(cfg)
    keys = [k for k in rows[0] if k not in ("baseline", "seed")]
    with open(os.path.join(base, "baseline_results.csv"), "w", newline="") as f:
        for k, v in provenance({"n_features": Ftr.shape[1]}).items():
            f.write(f"# {k}: {v}\n")
        w = csv.DictWriter(f, fieldnames=["baseline", "seed"] + keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(base, "baseline_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["baseline", "metric", "n", "mean", "std_sample"])
        for b in ("majority", "feat_logreg", "feat_rf"):
            for k in keys:
                v = np.array([r[k] for r in rows if r["baseline"] == b])
                w.writerow([b, k, len(v), f"{v.mean():.4f}", f"{v.std(ddof=1):.4f}"])
    print(f"Ditulis: {base}/baseline_results.csv, baseline_summary.csv")


if __name__ == "__main__":
    main()
