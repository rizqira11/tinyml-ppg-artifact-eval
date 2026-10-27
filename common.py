"""Utilitas bersama: config, loader dataset, metrik, dan penulis CSV prediksi.

Hanya butuh numpy + stdlib agar bisa dipakai juga oleh skrip non-TensorFlow.
"""
import csv
import json
import os
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))


_DATA_STATUS = "unknown"


def load_config(path=None):
    """Urutan: argumen path, env TINYML_CONFIG, lalu config.json."""
    global _DATA_STATUS
    path = path or os.environ.get("TINYML_CONFIG") or os.path.join(ROOT, "config.json")
    with open(path if os.path.isabs(path) else os.path.join(ROOT, path)) as f:
        cfg = json.load(f)
    _DATA_STATUS = cfg.get("data_status", "unknown")
    assert len(cfg["mechanism_names"]) == cfg["n_mechanism"]
    assert len(cfg["severity_names"]) == cfg["n_severity"]
    return cfg


def results_dir(cfg, *parts):
    d = os.path.join(ROOT, cfg["results_dir"], *parts)
    os.makedirs(d, exist_ok=True)
    return d


def load_dataset(cfg):
    """Membaca dataset.npz dan memvalidasi bentuknya terhadap config.

    Kunci wajib untuk tiap split s in {train, val, test}:
      X_s        float32 (N, C, L)  -> C=input_channels, L=input_length (format naskah 2x1280)
      y_mech_s   int     (N,)       -> 0..n_mechanism-1
      y_sev_s    int     (N,)       -> 0..n_severity-1
    Opsional: id_s (N,) id sampel, subject_s (N,) id subjek (untuk cek kebocoran).
    Dikembalikan dalam format channels-last (N, L, C) untuk Conv1D.
    """
    path = os.path.join(ROOT, cfg["dataset_path"])
    z = np.load(path, allow_pickle=False)
    C, L = cfg["input_channels"], cfg["input_length"]
    out = {}
    for s in ("train", "val", "test"):
        X = z[f"X_{s}"].astype(np.float32)
        if X.shape[1:] != (C, L):
            raise ValueError(
                f"X_{s} berbentuk {X.shape[1:]}, config menuntut ({C}, {L}). "
                "Jangan lanjut: ini persis ketidaksesuaian 256x3 vs 2x1280.")
        ym, ys = z[f"y_mech_{s}"].astype(np.int64), z[f"y_sev_{s}"].astype(np.int64)
        _check_labels(ym, cfg["n_mechanism"], f"y_mech_{s}")
        _check_labels(ys, cfg["n_severity"], f"y_sev_{s}")
        n = len(X)
        ids = z[f"id_{s}"] if f"id_{s}" in z else np.arange(n)
        subj = z[f"subject_{s}"] if f"subject_{s}" in z else np.full(n, -1)
        out[s] = dict(X=np.transpose(X, (0, 2, 1)), y_mech=ym, y_sev=ys, id=ids, subject=subj)
    _check_subject_leak(out)
    return out


def _check_labels(y, n, name):
    u = np.unique(y)
    if u.min() < 0 or u.max() >= n:
        raise ValueError(f"{name}: label di luar 0..{n-1} (ditemukan {u.tolist()})")
    if len(u) != n:
        print(f"PERINGATAN: {name} hanya memuat {len(u)} dari {n} kelas: {u.tolist()}")


def _check_subject_leak(d):
    sets = {s: set(np.asarray(d[s]["subject"]).tolist()) - {-1} for s in d}
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        both = sets[a] & sets[b]
        if both:
            print(f"PERINGATAN: subjek muncul di {a} dan {b}: {sorted(both)[:10]}")


# ---------------------------------------------------------------- metrik

def confusion(y, p, n):
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (y, p), 1)
    return m


def metrics(y, p, n):
    cm = confusion(y, p, n)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(n), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(n), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n), where=(prec + rec) > 0)
    present = cm.sum(1) > 0
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_f1": float(f1[present].mean()),
        "balanced_accuracy": float(rec[present].mean()),
    }


def head_metrics(cfg, y_mech, p_mech, y_sev, p_sev):
    m = metrics(y_mech, p_mech, cfg["n_mechanism"])
    s = metrics(y_sev, p_sev, cfg["n_severity"])
    out = {f"mech_{k}": v for k, v in m.items()}
    out.update({f"sev_{k}": v for k, v in s.items()})
    out["joint_accuracy"] = float(np.mean((y_mech == p_mech) & (y_sev == p_sev)))
    return out


# ---------------------------------------------------------------- CSV

def prediction_header(cfg):
    return (["sample_id", "subject_id", "y_mech", "y_sev", "pred_mech", "pred_sev"]
            + [f"p_mech_{i}" for i in range(cfg["n_mechanism"])]
            + [f"p_sev_{i}" for i in range(cfg["n_severity"])])


def write_predictions(path, cfg, split, prob_mech, prob_sev, meta):
    """meta: dict tambahan yang ditulis sebagai baris komentar '#' di awal file."""
    assert prob_mech.shape[1] == cfg["n_mechanism"], prob_mech.shape
    assert prob_sev.shape[1] == cfg["n_severity"], prob_sev.shape
    pm, ps = prob_mech.argmax(1), prob_sev.argmax(1)
    with open(path, "w", newline="") as f:
        for k, v in provenance(meta).items():
            f.write(f"# {k}: {v}\n")
        w = csv.writer(f)
        w.writerow(prediction_header(cfg))
        for i in range(len(pm)):
            w.writerow([split["id"][i], split["subject"][i], split["y_mech"][i], split["y_sev"][i],
                        pm[i], ps[i]]
                       + [f"{x:.6f}" for x in prob_mech[i]] + [f"{x:.6f}" for x in prob_sev[i]])
    return pm, ps


def read_csv_rows(path):
    """Membaca CSV dengan baris komentar '#'. Mengembalikan (meta, header, rows)."""
    meta, lines = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                k, _, v = line[1:].partition(":")
                meta[k.strip()] = v.strip()
            elif line.strip():
                lines.append(line)
    r = list(csv.reader(lines))
    return meta, r[0], r[1:]


def provenance(extra=None):
    """Jejak asal-usul: kapan, di mesin apa, commit git berapa."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = "n/a"
    p = {"data_status": _DATA_STATUS,
         "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "host": platform.node(), "machine": platform.machine(), "git_commit": commit}
    p.update(extra or {})
    return p


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
