"""Shared utilities: configuration loading, strict dataset validation, metrics, and provenance CSV/JSON I/O.

Requires only NumPy and the Python standard library so non-TensorFlow audit scripts can import it.
"""
import csv
import json
import os
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
VERSION = "1.1.0"

_DATA_STATUS = "unknown"
_CONFIG_PATH = None


def load_config(path=None):
    """Load JSON configuration. Resolution order: explicit path, TINYML_CONFIG env var, config.json."""
    global _DATA_STATUS, _CONFIG_PATH
    raw_path = path or os.environ.get("TINYML_CONFIG") or os.path.join(ROOT, "config.json")
    resolved = raw_path if os.path.isabs(raw_path) else os.path.join(ROOT, raw_path)
    with open(resolved, encoding="utf-8") as f:
        cfg = json.load(f)
    _DATA_STATUS = cfg.get("data_status", "unknown")
    _CONFIG_PATH = resolved
    if len(cfg["mechanism_names"]) != cfg["n_mechanism"]:
        raise ValueError(
            f"mechanism_names length ({len(cfg['mechanism_names'])}) != n_mechanism ({cfg['n_mechanism']})"
        )
    if len(cfg["severity_names"]) != cfg["n_severity"]:
        raise ValueError(
            f"severity_names length ({len(cfg['severity_names'])}) != n_severity ({cfg['n_severity']})"
        )
    return cfg


def resolve_path(p):
    """Resolve a path relative to ROOT unless it is already absolute."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def rel_path(p):
    """Return a clean path relative to ROOT when possible."""
    try:
        r = os.path.relpath(p, ROOT)
        return r if not r.startswith("..") else p
    except ValueError:
        return p


def results_dir(cfg, *parts):
    d = os.path.join(resolve_path(cfg["results_dir"]), *parts)
    os.makedirs(d, exist_ok=True)
    return d


def _is_missing_subject(val):
    s = str(val).strip()
    return s in ("", "-1", "None", "none", "nan", "NaN")


def inspect_subject_splits(splits):
    """Inspect subject IDs across train/val/test splits.

    Returns a dict:
      - status: 'disjoint' | 'overlap' | 'unchecked'
      - overlaps: dict of 'a_b' -> sorted list of overlapping subject IDs
      - counts: dict of split -> number of valid unique subject IDs
      - detail: human-readable summary
    """
    sets = {}
    for s in ("train", "val", "test"):
        arr = np.asarray(splits[s]["subject"]).tolist()
        sets[s] = {str(v).strip() for v in arr if not _is_missing_subject(v)}

    counts = {s: len(sets[s]) for s in ("train", "val", "test")}
    missing_splits = [s for s in ("train", "val", "test") if counts[s] == 0]
    overlaps = {}
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        both = sorted(sets[a] & sets[b])
        if both:
            overlaps[f"{a}_{b}"] = both

    if overlaps:
        parts = [f"{k}={v[:10]}" for k, v in overlaps.items()]
        return {
            "status": "overlap",
            "overlaps": overlaps,
            "counts": counts,
            "detail": "Subject leakage detected across splits: " + "; ".join(parts),
        }
    if missing_splits:
        return {
            "status": "unchecked",
            "overlaps": {},
            "counts": counts,
            "detail": f"Subject split could not be checked (missing subject IDs in {missing_splits})",
        }
    return {
        "status": "disjoint",
        "overlaps": {},
        "counts": counts,
        "detail": f"Disjoint subjects: train={counts['train']}, val={counts['val']}, test={counts['test']}",
    }


def _check_labels(y, n, name):
    if y.size == 0:
        raise ValueError(f"{name}: empty label array")
    ymin, ymax = int(y.min()), int(y.max())
    if ymin < 0 or ymax >= n:
        raise ValueError(f"{name}: labels out of range 0..{n - 1} (found min={ymin}, max={ymax})")
    u = np.unique(y)
    if len(u) != n:
        print(f"WARNING: {name} contains {len(u)} of {n} expected classes: {u.tolist()}")


def _check_subject_leak(d):
    """Fail with ValueError if any subject appears in more than one split."""
    info = inspect_subject_splits(d)
    if info["status"] == "overlap":
        raise ValueError(info["detail"])
    if info["status"] == "unchecked":
        print(f"WARNING: {info['detail']}")
    return info


def load_dataset(cfg):
    """Read dataset .npz and strictly validate tensor shape, label bounds, and subject disjointness.

    Required keys for each split s in {train, val, test}:
      X_s        float32 (N, C, L)  -> C=input_channels, L=input_length (e.g. 2x1280)
      y_mech_s   int     (N,)       -> 0..n_mechanism-1
      y_sev_s    int     (N,)       -> 0..n_severity-1
    Optional keys:
      id_s       (N,) sample identifiers
      subject_s  (N,) subject identifiers (enforced disjoint when present)

    Returns splits with X transposed to channels-last (N, L, C) for Conv1D.
    """
    path = resolve_path(cfg["dataset_path"])
    z = np.load(path, allow_pickle=False)
    C, L = cfg["input_channels"], cfg["input_length"]
    out = {}
    for s in ("train", "val", "test"):
        X = z[f"X_{s}"].astype(np.float32)
        if X.ndim != 3 or X.shape[1:] != (C, L):
            raise ValueError(
                f"X_{s} has shape {X.shape}, expected (N, {C}, {L}). "
                "Refusing to continue due to input-schema mismatch."
            )
        ym = z[f"y_mech_{s}"].astype(np.int64)
        ys = z[f"y_sev_{s}"].astype(np.int64)
        if len(ym) != len(X) or len(ys) != len(X):
            raise ValueError(f"Length mismatch in split '{s}': X={len(X)}, y_mech={len(ym)}, y_sev={len(ys)}")
        _check_labels(ym, cfg["n_mechanism"], f"y_mech_{s}")
        _check_labels(ys, cfg["n_severity"], f"y_sev_{s}")
        n = len(X)
        ids = z[f"id_{s}"] if f"id_{s}" in z else np.arange(n)
        subj = z[f"subject_{s}"] if f"subject_{s}" in z else np.full(n, -1)
        out[s] = dict(X=np.transpose(X, (0, 2, 1)), y_mech=ym, y_sev=ys, id=ids, subject=subj)
    _check_subject_leak(out)
    return out


# ---------------------------------------------------------------- metrics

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


# ---------------------------------------------------------------- CSV / Provenance

def prediction_header(cfg, include_quantized=False):
    hdr = (
        ["sample_id", "subject_id", "y_mech", "y_sev", "pred_mech", "pred_sev"]
        + [f"p_mech_{i}" for i in range(cfg["n_mechanism"])]
        + [f"p_sev_{i}" for i in range(cfg["n_severity"])]
    )
    if include_quantized:
        hdr += [f"q_mech_{i}" for i in range(cfg["n_mechanism"])]
        hdr += [f"q_sev_{i}" for i in range(cfg["n_severity"])]
    return hdr


def write_provenance(f, extra=None):
    for k, v in provenance(extra).items():
        f.write(f"# {k}: {v}\n")


def write_predictions(path, cfg, split, prob_mech, prob_sev, meta, q_mech=None, q_sev=None):
    """Write predictions CSV with '#' provenance header. Optionally stores quantized INT8 output scores."""
    assert prob_mech.shape[1] == cfg["n_mechanism"], prob_mech.shape
    assert prob_sev.shape[1] == cfg["n_severity"], prob_sev.shape
    has_q = q_mech is not None and q_sev is not None
    if has_q:
        assert q_mech.shape == prob_mech.shape
        assert q_sev.shape == prob_sev.shape
    pm, ps = prob_mech.argmax(1), prob_sev.argmax(1)
    with open(path, "w", newline="", encoding="utf-8") as f:
        write_provenance(f, meta)
        w = csv.writer(f)
        w.writerow(prediction_header(cfg, include_quantized=has_q))
        for i in range(len(pm)):
            row = (
                [split["id"][i], split["subject"][i], split["y_mech"][i], split["y_sev"][i], pm[i], ps[i]]
                + [f"{x:.6f}" for x in prob_mech[i]]
                + [f"{x:.6f}" for x in prob_sev[i]]
            )
            if has_q:
                row += [int(x) for x in q_mech[i]] + [int(x) for x in q_sev[i]]
            w.writerow(row)
    return pm, ps


def read_csv_rows(path):
    """Read a CSV file with leading '#' provenance comment lines. Returns (meta, header, rows)."""
    meta, lines = {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                k, _, v = line[1:].partition(":")
                meta[k.strip()] = v.strip()
            elif line.strip():
                lines.append(line)
    r = list(csv.reader(lines))
    return meta, r[0], r[1:]


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "n/a"


def provenance(extra=None):
    """Return provenance metadata stamped onto every generated evidence file."""
    p = {
        "pipeline_version": VERSION,
        "data_status": _DATA_STATUS,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "machine": platform.machine(),
        "git_commit": git_commit(),
    }
    p.update(extra or {})
    return p


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
