"""Build a strict subject-disjoint (N, 2, 1280) benchmark from the public Zenodo PPG+ACC corpus.

Public source corpus (Ref. [10]):
  Ramadhan, R., Akbar, I. A., & Samopa, F. (2026). A multimodal upper-arm photoplethysmography
  and accelerometry dataset across darker skin phototypes [Dataset].
  Zenodo. https://doi.org/10.5281/zenodo.24738593

Supports BOTH:
  1. The public Zenodo consolidated file `all_signals.parquet` (direct download from Zenodo):
       python prepare_zenodo_ppg.py --parquet /path/to/all_signals.parquet
     or placing `all_signals.parquet` inside `--raw-dir`.
  2. Per-subject raw CSV files (`sinyal_per_subyek/P*_sensor_raw.csv` or `S*_sensor_raw.csv`):
       python prepare_zenodo_ppg.py --raw-dir /path/to/zenodo_corpus

Channel layout (2 x 1280 at 128 Hz, 10 s non-overlapping windows):
  Channel 0: raw upper-arm PPG (ppg_raw_adc, linearly resampled from ~135 Hz to 128 Hz)
  Channel 1: dynamic triaxial accelerometer magnitude (sqrt(ax^2 + ay^2 + az^2) - 1.0 g, 128 Hz)

Dual-head labels derived from the public protocol table:
  Head 1 (mechanism, 12 classes): AL, BD, FE, FS, FT, PC, PS, RN, ST, SW, TS, WK
  Head 2 (coarse motion-intensity grouping of Head 1, 4 classes — deterministic mapping,
          not an independent severity annotation):
      0 = Non-motion        (AL, BD, PC, SW, TS)
      1 = Motion_light      (FT, WK)
      2 = Motion_moderate   (FE, PS, ST)
      3 = Motion_heavy      (FS, RN)

Subject split (strictly disjoint across 100 participants P001..P100 / S001..S100):
  train: 1..70  (70 subjects)
  val  : 71..85 (15 subjects)
  test : 86..100 (15 subjects)
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

from common import load_config, resolve_path

COND_ORDER = ["AL", "BD", "FE", "FS", "FT", "PC", "PS", "RN", "ST", "SW", "TS", "WK"]
COND_TO_MECH = {c: i for i, c in enumerate(COND_ORDER)}
COND_TO_SEV = {
    "AL": 0, "BD": 0, "PC": 0, "SW": 0, "TS": 0,  # Non-motion
    "FT": 1, "WK": 1,                              # Motion_light
    "FE": 2, "PS": 2, "ST": 2,                     # Motion_moderate
    "FS": 3, "RN": 3,                              # Motion_heavy
}

WIN_SEC = 10.0
TARGET_FS = 128
TARGET_LEN = 1280


def parse_subject_num(pid_str):
    m = re.search(r"(\d+)", str(pid_str))
    if not m:
        raise ValueError(f"Cannot parse numeric subject ID from {pid_str!r}")
    return int(m.group(1))


def resample_segment(t_rel, ppg, acc_mag, win_sec=WIN_SEC, target_len=TARGET_LEN):
    """Slice a continuous repetition recording into non-overlapping 10 s windows at 128 Hz."""
    if len(t_rel) < 50:
        return []
    t0 = t_rel[0]
    t_end = t_rel[-1]
    n_wins = int((t_end - t0) // win_sec)
    windows = []
    for k in range(n_wins):
        a = t0 + k * win_sec
        b = a + win_sec
        grid = np.linspace(a, b, target_len, endpoint=False)
        ch0 = np.interp(grid, t_rel, ppg).astype(np.float32)
        ch1 = np.interp(grid, t_rel, acc_mag).astype(np.float32)
        windows.append(np.stack([ch0, ch1], axis=0))  # (2, 1280)
    return windows


def split_of_subject(subj_num):
    if 1 <= subj_num <= 70:
        return "train"
    if 71 <= subj_num <= 85:
        return "val"
    return "test"


def _windows_from_groups(groups, subj_num, max_wins_per_rep=2):
    items = []
    for (cc, rep), (ts, ppgs, accs) in sorted(groups.items()):
        t_arr = np.asarray(ts, dtype=np.float64)
        p_arr = np.asarray(ppgs, dtype=np.float64)
        a_arr = np.asarray(accs, dtype=np.float64)
        order = np.argsort(t_arr)
        wins = resample_segment(t_arr[order], p_arr[order], a_arr[order])
        for wi, w in enumerate(wins[:max_wins_per_rep]):
            sid = f"P{subj_num:03d}_{cc}_R{rep}_W{wi}"
            items.append((w, COND_TO_MECH[cc], COND_TO_SEV[cc], sid, subj_num))
    return items


def process_subject_csv(path, subj_num, max_wins_per_rep=2):
    groups = defaultdict(lambda: ([], [], []))
    with open(path, encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            cc = row["condition_code"].strip()
            if cc not in COND_TO_MECH:
                continue
            rep = str(row["repetition_number"]).strip()
            t_rel = float(row["relative_time_s"])
            ppg = float(row["ppg_raw_adc"])
            ax = float(row["accel_x_g"])
            ay = float(row["accel_y_g"])
            az = float(row["accel_z_g"])
            acc_mag = float(np.sqrt(ax * ax + ay * ay + az * az) - 1.0)
            g = groups[(cc, rep)]
            g[0].append(t_rel)
            g[1].append(ppg)
            g[2].append(acc_mag)
    return _windows_from_groups(groups, subj_num, max_wins_per_rep=max_wins_per_rep)


def process_parquet(parquet_path, max_wins_per_rep=2):
    """Stream public Zenodo `all_signals.parquet` row-group by row-group to bound memory."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read all_signals.parquet. Install via `pip install pyarrow`."
        ) from exc

    needed_cols = [
        "participant_id", "condition_code", "repetition_number",
        "relative_time_s", "ppg_raw_adc", "accel_x_g", "accel_y_g", "accel_z_g",
    ]
    pf = pq.ParquetFile(parquet_path)
    avail = set(pf.schema_arrow.names)
    missing = [c for c in needed_cols if c not in avail]
    if missing:
        raise ValueError(f"Parquet file {parquet_path} missing required columns: {missing}")

    per_subj_groups = defaultdict(lambda: defaultdict(lambda: ([], [], [])))
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=needed_cols)
        pids = tbl["participant_id"].to_pylist()
        ccs = tbl["condition_code"].to_pylist()
        reps = tbl["repetition_number"].to_pylist()
        ts = tbl["relative_time_s"].to_numpy(zero_copy_only=False).astype(np.float64)
        ppgs = tbl["ppg_raw_adc"].to_numpy(zero_copy_only=False).astype(np.float64)
        ax = tbl["accel_x_g"].to_numpy(zero_copy_only=False).astype(np.float64)
        ay = tbl["accel_y_g"].to_numpy(zero_copy_only=False).astype(np.float64)
        az = tbl["accel_z_g"].to_numpy(zero_copy_only=False).astype(np.float64)
        acc_mags = np.sqrt(ax * ax + ay * ay + az * az) - 1.0

        for i, cc_raw in enumerate(ccs):
            cc = str(cc_raw).strip()
            if cc not in COND_TO_MECH:
                continue
            snum = parse_subject_num(pids[i])
            rep = str(reps[i]).strip()
            g = per_subj_groups[snum][(cc, rep)]
            g[0].append(float(ts[i]))
            g[1].append(float(ppgs[i]))
            g[2].append(float(acc_mags[i]))

    all_items = []
    for snum in sorted(per_subj_groups):
        all_items.extend(
            _windows_from_groups(per_subj_groups[snum], snum, max_wins_per_rep=max_wins_per_rep)
        )
    return all_items


def build_npz(items, out_path):
    buckets = {s: {"X": [], "y_mech": [], "y_sev": [], "id": [], "subject": []} for s in ("train", "val", "test")}
    for w, ym, ys, sid, snum in items:
        sp = split_of_subject(snum)
        b = buckets[sp]
        b["X"].append(w)
        b["y_mech"].append(ym)
        b["y_sev"].append(ys)
        b["id"].append(sid)
        b["subject"].append(snum)

    out = {}
    for sp in ("train", "val", "test"):
        b = buckets[sp]
        if not b["X"]:
            raise ValueError(f"Split '{sp}' is empty; verify participant IDs span train/val/test.")
        out[f"X_{sp}"] = np.stack(b["X"]).astype(np.float32)
        out[f"y_mech_{sp}"] = np.asarray(b["y_mech"], dtype=np.int64)
        out[f"y_sev_{sp}"] = np.asarray(b["y_sev"], dtype=np.int64)
        out[f"id_{sp}"] = np.asarray(b["id"])
        out[f"subject_{sp}"] = np.asarray(b["subject"], dtype=np.int64)
        print(f"{sp}: X={out[f'X_{sp}'].shape}, unique_subjects={len(np.unique(out[f'subject_{sp}']))}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, **out)
    print(f"Wrote: {out_path}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Prepare public Zenodo PPG+ACC corpus for tinyml_eval.")
    ap.add_argument("--parquet", default=None, help="Path to public Zenodo all_signals.parquet")
    ap.add_argument("--raw-dir", default=None, help="Directory containing all_signals.parquet or sinyal_per_subyek/*_sensor_raw.csv")
    ap.add_argument("--config", default="config_ZENODO_PPG.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-wins-per-rep", type=int, default=2)
    args = ap.parse_args()

    if not args.parquet and not args.raw_dir:
        ap.error("Provide either --parquet /path/to/all_signals.parquet or --raw-dir /path/to/zenodo_corpus")

    cfg = load_config(args.config)
    parquet_path = args.parquet
    if not parquet_path and args.raw_dir:
        cand = os.path.join(args.raw_dir, "all_signals.parquet")
        if os.path.isfile(cand):
            parquet_path = cand

    if parquet_path:
        print(f"Loading public Zenodo parquet: {parquet_path}")
        items = process_parquet(parquet_path, max_wins_per_rep=args.max_wins_per_rep)
    else:
        sig_dir = os.path.join(args.raw_dir, "sinyal_per_subyek")
        if not os.path.isdir(sig_dir):
            sig_dir = args.raw_dir
        files = sorted(
            glob.glob(os.path.join(sig_dir, "P*_sensor_raw.csv"))
            + glob.glob(os.path.join(sig_dir, "S*_sensor_raw.csv"))
        )
        if not files:
            raise FileNotFoundError(f"No all_signals.parquet or P*/S*_sensor_raw.csv found in {args.raw_dir}")
        items = []
        for fp in files:
            subj_num = parse_subject_num(os.path.basename(fp).split("_")[0])
            items.extend(process_subject_csv(fp, subj_num, max_wins_per_rep=args.max_wins_per_rep))

    out_path = resolve_path(args.out or cfg["dataset_path"])
    build_npz(items, out_path)


if __name__ == "__main__":
    main()
