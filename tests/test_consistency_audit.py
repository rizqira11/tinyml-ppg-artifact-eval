"""Integration and deliberate-failure tests for check_consistency.py."""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import check_consistency as cc
import common


def _build_full_synthetic_workspace(tmp_path, include_subjects=True, leak_subject=False,
                                    corrupt_int8_label=False, mismatch_truth=False,
                                    drop_seed1=False, low_agreement=False):
    cfg_path = tmp_path / "cfg.json"
    ds_path = tmp_path / "data.npz"
    res_dir = tmp_path / "results"
    cfg = {
        "data_status": "TEST_INTEGRATION",
        "dataset_path": str(ds_path),
        "results_dir": str(res_dir),
        "input_channels": 2,
        "input_length": 16,
        "n_mechanism": 3,
        "n_severity": 2,
        "mechanism_names": ["m0", "m1", "m2"],
        "severity_names": ["s0", "s1"],
        "seeds": [0, 1],
        "main_seed": 0,
        "mcu": {"name": "TEST_MCU", "cpu_hz": 25000000, "flash_bytes": 100000, "ram_bytes": 100000},
    }
    cfg_path.write_text(json.dumps(cfg))

    # Dataset
    n = 6
    ds = {}
    for split, subs in (
        ("train", [1, 1, 2, 2, 3, 3]),
        ("val", [4, 4, 5, 5, 6, 6]),
        ("test", [1 if leak_subject else 7, 7, 8, 8, 9, 9]),
    ):
        ds[f"X_{split}"] = np.zeros((n, 2, 16), dtype=np.float32)
        ds[f"y_mech_{split}"] = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
        ds[f"y_sev_{split}"] = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
        ds[f"id_{split}"] = np.array([f"SIM_{i:05d}" for i in range(n)])
        if include_subjects:
            ds[f"subject_{split}"] = np.array(subs, dtype=np.int64)
    np.savez(ds_path, **ds)

    split_test = {
        "id": ds["id_test"],
        "subject": ds["subject_test"] if include_subjects else np.full(n, -1),
        "y_mech": ds["y_mech_test"],
        "y_sev": ds["y_sev_test"],
    }
    prob_m = np.eye(3, dtype=np.float32)[split_test["y_mech"]]
    prob_s = np.eye(2, dtype=np.float32)[split_test["y_sev"]]
    q_m = (prob_m * 100 - 50).astype(np.int8)
    q_s = (prob_s * 100 - 50).astype(np.int8)

    # Write per-seed predictions
    for s in cfg["seeds"]:
        if drop_seed1 and s == 1:
            continue
        sdir = res_dir / f"seed_{s}"
        sdir.mkdir(parents=True, exist_ok=True)
        common.write_predictions(
            sdir / "test_predictions_fp32.csv", cfg, split_test, prob_m, prob_s,
            {"stage": "fp32_desktop", "seed": s, "input_shape": [16, 2]},
        )
        split_q8 = dict(split_test)
        if s == 0 and corrupt_int8_label:
            ym_bad = split_test["y_mech"].copy()
            ym_bad[0] = -1
            split_q8["y_mech"] = ym_bad
        elif s == 0 and mismatch_truth:
            ym_bad = split_test["y_mech"].copy()
            ym_bad[0] = 2
            split_q8["y_mech"] = ym_bad
        common.write_predictions(
            sdir / "test_predictions_int8_desktop.csv", cfg, split_q8, prob_m, prob_s,
            {"stage": "int8_desktop", "seed": s, "tflite_bytes": 1234},
            q_mech=q_m, q_sev=q_s,
        )

    # Seeds & baseline summaries
    with open(res_dir / "seeds_summary.csv", "w", newline="") as f:
        common.write_provenance(f, {"source_file": "seeds_results.csv"})
        w = csv.writer(f)
        w.writerow(["stage", "metric", "n", "mean", "std_sample", "min", "max"])
        for st in ("fp32", "int8_desktop"):
            for met in ("mech_macro_f1", "sev_macro_f1", "joint_accuracy"):
                w.writerow([st, met, 2, "1.0000", "0.0000", "1.0000", "1.0000"])
    with open(res_dir / "baseline_summary.csv", "w", newline="") as f:
        common.write_provenance(f, {"source_file": "baseline_results.csv"})
        w = csv.writer(f)
        w.writerow(["baseline", "metric", "n", "mean", "std_sample"])
        for b in ("majority", "feat_logreg", "feat_rf"):
            for met in ("mech_macro_f1", "sev_macro_f1", "joint_accuracy"):
                w.writerow([b, met, 2, "0.5000", "0.0000"])

    # MCU artifacts
    mcu = res_dir / "mcu"
    mcu.mkdir(parents=True, exist_ok=True)
    (mcu / "arena_log.txt").write_text(
        "# data_status: TEST_INTEGRATION\n"
        "ARENA,begin\nARENA,cpu_hz,25000000\nARENA,model_bytes,1234\n"
        "ARENA,arena_configured_bytes,4096\nARENA,arena_used_bytes,2048\n"
        "ARENA,input_dims,1x16x2\nARENA,output_mech_dims,1x3\nARENA,output_sev_dims,1x2\nARENA,end\n"
    )
    with open(mcu / "firmware_replay.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["sample_id", "y_mech", "y_sev", "pred_mech", "pred_sev"]
            + [f"q_mech_{i}" for i in range(3)]
            + [f"q_sev_{i}" for i in range(2)]
            + ["cycles_preprocess", "cycles_invoke", "cycles_postprocess", "cycles_feedback", "us_total"]
        )
        for i in range(n):
            pm = (int(split_test["y_mech"][i]) + 1) % 3 if (low_agreement and i == 0) else int(split_test["y_mech"][i])
            ps = int(split_test["y_sev"][i])
            w.writerow(
                [split_test["id"][i], int(split_test["y_mech"][i]), int(split_test["y_sev"][i]), pm, ps]
                + [int(x) for x in q_m[i]]
                + [int(x) for x in q_s[i]]
                + [100, 1000, 50, 10, "46.4"]
            )
    with open(mcu / "latency_per_stage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["platform", "mcu", "cpu_hz", "run", "stage", "cycles", "us"])
        for r in range(5):
            for st, c in (("preprocess", 100), ("invoke", 1000), ("postprocess", 50), ("feedback", 10)):
                w.writerow(["mcu", "TEST_MCU", 25000000, r, st, c, f"{c / 25:.2f}"])
    (mcu / "linker_summary.json").write_text(json.dumps({
        "flash_used_bytes": 10000,
        "ram_reserved_arena_static_stack_bytes": 8000,
        "ram_reserved_plus_heap_bytes": 9000,
        "ram_arena_used_plus_static_and_reserved_stack_bytes": 6000,
        "ram_peak_arena_used_static_stack_bytes": 6000,
    }))
    return cfg_path, res_dir


def test_full_pass_and_table2_generation(tmp_path):
    cfg_path, res_dir = _build_full_synthetic_workspace(tmp_path)
    cfg = common.load_config(str(cfg_path))
    out, rep, issues = cc.run_audit(cfg)
    assert rep.failed == 0
    assert rep.missing_count == 0
    assert issues == 0
    assert (res_dir / "table2_benchmark.md").exists()
    t2 = (res_dir / "table2_benchmark.md").read_text()
    assert "dual_head_cnn (FP32)" in t2
    assert "Per-seed scores" in t2


def test_deliberate_failure_negative_label_in_int8_csv(tmp_path):
    """Reviewer 2 #1: changing y_mech of a sample from 0 to -1 must FAIL audit and exit non-zero."""
    cfg_path, _ = _build_full_synthetic_workspace(tmp_path, corrupt_int8_label=True)
    proc = subprocess.run(
        [sys.executable, os.path.join(common.ROOT, "check_consistency.py"), "--config", str(cfg_path)],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "FAIL | int8 desktop: label bounds" in proc.stdout
    assert "FAIL | fp32 vs int8: ground-truth labels match" in proc.stdout


def test_deliberate_failure_ground_truth_mismatch_across_files(tmp_path):
    """Changing y_mech to another in-range value in one file must still FAIL cross-file comparison."""
    cfg_path, _ = _build_full_synthetic_workspace(tmp_path, mismatch_truth=True)
    cfg = common.load_config(str(cfg_path))
    _, rep, issues = cc.run_audit(cfg)
    assert rep.failed >= 1
    assert issues >= 1


def test_deliberate_failure_subject_overlap_in_audit(tmp_path):
    """Reviewer 2 #2: overlapping subject between train and test must FAIL audit."""
    cfg_path, _ = _build_full_synthetic_workspace(tmp_path, leak_subject=True)
    cfg = common.load_config(str(cfg_path))
    out, rep, _ = cc.run_audit(cfg)
    assert rep.failed >= 1
    assert "FAIL | dataset: subject split disjointness" in open(out).read()


def test_missing_subjects_marked_unchecked(tmp_path):
    """Reviewer 2 #2: when no subject IDs exist, report must state subject split could not be checked."""
    cfg_path, _ = _build_full_synthetic_workspace(tmp_path, include_subjects=False)
    cfg = common.load_config(str(cfg_path))
    out, _, _ = cc.run_audit(cfg)
    text = open(out).read()
    assert "UNCHECKED | dataset: subject split disjointness" in text
    assert "could not be checked" in text


def test_deliberate_failure_missing_per_seed_file(tmp_path):
    """Reviewer 2 #1: seeds_summary.csv alone cannot pass if seed_1 predictions are missing."""
    cfg_path, _ = _build_full_synthetic_workspace(tmp_path, drop_seed1=True)
    cfg = common.load_config(str(cfg_path))
    out, rep, _ = cc.run_audit(cfg)
    assert rep.failed >= 1
    assert "FAIL | per-seed files: all 2 seeds present" in open(out).read()


def test_deliberate_failure_low_mcu_agreement(tmp_path):
    """Agreement below 99% must fail check and exit non-zero."""
    cfg_path, _ = _build_full_synthetic_workspace(tmp_path, low_agreement=True)
    cfg = common.load_config(str(cfg_path))
    out, rep, _ = cc.run_audit(cfg)
    assert rep.failed >= 1
    assert "FAIL | firmware vs int8 desktop: per-head agreement" in open(out).read()
