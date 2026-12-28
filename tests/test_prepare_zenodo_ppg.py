"""Unit tests for prepare_zenodo_ppg.py against the public Zenodo all_signals.parquet schema."""
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
import prepare_zenodo_ppg as pzp


def _make_mini_parquet(path):
    """Create a mini parquet matching public Zenodo 10.5281/zenodo.24738593 all_signals.parquet."""
    rows = {
        "participant_id": [],
        "condition_code": [],
        "repetition_number": [],
        "relative_time_s": [],
        "ppg_raw_adc": [],
        "accel_x_g": [],
        "accel_y_g": [],
        "accel_z_g": [],
    }
    # Span train (P001), val (S071), and test (P086) to verify both P### and S### IDs
    t = np.linspace(0.0, 21.0, 21 * 135, endpoint=False)
    for pid, cc in [("P001", "AL"), ("P001", "WK"), ("S071", "FE"), ("P086", "RN")]:
        n = len(t)
        rows["participant_id"].extend([pid] * n)
        rows["condition_code"].extend([cc] * n)
        rows["repetition_number"].extend([1] * n)
        rows["relative_time_s"].extend(t.tolist())
        rows["ppg_raw_adc"].extend((1000.0 + 50.0 * np.sin(2 * np.pi * 1.2 * t)).tolist())
        rows["accel_x_g"].extend((0.05 * np.cos(t)).tolist())
        rows["accel_y_g"].extend((0.05 * np.sin(t)).tolist())
        rows["accel_z_g"].extend(np.ones(n).tolist())
    pq.write_table(pa.table(rows), path)


def test_prepare_zenodo_from_public_parquet_schema(tmp_path):
    pq_path = tmp_path / "all_signals.parquet"
    npz_path = tmp_path / "ZENODO_mini.npz"
    _make_mini_parquet(pq_path)

    items = pzp.process_parquet(str(pq_path), max_wins_per_rep=2)
    out = pzp.build_npz(items, str(npz_path))

    assert out["X_train"].shape == (4, 2, 1280)
    assert out["X_val"].shape == (2, 2, 1280)
    assert out["X_test"].shape == (2, 2, 1280)
    # Deterministic motion-intensity mapping check: RN -> Heavy (3), FE -> Moderate (2)
    assert np.all(out["y_mech_test"] == pzp.COND_TO_MECH["RN"])
    assert np.all(out["y_sev_test"] == 3)
    assert np.all(out["y_sev_val"] == 2)

    # Confirm strict subject-disjoint gate in common.load_dataset accepts the generated archive
    cfg = {
        "data_status": "public_real_zenodo",
        "dataset_path": str(npz_path),
        "results_dir": str(tmp_path / "res"),
        "input_channels": 2,
        "input_length": 1280,
        "n_mechanism": 12,
        "n_severity": 4,
    }
    loaded = common.load_dataset(cfg)
    assert loaded["train"]["X"].shape == (4, 1280, 2)
    assert loaded["test"]["X"].shape == (2, 1280, 2)


def test_prepare_zenodo_rejects_missing_columns(tmp_path):
    bad_pq = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"participant_id": ["P001"], "ppg_raw_adc": [1.0]}), bad_pq)
    with pytest.raises(ValueError, match="missing required columns"):
        pzp.process_parquet(str(bad_pq))
