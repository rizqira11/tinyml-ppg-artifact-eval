"""Unit tests for common.py schema validation, label bounds, and hard-error subject leakage."""
import numpy as np
import pytest
import common


def _make_cfg(tmp_path, npz_path):
    return {
        "data_status": "TEST_UNIT",
        "dataset_path": str(npz_path),
        "results_dir": str(tmp_path / "results"),
        "input_channels": 2,
        "input_length": 16,
        "n_mechanism": 3,
        "n_severity": 2,
        "mechanism_names": ["m0", "m1", "m2"],
        "severity_names": ["s0", "s1"],
    }


def _save_npz(path, C=2, L=16, subj_train=(1, 2, 3), subj_val=(4, 5, 6), subj_test=(7, 8, 9),
              y_mech_test=(0, 1, 2), include_subjects=True):
    data = {}
    for split, subs, ym in (
        ("train", subj_train, (0, 1, 2)),
        ("val", subj_val, (0, 1, 2)),
        ("test", subj_test, y_mech_test),
    ):
        n = len(subs)
        data[f"X_{split}"] = np.zeros((n, C, L), dtype=np.float32)
        data[f"y_mech_{split}"] = np.array(ym, dtype=np.int64)
        data[f"y_sev_{split}"] = np.array([i % 2 for i in range(n)], dtype=np.int64)
        data[f"id_{split}"] = np.array([f"{split}_{i}" for i in range(n)])
        if include_subjects:
            data[f"subject_{split}"] = np.array(subs, dtype=np.int64)
    np.savez(path, **data)


def test_load_dataset_valid_disjoint(tmp_path):
    p = tmp_path / "ok.npz"
    _save_npz(p)
    d = common.load_dataset(_make_cfg(tmp_path, p))
    assert d["train"]["X"].shape == (3, 16, 2)


def test_deliberate_failure_subject_overlap_is_hard_error(tmp_path):
    """Reviewer 2 #2 & Reviewer 5 #3: subject overlap must raise ValueError, not just warn."""
    p = tmp_path / "leak.npz"
    _save_npz(p, subj_train=(1, 2, 3), subj_test=(1, 8, 9))
    with pytest.raises(ValueError, match="Subject leakage detected"):
        common.load_dataset(_make_cfg(tmp_path, p))


def test_deliberate_failure_negative_label(tmp_path):
    """Negative labels (e.g. -1) must raise ValueError."""
    p = tmp_path / "neg.npz"
    _save_npz(p, y_mech_test=(-1, 1, 2))
    with pytest.raises(ValueError, match="out of range"):
        common.load_dataset(_make_cfg(tmp_path, p))


def test_deliberate_failure_shape_mismatch(tmp_path):
    """Wrong channel/length schema (e.g. 3x8 instead of 2x16) must raise ValueError."""
    p = tmp_path / "badshape.npz"
    _save_npz(p, C=3, L=8)
    with pytest.raises(ValueError, match="input-schema mismatch"):
        common.load_dataset(_make_cfg(tmp_path, p))


def test_missing_subjects_reported_as_unchecked():
    splits = {
        "train": {"subject": np.array([-1, -1])},
        "val": {"subject": np.array([-1, -1])},
        "test": {"subject": np.array([-1, -1])},
    }
    info = common.inspect_subject_splits(splits)
    assert info["status"] == "unchecked"
    assert "could not be checked" in info["detail"]
