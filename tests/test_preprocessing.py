"""Automated pytest guardrails for Phase 2 preprocessed EEG outputs."""

import json

import numpy as np

from src.utils.paths import PATHS

PILOT_SUBJECT = "sub-08"


def test_preprocessed_shapes_and_dtypes() -> None:
    """Assert exact tensor shapes and dtypes for sub-08 train/val/test EEG."""
    sub_dir = PATHS.processed / PILOT_SUBJECT
    assert sub_dir.is_dir(), f"Missing processed directory: {sub_dir}"

    train_eeg = np.load(sub_dir / "train_eeg.npy", mmap_mode="r")
    val_eeg = np.load(sub_dir / "val_eeg.npy", mmap_mode="r")
    test_eeg = np.load(sub_dir / "test_eeg.npy", mmap_mode="r")

    assert train_eeg.shape == (14540, 4, 63, 200)
    assert train_eeg.dtype == np.float16

    assert val_eeg.shape == (2000, 4, 63, 200)
    assert val_eeg.dtype == np.float32

    assert test_eeg.shape == (200, 80, 63, 200)
    assert test_eeg.dtype == np.float32


def test_preprocessed_finite_values() -> None:
    """Assert zero NaN/Inf values in all preprocessed EEG arrays."""
    sub_dir = PATHS.processed / PILOT_SUBJECT
    for fname in ("train_eeg.npy", "val_eeg.npy", "test_eeg.npy", "pre_ica_sample.npy"):
        arr = np.load(sub_dir / fname, mmap_mode="r")
        assert np.all(np.isfinite(arr)), f"Non-finite values found in {fname}"


def test_channel_names_valid() -> None:
    """Assert 63 unique valid EEG channel names without stim."""
    sub_dir = PATHS.processed / PILOT_SUBJECT
    with (sub_dir / "ch_names.json").open("r", encoding="utf-8") as f:
        ch_names = json.load(f)

    assert len(ch_names) == 63
    assert len(set(ch_names)) == 63
    assert "stim" not in ch_names


def test_mvnn_whiteners_spd() -> None:
    """Assert finite symmetric positive-definite mvnn_whiteners.npz matrices."""
    sub_dir = PATHS.processed / PILOT_SUBJECT
    with np.load(sub_dir / "mvnn_whiteners.npz") as whiteners:
        assert len(whiteners.files) == 4
        for key in whiteners.files:
            mat = whiteners[key]
            assert mat.shape == (63, 63)
            assert np.all(np.isfinite(mat))
            assert np.allclose(mat, mat.T, atol=1e-6), f"{key} is not symmetric"
            eigvals = np.linalg.eigvalsh(mat)
            assert np.all(eigvals > 0.0), f"{key} is not positive-definite (min eig={eigvals.min()})"
