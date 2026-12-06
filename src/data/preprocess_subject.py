"""Phase 2 & 5: Reusable 63-channel raw EEG preprocessing CLI."""

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from sklearn.covariance import LedoitWolf

from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed

NUM_TRAIN_REPS = 4
NUM_TEST_REPS = 80
PRE_ICA_TOTAL_MAX = 500
N_CHANNELS = 63
N_TIMES = 200


def _load_splits() -> Dict[str, Any]:
    if not PATHS.splits.is_file():
        raise FileNotFoundError(
            f"Missing {PATHS.splits}. Run `python -m src.data.make_splits` first."
        )
    with PATHS.splits.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_raw_recording(
    npy_path: Path,
    sfreq_expected: float,
) -> Tuple[mne.io.RawArray, np.ndarray, List[str]]:
    """Load raw EEG dict, separate 63 EEG channels from stim, and wrap in RawArray."""
    obj = np.load(npy_path, allow_pickle=True)
    d = obj.item() if isinstance(obj, np.ndarray) and obj.ndim == 0 else dict(obj)

    ch_names: List[str] = [str(c) for c in d["ch_names"]]
    ch_types: List[str] = [str(t) for t in d["ch_types"]]
    sfreq = float(d["sfreq"])
    if abs(sfreq - sfreq_expected) > 1e-3:
        raise ValueError(f"Expected sfreq={sfreq_expected}, got {sfreq} in {npy_path}")

    raw_data = np.asarray(d["raw_eeg_data"], dtype=np.float64)
    eeg_idx = [i for i, t in enumerate(ch_types) if t == "eeg"]
    stim_idx = [i for i, t in enumerate(ch_types) if t != "eeg"]

    if len(eeg_idx) != N_CHANNELS:
        raise ValueError(f"Expected {N_CHANNELS} EEG channels, found {len(eeg_idx)} in {npy_path}")
    if len(stim_idx) != 1:
        raise ValueError(f"Expected 1 stim channel, found {len(stim_idx)} in {npy_path}")

    eeg_names = [ch_names[i] for i in eeg_idx]
    eeg_data = raw_data[eeg_idx].copy()
    stim_data = raw_data[stim_idx[0]].copy()

    # Convert microvolts to Volts if raw EEG std exceeds 1e-2 V.
    if float(np.std(eeg_data)) > 1e-2:
        eeg_data *= 1e-6

    info = mne.create_info(ch_names=eeg_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(eeg_data, info, verbose=False)
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="raise", verbose=False)
    return raw, stim_data, eeg_names


def _filter_interpolate_car(
    raw: mne.io.RawArray,
    cfg: Dict[str, Any],
    forced_bads: Optional[List[str]] = None,
    n_jobs: int = 1,
) -> Tuple[mne.io.RawArray, List[str]]:
    """Apply notch, zero-phase FIR bandpass, bad-channel interpolation, and CAR."""
    notch_freqs = [float(f) for f in cfg["notch_freqs"]]
    l_freq, h_freq = float(cfg["bandpass"][0]), float(cfg["bandpass"][1])

    raw.notch_filter(freqs=notch_freqs, n_jobs=n_jobs, verbose=False)
    raw.filter(l_freq=l_freq, h_freq=h_freq, method="fir", phase="zero", n_jobs=n_jobs, verbose=False)

    if forced_bads is None:
        data = raw.get_data()
        ch_stds = np.std(data, axis=1)
        med_std = float(np.median(ch_stds))
        high_thr = float(cfg["bad_ch_high_factor"]) * med_std
        low_thr = float(cfg["bad_ch_low_factor"]) * med_std
        bad_chs = [
            raw.ch_names[i]
            for i, s in enumerate(ch_stds)
            if (s > high_thr or s < low_thr)
        ]
    else:
        bad_chs = list(forced_bads)

    if bad_chs:
        raw.info["bads"] = bad_chs
        raw.interpolate_bads(reset_bads=True, mode="accurate", verbose=False)

    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw, bad_chs


def _fit_and_select_ica(
    raw_train: mne.io.RawArray,
    cfg: Dict[str, Any],
    fig_path: Path,
) -> Tuple[mne.preprocessing.ICA, List[int], Dict[str, float]]:
    """Fit FastICA on a 1 Hz high-passed copy and auto-select 1..ica_max_exclude blink ICs."""
    n_components = int(cfg["ica_n_components"])
    max_exclude = int(cfg["ica_max_exclude"])
    seed = int(cfg["seed"])

    raw_hp = raw_train.copy().filter(l_freq=1.0, h_freq=None, method="fir", phase="zero", verbose=False)
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        method="fastica",
        random_state=seed,
        max_iter="auto",
    )
    # Decimate 5x (1000 -> 200 Hz) for FastICA stability & speed on >1.2M samples.
    ica.fit(raw_hp, decim=5, verbose=False)

    frontal_chs = [ch for ch in ("Fp1", "Fp2") if ch in raw_hp.ch_names]
    if not frontal_chs:
        raise ValueError("Neither Fp1 nor Fp2 found for blink ICA identification.")

    # Compute per-IC absolute Pearson correlation with Fp1/Fp2 and use find_bads_eog.
    sources = ica.get_sources(raw_hp).get_data()  # (n_components, T)
    frontal_data = raw_hp.get_data(picks=frontal_chs)  # (n_frontal, T)

    ic_scores: Dict[int, float] = {}
    for k in range(n_components):
        src = sources[k]
        src_std = float(np.std(src))
        best_r = 0.0
        if src_std > 1e-12:
            src_z = (src - np.mean(src)) / src_std
            for f_row in frontal_data:
                f_std = float(np.std(f_row))
                if f_std > 1e-12:
                    f_z = (f_row - np.mean(f_row)) / f_std
                    r = abs(float(np.mean(src_z * f_z)))
                    if r > best_r:
                        best_r = r
        ic_scores[k] = best_r

    eog_indices, _ = ica.find_bads_eog(raw_hp, ch_name=frontal_chs, verbose=False)
    ranked_ics = sorted(range(n_components), key=lambda k: ic_scores[k], reverse=True)

    # Combine MNE EOG detections ranked by frontal correlation, capped to [1, max_exclude].
    eog_ranked = [idx for idx in ranked_ics if idx in set(eog_indices)]
    if not eog_ranked:
        eog_ranked = ranked_ics[:1]
    excluded = sorted(eog_ranked[:max_exclude])
    ica.exclude = excluded

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    figs = ica.plot_components(picks=range(n_components), show=False)
    fig = figs[0] if isinstance(figs, list) else figs
    fig.suptitle(
        f"{fig_path.stem} | excluded={excluded} | max|r|={ic_scores[excluded[0]]:.3f}",
        fontsize=10,
    )
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    score_summary = {str(k): round(ic_scores[k], 4) for k in excluded}
    del raw_hp, sources, frontal_data
    return ica, excluded, score_summary


def _extract_epochs(
    raw: mne.io.RawArray,
    stim_data: np.ndarray,
    cfg: Dict[str, Any],
    apply_baseline: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Epoch around non-catch triggers, optionally baseline-correct, and resample to 200 Hz."""
    catch_code = int(cfg["catch_event_code"])
    nz_pos = np.flatnonzero(stim_data)
    codes = stim_data[nz_pos].astype(np.int64)
    keep = codes != catch_code
    nz_pos = nz_pos[keep]
    codes = codes[keep]

    events = np.column_stack([nz_pos, np.zeros_like(nz_pos), codes]).astype(np.int64)
    baseline = (float(cfg["baseline"][0]), float(cfg["baseline"][1])) if apply_baseline else None

    epochs = mne.Epochs(
        raw,
        events,
        event_id=None,
        tmin=float(cfg["tmin"]),
        tmax=float(cfg["tmax"]),
        baseline=baseline,
        preload=True,
        verbose=False,
    )
    epochs.resample(float(cfg["sfreq_target"]), verbose=False)
    data = epochs.get_data(copy=False)[:, :, :N_TIMES]
    if data.shape[1:] != (N_CHANNELS, N_TIMES):
        raise ValueError(f"Unexpected epoch shape {data.shape}; expected (N, {N_CHANNELS}, {N_TIMES}).")
    out_codes = epochs.events[:, 2].astype(np.int64)
    return data, out_codes


def _fit_mvnn_whitener(
    train_epochs: np.ndarray,
    eig_floor: float,
) -> np.ndarray:
    """Fit Ledoit-Wolf spatial covariance across training-only epochs and return Sigma^(-1/2)."""
    if train_epochs.ndim != 3 or train_epochs.shape[1] != N_CHANNELS:
        raise ValueError(f"Expected (N, {N_CHANNELS}, T) for MVNN fit, got {train_epochs.shape}")

    n_times = train_epochs.shape[2]
    sigma = np.zeros((N_CHANNELS, N_CHANNELS), dtype=np.float64)
    lw = LedoitWolf(assume_centered=False)
    for t in range(n_times):
        lw.fit(train_epochs[:, :, t])
        sigma += lw.covariance_
    sigma /= float(n_times)
    sigma = 0.5 * (sigma + sigma.T)

    eigvals, eigvecs = np.linalg.eigh(sigma)
    # Scale the eigenvalue floor relative to the largest eigenvalue so rank-deficient
    # null modes (after CAR/interpolation/ICA) are clamped regardless of Volt vs uV units.
    rel_floor = eig_floor * max(float(np.max(eigvals)), 1e-30)
    eigvals_safe = np.maximum(eigvals, rel_floor)
    whitener = (eigvecs * (eigvals_safe ** -0.5)) @ eigvecs.T
    whitener = 0.5 * (whitener + whitener.T)
    return whitener


def _apply_mvnn(epochs: np.ndarray, whitener: np.ndarray) -> np.ndarray:
    """Apply (63, 63) whitening matrix to (N, 63, T) epochs."""
    return np.einsum("ij,njt->nit", whitener, epochs, optimize=True)


def _select_high_frontal_variance_epochs(
    pre_ica_epochs: np.ndarray,
    ch_names: Sequence[str],
    max_keep: int,
) -> np.ndarray:
    """Select up to `max_keep` pre-ICA epochs with highest frontal variance (blink preservation)."""
    frontal_idx = [i for i, ch in enumerate(ch_names) if ch in ("Fp1", "Fp2")]
    if not frontal_idx:
        frontal_idx = [0]
    frontal_var = np.var(pre_ica_epochs[:, frontal_idx, :], axis=(1, 2))
    n_keep = min(max_keep, len(pre_ica_epochs))
    top_idx = np.argsort(frontal_var)[-n_keep:][::-1]
    return pre_ica_epochs[top_idx].astype(np.float32)


def _init_split_buffers(
    n_train: int,
    n_val: int,
    n_test: int,
) -> Dict[str, Any]:
    return {
        "train": np.zeros((n_train, NUM_TRAIN_REPS, N_CHANNELS, N_TIMES), dtype=np.float16),
        "val": np.zeros((n_val, NUM_TRAIN_REPS, N_CHANNELS, N_TIMES), dtype=np.float32),
        "test": np.zeros((n_test, NUM_TEST_REPS, N_CHANNELS, N_TIMES), dtype=np.float32),
        "train_counts": np.zeros(n_train, dtype=np.int32),
        "val_counts": np.zeros(n_val, dtype=np.int32),
        "test_counts": np.zeros(n_test, dtype=np.int32),
    }


def _fill_split_epochs(
    buffers: Dict[str, Any],
    epochs_data: np.ndarray,
    codes_1idx: np.ndarray,
    train_idx_to_pos: Dict[int, int],
    val_idx_to_pos: Dict[int, int],
    test_idx_to_pos: Dict[int, int],
    is_test_recording: bool,
    save_train: bool = True,
) -> Tuple[int, int, int]:
    """Place session epochs into `splits.json` order; returns (train_added, val_added, test_added)."""
    tr_added = va_added = te_added = 0
    zero_based = codes_1idx - 1

    if not is_test_recording:
        for ep_i, img_idx in enumerate(zero_based.tolist()):
            if save_train and img_idx in train_idx_to_pos:
                pos = train_idx_to_pos[img_idx]
                rep = int(buffers["train_counts"][pos])
                if rep < NUM_TRAIN_REPS:
                    buffers["train"][pos, rep] = epochs_data[ep_i].astype(np.float16)
                    buffers["train_counts"][pos] += 1
                    tr_added += 1
            elif img_idx in val_idx_to_pos:
                pos = val_idx_to_pos[img_idx]
                rep = int(buffers["val_counts"][pos])
                if rep < NUM_TRAIN_REPS:
                    buffers["val"][pos, rep] = epochs_data[ep_i].astype(np.float32)
                    buffers["val_counts"][pos] += 1
                    va_added += 1
    else:
        for ep_i, img_idx in enumerate(zero_based.tolist()):
            if img_idx in test_idx_to_pos:
                pos = test_idx_to_pos[img_idx]
                rep = int(buffers["test_counts"][pos])
                if rep < NUM_TEST_REPS:
                    buffers["test"][pos, rep] = epochs_data[ep_i].astype(np.float32)
                    buffers["test_counts"][pos] += 1
                    te_added += 1

    return tr_added, va_added, te_added


def preprocess_subject(subject: str, save_audit_variants: bool = False) -> Dict[str, Any]:
    """Run full 4-session EEG preprocessing pipeline for a single subject."""
    cfg = load_config("preprocess.yaml")
    set_seed(int(cfg["seed"]))

    raw_sub_dir = PATHS.raw_scratch / subject
    if not raw_sub_dir.is_dir():
        raise FileNotFoundError(f"Raw subject directory not found: {raw_sub_dir}")

    sessions = sorted(p.name for p in raw_sub_dir.iterdir() if p.is_dir() and p.name.startswith("ses-"))
    if len(sessions) != 4:
        raise ValueError(f"Expected 4 sessions under {raw_sub_dir}, found {sessions}")

    splits = _load_splits()
    train_indices = [int(i) for i in splits["train"]["indices"]]
    val_indices = [int(i) for i in splits["val"]["indices"]]
    test_indices = [int(i) for i in splits["test"]["indices"]]

    train_idx_set = set(train_indices)
    train_idx_to_pos = {img_idx: pos for pos, img_idx in enumerate(train_indices)}
    val_idx_to_pos = {img_idx: pos for pos, img_idx in enumerate(val_indices)}
    test_idx_to_pos = {img_idx: pos for pos, img_idx in enumerate(test_indices)}

    main_buf = _init_split_buffers(len(train_indices), len(val_indices), len(test_indices))
    audit_bufs: Dict[str, Dict[str, Any]] = {}
    if save_audit_variants:
        for variant in ("no_mvnn", "no_ica", "no_baseline"):
            audit_bufs[variant] = {
                "val": np.zeros((len(val_indices), NUM_TRAIN_REPS, N_CHANNELS, N_TIMES), dtype=np.float32),
                "test": np.zeros((len(test_indices), NUM_TEST_REPS, N_CHANNELS, N_TIMES), dtype=np.float32),
                "val_counts": np.zeros(len(val_indices), dtype=np.int32),
                "test_counts": np.zeros(len(test_indices), dtype=np.int32),
            }

    mvnn_whiteners: Dict[str, np.ndarray] = {}
    pre_ica_chunks: List[np.ndarray] = []
    per_session_qc: Dict[str, Any] = {}
    canonical_ch_names: Optional[List[str]] = None

    sfreq_raw = float(cfg["sfreq_raw"])
    eig_floor = float(cfg["mvnn_eig_floor"])
    per_ses_pre_ica_cap = PRE_ICA_TOTAL_MAX // len(sessions)

    for ses in sessions:
        print(f"[{subject}] Processing {ses}...")
        ses_dir = raw_sub_dir / ses

        raw_train, stim_train, ch_names = _load_raw_recording(
            ses_dir / "raw_eeg_training.npy", sfreq_raw
        )
        if canonical_ch_names is None:
            canonical_ch_names = ch_names
        elif ch_names != canonical_ch_names:
            raise ValueError(f"Channel mismatch in {ses}: {ch_names} != {canonical_ch_names}")

        raw_train, bad_chs_train = _filter_interpolate_car(raw_train, cfg)

        raw_test, stim_test, ch_names_test = _load_raw_recording(
            ses_dir / "raw_eeg_test.npy", sfreq_raw
        )
        if ch_names_test != canonical_ch_names:
            raise ValueError(f"Test channel mismatch in {ses}")
        raw_test, bad_chs_test = _filter_interpolate_car(raw_test, cfg, forced_bads=bad_chs_train)

        # Fit ICA strictly on 1 Hz high-passed training recording.
        fig_path = PATHS.figures / f"{subject}_{ses}_ica.png"
        ica, excluded_ics, ic_scores = _fit_and_select_ica(raw_train, cfg, fig_path)

        # Pre-ICA branch (preserved blink epochs).
        ep_pre_train, codes_pre_train = _extract_epochs(raw_train, stim_train, cfg, apply_baseline=True)
        pre_ica_sel = _select_high_frontal_variance_epochs(ep_pre_train, ch_names, per_ses_pre_ica_cap)

        if save_audit_variants:
            ep_pre_test, codes_pre_test = _extract_epochs(raw_test, stim_test, cfg, apply_baseline=True)
            train_mask_pre = np.array([(int(c) - 1) in train_idx_set for c in codes_pre_train])
            w_no_ica = _fit_mvnn_whitener(ep_pre_train[train_mask_pre], eig_floor)
            ep_no_ica_tr = _apply_mvnn(ep_pre_train, w_no_ica)
            ep_no_ica_te = _apply_mvnn(ep_pre_test, w_no_ica)
            _fill_split_epochs(
                audit_bufs["no_ica"], ep_no_ica_tr, codes_pre_train,
                train_idx_to_pos, val_idx_to_pos, test_idx_to_pos,
                is_test_recording=False, save_train=False,
            )
            _fill_split_epochs(
                audit_bufs["no_ica"], ep_no_ica_te, codes_pre_test,
                train_idx_to_pos, val_idx_to_pos, test_idx_to_pos,
                is_test_recording=True, save_train=False,
            )
            del ep_pre_test, ep_no_ica_tr, ep_no_ica_te

        # Apply ICA to training and test recordings (modify copies so raw_train can be freed).
        ica.apply(raw_train, verbose=False)
        ica.apply(raw_test, verbose=False)

        if save_audit_variants:
            ep_nb_tr, codes_nb_tr = _extract_epochs(raw_train, stim_train, cfg, apply_baseline=False)
            ep_nb_te, codes_nb_te = _extract_epochs(raw_test, stim_test, cfg, apply_baseline=False)
            train_mask_nb = np.array([(int(c) - 1) in train_idx_set for c in codes_nb_tr])
            w_no_base = _fit_mvnn_whitener(ep_nb_tr[train_mask_nb], eig_floor)
            ep_nb_tr_w = _apply_mvnn(ep_nb_tr, w_no_base)
            ep_nb_te_w = _apply_mvnn(ep_nb_te, w_no_base)
            _fill_split_epochs(
                audit_bufs["no_baseline"], ep_nb_tr_w, codes_nb_tr,
                train_idx_to_pos, val_idx_to_pos, test_idx_to_pos,
                is_test_recording=False, save_train=False,
            )
            _fill_split_epochs(
                audit_bufs["no_baseline"], ep_nb_te_w, codes_nb_te,
                train_idx_to_pos, val_idx_to_pos, test_idx_to_pos,
                is_test_recording=True, save_train=False,
            )
            del ep_nb_tr, ep_nb_te, ep_nb_tr_w, ep_nb_te_w

        # Main ICA + baseline-corrected epochs.
        ep_train, codes_train = _extract_epochs(raw_train, stim_train, cfg, apply_baseline=True)
        ep_test, codes_test = _extract_epochs(raw_test, stim_test, cfg, apply_baseline=True)
        del raw_train, raw_test
        gc.collect()

        if save_audit_variants:
            _fill_split_epochs(
                audit_bufs["no_mvnn"], ep_train, codes_train,
                train_idx_to_pos, val_idx_to_pos, test_idx_to_pos,
                is_test_recording=False, save_train=False,
            )
            _fill_split_epochs(
                audit_bufs["no_mvnn"], ep_test, codes_test,
                train_idx_to_pos, val_idx_to_pos, test_idx_to_pos,
                is_test_recording=True, save_train=False,
            )

        # Training-only MVNN fit strictly on epochs belonging to the 1,454 training concepts.
        train_only_mask = np.array([(int(c) - 1) in train_idx_set for c in codes_train])
        n_mvnn_fit = int(np.sum(train_only_mask))
        whitener = _fit_mvnn_whitener(ep_train[train_only_mask], eig_floor)
        mvnn_whiteners[ses] = whitener.astype(np.float64)

        # Whiten pre-ICA blink sample with same session whitener to match channel scaling.
        pre_ica_chunks.append(_apply_mvnn(pre_ica_sel, whitener).astype(np.float32))
        del ep_pre_train, pre_ica_sel

        ep_train_w = _apply_mvnn(ep_train, whitener)
        ep_test_w = _apply_mvnn(ep_test, whitener)
        del ep_train, ep_test

        tr_n, va_n, _ = _fill_split_epochs(
            main_buf, ep_train_w, codes_train,
            train_idx_to_pos, val_idx_to_pos, test_idx_to_pos,
            is_test_recording=False, save_train=True,
        )
        _, _, te_n = _fill_split_epochs(
            main_buf, ep_test_w, codes_test,
            train_idx_to_pos, val_idx_to_pos, test_idx_to_pos,
            is_test_recording=True, save_train=True,
        )
        del ep_train_w, ep_test_w
        gc.collect()

        per_session_qc[ses] = {
            "bad_channels": bad_chs_train,
            "excluded_ica_components": excluded_ics,
            "excluded_ica_frontal_corr": ic_scores,
            "ica_figure": str(fig_path.relative_to(PATHS.root).as_posix()),
            "mvnn_fit_epochs": n_mvnn_fit,
            "train_epochs_placed": tr_n,
            "val_epochs_placed": va_n,
            "test_epochs_placed": te_n,
        }

    # Verify complete repetition coverage across all splits.
    if not np.all(main_buf["train_counts"] >= NUM_TRAIN_REPS):
        missing = int(np.sum(main_buf["train_counts"] < NUM_TRAIN_REPS))
        raise RuntimeError(f"{missing} train images had < {NUM_TRAIN_REPS} epochs.")
    if not np.all(main_buf["val_counts"] >= NUM_TRAIN_REPS):
        missing = int(np.sum(main_buf["val_counts"] < NUM_TRAIN_REPS))
        raise RuntimeError(f"{missing} val images had < {NUM_TRAIN_REPS} epochs.")
    if not np.all(main_buf["test_counts"] >= NUM_TEST_REPS):
        missing = int(np.sum(main_buf["test_counts"] < NUM_TEST_REPS))
        raise RuntimeError(f"{missing} test images had < {NUM_TEST_REPS} epochs.")

    out_dir = PATHS.subject_dir(subject)
    train_arr = main_buf["train"]
    val_arr = main_buf["val"]
    test_arr = main_buf["test"]
    pre_ica_arr = np.concatenate(pre_ica_chunks, axis=0).astype(np.float32)[:PRE_ICA_TOTAL_MAX]

    for arr_name, arr in (
        ("train_eeg", train_arr),
        ("val_eeg", val_arr),
        ("test_eeg", test_arr),
        ("pre_ica_sample", pre_ica_arr),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in {arr_name} for {subject}!")

    np.save(out_dir / "train_eeg.npy", train_arr)
    np.save(out_dir / "val_eeg.npy", val_arr)
    np.save(out_dir / "test_eeg.npy", test_arr)
    np.save(out_dir / "pre_ica_sample.npy", pre_ica_arr)
    np.savez(out_dir / "mvnn_whiteners.npz", **mvnn_whiteners)

    with (out_dir / "ch_names.json").open("w", encoding="utf-8") as f:
        json.dump(canonical_ch_names, f, indent=2)

    if save_audit_variants:
        audit_root = out_dir / "audit_variants"
        for variant, vbuf in audit_bufs.items():
            vdir = audit_root / variant
            vdir.mkdir(parents=True, exist_ok=True)
            np.save(vdir / "val_eeg.npy", vbuf["val"])
            np.save(vdir / "test_eeg.npy", vbuf["test"])

    qc_summary = {
        "subject": subject,
        "ch_names": canonical_ch_names,
        "shapes": {
            "train_eeg": list(train_arr.shape),
            "val_eeg": list(val_arr.shape),
            "test_eeg": list(test_arr.shape),
            "pre_ica_sample": list(pre_ica_arr.shape),
        },
        "dtypes": {
            "train_eeg": str(train_arr.dtype),
            "val_eeg": str(val_arr.dtype),
            "test_eeg": str(test_arr.dtype),
            "pre_ica_sample": str(pre_ica_arr.dtype),
        },
        "stats": {
            "train_min": float(np.min(train_arr)),
            "train_max": float(np.max(train_arr)),
            "val_min": float(np.min(val_arr)),
            "val_max": float(np.max(val_arr)),
            "test_min": float(np.min(test_arr)),
            "test_max": float(np.max(test_arr)),
            "nan_count": int(
                np.isnan(train_arr).sum() + np.isnan(val_arr).sum() + np.isnan(test_arr).sum()
            ),
            "inf_count": int(
                np.isinf(train_arr).sum() + np.isinf(val_arr).sum() + np.isinf(test_arr).sum()
            ),
        },
        "sessions": per_session_qc,
        "audit_variants_saved": save_audit_variants,
    }
    with (out_dir / "qc_summary.json").open("w", encoding="utf-8") as f:
        json.dump(qc_summary, f, indent=2)

    print(f"[{subject}] Preprocessing complete. Saved outputs to {out_dir}")
    return qc_summary


def main() -> None:
    """CLI entry point for single-subject raw EEG preprocessing."""
    parser = argparse.ArgumentParser(description="Preprocess 63-channel raw THINGS-EEG2 subject.")
    parser.add_argument("--subject", type=str, required=True, help="Subject ID (e.g., sub-08).")
    parser.add_argument(
        "--save-audit-variants",
        action="store_true",
        help="Also save val/test no_mvnn, no_ica, and no_baseline audit copies.",
    )
    args = parser.parse_args()
    preprocess_subject(subject=args.subject, save_audit_variants=args.save_audit_variants)


if __name__ == "__main__":
    main()
