"""Step 1: Stream-preprocess, validate, QC-rank, and clean up raw_scratch for all 10 subjects."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import RidgeCV

from src.data.dataloader import resolve_channel_indices, standardize_per_trial_per_channel
from src.data.preprocess_subject import preprocess_subject
from src.utils.paths import PATHS


def _validate_and_qc_subject(subject: str) -> Dict[str, Any]:
    """Validate shapes, finiteness, SPD MVNN, and compute CPU val-only QC + Ridge floor."""
    sub_dir = PATHS.processed / subject
    if not sub_dir.is_dir():
        raise FileNotFoundError(f"Missing processed dir: {sub_dir}")

    tr = np.load(sub_dir / "train_eeg.npy", mmap_mode="r")
    va = np.load(sub_dir / "val_eeg.npy", mmap_mode="r")
    te = np.load(sub_dir / "test_eeg.npy", mmap_mode="r")

    assert tr.shape == (14540, 4, 63, 200) and tr.dtype == np.float16, f"{subject} bad train shape/dtype: {tr.shape} {tr.dtype}"
    assert va.shape == (2000, 4, 63, 200) and va.dtype == np.float32, f"{subject} bad val shape/dtype: {va.shape} {va.dtype}"
    assert te.shape == (200, 80, 63, 200) and te.dtype == np.float32, f"{subject} bad test shape/dtype: {te.shape} {te.dtype}"

    # Check finiteness on train/val/test headers/chunks without feeding test into any Phase 5 model.
    assert np.all(np.isfinite(tr)), f"{subject} train non-finite"
    assert np.all(np.isfinite(va)), f"{subject} val non-finite"
    assert np.all(np.isfinite(te)), f"{subject} test non-finite"

    with np.load(sub_dir / "mvnn_whiteners.npz") as w_npz:
        assert len(w_npz.files) == 4
        min_eig_all = float("inf")
        for k in w_npz.files:
            mat = w_npz[k]
            assert mat.shape == (63, 63) and np.all(np.isfinite(mat))
            assert np.allclose(mat, mat.T, atol=1e-6)
            ev = np.linalg.eigvalsh(mat)
            assert np.all(ev > 0.0)
            min_eig_all = min(min_eig_all, float(ev.min()))

    with (sub_dir / "qc_summary.json").open("r", encoding="utf-8") as f:
        qc = json.load(f)

    # Val-only split-half reliability (20 random 2-vs-2 splits of 4 val reps, Spearman-Brown).
    rng = np.random.default_rng(42)
    val_arr = np.asarray(va, dtype=np.float32)  # (2000, 4, 63, 200)
    curves = np.zeros((10, 200), dtype=np.float64)
    for s_i in range(10):
        perm = rng.permutation(4)
        a = np.mean(val_arr[:, perm[:2]], axis=1)
        b = np.mean(val_arr[:, perm[2:]], axis=1)
        a_c = a - a.mean(axis=0, keepdims=True)
        b_c = b - b.mean(axis=0, keepdims=True)
        r = np.sum(a_c * b_c, axis=0) / np.clip(np.sqrt(np.sum(a_c**2, axis=0) * np.sum(b_c**2, axis=0)), 1e-12, None)
        r_sb = (2.0 * r) / (1.0 + np.maximum(r, -0.95))
        curves[s_i] = np.mean(r_sb, axis=0)
    mean_curve = np.mean(curves, axis=0)
    val_nc_pre0 = float(np.mean(mean_curve[:40]))
    val_nc_peak = float(np.max(mean_curve[40:]))
    val_nc_peak_ms = float((np.argmax(mean_curve[40:]) + 40) * 5.0 - 200.0)

    # Lightweight Ridge val k=4 floor (fit on 1,600 val images -> score 400 concept-disjoint val images, all63 vs visual17).
    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    clip_val = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    val_concepts = [Path(rel).parent.name for rel in splits["val"]["image_paths"]]
    uniq_c = sorted(set(val_concepts))
    fit_c = set(uniq_c[:160])
    fit_idx = np.array([i for i, c in enumerate(val_concepts) if c in fit_c])
    eval_idx = np.array([i for i, c in enumerate(val_concepts) if c not in fit_c])

    val_k4 = standardize_per_trial_per_channel(np.mean(val_arr, axis=1))
    ch17_idx = resolve_channel_indices(subject, "visual17")

    ridge_scores: Dict[str, float] = {}
    for label, x_sub in (
        ("all63_40way_top1", val_k4[:, :, 40:160].reshape(2000, -1)),
        ("visual17_40way_top1", val_k4[:, ch17_idx, 40:160].reshape(2000, -1)),
    ):
        # Downsample 2x temporally for instant CPU Ridge QC.
        x_ds = x_sub[:, ::2]
        m = RidgeCV(alphas=np.logspace(2, 5, 4)).fit(x_ds[fit_idx], clip_val[fit_idx])
        preds = m.predict(x_ds[eval_idx])
        p_n = preds / np.clip(np.linalg.norm(preds, axis=-1, keepdims=True), 1e-12, None)
        t_n = clip_val[eval_idx]
        # Evaluate 40-way (1 image per held-out concept) across 10 draws.
        eval_c_list = [val_concepts[i] for i in eval_idx]
        c_groups: Dict[str, List[int]] = {}
        for loc_i, cname in enumerate(eval_c_list):
            c_groups.setdefault(cname, []).append(loc_i)
        grp_vals = list(c_groups.values())
        hits = []
        for _ in range(10):
            chosen = np.array([rng.choice(g) for g in grp_vals])
            sims = p_n[chosen] @ t_n[chosen].T
            hits.append(float(np.mean(np.argmax(sims, axis=1) == np.arange(len(chosen))) * 100.0))
        ridge_scores[label] = float(np.mean(hits))

    bad_ch_counts = {s: len(v["bad_channels"]) for s, v in qc["sessions"].items()}
    ica_counts = {s: len(v["excluded_ica_components"]) for s, v in qc["sessions"].items()}

    return {
        "subject": subject,
        "val_noise_ceiling_peak_r_sb": round(val_nc_peak, 4),
        "val_noise_ceiling_peak_ms": val_nc_peak_ms,
        "val_noise_ceiling_pre0": round(val_nc_pre0, 4),
        "mvnn_min_eig": min_eig_all,
        "bad_channels_per_ses": bad_ch_counts,
        "ica_excluded_per_ses": ica_counts,
        "ridge_val_floor": ridge_scores,
    }


def _process_one_subject(subject: str, delete_raw: bool) -> Dict[str, Any]:
    sub_proc = PATHS.processed / subject
    needed = ("train_eeg.npy", "val_eeg.npy", "test_eeg.npy", "mvnn_whiteners.npz", "qc_summary.json")
    already_done = all((sub_proc / f).is_file() for f in needed)

    if not already_done:
        raw_sub = PATHS.raw_scratch / subject
        if not raw_sub.is_dir():
            raise FileNotFoundError(f"Missing raw subject directory: {raw_sub}")
        preprocess_subject(subject=subject, save_audit_variants=False)

    qc_row = _validate_and_qc_subject(subject)

    if delete_raw:
        raw_sub = PATHS.raw_scratch / subject
        if raw_sub.is_dir():
            shutil.rmtree(raw_sub)
        raw_zip = PATHS.raw_scratch / f"{subject}.zip"
        if raw_zip.is_file():
            raw_zip.unlink()

    return qc_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-preprocess and QC all 10 subjects.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--delete-raw", action="store_true", help="Delete raw_scratch/sub-XX after QC passes.")
    args = parser.parse_args()

    subjects = [f"sub-{i:02d}" for i in range(1, 11)]

    # First clean raw_scratch/sub-08 if archived in processed/sub-08.
    if args.delete_raw and (PATHS.processed / "sub-08" / "qc_summary.json").is_file():
        if (PATHS.raw_scratch / "sub-08").is_dir():
            shutil.rmtree(PATHS.raw_scratch / "sub-08")
            print("Cleaned archived data/raw_scratch/sub-08", flush=True)

    rows: List[Dict[str, Any]] = []
    # Check already-processed subjects first so only missing ones hit the worker pool.
    todo: List[str] = []
    for sub in subjects:
        sub_proc = PATHS.processed / sub
        if all((sub_proc / f).is_file() for f in ("train_eeg.npy", "val_eeg.npy", "test_eeg.npy", "mvnn_whiteners.npz", "qc_summary.json")):
            print(f"[{sub}] Already processed; running QC...", flush=True)
            rows.append(_process_one_subject(sub, delete_raw=args.delete_raw))
        else:
            todo.append(sub)

    if todo:
        print(f"Preprocessing {len(todo)} subjects {todo} with max_workers={args.workers}...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_process_one_subject, sub, args.delete_raw): sub for sub in todo}
            for fut in as_completed(futs):
                sub = futs[fut]
                row = fut.result()
                rows.append(row)
                print(
                    f"[{sub}] DONE | val_NC_peak={row['val_noise_ceiling_peak_r_sb']:.3f} | "
                    f"pre0={row['val_noise_ceiling_pre0']:.3f} | "
                    f"ridge63={row['ridge_val_floor']['all63_40way_top1']:.1f}% | "
                    f"ridge17={row['ridge_val_floor']['visual17_40way_top1']:.1f}%",
                    flush=True,
                )

    rows.sort(key=lambda r: r["val_noise_ceiling_peak_r_sb"], reverse=True)
    for rank, r in enumerate(rows, start=1):
        r["snr_rank"] = rank

    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    out_json = PATHS.metrics / "phase5_subject_qc_table.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"subjects_ranked": rows}, f, indent=2)

    print(f"\n=== 10-Subject QC Table (saved to {out_json}) ===")
    for r in rows:
        print(
            f"  #{r['snr_rank']:2d} {r['subject']} | val_NC={r['val_noise_ceiling_peak_r_sb']:.3f} @ {int(r['val_noise_ceiling_peak_ms']):3d}ms | "
            f"pre0={r['val_noise_ceiling_pre0']:+.3f} | ridge63={r['ridge_val_floor']['all63_40way_top1']:.1f}% | "
            f"ridge17={r['ridge_val_floor']['visual17_40way_top1']:.1f}%"
        )


if __name__ == "__main__":
    main()
