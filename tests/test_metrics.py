"""Unit tests for Phase 7 non-circular metrics engine, 2-way identification, and BAG."""

import numpy as np
import torch

from src.eval.metrics import (
    IndependentImageEvaluator,
    bootstrap_ci,
    compute_2way_identification,
    compute_bag,
    paired_wilcoxon,
)


def test_2way_identification_and_bag_invariants() -> None:
    rng = np.random.default_rng(42)
    gt = rng.normal(0.0, 1.0, size=(30, 128))
    # Identical features -> 100% 2-way identification
    acc_perf, arr_perf = compute_2way_identification(gt, gt)
    assert acc_perf == 100.0
    assert arr_perf.shape == (30,)

    # Shuffled features -> near 50% chance
    perm = rng.permutation(30)
    acc_shuf, _ = compute_2way_identification(gt[perm], gt)
    assert 20.0 <= acc_shuf <= 80.0

    # BAG symmetry for higher-is-better vs lower-is-better distance metrics
    assert np.isclose(compute_bag(0.6, 0.2, 0.8), (0.6 - 0.2) / (0.8 - 0.2))
    assert np.isclose(compute_bag(0.4, 0.8, 0.2), (0.8 - 0.4) / (0.8 - 0.2))

    ci = bootstrap_ci(arr_perf, n_boot=200)
    assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]
    assert paired_wilcoxon(arr_perf, np.full_like(arr_perf, 50.0)) < 1e-4


def test_independent_image_evaluator_shapes() -> None:
    evaluator = IndependentImageEvaluator(device=torch.device("cpu"), batch_size=2)
    rng = np.random.default_rng(7)
    imgs_a = (rng.uniform(0, 1, size=(4, 64, 64, 3))).astype(np.float32)
    imgs_b = (rng.uniform(0, 1, size=(4, 64, 64, 3))).astype(np.float32)

    res = evaluator.evaluate(imgs_a, gt_images=imgs_b, n_boot=100)
    for key in (
        "pixcorr_64",
        "pixcorr_425",
        "ssim",
        "clip_vitl14_cos",
        "clip_vitl14_2way",
        "inception_cos",
        "inception_2way",
        "alexnet2_2way",
        "alexnet5_2way",
        "effnet_b1_dist",
        "swav_dist",
    ):
        assert key in res and "mean" in res[key]
        assert np.isfinite(res[key]["mean"])
