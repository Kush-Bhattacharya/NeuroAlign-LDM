"""Unit tests for Phase 5 multi-subject adapters, balanced sampler, & LOSO leak-free MVNN."""

import json
from typing import Set

import numpy as np
import torch

from src.data.dataloader import (
    SubjectBalancedConceptUniqueSampler,
    load_splits_and_concepts,
)
from src.models.adapters import (
    FiLMAdapter,
    LowRankResidualAdapter,
    SpatiotemporalSubjectAdapter,
)
from src.train.train_loso import fit_kshot_mvnn_whitener
from src.utils.paths import PATHS


def test_adapter_parameter_counts_and_identity_init() -> None:
    film = FiLMAdapter(n_channels=63)
    lowrank = LowRankResidualAdapter(n_channels=63, rank=4, use_temporal_shift=False)
    spatio = SpatiotemporalSubjectAdapter(n_channels=63, kernel_size=5)

    assert sum(p.numel() for p in film.parameters() if p.requires_grad) == 126
    assert sum(p.numel() for p in lowrank.parameters() if p.requires_grad) == 504

    x = torch.randn(8, 63, 120)
    assert torch.allclose(film(x), x, atol=1e-6)
    assert torch.allclose(lowrank(x), x, atol=1e-6)
    assert torch.allclose(spatio(x), x, atol=1e-6)

    # Confirm non-zero first-step gradients into both branches for residual adapters.
    y_lr = lowrank(x).pow(2).mean() + 0.1 * lowrank.identity_reg_loss()
    y_lr.backward()
    assert lowrank.B.grad is not None and lowrank.B.grad.abs().sum().item() > 0.0

    y_sp = (spatio(x) * torch.randn_like(x)).mean()
    y_sp.backward()
    assert spatio.spatial_mix.weight.grad is not None
    assert spatio.spatial_mix.weight.grad.abs().sum().item() > 0.0


def test_subject_balanced_concept_unique_sampler_full_and_bootstrap() -> None:
    n_subjects = 10
    n_concepts = 1454
    imgs_per_concept = 10

    base_cids = np.repeat(np.arange(n_concepts, dtype=np.int64), imgs_per_concept)
    concept_ids = np.tile(base_cids, n_subjects)
    subject_ids = np.repeat(np.arange(n_subjects, dtype=np.int64), n_concepts * imgs_per_concept)

    for bs in (256, 512, 768):
        sampler = SubjectBalancedConceptUniqueSampler(
            concept_ids=concept_ids,
            subject_ids=subject_ids,
            batch_size=bs,
            drop_last=True,
            seed=42,
        )
        batches = list(iter(sampler))
        assert len(batches) >= int(0.98 * (len(concept_ids) // bs))
        for batch in batches:
            assert len(batch) == bs
            c_b = concept_ids[batch]
            s_b = subject_ids[batch]
            assert len(np.unique(c_b)) == bs, "Duplicate concept found inside batch!"
            counts = np.bincount(s_b, minlength=n_subjects)
            assert int(counts.max() - counts.min()) <= 2, f"Subject imbalance: {counts}"

    # 80% concept bootstrap subset verification (zero overlap with held-out 20% or val/test).
    rng = np.random.default_rng(101)
    boot_concepts = sorted(rng.choice(np.arange(n_concepts), size=1163, replace=False).tolist())
    boot_set: Set[int] = set(boot_concepts)
    sampler_boot = SubjectBalancedConceptUniqueSampler(
        concept_ids=concept_ids,
        subject_ids=subject_ids,
        batch_size=512,
        allowed_concept_ids=boot_concepts,
        drop_last=True,
        seed=101,
    )
    boot_batches = list(iter(sampler_boot))
    assert len(boot_batches) > 200
    for batch in boot_batches[:25]:
        c_b = concept_ids[batch]
        assert len(np.unique(c_b)) == 512
        assert all(int(c) in boot_set for c in c_b)


def test_split_concept_disjointness_with_bootstrap() -> None:
    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    train_names = sorted(splits["train"]["concepts"])
    val_names = set(splits["val"]["concepts"])
    test_names = set(splits["test"]["concepts"])
    assert len(train_names) == 1454
    _, train_cids, _ = load_splits_and_concepts("train")
    unique_cids = sorted(set(train_cids))

    rng = np.random.default_rng(101)
    boot = rng.choice(unique_cids, size=int(round(0.8 * len(unique_cids))), replace=False)
    boot_names = {train_names[int(i)] for i in boot}
    assert len(boot_names & val_names) == 0
    assert len(boot_names & test_names) == 0


def test_loso_kshot_mvnn_leakfree_and_spd() -> None:
    rng = np.random.default_rng(7)
    for k_shots in (20, 50, 200):
        k_epochs = rng.normal(0.0, 1.0, size=(k_shots, 4, 63, 200)).astype(np.float32)
        whitener, stats = fit_kshot_mvnn_whitener(k_epochs, eig_floor=1e-5)
        assert whitener.shape == (63, 63)
        assert np.all(np.isfinite(whitener))
        assert stats["whitener_sym_err"] < 1e-6
        assert stats["whitener_min_eig"] >= 1e-5
