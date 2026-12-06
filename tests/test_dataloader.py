"""Automated pytest guardrails for Phase 4 leak-free DataLoader & Vectorized GPU/Pinned Batcher."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataloader import (
    ConceptUniqueBatchSampler,
    ThingsEEGDataset,
    VectorizedEEGBatchIterator,
)

SUBJECT = "sub-08"


def test_concept_unique_batch_sampler_no_duplicates() -> None:
    """(a) Assert zero duplicate concepts inside sampled training minibatches."""
    ds = ThingsEEGDataset(
        subject=SUBJECT,
        split="train",
        channel_mode="all63",
        random_subavg=True,
        time_jitter=0,
        ch_dropout=0.0,
        seed=42,
    )
    sampler = ConceptUniqueBatchSampler(ds.concept_ids, batch_size=256, drop_last=True, seed=42)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=0)

    n_batches = 0
    for batch in loader:
        cids = batch["concept_id"].tolist()
        assert len(cids) == 256
        assert len(set(cids)) == len(cids), "Duplicate concept found inside training minibatch!"
        n_batches += 1

    assert n_batches >= 40


def test_post_averaging_per_trial_per_channel_standardization() -> None:
    """(b) Assert post-averaging per-trial/per-channel mean ~0 and std ~1 across k=1 and k=4."""
    for split, random_subavg, eval_k in (
        ("train", True, 4),
        ("val", False, 4),
        ("val", False, 1),
    ):
        ds = ThingsEEGDataset(
            subject=SUBJECT,
            split=split,
            channel_mode="all63",
            time_slice=(40, 160),
            random_subavg=random_subavg,
            eval_k=eval_k,
            time_jitter=0,
            ch_dropout=0.0,
            seed=42,
        )
        for idx in range(16):
            eeg = ds[idx]["eeg"].numpy()  # (63, 120)
            ch_means = eeg.mean(axis=-1)
            ch_stds = eeg.std(axis=-1)
            assert np.all(np.abs(ch_means) < 1e-4), f"Non-zero channel mean in {split}: {ch_means.max()}"
            assert np.all(np.abs(ch_stds - 1.0) < 1e-3), f"Non-unit channel std in {split}: {ch_stds}"


def test_dataloader_shapes_63ch_and_17ch() -> None:
    """(c) Assert exact tensor shapes for both 63-ch and 17-ch modes (full and sliced)."""
    ds_63_full = ThingsEEGDataset(subject=SUBJECT, split="val", channel_mode="all63")
    ds_17_full = ThingsEEGDataset(subject=SUBJECT, split="val", channel_mode="visual17")
    ds_63_late = ThingsEEGDataset(subject=SUBJECT, split="val", channel_mode="all63", time_slice=(40, 160))
    ds_17_early = ThingsEEGDataset(subject=SUBJECT, split="val", channel_mode="visual17", time_slice=(50, 90))

    assert tuple(ds_63_full[0]["eeg"].shape) == (63, 200)
    assert tuple(ds_17_full[0]["eeg"].shape) == (17, 200)
    assert tuple(ds_63_late[0]["eeg"].shape) == (63, 120)
    assert tuple(ds_17_early[0]["eeg"].shape) == (17, 40)


def test_vectorized_batch_iterator_gpu_and_pinned() -> None:
    """(d) Verify VectorizedEEGBatchIterator concept uniqueness, scaling, and shapes in cuda/pinned modes."""
    dummy_targets = np.zeros((14540, 1024), dtype=np.float32)
    modes = ["pinned"] + (["cuda"] if torch.cuda.is_available() else [])

    for resident in modes:
        it = VectorizedEEGBatchIterator(
            subjects=SUBJECT,
            split="train",
            target_array=dummy_targets,
            channel_mode="visual17",
            time_slice=(40, 160),
            batch_size=512,
            drop_last=True,
            concept_unique=True,
            random_subavg=True,
            time_jitter=1,
            ch_dropout=0.0,
            resident=resident,
            seed=42,
        )
        batch = next(iter(it))
        assert tuple(batch["eeg"].shape) == (512, 17, 120)
        assert tuple(batch["target"].shape) == (512, 1024)
        cids = batch["concept_id"].tolist()
        assert len(set(cids)) == len(cids), "Duplicate concept in VectorizedEEGBatchIterator!"

        eeg_np = batch["eeg"].detach().cpu().numpy()
        assert np.all(np.abs(eeg_np.mean(axis=-1)) < 1e-4)
        assert np.all(np.abs(eeg_np.std(axis=-1) - 1.0) < 1e-3)
        del it
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
