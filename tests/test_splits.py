"""Automated pytest guardrails for frozen concept-disjoint splits."""

import json

from src.utils.paths import PATHS


def _load_splits() -> dict:
    assert PATHS.splits.is_file(), (
        f"Splits file missing: {PATHS.splits}. Run `python -m src.data.make_splits` first."
    )
    with PATHS.splits.open("r", encoding="utf-8") as f:
        return json.load(f)


def test_split_exact_counts() -> None:
    """(a) Assert exact concept and image counts across train/val/test."""
    splits = _load_splits()

    assert len(splits["train"]["concepts"]) == 1454
    assert len(splits["val"]["concepts"]) == 200
    assert len(splits["test"]["concepts"]) == 200

    assert len(splits["train"]["image_paths"]) == 14540
    assert len(splits["val"]["image_paths"]) == 2000
    assert len(splits["test"]["image_paths"]) == 200

    assert len(splits["train"]["indices"]) == 14540
    assert len(splits["val"]["indices"]) == 2000
    assert len(splits["test"]["indices"]) == 200


def test_zero_concept_overlap() -> None:
    """(b) Assert zero concept overlap across all three splits."""
    splits = _load_splits()

    train_c = set(splits["train"]["concepts"])
    val_c = set(splits["val"]["concepts"])
    test_c = set(splits["test"]["concepts"])

    assert train_c.isdisjoint(val_c)
    assert train_c.isdisjoint(test_c)
    assert val_c.isdisjoint(test_c)


def test_all_split_images_exist_on_disk() -> None:
    """(c) Assert every listed image file exists under PATHS.imgs."""
    splits = _load_splits()

    for split_name in ("train", "val", "test"):
        for rel_path in splits[split_name]["image_paths"]:
            img_path = PATHS.imgs / rel_path
            assert img_path.is_file(), f"Missing {split_name} image on disk: {img_path}"
