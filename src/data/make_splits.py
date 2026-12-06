"""Phase 1: Generate frozen 1,454 / 200 / 200 concept-disjoint splits in ``PATHS.splits``."""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.utils.paths import PATHS
from src.utils.seed import set_seed

NUM_TRAIN_CONCEPTS = 1454
NUM_VAL_CONCEPTS = 200
NUM_TEST_CONCEPTS = 200


def _decode_str_list(values: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for v in values:
        if isinstance(v, bytes):
            out.append(v.decode("utf-8"))
        elif isinstance(v, np.bytes_):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return out


def _pick_key(meta: Dict[str, Any], candidates: Sequence[str], kind: str) -> str:
    for key in candidates:
        if key in meta:
            return key
    raise KeyError(
        f"Could not locate {kind} key in image_metadata.npy. "
        f"Available keys: {sorted(meta.keys())}"
    )


def _resolve_relative_image_path(
    split_subdir: str,
    concept: str,
    filename: str,
    imgs_root: Path,
) -> str:
    """Resolve the relative image path under ``PATHS.imgs`` and verify it exists."""
    clean_file = filename.replace("\\", "/").lstrip("/")
    candidates = [
        Path(split_subdir) / clean_file,
        Path(split_subdir) / concept / clean_file,
        Path(clean_file),
    ]
    for rel in candidates:
        if (imgs_root / rel).is_file():
            return rel.as_posix()
    raise FileNotFoundError(
        f"Image file not found under {imgs_root} for split='{split_subdir}', "
        f"concept='{concept}', filename='{filename}'. Tried: {[c.as_posix() for c in candidates]}"
    )


def build_splits(
    metadata_path: Path = PATHS.imgs / "image_metadata.npy",
    imgs_root: Path = PATHS.imgs,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build deterministic concept-disjoint train/val/test split metadata."""
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing image metadata file: {metadata_path}. "
            "Download the THINGS image_set into PATHS.imgs first."
        )

    raw = np.load(metadata_path, allow_pickle=True)
    meta: Dict[str, Any] = raw.item() if isinstance(raw, np.ndarray) and raw.ndim == 0 else dict(raw)
    print(f"Loaded {metadata_path} with keys: {sorted(meta.keys())}")

    train_concepts_key = _pick_key(
        meta,
        ("train_img_concepts", "train_concepts", "train_img_concepts_THINGS"),
        "train concepts",
    )
    train_files_key = _pick_key(
        meta,
        ("train_img_files", "train_files", "train_images"),
        "train filenames",
    )
    test_concepts_key = _pick_key(
        meta,
        ("test_img_concepts", "test_concepts", "test_img_concepts_THINGS"),
        "test concepts",
    )
    test_files_key = _pick_key(
        meta,
        ("test_img_files", "test_files", "test_images"),
        "test filenames",
    )

    train_concepts_all = _decode_str_list(meta[train_concepts_key])
    train_files_all = _decode_str_list(meta[train_files_key])
    test_concepts_all = _decode_str_list(meta[test_concepts_key])
    test_files_all = _decode_str_list(meta[test_files_key])

    if len(train_concepts_all) != len(train_files_all):
        raise ValueError(
            f"Mismatched train concepts ({len(train_concepts_all)}) vs files ({len(train_files_all)})."
        )
    if len(test_concepts_all) != len(test_files_all):
        raise ValueError(
            f"Mismatched test concepts ({len(test_concepts_all)}) vs files ({len(test_files_all)})."
        )

    unique_train_concepts = sorted(set(train_concepts_all))
    unique_test_concepts = sorted(set(test_concepts_all))

    if len(unique_train_concepts) != NUM_TRAIN_CONCEPTS + NUM_VAL_CONCEPTS:
        raise ValueError(
            f"Expected {NUM_TRAIN_CONCEPTS + NUM_VAL_CONCEPTS} unique train concepts, "
            f"found {len(unique_train_concepts)}."
        )
    if len(unique_test_concepts) != NUM_TEST_CONCEPTS:
        raise ValueError(
            f"Expected {NUM_TEST_CONCEPTS} unique test concepts, found {len(unique_test_concepts)}."
        )

    set_seed(seed)
    rng = np.random.default_rng(seed)
    shuffled_concepts = list(unique_train_concepts)
    rng.shuffle(shuffled_concepts)

    train_concept_set = set(shuffled_concepts[:NUM_TRAIN_CONCEPTS])
    val_concept_set = set(shuffled_concepts[NUM_TRAIN_CONCEPTS:])

    def _collect_split(
        concepts_seq: List[str],
        files_seq: List[str],
        allowed_concepts: set[str],
        split_subdir: str,
    ) -> Tuple[List[str], List[int], List[str]]:
        indices: List[int] = []
        rel_paths: List[str] = []
        seen_concepts: set[str] = set()
        for idx, (concept, fname) in enumerate(zip(concepts_seq, files_seq)):
            if concept in allowed_concepts:
                seen_concepts.add(concept)
                indices.append(idx)
                rel_paths.append(
                    _resolve_relative_image_path(split_subdir, concept, fname, imgs_root)
                )
        return sorted(seen_concepts), indices, rel_paths

    tr_concepts, tr_indices, tr_paths = _collect_split(
        train_concepts_all, train_files_all, train_concept_set, "training_images"
    )
    va_concepts, va_indices, va_paths = _collect_split(
        train_concepts_all, train_files_all, val_concept_set, "training_images"
    )
    te_concepts, te_indices, te_paths = _collect_split(
        test_concepts_all, test_files_all, set(unique_test_concepts), "test_images"
    )

    return {
        "seed": seed,
        "train": {
            "concepts": tr_concepts,
            "indices": tr_indices,
            "image_paths": tr_paths,
        },
        "val": {
            "concepts": va_concepts,
            "indices": va_indices,
            "image_paths": va_paths,
        },
        "test": {
            "concepts": te_concepts,
            "indices": te_indices,
            "image_paths": te_paths,
        },
    }


def main() -> None:
    """Generate and save ``PATHS.splits`` (`data/targets/splits.json`)."""
    PATHS.targets.mkdir(parents=True, exist_ok=True)
    splits = build_splits()
    with PATHS.splits.open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(
        f"Saved frozen splits to {PATHS.splits}: "
        f"train={len(splits['train']['concepts'])} concepts / {len(splits['train']['image_paths'])} imgs, "
        f"val={len(splits['val']['concepts'])} concepts / {len(splits['val']['image_paths'])} imgs, "
        f"test={len(splits['test']['concepts'])} concepts / {len(splits['test']['image_paths'])} imgs."
    )


if __name__ == "__main__":
    main()
