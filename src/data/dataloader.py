"""Phase 4 & 5: Leak-free memmap Dataset, Concept-Unique Sampler, and Vectorized GPU/Pinned Batcher."""

import json
import math
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.utils.paths import PATHS

VISUAL_17_CHS = [
    "O1", "Oz", "O2",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
]


def load_splits_and_concepts(split_name: str) -> Tuple[List[str], List[int], Dict[str, int]]:
    """Return per-image concept names, integer concept IDs, and concept->id map."""
    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    concepts = sorted(splits[split_name]["concepts"])
    concept_to_id = {c: i for i, c in enumerate(concepts)}
    img_concepts: List[str] = []
    img_concept_ids: List[int] = []
    for rel in splits[split_name]["image_paths"]:
        concept = Path(rel).parent.name
        img_concepts.append(concept)
        img_concept_ids.append(concept_to_id[concept])
    return img_concepts, img_concept_ids, concept_to_id


def resolve_channel_indices(subject: str, channel_mode: str = "all63") -> List[int]:
    """Resolve channel indices for `all63` or `visual17` from `ch_names.json`."""
    ch_path = PATHS.processed / subject / "ch_names.json"
    with ch_path.open("r", encoding="utf-8") as f:
        ch_names: List[str] = json.load(f)

    if channel_mode == "all63":
        return list(range(len(ch_names)))
    if channel_mode == "visual17":
        missing = [ch for ch in VISUAL_17_CHS if ch not in ch_names]
        if missing:
            raise ValueError(f"Missing visual channels in {ch_path}: {missing}")
        return [ch_names.index(ch) for ch in VISUAL_17_CHS]
    raise ValueError(f"Unsupported channel_mode='{channel_mode}'. Expected 'all63' or 'visual17'.")


def standardize_per_trial_per_channel(x: np.ndarray) -> np.ndarray:
    """Standardize `(C, T)` or `(N, C, T)` post-averaging across time per channel."""
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return ((x - mean) / (std + 1e-6)).astype(np.float32)


def standardize_per_trial_per_channel_torch(x: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU/torch per-trial, per-channel standardization across time."""
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, unbiased=False, keepdim=True)
    return (x - mean) / (std + 1e-6)


class ConceptUniqueBatchSampler(Sampler[List[int]]):
    """Yield minibatches containing at most ONE image per concept."""

    def __init__(
        self,
        concept_ids: Sequence[int],
        batch_size: int = 256,
        drop_last: bool = True,
        seed: int = 42,
    ) -> None:
        self.concept_ids = list(concept_ids)
        self.batch_size = int(batch_size)
        self.drop_last = drop_last
        self.seed = int(seed)
        self._epoch = 0

        self.by_concept: Dict[int, List[int]] = {}
        for idx, cid in enumerate(self.concept_ids):
            self.by_concept.setdefault(int(cid), []).append(idx)
        self.unique_concepts = sorted(self.by_concept.keys())
        self.max_group_size = max(len(v) for v in self.by_concept.values())

        if self.batch_size > len(self.unique_concepts):
            raise ValueError(
                f"batch_size={self.batch_size} exceeds unique concepts ({len(self.unique_concepts)})."
            )

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        shuffled_groups: Dict[int, List[int]] = {}
        for cid in self.unique_concepts:
            arr = list(self.by_concept[cid])
            rng.shuffle(arr)
            shuffled_groups[cid] = arr

        for round_idx in range(self.max_group_size):
            active_concepts = [
                cid for cid in self.unique_concepts if round_idx < len(shuffled_groups[cid])
            ]
            rng.shuffle(active_concepts)
            for start in range(0, len(active_concepts), self.batch_size):
                chunk_c = active_concepts[start : start + self.batch_size]
                if self.drop_last and len(chunk_c) < self.batch_size:
                    continue
                yield [shuffled_groups[cid][round_idx] for cid in chunk_c]

    def __len__(self) -> int:
        total = 0
        for round_idx in range(self.max_group_size):
            n_active = sum(
                1 for cid in self.unique_concepts if round_idx < len(self.by_concept[cid])
            )
            if self.drop_last:
                total += n_active // self.batch_size
            else:
                total += (n_active + self.batch_size - 1) // self.batch_size
        return total


class SubjectBalancedConceptUniqueSampler(Sampler[List[int]]):
    """Yield minibatches with zero concept duplicates and balanced subjects per batch."""

    def __init__(
        self,
        concept_ids: Sequence[int],
        subject_ids: Sequence[int],
        batch_size: int = 512,
        allowed_concept_ids: Optional[Sequence[int]] = None,
        drop_last: bool = True,
        seed: int = 42,
    ) -> None:
        self.concept_ids = np.asarray(concept_ids, dtype=np.int64)
        self.subject_ids = np.asarray(subject_ids, dtype=np.int64)
        if len(self.concept_ids) != len(self.subject_ids):
            raise ValueError("concept_ids and subject_ids must have the same length.")

        self.batch_size = int(batch_size)
        self.drop_last = drop_last
        self.seed = int(seed)
        self._epoch = 0

        allowed_set = set(int(c) for c in allowed_concept_ids) if allowed_concept_ids is not None else None
        unique_subs = sorted(int(s) for s in np.unique(self.subject_ids))
        self.sub_to_pos = {s: i for i, s in enumerate(unique_subs)}
        self.n_subjects = len(unique_subs)

        # Group indices by (local_c, local_s).
        allowed_concepts = sorted(
            int(c) for c in np.unique(self.concept_ids) if allowed_set is None or int(c) in allowed_set
        )
        self.concept_to_pos = {c: i for i, c in enumerate(allowed_concepts)}
        self.n_concepts = len(allowed_concepts)
        if self.batch_size > self.n_concepts:
            raise ValueError(
                f"batch_size={self.batch_size} exceeds allowed unique concepts ({self.n_concepts})."
            )

        self.buckets: List[List[List[int]]] = [
            [[] for _ in range(self.n_subjects)] for _ in range(self.n_concepts)
        ]
        self.base_counts = np.zeros((self.n_concepts, self.n_subjects), dtype=np.int32)
        for idx, (cid, sid) in enumerate(zip(self.concept_ids.tolist(), self.subject_ids.tolist())):
            c_pos = self.concept_to_pos.get(int(cid))
            if c_pos is None:
                continue
            s_pos = self.sub_to_pos[int(sid)]
            self.buckets[c_pos][s_pos].append(idx)
            self.base_counts[c_pos, s_pos] += 1

        self.total_valid = int(self.base_counts.sum())

    def _build_epoch_batches(self, seed: int) -> List[List[int]]:
        rng = np.random.default_rng(seed)
        shuffled: List[List[np.ndarray]] = []
        for c_pos in range(self.n_concepts):
            row: List[np.ndarray] = []
            for s_pos in range(self.n_subjects):
                arr = np.asarray(self.buckets[c_pos][s_pos], dtype=np.int64)
                if len(arr) > 1:
                    rng.shuffle(arr)
                row.append(arr)
            shuffled.append(row)

        if np.all(self.base_counts == self.base_counts[0, 0]):
            return self._build_uniform_latin_batches(rng, shuffled, int(self.base_counts[0, 0]))
        return self._build_greedy_batches(rng, shuffled)

    def _build_uniform_latin_batches(
        self,
        rng: np.random.Generator,
        shuffled: List[List[np.ndarray]],
        n_reps: int,
    ) -> List[List[int]]:
        """O(N) cyclic Latin construction: exact concept uniqueness & max-min<=1 subject balance."""
        c_n = self.n_concepts
        s_n = self.n_subjects
        g = math.gcd(c_n, s_n)
        block_passes = s_n // g  # number of C-concept sweeps per phase
        cursors = np.zeros((c_n, s_n), dtype=np.int32)
        batches: List[List[int]] = []

        perm_c = rng.permutation(c_n)
        perm_s = rng.permutation(s_n)
        for phase in range(g):
            total_steps = n_reps * block_passes * c_n
            t_arr = np.arange(total_steps, dtype=np.int64)
            c_seq = perm_c[t_arr % c_n]
            s_seq = perm_s[(t_arr + phase) % s_n]

            # Build flat index stream via fast cursor lookup per step.
            flat_idx = np.empty(total_steps, dtype=np.int64)
            for i in range(total_steps):
                c_i = int(c_seq[i])
                s_i = int(s_seq[i])
                pos = int(cursors[c_i, s_i])
                flat_idx[i] = shuffled[c_i][s_i][pos]
                cursors[c_i, s_i] = pos + 1

            n_full = total_steps // self.batch_size
            for b in range(n_full):
                chunk = flat_idx[b * self.batch_size : (b + 1) * self.batch_size].copy()
                rng.shuffle(chunk)
                batches.append(chunk.tolist())
            if not self.drop_last and (total_steps % self.batch_size) > 0:
                chunk = flat_idx[n_full * self.batch_size :].copy()
                rng.shuffle(chunk)
                batches.append(chunk.tolist())

        # Randomize batch order across the epoch.
        order = rng.permutation(len(batches))
        return [batches[int(k)] for k in order]

    def _build_greedy_batches(
        self,
        rng: np.random.Generator,
        shuffled: List[List[np.ndarray]],
    ) -> List[List[int]]:
        """Fallback balanced sampler when (concept, subject) bucket counts are non-uniform."""
        counts = self.base_counts.copy()
        cursors = np.zeros_like(counts)
        rem_sub_total = counts.sum(axis=0).astype(np.int64)
        batches: List[List[int]] = []
        max_batches = self.total_valid // self.batch_size if self.drop_last else (
            (self.total_valid + self.batch_size - 1) // self.batch_size
        )

        for b_idx in range(max_batches):
            rem_all = int(rem_sub_total.sum())
            cur_bs = self.batch_size if rem_all >= self.batch_size else rem_all
            if cur_bs == 0 or (self.drop_last and cur_bs < self.batch_size):
                break

            target_sub = np.full(self.n_subjects, cur_bs // self.n_subjects, dtype=np.int64)
            rem_q = cur_bs % self.n_subjects
            if rem_q > 0:
                order = sorted(
                    range(self.n_subjects),
                    key=lambda s: (int(rem_sub_total[s]), -((s - b_idx) % self.n_subjects)),
                    reverse=True,
                )
                for s in order[:rem_q]:
                    target_sub[s] += 1

            concept_rem = counts.sum(axis=1)
            eligible = np.flatnonzero(concept_rem > 0)
            if len(eligible) < cur_bs:
                break
            tie_noise = rng.random(len(eligible))
            order_c = np.lexsort((tie_noise, -concept_rem[eligible]))
            chosen_c = eligible[order_c[:cur_bs]]
            n_avail_subs = (counts[chosen_c] > 0).sum(axis=1)
            c_match_order = chosen_c[np.argsort(n_avail_subs, kind="stable")]

            batch_indices: List[int] = []
            picked_pairs: List[List[int]] = []
            rem_quota = target_sub.copy()
            failed = False

            for c_pos in c_match_order:
                c_int = int(c_pos)
                row_c = counts[c_int]
                cand_s = [s for s in range(self.n_subjects) if row_c[s] > 0 and rem_quota[s] > 0]
                if not cand_s:
                    cand_s = [s for s in range(self.n_subjects) if row_c[s] > 0]
                    if not cand_s:
                        failed = True
                        break
                best_s = max(cand_s, key=lambda s: (int(row_c[s]), int(rem_quota[s])))
                picked_pairs.append([c_int, best_s])
                rem_quota[best_s] -= 1

            if failed or len(picked_pairs) < cur_bs:
                break
            for c_int, s_int in picked_pairs:
                pos = int(cursors[c_int, s_int])
                batch_indices.append(int(shuffled[c_int][s_int][pos]))
                cursors[c_int, s_int] += 1
                counts[c_int, s_int] -= 1
                rem_sub_total[s_int] -= 1
            rng.shuffle(batch_indices)
            batches.append(batch_indices)

        return batches

    def __iter__(self) -> Iterator[List[int]]:
        batches = self._build_epoch_batches(self.seed + self._epoch)
        self._epoch += 1
        yield from batches

    def __len__(self) -> int:
        # Cached deterministic estimate matching typical epoch yield.
        return self.total_valid // self.batch_size if self.drop_last else (
            (self.total_valid + self.batch_size - 1) // self.batch_size
        )


class ThingsEEGDataset(Dataset):
    """Memmap-backed THINGS-EEG2 dataset with random sub-averaging & post-avg scaling."""

    def __init__(
        self,
        subject: str,
        split: str,
        target_array: Optional[np.ndarray] = None,
        channel_mode: str = "all63",
        time_slice: Optional[Tuple[int, int]] = None,
        random_subavg: bool = True,
        k_choices: Sequence[int] = (1, 2, 3, 4),
        eval_k: int = 4,
        time_jitter: int = 0,
        ch_dropout: float = 0.0,
        seed: int = 42,
        preload: bool = False,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split '{split}'")

        self.subject = subject
        self.split = split
        eeg_mmap = np.load(PATHS.processed / subject / f"{split}_eeg.npy", mmap_mode="r")
        self.eeg_mmap = np.asarray(eeg_mmap) if preload else eeg_mmap
        self.n_images, self.max_reps, _, self.n_times = self.eeg_mmap.shape
        self.ch_indices = np.asarray(resolve_channel_indices(subject, channel_mode), dtype=np.int64)
        self.time_slice = time_slice
        self.random_subavg = random_subavg and (split == "train")
        self.k_choices = tuple(int(k) for k in k_choices)
        self.eval_k = min(int(eval_k), self.max_reps)
        self.time_jitter = int(time_jitter)
        self.ch_dropout = float(ch_dropout)
        self.rng = np.random.default_rng(seed)

        _, self.concept_ids, _ = load_splits_and_concepts(split)
        self.targets = (
            np.asarray(target_array, dtype=np.float32) if target_array is not None else None
        )
        if self.targets is not None and len(self.targets) != self.n_images:
            raise ValueError(
                f"Target count ({len(self.targets)}) != EEG image count ({self.n_images})."
            )

    def __len__(self) -> int:
        return self.n_images

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.random_subavg:
            k = int(self.rng.choice(self.k_choices))
            rep_idx = self.rng.choice(self.max_reps, size=k, replace=False)
            trial = np.mean(
                self.eeg_mmap[idx, rep_idx][:, self.ch_indices, :],
                axis=0,
                dtype=np.float32,
            )
        else:
            trial = np.mean(
                self.eeg_mmap[idx, : self.eval_k][:, self.ch_indices, :],
                axis=0,
                dtype=np.float32,
            )

        if self.split == "train" and self.time_jitter > 0:
            shift = int(self.rng.integers(-self.time_jitter, self.time_jitter + 1))
            if shift != 0:
                trial = np.roll(trial, shift=shift, axis=-1)
                if shift > 0:
                    trial[:, :shift] = 0.0
                else:
                    trial[:, shift:] = 0.0

        if self.time_slice is not None:
            t0, t1 = self.time_slice
            trial = trial[:, t0:t1]

        trial = standardize_per_trial_per_channel(trial)

        if self.split == "train" and self.ch_dropout > 0.0:
            keep_mask = (self.rng.random(trial.shape[0]) >= self.ch_dropout).astype(np.float32)
            trial = trial * keep_mask[:, None]

        item: Dict[str, torch.Tensor] = {
            "eeg": torch.from_numpy(trial),
            "index": torch.tensor(idx, dtype=torch.long),
            "concept_id": torch.tensor(self.concept_ids[idx], dtype=torch.long),
        }
        if self.targets is not None:
            item["target"] = torch.from_numpy(self.targets[idx].copy())
        return item


class VectorizedEEGBatchIterator:
    """High-throughput GPU-resident or pinned-RAM vectorized EEG batch iterator.

    - ``resident='cuda'``: holds `(N, R, C_sel, T_full)` fp16 EEG & targets directly in GPU VRAM
      for single-subject training (zero per-item CPU overhead or H2D transfers).
    - ``resident='pinned'``: holds tensors in pinned system RAM and copies whole batches at once
      with `.to(device, non_blocking=True)` for multi-subject Phase 5 (> VRAM capacity).
    """

    def __init__(
        self,
        subjects: Union[Sequence[str], str],
        split: str = "train",
        target_array: Optional[np.ndarray] = None,
        channel_mode: str = "all63",
        time_slice: Optional[Tuple[int, int]] = None,
        batch_size: int = 512,
        drop_last: bool = True,
        concept_unique: bool = True,
        allowed_concept_ids: Optional[Sequence[int]] = None,
        random_subavg: bool = True,
        k_choices: Sequence[int] = (1, 2, 3, 4),
        eval_k: int = 4,
        time_jitter: int = 0,
        ch_dropout: float = 0.0,
        resident: str = "cuda",
        device: Optional[torch.device] = None,
        seed: int = 42,
        preloaded_buffers: Optional[Dict[str, object]] = None,
    ) -> None:
        if isinstance(subjects, str):
            subject_list = [subjects]
        else:
            subject_list = list(subjects)
        self.subjects = subject_list

        if resident not in ("cuda", "pinned"):
            raise ValueError(f"Unsupported resident='{resident}'; expected 'cuda' or 'pinned'.")

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if resident == "cuda" and self.device.type != "cuda":
            resident = "pinned"
        self.resident = resident
        self.split = split
        self.batch_size = int(batch_size)
        self.drop_last = drop_last
        self.concept_unique = concept_unique and (split == "train")
        self.random_subavg = random_subavg and (split == "train")
        self.k_choices = tuple(int(k) for k in k_choices)
        self.eval_k = int(eval_k)
        self.time_jitter = int(time_jitter)
        self.ch_dropout = float(ch_dropout)
        self.time_slice = time_slice
        self.seed = int(seed)

        if preloaded_buffers is not None:
            self.eeg_buf = preloaded_buffers["eeg_buf"]  # type: ignore[assignment]
            self.subject_ids_buf = preloaded_buffers["subject_ids_buf"]  # type: ignore[assignment]
            self.concept_ids_buf = preloaded_buffers["concept_ids_buf"]  # type: ignore[assignment]
            self.targets_buf = preloaded_buffers["targets_buf"]  # type: ignore[assignment]
            self.concept_ids_list = list(preloaded_buffers["concept_ids_list"])  # type: ignore[arg-type]
            self.subject_ids_list = list(preloaded_buffers["subject_ids_list"])  # type: ignore[arg-type]
            self.n_samples, self.max_reps, self.n_channels, self.n_times_full = self.eeg_buf.shape
        else:
            _, base_concept_ids, _ = load_splits_and_concepts(split)
            ch_idx = resolve_channel_indices(subject_list[0], channel_mode)

            eeg_parts: List[torch.Tensor] = []
            sub_id_parts: List[torch.Tensor] = []
            concept_parts: List[int] = []
            target_parts: List[torch.Tensor] = []

            base_target_t = (
                torch.from_numpy(np.asarray(target_array, dtype=np.float32))
                if target_array is not None
                else None
            )

            for s_idx, sub in enumerate(subject_list):
                arr = np.load(PATHS.processed / sub / f"{split}_eeg.npy", mmap_mode="r")
                sub_arr = np.asarray(arr[:, :, ch_idx, :], dtype=np.float16)
                eeg_parts.append(torch.from_numpy(sub_arr))
                sub_id_parts.append(torch.full((len(sub_arr),), s_idx, dtype=torch.long))
                concept_parts.extend(base_concept_ids)
                if base_target_t is not None:
                    target_parts.append(base_target_t)

            eeg_all = eeg_parts[0] if len(eeg_parts) == 1 else torch.cat(eeg_parts, dim=0)
            sub_all = sub_id_parts[0] if len(sub_id_parts) == 1 else torch.cat(sub_id_parts, dim=0)
            concepts_all = torch.tensor(concept_parts, dtype=torch.long)
            targets_all = (
                (target_parts[0] if len(target_parts) == 1 else torch.cat(target_parts, dim=0))
                if target_parts
                else None
            )

            self.n_samples, self.max_reps, self.n_channels, self.n_times_full = eeg_all.shape

            if self.resident == "cuda":
                self.eeg_buf = eeg_all.to(self.device)
                self.subject_ids_buf = sub_all.to(self.device)
                self.concept_ids_buf = concepts_all.to(self.device)
                self.targets_buf = targets_all.to(self.device) if targets_all is not None else None
            else:
                use_pin = torch.cuda.is_available()
                self.eeg_buf = eeg_all.pin_memory() if use_pin else eeg_all
                self.subject_ids_buf = sub_all.pin_memory() if use_pin else sub_all
                self.concept_ids_buf = concepts_all.pin_memory() if use_pin else concepts_all
                self.targets_buf = (
                    (targets_all.pin_memory() if use_pin else targets_all)
                    if targets_all is not None
                    else None
                )

            self.concept_ids_list = concept_parts
            self.subject_ids_list = sub_all.tolist()

        self.k_choices_t = torch.tensor(self.k_choices, dtype=torch.long, device=self.device)
        if self.concept_unique:
            if len(subject_list) > 1 or allowed_concept_ids is not None:
                self.sampler: Optional[Sampler[List[int]]] = SubjectBalancedConceptUniqueSampler(
                    self.concept_ids_list,
                    self.subject_ids_list,
                    batch_size=self.batch_size,
                    allowed_concept_ids=allowed_concept_ids,
                    drop_last=self.drop_last,
                    seed=self.seed,
                )
            else:
                self.sampler = ConceptUniqueBatchSampler(
                    self.concept_ids_list,
                    batch_size=self.batch_size,
                    drop_last=self.drop_last,
                    seed=self.seed,
                )
        else:
            self.sampler = None
        self._rng = np.random.default_rng(self.seed)

    def export_buffers(self) -> Dict[str, object]:
        """Return underlying tensors & index lists so multiple runs can share pinned RAM."""
        return {
            "eeg_buf": self.eeg_buf,
            "subject_ids_buf": self.subject_ids_buf,
            "concept_ids_buf": self.concept_ids_buf,
            "targets_buf": self.targets_buf,
            "concept_ids_list": self.concept_ids_list,
            "subject_ids_list": self.subject_ids_list,
        }

    def set_sampler_config(
        self,
        allowed_concept_ids: Optional[Sequence[int]] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Rebuild sampler (e.g. new bootstrap concept subset) without reloading buffers."""
        if seed is not None:
            self.seed = int(seed)
            self._rng = np.random.default_rng(self.seed)
        if self.concept_unique:
            if len(self.subjects) > 1 or allowed_concept_ids is not None:
                self.sampler = SubjectBalancedConceptUniqueSampler(
                    self.concept_ids_list,
                    self.subject_ids_list,
                    batch_size=self.batch_size,
                    allowed_concept_ids=allowed_concept_ids,
                    drop_last=self.drop_last,
                    seed=self.seed,
                )
            else:
                self.sampler = ConceptUniqueBatchSampler(
                    self.concept_ids_list,
                    batch_size=self.batch_size,
                    drop_last=self.drop_last,
                    seed=self.seed,
                )

    def __len__(self) -> int:
        if self.sampler is not None:
            return len(self.sampler)
        if self.drop_last:
            return self.n_samples // self.batch_size
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def _batch_indices_iter(self) -> Iterator[List[int]]:
        if self.sampler is not None:
            yield from self.sampler
        else:
            perm = self._rng.permutation(self.n_samples) if self.split == "train" else np.arange(self.n_samples)
            for start in range(0, len(perm), self.batch_size):
                chunk = perm[start : start + self.batch_size]
                if self.drop_last and len(chunk) < self.batch_size:
                    continue
                yield chunk.tolist()

    def _process_batch_on_device(self, eeg_raw: torch.Tensor) -> torch.Tensor:
        """Vectorized GPU sub-avg -> optional jitter -> slice -> standardize -> ch dropout."""
        b, max_r, c, t_full = eeg_raw.shape
        dev = eeg_raw.device

        if self.random_subavg:
            k_idx = torch.randint(0, len(self.k_choices_t), (b,), device=dev)
            k = self.k_choices_t[k_idx]  # (B,)
            # Uniform random permutation rank in [0..max_r-1] per row -> exact without-replacement mask.
            perm_rank = torch.rand((b, max_r), device=dev).argsort(dim=1).argsort(dim=1)
            mask = (perm_rank < k[:, None]).to(torch.float32)  # (B, R)
            trial = (eeg_raw.float() * mask[:, :, None, None]).sum(dim=1) / k[:, None, None].float()
        else:
            use_k = min(self.eval_k, max_r)
            trial = eeg_raw[:, :use_k].float().mean(dim=1)

        if self.split == "train" and self.time_jitter > 0:
            shifts = torch.randint(-self.time_jitter, self.time_jitter + 1, (b,), device=dev)
            base_t = torch.arange(t_full, device=dev)[None, :]
            src_t = base_t - shifts[:, None]
            valid = (src_t >= 0) & (src_t < t_full)
            src_clamped = src_t.clamp(0, t_full - 1)[:, None, :].expand(-1, c, -1)
            trial = trial.gather(2, src_clamped) * valid[:, None, :].to(trial.dtype)

        if self.time_slice is not None:
            t0, t1 = self.time_slice
            trial = trial[:, :, t0:t1]

        trial = standardize_per_trial_per_channel_torch(trial)

        if self.split == "train" and self.ch_dropout > 0.0:
            keep = (torch.rand((b, c, 1), device=dev) >= self.ch_dropout).to(trial.dtype)
            trial = trial * keep

        return trial

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        for idx_list in self._batch_indices_iter():
            if self.resident == "cuda":
                idx_t = torch.tensor(idx_list, dtype=torch.long, device=self.device)
                eeg_raw = self.eeg_buf[idx_t]
                cids = self.concept_ids_buf[idx_t]
                sids = self.subject_ids_buf[idx_t]
                targets = self.targets_buf[idx_t] if self.targets_buf is not None else None
            else:
                idx_t = torch.tensor(idx_list, dtype=torch.long)
                eeg_raw = self.eeg_buf[idx_t].to(self.device, non_blocking=True)
                cids = self.concept_ids_buf[idx_t].to(self.device, non_blocking=True)
                sids = self.subject_ids_buf[idx_t].to(self.device, non_blocking=True)
                targets = (
                    self.targets_buf[idx_t].to(self.device, non_blocking=True)
                    if self.targets_buf is not None
                    else None
                )
                idx_t = idx_t.to(self.device, non_blocking=True)

            out: Dict[str, torch.Tensor] = {
                "eeg": self._process_batch_on_device(eeg_raw),
                "index": idx_t,
                "concept_id": cids,
                "subject_id": sids,
            }
            if targets is not None:
                out["target"] = targets
            yield out
