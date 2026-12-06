"""Step 0: Phase 5 Hardware Throughput Benchmark (CPU + 48 GB RAM + RTX 4050)."""

import gc
import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.data.dataloader import standardize_per_trial_per_channel_torch
from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.utils.paths import PATHS
from src.utils.seed import set_seed

VRAM_LIMIT_GB = 5.20
RAM_BUDGET_GB = 36.0


def _benchmark_batch_size(
    batch_size: int,
    eeg_pinned: torch.Tensor,
    targets_pinned: torch.Tensor,
    sids_pinned: torch.Tensor,
    device: torch.device,
    n_subjects: int = 10,
    n_steps: int = 30,
) -> Dict[str, Any]:
    """Measure throughput, data-wait %, and peak VRAM for one batch size."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    adapters = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in range(n_subjects)]).to(device)
    backbone = BrainCLIP(in_channels=63, n_times=120).to(device)
    params = list(adapters.parameters()) + list(backbone.parameters())
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=5e-2)

    n_total = len(eeg_pinned)
    k_choices_t = torch.tensor([1, 2, 3, 4], dtype=torch.long, device=device)

    data_wait_s = 0.0
    compute_s = 0.0
    warmup_steps = 5

    for step in range(n_steps + warmup_steps):
        idx = torch.randint(0, n_total, (batch_size,), dtype=torch.long)

        t0 = time.perf_counter()
        eeg_raw = eeg_pinned[idx].to(device, non_blocking=True)
        yb = F.normalize(targets_pinned[idx].to(device, non_blocking=True), dim=-1)
        sb = sids_pinned[idx].to(device, non_blocking=True)

        # Vectorized GPU sub-averaging + slicing [40:160] + per-trial/per-channel std.
        b, max_r, _, _ = eeg_raw.shape
        k = k_choices_t[torch.randint(0, 4, (b,), device=device)]
        perm_rank = torch.rand((b, max_r), device=device).argsort(dim=1).argsort(dim=1)
        mask = (perm_rank < k[:, None]).to(torch.float32)
        trial = (eeg_raw.float() * mask[:, :, None, None]).sum(dim=1) / k[:, None, None].float()
        xb = standardize_per_trial_per_channel_torch(trial[:, :, 40:160])
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Apply per-subject adapters via mask/indexing.
            x_ad = torch.empty_like(xb)
            for s_i in range(n_subjects):
                m = sb == s_i
                if m.any():
                    x_ad[m] = adapters[s_i](xb[m])
            z = backbone(x_ad)
            logits = backbone.clamped_logit_scale() * (z @ yb.T)
            labels = torch.arange(b, device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            loss = loss + 0.1 * (1.0 - torch.sum(z * yb, dim=-1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        if step >= warmup_steps:
            data_wait_s += t1 - t0
            compute_s += t2 - t1

    peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
    peak_res_gb = torch.cuda.max_memory_reserved() / (1024**3)
    total_s = data_wait_s + compute_s
    total_samples = n_steps * batch_size
    throughput = total_samples / max(total_s, 1e-6)
    data_wait_pct = 100.0 * data_wait_s / max(total_s, 1e-6)

    del adapters, backbone, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "batch_size": batch_size,
        "samples_per_sec": round(throughput, 1),
        "data_wait_pct": round(data_wait_pct, 2),
        "compute_pct": round(100.0 - data_wait_pct, 2),
        "peak_allocated_gb": round(peak_alloc_gb, 3),
        "peak_reserved_gb": round(peak_res_gb, 3),
        "within_vram_cap": bool(peak_res_gb <= VRAM_LIMIT_GB and peak_alloc_gb <= VRAM_LIMIT_GB),
    }


def main() -> None:
    """Benchmark CPU, RAM, and GPU throughput and write winning profile to stage_multisubject.yaml."""
    set_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 5 hardware benchmark.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    logical_cpus = os.cpu_count() or 8
    vm = psutil.virtual_memory()
    ram_total_gb = vm.total / (1024**3)
    ram_avail_gb = vm.available / (1024**3)

    # Optimal preprocessing concurrency: ~3.5 GB peak RAM per raw session worker.
    max_ram_workers = max(1, int(min(RAM_BUDGET_GB, ram_avail_gb * 0.75) // 4.0))
    preproc_workers = min(max_ram_workers, max(1, logical_cpus // 6), 4)
    mne_n_jobs = max(1, min(4, logical_cpus // preproc_workers))

    # Allocate a representative pinned-RAM buffer (~3.0 GB, scaled across 10 subjects)
    # so pinned H2D transfer throughput matches real multi-subject Phase 5 behavior.
    n_synth = 29080  # 2 * 14540 (~2.8 GB fp16 pinned buffer)
    eeg_pinned = torch.randn((n_synth, 4, 63, 200), dtype=torch.float16).pin_memory()
    targets_pinned = F.normalize(torch.randn((n_synth, 1024), dtype=torch.float32), dim=-1).pin_memory()
    sids_pinned = torch.randint(0, 10, (n_synth,), dtype=torch.long).pin_memory()

    batch_results: List[Dict[str, Any]] = []
    for bs in (256, 512, 768, 1024):
        try:
            res = _benchmark_batch_size(bs, eeg_pinned, targets_pinned, sids_pinned, device)
            batch_results.append(res)
            print(
                f"  bs={bs:4d}: {res['samples_per_sec']:8.1f} samp/s | "
                f"data_wait={res['data_wait_pct']:5.1f}% | "
                f"alloc={res['peak_allocated_gb']:.2f} GB | res={res['peak_reserved_gb']:.2f} GB | "
                f"{'PASS' if res['within_vram_cap'] else 'EXCEEDED'}"
            )
        except torch.cuda.OutOfMemoryError:
            batch_results.append({"batch_size": bs, "oom": True, "within_vram_cap": False})
            print(f"  bs={bs:4d}: OOM")
            gc.collect()
            torch.cuda.empty_cache()

    del eeg_pinned, targets_pinned, sids_pinned
    gc.collect()

    valid = [r for r in batch_results if r.get("within_vram_cap")]
    if not valid:
        raise RuntimeError("No batch size stayed within 5.20 GB VRAM limit!")

    # Highest throughput valid batch size; also record best contrastive sweet spot <= 512.
    fastest = max(valid, key=lambda r: r["samples_per_sec"])
    sweet_candidates = [r for r in valid if r["batch_size"] in (256, 512)]
    sweet_spot = max(sweet_candidates, key=lambda r: r["samples_per_sec"]) if sweet_candidates else fastest

    hw_profile = {
        "cpu_logical": logical_cpus,
        "ram_total_gb": round(ram_total_gb, 2),
        "ram_avail_gb": round(ram_avail_gb, 2),
        "preproc_workers": preproc_workers,
        "mne_n_jobs": mne_n_jobs,
        "gpu_name": torch.cuda.get_device_name(0),
        "use_ram_preload": bool(ram_avail_gb >= 18.0),
        "pin_memory": True,
        "amp_dtype": "bfloat16",
        "optimal_batch_size": int(sweet_spot["batch_size"]),
        "fastest_raw_batch_size": int(fastest["batch_size"]),
        "samples_per_sec": float(sweet_spot["samples_per_sec"]),
        "peak_vram_gb": float(sweet_spot["peak_reserved_gb"]),
        "batch_sweep": batch_results,
    }

    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    out_json = PATHS.metrics / "phase5_hardware_benchmark.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(hw_profile, f, indent=2)

    cfg_path = PATHS.configs / "stage_multisubject.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["hardware"] = {
        "optimal_batch_size": hw_profile["optimal_batch_size"],
        "fastest_raw_batch_size": hw_profile["fastest_raw_batch_size"],
        "use_ram_preload": hw_profile["use_ram_preload"],
        "pin_memory": hw_profile["pin_memory"],
        "amp_dtype": hw_profile["amp_dtype"],
        "preproc_workers": hw_profile["preproc_workers"],
        "mne_n_jobs": hw_profile["mne_n_jobs"],
        "peak_vram_gb": hw_profile["peak_vram_gb"],
        "samples_per_sec": hw_profile["samples_per_sec"],
    }
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(
        f"\nHardware profile saved to {out_json} and {cfg_path}: "
        f"optimal_bs={hw_profile['optimal_batch_size']} ({hw_profile['samples_per_sec']:.1f} samp/s, "
        f"peak_vram={hw_profile['peak_vram_gb']:.2f} GB), preproc_workers={preproc_workers}, mne_n_jobs={mne_n_jobs}"
    )


if __name__ == "__main__":
    main()
