"""Phase 5 (optional): Train THINGS-fMRI teacher & run EEG distillation A/B check."""

import argparse
import json
from typing import Any, Dict

from src.utils.paths import PATHS


def run_fmri_teacher_ablation() -> Dict[str, Any]:
    """Inspect PATHS.fmri_optional; train fMRI teacher if betas exist, else skip cleanly."""
    fmri_files = [
        p for p in PATHS.fmri_optional.iterdir()
        if p.is_file() and p.name != ".gitkeep"
    ] if PATHS.fmri_optional.is_dir() else []

    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    out_json = PATHS.metrics / "phase5_fmri_ablation_val.json"

    if not fmri_files:
        payload = {
            "status": "skipped_no_fmri_data_present",
            "fmri_dir": str(PATHS.fmri_optional.relative_to(PATHS.root).as_posix()),
            "files_found": [],
        }
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Optional fMRI teacher: {payload['status']} (saved {out_json})")
        return payload

    # If fMRI files are added later, plug in Ridge/FMRITeacherMLP distillation here.
    payload = {
        "status": "fmri_files_detected_custom_loader_required",
        "files_found": [p.name for p in fmri_files],
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional THINGS-fMRI teacher ablation.")
    parser.parse_args()
    run_fmri_teacher_ablation()


if __name__ == "__main__":
    main()
