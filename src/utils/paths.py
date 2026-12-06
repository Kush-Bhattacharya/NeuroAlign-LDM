"""Project root anchoring and canonical directory paths."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical project paths anchored at ``PROJECT_ROOT``."""

    root: Path = PROJECT_ROOT
    configs: Path = PROJECT_ROOT / "configs"
    data: Path = PROJECT_ROOT / "data"
    raw_scratch: Path = PROJECT_ROOT / "data" / "raw_scratch"
    imgs: Path = PROJECT_ROOT / "data" / "imgs"
    targets: Path = PROJECT_ROOT / "data" / "targets"
    splits: Path = PROJECT_ROOT / "data" / "targets" / "splits.json"
    processed: Path = PROJECT_ROOT / "data" / "processed"
    resting_optional: Path = PROJECT_ROOT / "data" / "resting_optional"
    fmri_optional: Path = PROJECT_ROOT / "data" / "fmri_optional"
    outputs: Path = PROJECT_ROOT / "outputs"
    checkpoints: Path = PROJECT_ROOT / "outputs" / "checkpoints"
    figures: Path = PROJECT_ROOT / "outputs" / "figures"
    metrics: Path = PROJECT_ROOT / "outputs" / "metrics"
    reconstructions: Path = PROJECT_ROOT / "outputs" / "reconstructions"
    demo_cache: Path = PROJECT_ROOT / "outputs" / "demo_cache"

    def subject_dir(self, subject_id: str) -> Path:
        """Create (if needed) and return the processed directory for ``subject_id``."""
        path = self.processed / subject_id
        path.mkdir(parents=True, exist_ok=True)
        return path


PATHS = ProjectPaths()
