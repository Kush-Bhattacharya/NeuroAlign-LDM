"""Create clean, non-bloated team-shareable zip archives in Downloads (CPU-only)."""

import os
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.paths import PATHS


ARCHIVE_TOP = "NeuroAlign-LDM"
DEFAULT_OUT_ZIP = Path(r"C:\Users\Kush\Downloads\NeuroAlign-LDM_TeamShare.zip")
DEFAULT_LITE_ZIP = Path(r"C:\Users\Kush\Downloads\NeuroAlign-LDM_TeamShare_Lite.zip")

EXCLUDED_DIR_PARTS = {
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".vscode",
    ".git",
    ".idea",
}
EXCLUDED_EXTS = {".pyc", ".pyo", ".log", ".tmp", ".zip"}
FORBIDDEN_PREFIXES = (
    f"{ARCHIVE_TOP}/data/imgs/",
    f"{ARCHIVE_TOP}/data/raw_scratch/",
    f"{ARCHIVE_TOP}/data/processed/",
    f"{ARCHIVE_TOP}/data/fmri_optional/",
    f"{ARCHIVE_TOP}/.venv/",
    f"{ARCHIVE_TOP}/outputs/reconstructions/",
    f"{ARCHIVE_TOP}/outputs/checkpoints/",
)


def _is_clean_rel(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    if any(p in EXCLUDED_DIR_PARTS for p in parts):
        return False
    suffix = Path(rel_posix).suffix.lower()
    if suffix in EXCLUDED_EXTS:
        return False
    return True


def _pick_latest_bundle(outputs_dir: Path) -> Optional[Path]:
    final_b = outputs_dir / "final_bundle_phase8_test"
    if final_b.is_dir():
        return final_b
    pilots = sorted([p for p in outputs_dir.glob("pilot_bundle_*") if p.is_dir()])
    return pilots[-1] if pilots else None


def _build_readme_data() -> str:
    return """# THINGS-EEG2 Data Directory (Not Bundled in Team Share Zip)

Raw and preprocessed THINGS-EEG2 EEG and image files (`>100 GB` raw / `~20 GB` processed) were intentionally excluded from the team-share archive to keep sharing lightweight.

## How to Restore Full Retraining Data

1. Download the official **THINGS-EEG2** dataset (Gifford et al., 2022) from OSF:
   `https://osf.io/3jk45/`
2. Place stimulus images under `data/imgs/` (`training_images/`, `test_images/`) matching `data/targets/splits.json`.
3. Place raw per-subject EEG recordings under `data/raw_scratch/sub-01/` ... `sub-10/`.
4. Run preprocessing (`sub-01` .. `sub-10`) cleanly via:
   ```powershell
   python -m src.data.preprocess_subject --subject sub-08
   ```
5. Precomputed split definitions and CLIP target norm statistics are already bundled inside `data/targets/*.json`.
"""


def _build_team_quickstart(latest_bundle_name: str, cpu_demo_rel: Optional[str], has_rsvp: bool) -> str:
    rsvp_line = (
        f"- **Interactive 60s Panel RSVP Challenge:** Double-click `outputs/{latest_bundle_name}/rsvp_panel_game.html` (no Python required).\n"
        if has_rsvp
        else ""
    )
    cpu_line = (
        f"python {cpu_demo_rel}\n"
        if cpu_demo_rel
        else f"# Check outputs/{latest_bundle_name}/ for CPU replay scripts\n"
    )
    return f"""# NeuroAlign-LDM — Team Quickstart Guide

Welcome! Everything here runs **100% offline with zero GPU required** for viewing results, exploring reconstructions, and replaying neural predictions on CPU.

## 1. Zero-Install Viewing (Any Laptop, No Python Needed)

Double-click directly inside `NeuroAlign-LDM/`:
- **16:9 Slide Deck:** `outputs/presentation/slides.pptx` (18 slides + backup, embedded figures & speaker notes)
- **Academic Technical Report:** `outputs/presentation/report.pdf` (and editable `report.docx`)
- **Offline Interactive Architecture Panel:** `outputs/presentation/panel.html` (works via `file://` with zero network requests)
- **Master Audit Portfolio HTML:** `outputs/{latest_bundle_name}/present_final.html` (or latest `present_*.html`)
{rsvp_line}
## 2. Offline Interactive Streamlit Demo & Live CPU Replay

From the extracted `NeuroAlign-LDM/` root folder:
```powershell
python -m venv .venv
.\\.venv\\Scripts\\activate
pip install -r requirements.txt

# Launch the interactive offline EEG-to-Image explorer (uses outputs/demo_cache/):
streamlit run app/demo.py

# Run standalone zero-GPU model inference & metric verification (~3-4s on CPU):
{cpu_line}```

## 3. What Was Intentionally Excluded (How to Retrain)

To keep this zip cleanly shareable instead of >120 GB:
- Excluded `data/imgs/`, `data/raw_scratch/`, `data/processed/`, `data/fmri_optional/`, large target `.npy` caches, `.venv/`, `outputs/reconstructions/`, and duplicate per-phase checkpoints in `outputs/checkpoints/`.
- Only tiny metadata JSONs (`data/targets/*.json`) and the portable CPU models + sample pack inside `outputs/{latest_bundle_name}/` are bundled.
- See `data/README_DATA.md` for OSF (`osf.io/3jk45`) download & preprocessing instructions if you want to retrain from raw EEG.
"""


def collect_entries(
    lite: bool = False,
) -> Tuple[List[Tuple[Optional[Path], str, Optional[bytes]]], str]:
    """Collect `(disk_path_or_None, arcname, raw_bytes_or_None)` deterministically."""
    entries: List[Tuple[Optional[Path], str, Optional[bytes]]] = []
    seen_arcs = set()

    def add_file(disk_p: Path, rel_arc: str) -> None:
        rel_posix = rel_arc.replace("\\", "/")
        if not _is_clean_rel(rel_posix):
            return
        arc = f"{ARCHIVE_TOP}/{rel_posix}"
        if arc in seen_arcs:
            return
        seen_arcs.add(arc)
        entries.append((disk_p, arc, None))

    def add_bytes(rel_arc: str, data: bytes) -> None:
        arc = f"{ARCHIVE_TOP}/{rel_arc.replace(chr(92), '/')}"
        if arc not in seen_arcs:
            seen_arcs.add(arc)
            entries.append((None, arc, data))

    # 1. Core code & root config files
    for folder in ("src", "scripts", "app", "tests", "configs"):
        fp = PATHS.root / folder
        if fp.is_dir():
            for f in sorted(fp.rglob("*")):
                if f.is_file():
                    add_file(f, f.relative_to(PATHS.root).as_posix())

    for root_fn in ("requirements.txt", "pyproject.toml", "setup.py", "README.md", ".gitignore"):
        rp = PATHS.root / root_fn
        if rp.is_file():
            add_file(rp, root_fn)

    # 2. Tiny data/targets/*.json metadata + data/README_DATA.md + empty placeholder folders (dirs only, 0 files)
    if (PATHS.targets).is_dir():
        for jf in sorted(PATHS.targets.glob("*.json")):
            if jf.is_file():
                add_file(jf, jf.relative_to(PATHS.root).as_posix())
    add_bytes("data/README_DATA.md", _build_readme_data().encode("utf-8"))
    for empty_d in ("data/imgs/", "data/raw_scratch/", "data/processed/"):
        arc_dir = f"{ARCHIVE_TOP}/{empty_d}"
        if arc_dir not in seen_arcs:
            seen_arcs.add(arc_dir)
            entries.append((None, arc_dir, b""))

    # 3. Presentation, Metrics, Figures
    for out_sub in ("presentation", "metrics", "figures"):
        sp = PATHS.outputs / out_sub
        if sp.is_dir():
            for f in sorted(sp.rglob("*")):
                if f.is_file():
                    add_file(f, f.relative_to(PATHS.root).as_posix())

    # 4. Offline Streamlit demo cache (full archive includes WebP cache; lite omits binary demo_cache/ or keeps light metadata)
    if not lite and PATHS.demo_cache.is_dir():
        for f in sorted(PATHS.demo_cache.rglob("*")):
            if f.is_file():
                add_file(f, f.relative_to(PATHS.root).as_posix())

    # 5. Deduplicated audit bundles (latest keeps portable_cpu_models & sample_pack)
    latest_bundle = _pick_latest_bundle(PATHS.outputs)
    latest_name = latest_bundle.name if latest_bundle else "final_bundle_phase8_test"

    bundles = sorted(
        list(PATHS.outputs.glob("pilot_bundle_*")) + list(PATHS.outputs.glob("final_bundle_*"))
    )
    cpu_demo_rel: Optional[str] = None
    has_rsvp = False

    for bdir in bundles:
        if not bdir.is_dir():
            continue
        is_latest = latest_bundle is not None and bdir.resolve() == latest_bundle.resolve()

        # Root metadata / reports / scripts inside bundle
        for f in sorted(bdir.iterdir()):
            if not f.is_file():
                continue
            rel = f.relative_to(PATHS.root).as_posix()
            name = f.name
            suf = f.suffix.lower()
            if name == "rsvp_panel_game.html":
                add_file(f, rel)
                has_rsvp = True
                continue
            if suf in (".md", ".json", ".txt") or (suf == ".py" and name.startswith("run_cpu_demo")):
                if lite and f.stat().st_size > 5 * 1024 * 1024:
                    continue
                add_file(f, rel)
                if is_latest and name.startswith("run_cpu_demo"):
                    cpu_demo_rel = rel
            elif suf == ".html":
                if not lite:
                    add_file(f, rel)
            elif is_latest and not lite and name.startswith("sample_") and suf == ".npz":
                add_file(f, rel)

        if is_latest and not lite:
            pcm = bdir / "portable_cpu_models"
            if pcm.is_dir():
                for mf in sorted(pcm.rglob("*")):
                    if mf.is_file():
                        add_file(mf, mf.relative_to(PATHS.root).as_posix())

    # 6. Auto-generated TEAM_QUICKSTART.md at zip root
    add_bytes("TEAM_QUICKSTART.md", _build_team_quickstart(latest_name, cpu_demo_rel, has_rsvp).encode("utf-8"))
    return entries, latest_name


def write_and_verify_zip(
    zip_path: Path,
    entries: List[Tuple[Optional[Path], str, Optional[bytes]]],
) -> Dict[str, object]:
    """Write zip with DEFLATE level 6, run testzip(), assert zero forbidden files, and summarize."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for disk_p, arc, raw_bytes in entries:
            if arc.endswith("/"):
                zi = zipfile.ZipInfo(arc)
                zi.external_attr = 0o755 << 16 | 0x10
                zf.writestr(zi, b"")
            elif disk_p is not None:
                zf.write(disk_p, arcname=arc)
            else:
                zf.writestr(arc, raw_bytes or b"")

    # Verification checks
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_entry = zf.testzip()
        if bad_entry is not None:
            raise RuntimeError(f"Zip integrity check failed on member: {bad_entry}")

        infos = zf.infolist()
        file_infos = [i for i in infos if not i.is_dir()]
        for fi in file_infos:
            for pref in FORBIDDEN_PREFIXES:
                if fi.filename.startswith(pref):
                    raise RuntimeError(f"Forbidden path leaked into archive: {fi.filename}")
            if fi.filename.startswith(f"{ARCHIVE_TOP}/data/") and Path(fi.filename).suffix.lower() in (".npy", ".npz", ".joblib", ".zip"):
                raise RuntimeError(f"Forbidden data binary leaked into archive: {fi.filename}")

        uncomp_mb = sum(i.file_size for i in file_infos) / (1024**2)
        comp_mb = zip_path.stat().st_size / (1024**2)

        folder_comp: Dict[str, int] = defaultdict(int)
        folder_uncomp: Dict[str, int] = defaultdict(int)
        for fi in file_infos:
            parts = fi.filename.split("/")
            bucket = "/".join(parts[1:3]) if len(parts) > 2 and parts[1] == "outputs" else (parts[1] if len(parts) > 2 else "(root)")
            folder_comp[bucket] += fi.compress_size
            folder_uncomp[bucket] += fi.file_size

        top10 = sorted(file_infos, key=lambda x: x.compress_size, reverse=True)[:10]

    return {
        "zip_path": str(zip_path),
        "n_files": len(file_infos),
        "n_dirs": len(infos) - len(file_infos),
        "uncompressed_mb": round(uncomp_mb, 2),
        "compressed_mb": round(comp_mb, 2),
        "folder_breakdown": sorted(
            [(k, round(folder_uncomp[k] / (1024**2), 2), round(folder_comp[k] / (1024**2), 2)) for k in folder_comp],
            key=lambda x: -x[2],
        ),
        "top10": [
            (t.filename, round(t.file_size / (1024**2), 2), round(t.compress_size / (1024**2), 2))
            for t in top10
        ],
    }


def _print_summary(label: str, stats: Dict[str, object]) -> None:
    print(f"\n=== {label} ===")
    print(f"Path:            {stats['zip_path']}")
    print(f"Files / Dirs:    {stats['n_files']} files, {stats['n_dirs']} empty placeholder dirs")
    print(f"Uncompressed:    {stats['uncompressed_mb']} MB")
    print(f"Compressed:      {stats['compressed_mb']} MB (testzip() == None, 0 forbidden files)")
    print("Folder Breakdown (uncompressed -> compressed MB):")
    for folder, u_mb, c_mb in stats["folder_breakdown"]:  # type: ignore[attr-defined]
        print(f"  {folder:34s} {u_mb:7.2f} MB -> {c_mb:7.2f} MB")
    print("Top 10 Largest Entries:")
    for fn, u_mb, c_mb in stats["top10"]:  # type: ignore[attr-defined]
        print(f"  {c_mb:6.2f} MB (raw {u_mb:6.2f} MB)  {fn}")


def main() -> None:
    entries_full, _ = collect_entries(lite=False)
    stats_full = write_and_verify_zip(DEFAULT_OUT_ZIP, entries_full)
    _print_summary("PRIMARY TEAM SHARE ZIP", stats_full)

    if float(stats_full["compressed_mb"]) > 150.0:  # type: ignore[arg-type]
        entries_lite, _ = collect_entries(lite=True)
        stats_lite = write_and_verify_zip(DEFAULT_LITE_ZIP, entries_lite)
        _print_summary("COMPANION LITE ZIP (>150 MB trigger)", stats_lite)


if __name__ == "__main__":
    main()
