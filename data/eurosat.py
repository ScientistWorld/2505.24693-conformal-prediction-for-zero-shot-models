"""EuroSAT metadata and image indexing.

The paper uses CLIP zero-shot logits on EuroSAT with the CoOp class names and
the template "a centered satellite photo of {}." (paper Appendix C, Table 4).
This module indexes every image of the public EuroSAT RGB release (27,000
images, 10 classes) in a deterministic order. Logit extraction lives in
``data/extract_logits.py``.
"""

from __future__ import annotations

import zipfile
from pathlib import Path


EUROSAT_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

# CoOp / paper class names for the text prompts.
EUROSAT_PROMPT_NAMES = [
    "Annual Crop Land",
    "Forest",
    "Herbaceous Vegetation Land",
    "Highway or Road",
    "Industrial Buildings",
    "Pasture Land",
    "Permanent Crop Land",
    "Residential Buildings",
    "River",
    "Sea or Lake",
]

EUROSAT_TEMPLATE = "a centered satellite photo of {}."


def eurosat_prompts() -> list[str]:
    return [EUROSAT_TEMPLATE.format(name) for name in EUROSAT_PROMPT_NAMES]


def ensure_eurosat_extracted(download_dir: Path | str = "data/downloads/eurosat") -> Path:
    """Return the directory holding the 10 class folders, extracting if needed."""

    download_dir = Path(download_dir)
    for candidate in (download_dir / "EuroSAT_RGB", download_dir / "2750",
                      download_dir / "EuroSAT" / "2750"):
        if (candidate / EUROSAT_CLASSES[0]).is_dir():
            return candidate

    archives = [download_dir / "EuroSAT_RGB.zip", download_dir / "EuroSAT.zip"]
    archive = next((a for a in archives if a.exists()), None)
    if archive is None:
        raise FileNotFoundError(
            f"No EuroSAT archive in {download_dir}. Run scripts/download.sh first."
        )
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(download_dir)
    for candidate in (download_dir / "EuroSAT_RGB", download_dir / "2750",
                      download_dir / "EuroSAT" / "2750"):
        if (candidate / EUROSAT_CLASSES[0]).is_dir():
            return candidate
    raise FileNotFoundError("EuroSAT archive extracted, but no class folders were found.")


def full_image_index(image_root: Path | str) -> tuple[list[str], list[int]]:
    """Return (relative paths, labels) for every EuroSAT image, sorted by class then name."""

    image_root = Path(image_root)
    paths: list[str] = []
    labels: list[int] = []
    for label, class_name in enumerate(EUROSAT_CLASSES):
        class_dir = image_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing EuroSAT class directory: {class_dir}")
        files = sorted(p.name for p in class_dir.glob("*.jpg"))
        paths.extend(f"{class_name}/{name}" for name in files)
        labels.extend([label] * len(files))
    return paths, labels
