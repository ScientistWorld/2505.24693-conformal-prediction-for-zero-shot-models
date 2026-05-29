"""EuroSAT metadata and lightweight loading helpers.

The paper evaluates EuroSAT through the CLIP benchmark split. The public
EuroSAT RGB archive does not ship that split, so this environment builds a
deterministic stratified subset with the same 8,100-image test-set size.
"""

from __future__ import annotations

import random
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

EUROSAT_PROMPT_NAMES = [
    "annual crop land",
    "forest",
    "herbaceous vegetation land",
    "highway",
    "industrial buildings",
    "pasture land",
    "permanent crop land",
    "residential buildings",
    "river",
    "sea or lake",
]

EUROSAT_TEMPLATE = "A centered satellite photo of {}"


def ensure_eurosat_extracted(download_dir: Path | str = "data/downloads/eurosat") -> Path:
    """Return the extracted EuroSAT image root, extracting the zip if needed."""

    download_dir = Path(download_dir)
    root = download_dir / "2750"
    if root.exists():
        return root

    nested_root = download_dir / "EuroSAT" / "2750"
    if nested_root.exists():
        return nested_root

    archive = download_dir / "EuroSAT.zip"
    if not archive.exists():
        raise FileNotFoundError(
            f"Missing {archive}. Run scripts/download.sh before launching experiments."
        )

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(download_dir)

    if nested_root.exists():
        return nested_root
    if root.exists():
        return root
    raise FileNotFoundError("EuroSAT archive extracted, but no 2750/ directory was found.")


def stratified_image_index(
    image_root: Path | str,
    limit_per_class: int | None = 810,
    seed: int = 2026,
) -> tuple[list[str], list[int]]:
    """Return deterministic image paths and labels in class-balanced order."""

    image_root = Path(image_root)
    paths: list[str] = []
    labels: list[int] = []
    rng = random.Random(seed)

    for label, class_name in enumerate(EUROSAT_CLASSES):
        class_dir = image_root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing EuroSAT class directory: {class_dir}")
        class_paths = sorted(str(p) for p in class_dir.glob("*.jpg"))
        if limit_per_class is not None:
            if len(class_paths) < limit_per_class:
                raise ValueError(
                    f"Class {class_name} has {len(class_paths)} images, "
                    f"less than requested limit_per_class={limit_per_class}."
                )
            rng.shuffle(class_paths)
            class_paths = sorted(class_paths[:limit_per_class])
        paths.extend(class_paths)
        labels.extend([label] * len(class_paths))

    order = list(range(len(paths)))
    rng.shuffle(order)
    return [paths[i] for i in order], [labels[i] for i in order]


def eurosat_prompts() -> list[str]:
    return [EUROSAT_TEMPLATE.format(name) for name in EUROSAT_PROMPT_NAMES]
