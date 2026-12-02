"""Read DeepGlobe images and RGB segmentation masks."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image


def read_palette(path: Path) -> dict[str, tuple[int, int, int]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"name", "r", "g", "b"} <= set(rows.fieldnames or ()):
            raise ValueError(f"{path}: expected the CSV columns name,r,g,b")

        palette = {}
        for row in rows:
            name = (row["name"] or "").strip()
            try:
                color = (int(row["r"]), int(row["g"]), int(row["b"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{rows.line_num}: RGB channels must be integers") from exc

            if not name or name in palette or color in palette.values():
                raise ValueError(f"{path}:{rows.line_num}: class names and RGB colors must be unique")
            if any(channel < 0 or channel > 255 for channel in color):
                raise ValueError(f"{path}:{rows.line_num}: RGB channels must be between 0 and 255")
            palette[name] = color

    if len(palette) < 2:
        raise ValueError(f"{path}: at least two classes are required")
    return palette


def image_mask_pairs(
    folder: Path, *, allow_unlabeled: bool = False
) -> list[tuple[Path, Path]]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {folder}")

    pairs = []
    for image_path in sorted(folder.glob("*_sat.jpg")):
        stem = image_path.name.removesuffix("_sat.jpg")
        mask_path = folder / f"{stem}_mask.png"
        if not mask_path.is_file():
            if allow_unlabeled:
                continue
            raise FileNotFoundError(f"Missing mask for {image_path.name}: {mask_path}")
        pairs.append((image_path, mask_path))
    if not pairs and not allow_unlabeled:
        raise ValueError(f"No satellite images (*_sat.jpg) found in {folder}")
    return pairs


def read_image(path: Path, size: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    with Image.open(path) as image:
        resized = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
        return np.asarray(resized, dtype=np.float32) / np.float32(255), image.size


def read_mask(path: Path, size: tuple[int, int], palette: dict) -> np.ndarray:
    with Image.open(path) as mask:
        resized = mask.convert("RGB").resize(size, Image.Resampling.NEAREST)
        colors = np.asarray(resized)

    labels = np.full(colors.shape[:2], -1, dtype=np.int32)
    for index, color in enumerate(palette.values()):
        labels[np.all(colors == color, axis=-1)] = index

    unrecognized = labels == -1
    if np.any(unrecognized):
        unknown_label = list(palette).index("unknown") if "unknown" in palette else None
        if unknown_label is None:
            rgb = tuple(int(channel) for channel in colors[unrecognized][0])
            raise ValueError(f"{path}: color {rgb} is absent from the class palette")
        labels[unrecognized] = unknown_label
    return labels
