"""Dataset folder layout and image loading (EXIF-transposed RGB)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from .ignore_artifact import (
    IgnoreArtifactRule,
    IgnoreArtifactRuleError,
    build_ignore_artifact_mask,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class DatasetError(ValueError):
    """The dataset folder is unusable."""


@dataclass(frozen=True)
class ImageEntry:
    """One image of the dataset.

    Attributes:
        stem: File name without extension; the image's key everywhere.
        path: Path of the image file.
    """

    stem: str
    path: Path


class Dataset:
    """A dataset folder.

    Reads ``root/images/*``; writes ``labels/``, ``.samat/``, ``metadata.json``
    and ``classes.json``.

    Args:
        root: The dataset folder.

    Raises:
        DatasetError: If ``images/`` is missing, holds no images, or two images
            share a stem.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.images_dir = self.root / "images"
        if not self.images_dir.is_dir():
            raise DatasetError(
                f"The folder must contain an 'images' sub-folder:\n{self.root}"
            )
        paths_by_stem: dict[str, Path] = {}
        for path in _image_files(self.images_dir):
            if path.stem in paths_by_stem:
                first = paths_by_stem[path.stem].name
                raise DatasetError(
                    f"Two images share the name {path.stem!r}: {first}, {path.name}"
                )
            paths_by_stem[path.stem] = path
        if not paths_by_stem:
            raise DatasetError(f"No .jpg/.jpeg/.png images found in\n{self.images_dir}")
        self.entries = [ImageEntry(s, p) for s, p in paths_by_stem.items()]
        self._index = {e.stem: i for i, e in enumerate(self.entries)}

    def __len__(self) -> int:
        return len(self.entries)

    def index_of(self, stem: str) -> int:
        """Position of an image in the sorted list.

        Args:
            stem: The image stem.

        Returns:
            Its index in ``entries``.

        Raises:
            KeyError: If there is no such image.
        """
        return self._index[stem]

    def image_path(self, stem: str) -> Path:
        """Path of the image file for ``stem``."""
        return self.entries[self.index_of(stem)].path

    @property
    def labels_dir(self) -> Path:
        """Folder of the final label PNGs."""
        return self.root / "labels"

    @property
    def state_dir(self) -> Path:
        """Folder of the working state files."""
        return self.root / ".samat"

    @property
    def metadata_path(self) -> Path:
        """Path of ``metadata.json``."""
        return self.root / "metadata.json"

    @property
    def classes_path(self) -> Path:
        """Path of the dataset's copy of ``classes.json``."""
        return self.root / "classes.json"

    def label_path(self, stem: str) -> Path:
        """Path of the label PNG for ``stem``."""
        return self.labels_dir / f"{stem}.png"

    def state_path(self, stem: str) -> Path:
        """Path of the saved record (ops, mask changes, masks) of ``stem``."""
        return self.state_dir / f"{stem}.npz"

    def relpath(self, path: Path) -> str:
        """``path`` relative to the dataset root, with forward slashes."""
        return path.relative_to(self.root).as_posix()


def _image_files(folder: Path) -> list[Path]:
    """Image files in ``folder``, sorted case-insensitively by name."""
    files = (
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return sorted(files, key=lambda p: p.name.lower())


def image_size(path: Path) -> tuple[int, int]:
    """Read the upright size of an image from its header, without decoding it.

    Args:
        path: Image file.

    Returns:
        ``(height, width)`` after applying the EXIF orientation.

    Raises:
        OSError: If the file cannot be read.
    """
    with Image.open(path) as image:
        width, height = image.size
        is_sideways = image.getexif().get(ExifTags.Base.Orientation, 1) >= 5
    return (width, height) if is_sideways else (height, width)


def ignore_artifact_problem(path: Path, rules: Sequence[IgnoreArtifactRule]) -> str:
    """Check that the ignore-artifact rules fit an image and leave some of it to label.

    Args:
        path: Image file.
        rules: The ignore-artifact rules.

    Returns:
        A message for the user, or an empty string if the image can be labelled.

    Raises:
        OSError: If the file cannot be read.
    """
    height, width = image_size(path)
    try:
        ignore_artifact = build_ignore_artifact_mask(rules, height, width)
    except IgnoreArtifactRuleError as exc:
        return f"{path.name} cannot be labelled: {exc}"
    if not ignore_artifact.all():
        return ""
    return (
        f"{path.name} cannot be labelled: the ignored-artifact region covers all "
        f"of it ({width} x {height} px).\n\n"
        "The ignored-artifact region is set by the ignore_artifact rules in "
        "annotator.json."
    )


def load_rgb(path: Path) -> np.ndarray:
    """Load an image upright.

    Args:
        path: Image file.

    Returns:
        H x W x 3 uint8 RGB array after applying the EXIF orientation.

    Raises:
        OSError: If the file cannot be read or decoded.
    """
    with Image.open(path) as image:
        upright = ImageOps.exif_transpose(image)
        return np.asarray(upright.convert("RGB"), dtype=np.uint8).copy()


def image_phash(rgb: np.ndarray) -> str:
    """Perceptual hash of an image (64-bit DCT pHash).

    The grey image is shrunk to 32 x 32, transformed with a DCT, and each of the
    8 x 8 lowest frequencies becomes one bit: above the median or not. Re-encoding
    or stripping metadata keeps the hash; other content or a rotation changes it.
    Near-identical images (e.g. consecutive frames of a still scene) may share it.

    Args:
        rgb: H x W x 3 uint8 image.

    Returns:
        16 hex characters.
    """
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    small = cv2.resize(grey, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small)[:8, :8]
    return np.packbits(low > np.median(low)).tobytes().hex()
