"""Persistence: palette PNG, ``.samat/<stem>.npz`` working state, ``metadata.json``.

Every write goes to a temporary file in the same folder and is moved into place
with ``os.replace``, so a crash mid-write never leaves a truncated file behind.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..classes import IGNORE_VALUE

METADATA_VERSION = 1
STATE_VERSION = 1
STATE_META_KEY = "__meta__"


# ---------------------------------------------------------------------- atomic writes
@contextmanager
def atomic_open(path: Path, mode: str = "wb"):
    """Open a temporary file that replaces ``path`` only when the block succeeds.

    Args:
        path: Destination file; parent folders are created.
        mode: ``"wb"`` or ``"w"`` (text is UTF-8).

    Yields:
        The open temporary file.

    Raises:
        OSError: If the file cannot be written or moved into place.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    encoding = None if "b" in mode else "utf-8"
    try:
        with os.fdopen(fd, mode, encoding=encoding) as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def write_json(path: Path, data: Any) -> None:
    """Atomically write ``data`` as indented UTF-8 JSON.

    Args:
        path: Destination file.
        data: JSON-serialisable value.

    Raises:
        OSError: If the file cannot be written.
    """
    with atomic_open(path, "w") as file:
        json.dump(data, file, indent=1, ensure_ascii=False)
        file.write("\n")


def now_iso() -> str:
    """Current local time as ISO 8601 with the UTC offset, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------- label PNG
def save_label_png(path: Path, composed: np.ndarray, palette: list[int]) -> None:
    """Write a palette ("P") PNG: 0 unlabelled, class ids, 255 ignore strip.

    Args:
        path: Destination PNG.
        composed: H x W uint8 label map.
        palette: 768-int flat RGB palette.

    Raises:
        ValueError: If ``composed`` is not a 2-D uint8 array.
        OSError: If the file cannot be written.
    """
    if composed.dtype != np.uint8 or composed.ndim != 2:
        raise ValueError("composed label map must be H x W uint8")
    image = Image.fromarray(composed, mode="P")
    image.putpalette(palette)
    with atomic_open(path, "wb") as file:
        image.save(file, format="PNG", optimize=False)


# ---------------------------------------------------------------------- working state
def save_state(
    path: Path,
    arrays: dict[str, np.ndarray],
    shape: tuple[int, int],
    strip_px: int,
    image_sha1: str,
) -> None:
    """Write the working state of one image as a compressed npz.

    Args:
        path: Destination ``.npz``.
        arrays: Named layer arrays.
        shape: Image ``(height, width)``.
        strip_px: Height of the ignore strip.
        image_sha1: Digest of the image file, to detect later changes.

    Raises:
        OSError: If the file cannot be written.
    """
    meta = {
        "version": STATE_VERSION,
        "height": shape[0],
        "width": shape[1],
        "strip_px": strip_px,
        "image_sha1": image_sha1,
    }
    meta_bytes = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    with atomic_open(path, "wb") as file:
        np.savez_compressed(file, **{STATE_META_KEY: meta_bytes}, **arrays)


def load_state(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """Read a working state written by ``save_state``.

    Args:
        path: The ``.npz`` file.

    Returns:
        ``(meta, arrays)``, or None if the file does not exist.

    Raises:
        Exception: Any numpy/zip/JSON error for a corrupt file.
    """
    if not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(bytes(archive[STATE_META_KEY]).decode())
        arrays = {k: archive[k] for k in archive.files if k != STATE_META_KEY}
    return meta, arrays


# ---------------------------------------------------------------------- metadata.json
class Metadata:
    """The single ``metadata.json`` of a dataset (one annotator per folder).

    Args:
        path: Location of ``metadata.json``.
        data: Parsed content; a new empty document when None.
    """

    def __init__(self, path: Path, data: dict[str, Any] | None = None):
        self.path = Path(path)
        self.data = data or {
            "version": METADATA_VERSION,
            "model": {},
            "ignore": {},
            "images": {},
        }
        self.data.setdefault("images", {})

    @classmethod
    def load(cls, path: Path) -> Metadata:
        """Read ``metadata.json``, or start an empty one if it does not exist.

        Args:
            path: Location of ``metadata.json``.

        Returns:
            The metadata document.

        Raises:
            ValueError: If the file is not valid JSON or has another version.
            OSError: If the file cannot be read.
        """
        path = Path(path)
        if not path.is_file():
            return cls(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != METADATA_VERSION:
            raise ValueError(f"Unsupported metadata.json version in {path}")
        return cls(path, data)

    def save(self) -> None:
        """Atomically write the document to ``path``."""
        write_json(self.path, self.data)

    def set_model(self, model_info: dict[str, Any]) -> None:
        """Record which model and device produced the labels."""
        self.data["model"] = dict(model_info)

    def set_ignore(self, strip_px: int) -> None:
        """Record the ignore strip height and its label value."""
        self.data["ignore"] = {"bottom_strip_px": strip_px, "value": IGNORE_VALUE}

    def image(self, stem: str) -> dict[str, Any] | None:
        """The record of one image, or None if it was never saved."""
        return self.data["images"].get(stem)

    def status(self, stem: str) -> str:
        """``new``, ``in_progress`` or ``complete`` for one image."""
        record = self.image(stem)
        return record["status"] if record else "new"

    def put_image(self, stem: str, record: dict[str, Any]) -> None:
        """Replace the record of one image (written on the next ``save``)."""
        self.data["images"][stem] = record


def ensure_classes_copy(source: Path, destination: Path) -> None:
    """Copy ``classes.json`` into the dataset unless an identical copy exists.

    Args:
        source: The app's ``classes.json``.
        destination: The dataset's copy.

    Raises:
        OSError: If either file cannot be read or written.
    """
    content = Path(source).read_bytes()
    if Path(destination).is_file() and Path(destination).read_bytes() == content:
        return
    with atomic_open(destination, "wb") as file:
        file.write(content)
