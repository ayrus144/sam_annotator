"""Persistence: palette PNG, ``.samat/<stem>.npz`` image record, ``metadata.json``.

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
from .history import MaskDiff
from .ops import Op

CURRENT_PREFIX = "current/"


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
    """Write a palette ("P") PNG: 0 unlabelled, class ids, 255 ignored-artifact region.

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


# ---------------------------------------------------------------------- image state
def save_image_state(
    path: Path, entries: list[tuple[Op, MaskDiff]], current: dict[str, np.ndarray]
) -> None:
    """Write the full record of one image as a compressed npz.

    Keys: ``ops`` (a JSON list of the op records, each with
    the ``bbox`` of its diff); ``op<seq>/add/<mask>`` and ``op<seq>/remove/<mask>``
    (bool crops of that bbox); ``current/<mask>`` (the masks that have pixels).

    Args:
        path: Destination ``.npz``.
        entries: Committed ``(op, diff)`` pairs, oldest first.
        current: The current masks by name.

    Raises:
        OSError: If the file cannot be written.
    """
    records, arrays = [], {}
    for op, diff in entries:
        record = op.to_json()
        if diff.box is not None:
            record["bbox"] = list(diff.box)
        records.append(record)
        for change, crops in (("add", diff.added), ("remove", diff.removed)):
            for name, crop in crops.items():
                arrays[f"{_op_prefix(op.seq)}/{change}/{name}"] = crop
    for name, mask in current.items():
        if mask.any():
            arrays[f"{CURRENT_PREFIX}{name}"] = mask
    with atomic_open(path, "wb") as file:
        np.savez_compressed(file, ops=np.array(json.dumps(records)), **arrays)


def load_image_state(
    path: Path,
) -> tuple[list[tuple[Op, MaskDiff]], dict[str, np.ndarray]] | None:
    """Read a record written by ``save_image_state``.

    Args:
        path: The ``.npz`` file.

    Returns:
        ``(entries, current)``, or None if the file does not exist.

    Raises:
        Exception: Any numpy/zip/JSON error for a corrupt file.
    """
    if not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        diffs: dict[str, MaskDiff] = {}
        current = {}
        for key in archive.files:
            if key.startswith(CURRENT_PREFIX):
                current[key.removeprefix(CURRENT_PREFIX)] = archive[key]
            elif "/" in key:  # op<seq>/<add|remove>/<mask>
                prefix, change, name = key.split("/", 2)
                diff = diffs.setdefault(prefix, MaskDiff())
                (diff.added if change == "add" else diff.removed)[name] = archive[key]
        entries = []
        for record in json.loads(archive["ops"].item()):
            box = record.pop("bbox", None)
            op = Op.from_json(record)
            diff = diffs.get(_op_prefix(op.seq), MaskDiff())
            diff.box = tuple(box) if box else None
            entries.append((op, diff))
    return entries, current


def _op_prefix(seq: int) -> str:
    """Key prefix of an op's arrays, e.g. ``op000003``."""
    return f"op{seq:06d}"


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
            "model": {},
            "ignore_artifact": {},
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
            ValueError: If the file is not a JSON object.
            OSError: If the file cannot be read.
        """
        path = Path(path)
        if not path.is_file():
            return cls(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path} does not hold a JSON object")
        return cls(path, data)

    def save(self) -> None:
        """Atomically write the document to ``path``."""
        write_json(self.path, self.data)

    def set_model(self, model_info: dict[str, Any]) -> None:
        """Record which model and device produced the labels."""
        self.data["model"] = dict(model_info)

    def set_ignore_artifact(self, rules: list[dict[str, Any]]) -> None:
        """Record the ignore-artifact rules (as in the config) and their label value."""
        self.data["ignore_artifact"] = {"rules": list(rules), "value": IGNORE_VALUE}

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

    def drop_image(self, stem: str) -> None:
        """Forget the record of one image (written on the next ``save``)."""
        self.data["images"].pop(stem, None)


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
