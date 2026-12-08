"""Class definitions from ``classes.json`` (never modified), palette and shortcuts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

IGNORE_VALUE = 255
IGNORE_COLOR = "#808080"
# Overlay colour-table indices 248..255 are reserved (outlines, hatch, strip).
MAX_CLASS_ID = 247


class ClassesError(ValueError):
    """``classes.json`` is missing, malformed or inconsistent."""


class ClassSet:
    """The ordered, validated set of annotation classes.

    Args:
        classes: Class definitions in any order.

    Raises:
        ClassesError: If the set is empty, ids or names repeat, or an id is
            outside ``1..MAX_CLASS_ID``.
    """

    def __init__(self, classes: list[ClassDef]):
        if not classes:
            raise ClassesError("classes.json defines no classes")
        ids = [c.id for c in classes]
        names = [c.name for c in classes]
        if len(set(ids)) != len(ids) or len(set(names)) != len(names):
            raise ClassesError("Class ids and names must be unique")
        if min(ids) < 1 or max(ids) > MAX_CLASS_ID:
            raise ClassesError(f"Class ids must be in 1..{MAX_CLASS_ID}")
        self.classes = sorted(classes, key=lambda c: c.id)
        self._by_id = {c.id: c for c in self.classes}
        self._by_name = {c.name: c for c in self.classes}

    @classmethod
    def load(cls, path: Path) -> ClassSet:
        """Read ``{"classes": [{"id", "name", "color"}, ...]}`` from a JSON file.

        Args:
            path: Path of ``classes.json``.

        Returns:
            The validated class set.

        Raises:
            ClassesError: If the file cannot be read or is invalid.
        """
        try:
            items = json.loads(Path(path).read_text(encoding="utf-8"))["classes"]
            return cls(
                [ClassDef(int(c["id"]), str(c["name"]), str(c["color"])) for c in items]
            )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ClassesError(f"Cannot read {path}: {exc}") from exc

    def __iter__(self):
        return iter(self.classes)

    def __len__(self) -> int:
        return len(self.classes)

    @property
    def ids(self) -> list[int]:
        """Class ids in ascending order."""
        return [c.id for c in self.classes]

    @property
    def names(self) -> list[str]:
        """Class names in id order."""
        return [c.name for c in self.classes]

    def by_id(self, class_id: int) -> ClassDef:
        """Look up a class by id.

        Args:
            class_id: The class id.

        Returns:
            The class definition.

        Raises:
            KeyError: If no class has this id.
        """
        return self._by_id[class_id]

    def by_name(self, name: str) -> ClassDef:
        """Look up a class by name.

        Args:
            name: The class name.

        Returns:
            The class definition.

        Raises:
            KeyError: If no class has this name.
        """
        return self._by_name[name]

    def by_shortcut(self, key: str) -> ClassDef | None:
        """Find the class selected by a digit key.

        Args:
            key: A single key character, e.g. ``"3"``.

        Returns:
            The class bound to ``key``, or None.
        """
        return next((c for c in self.classes if c.shortcut == key), None)

    def palette(self) -> list[int]:
        """Build the flat RGB palette for a PIL mode "P" label image.

        Returns:
            768 ints: index 0 black, each class id its colour, 255 grey.
        """
        palette = [0] * 768
        for c in self.classes:
            palette[3 * c.id : 3 * c.id + 3] = c.rgb
        palette[3 * IGNORE_VALUE : 3 * IGNORE_VALUE + 3] = hex_to_rgb(IGNORE_COLOR)
        return palette


@dataclass(frozen=True)
class ClassDef:
    """One annotation class.

    Attributes:
        id: Label value written to the PNG (1..MAX_CLASS_ID).
        name: Unique class name.
        color: Display colour as ``"#RRGGBB"``.
    """

    id: int
    name: str
    color: str

    @property
    def rgb(self) -> tuple[int, int, int]:
        """The colour as an ``(r, g, b)`` tuple."""
        return hex_to_rgb(self.color)

    @property
    def shortcut(self) -> str | None:
        """Digit key: '1'..'9', '0' for id 10; None for later classes."""
        if 1 <= self.id <= 9:
            return str(self.id)
        if self.id == 10:
            return "0"
        return None


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    """Convert ``"#RRGGBB"`` to an RGB tuple.

    Args:
        color: Hex colour, with or without the leading ``#``.

    Returns:
        The ``(r, g, b)`` tuple.

    Raises:
        ClassesError: If ``color`` is not six hex digits.
    """
    digits = color.lstrip("#")
    if len(digits) != 6:
        raise ClassesError(f"Invalid colour {color!r}")
    try:
        return int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)
    except ValueError as exc:
        raise ClassesError(f"Invalid colour {color!r}") from exc
