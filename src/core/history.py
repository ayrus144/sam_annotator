"""Exact mask changes of the ops, and undo/redo over them.

A ``MaskDiff`` holds, inside one bounding box, the pixels an op added to and
removed from each named mask. An added pixel was not in the mask before and a
removed one was, so applying and reverting a diff are exact inverses.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .masks import bbox
from .ops import Op

Masks = dict[str, np.ndarray]


@dataclass
class MaskDiff:
    """The pixels one op added and removed, cropped to ``box``.

    Attributes:
        box: ``(x1, y1, x2, y2)`` with exclusive end, or None for no change.
        added: Bool crop of the added pixels, by mask name (changed masks only).
        removed: Bool crop of the removed pixels, by mask name.
    """

    box: tuple[int, int, int, int] | None = None
    added: Masks = field(default_factory=dict)
    removed: Masks = field(default_factory=dict)

    @classmethod
    def record(cls, masks: Masks, box: tuple[int, int, int, int], edit: Callable):
        """Run ``edit`` and record what it changed inside ``box``.

        Args:
            masks: The live masks by name; ``edit`` changes them in place.
            box: ``(x1, y1, x2, y2)`` that contains every pixel ``edit`` changes.
            edit: Function without arguments that changes ``masks``.

        Returns:
            The diff, cropped to the changed pixels.
        """
        window = _window(box)
        before = {name: mask[window].copy() for name, mask in masks.items()}
        edit()
        added, removed = {}, {}
        changed = np.zeros_like(next(iter(before.values())))
        for name, old in before.items():
            new = masks[name][window]
            added[name], removed[name] = new & ~old, old & ~new
            changed |= added[name] | removed[name]
        tight = bbox(changed)
        if tight is None:
            return cls()
        x1, y1, x2, y2 = tight
        inner = np.s_[y1:y2, x1:x2]
        x0, y0 = box[0], box[1]
        return cls(
            (x0 + x1, y0 + y1, x0 + x2, y0 + y2),
            {n: a[inner] for n, a in added.items() if a.any()},
            {n: r[inner] for n, r in removed.items() if r.any()},
        )

    def apply(self, masks: Masks) -> None:
        """Redo the change on ``masks``."""
        if self.box is None:
            return
        window = _window(self.box)
        for name, crop in self.removed.items():
            masks[name][window] &= ~crop
        for name, crop in self.added.items():
            masks[name][window] |= crop

    def revert(self, masks: Masks) -> None:
        """Undo the change on ``masks``."""
        if self.box is None:
            return
        window = _window(self.box)
        for name, crop in self.added.items():
            masks[name][window] &= ~crop
        for name, crop in self.removed.items():
            masks[name][window] |= crop


class History:
    """The committed ops of one image with their diffs, plus a redo stack.

    Args:
        entries: Committed ``(op, diff)`` pairs, oldest first.
    """

    def __init__(self, entries: list[tuple[Op, MaskDiff]] | None = None):
        self.entries: list[tuple[Op, MaskDiff]] = list(entries or [])
        self.redo_stack: list[tuple[Op, MaskDiff]] = []

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def ops(self) -> list[Op]:
        """The committed ops, oldest first."""
        return [op for op, _ in self.entries]

    @property
    def next_seq(self) -> int:
        """The seq the next committed op gets."""
        return len(self.entries) + 1

    def push(self, op: Op, diff: MaskDiff) -> None:
        """Commit an op (its change is already applied); clears the redo stack."""
        self.entries.append((op, diff))
        self.redo_stack.clear()

    def undo(self, masks: Masks) -> Op | None:
        """Revert the newest op.

        Args:
            masks: The live masks by name.

        Returns:
            The undone op, or None if there is nothing to undo.
        """
        if not self.entries:
            return None
        op, diff = self.entries.pop()
        diff.revert(masks)
        self.redo_stack.append((op, diff))
        return op

    def redo(self, masks: Masks) -> Op | None:
        """Re-apply the most recently undone op.

        Args:
            masks: The live masks by name.

        Returns:
            The redone op, or None if there is nothing to redo.
        """
        if not self.redo_stack:
            return None
        op, diff = self.redo_stack.pop()
        diff.apply(masks)
        self.entries.append((op, diff))
        return op


def _window(box: tuple[int, int, int, int]) -> tuple[slice, slice]:
    """Numpy index of a box ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = box
    return np.s_[y1:y2, x1:x2]
