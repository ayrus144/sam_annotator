"""Operation records: the ordered history of one image.

Every committed action is one op. Its exact mask change is a ``MaskDiff``
(``history.py``); both are saved in ``.samat/<stem>.npz`` (see ``ADVANCED.md``).

Op types and their extra fields:

* ``auto_label``: ``label`` ("*" = all classes), ``variant``.
* ``cleanup_auto``: small areas fixed automatically (no fields).
* ``cleanup_accept`` / ``cleanup_reject``: suggestions decided (no fields).
* ``assign``: an area given to one class; ``label`` is that class.
* ``fill_holes``: enclosed holes given to a class; ``label`` is that class.
* ``discard``: an area cleared; ``label`` is the class losing it, "*" for all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ALL_LABELS = "*"


@dataclass
class Op:
    """One committed action.

    Attributes:
        seq: 1-based position in the history.
        type: The op type (see the module docstring).
        label: Class name, ``ALL_LABELS``, or None for ops without one.
        data: Type-specific fields, stored flat next to the above in JSON.
    """

    seq: int
    type: str
    label: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """Flat JSON object of the op (None fields left out)."""
        item: dict[str, Any] = {"seq": self.seq, "type": self.type}
        if self.label is not None:
            item["label"] = self.label
        return {**item, **self.data}

    @classmethod
    def from_json(cls, item: dict[str, Any]) -> Op:
        """Rebuild an op from ``to_json`` output.

        Args:
            item: The JSON object.

        Returns:
            The op.

        Raises:
            KeyError: If ``seq`` or ``type`` is missing.
        """
        data = dict(item)
        seq, op_type = int(data.pop("seq")), str(data.pop("type"))
        return cls(seq, op_type, data.pop("label", None), data)
