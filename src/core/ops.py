"""Operation records: the ordered prompt history of one image (metadata ``ops``).

Every committed action is one op. Its ``seq`` is also the provenance value written
into the layers for the pixels it adds. Phase 3's undo stack pops and pushes ops
here, so the log always mirrors the active part of the stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ALL_LABELS = "*"
MAX_SEQ = 65535  # provenance maps are uint16


@dataclass
class Op:
    """One committed action.

    Attributes:
        seq: 1-based position in the log; the provenance value of its pixels.
        label: Class name, or ``ALL_LABELS`` for ops touching several classes.
        type: auto_label | text | track | exemplar | point | resolve |
            relabel | discard | cleanup.
        data: Type-specific fields, stored flat next to the above in JSON.
    """

    seq: int
    label: str
    type: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """Flat JSON object of the op."""
        return {"seq": self.seq, "label": self.label, "type": self.type, **self.data}

    @classmethod
    def from_json(cls, item: dict[str, Any]) -> Op:
        """Rebuild an op from ``to_json`` output.

        Args:
            item: The JSON object.

        Returns:
            The op.

        Raises:
            KeyError: If ``seq``, ``label`` or ``type`` is missing.
        """
        data = dict(item)
        return cls(
            int(data.pop("seq")), str(data.pop("label")), str(data.pop("type")), data
        )


class OpLog:
    """Ordered list of the ops of one image.

    Args:
        ops: Initial ops, oldest first.
    """

    def __init__(self, ops: list[Op] | None = None):
        self.ops: list[Op] = list(ops or [])

    def __len__(self) -> int:
        return len(self.ops)

    def __iter__(self):
        return iter(self.ops)

    @property
    def next_seq(self) -> int:
        """The seq the next appended op will get."""
        return (self.ops[-1].seq + 1) if self.ops else 1

    def append(self, label: str, op_type: str, **data: Any) -> Op:
        """Add a new op at the end.

        Args:
            label: Class name or ``ALL_LABELS``.
            op_type: The op type.
            **data: Type-specific fields.

        Returns:
            The new op.

        Raises:
            OverflowError: If the seq would not fit the uint16 provenance maps.
        """
        seq = self.next_seq
        if seq > MAX_SEQ:
            raise OverflowError("Too many operations on one image")
        op = Op(seq, label, op_type, data)
        self.ops.append(op)
        return op

    def pop(self) -> Op:
        """Remove and return the newest op.

        Raises:
            IndexError: If the log is empty.
        """
        return self.ops.pop()

    def to_json(self) -> list[dict[str, Any]]:
        """JSON list of all ops, oldest first."""
        return [op.to_json() for op in self.ops]

    @classmethod
    def from_json(cls, items: list[dict[str, Any]]) -> OpLog:
        """Rebuild a log from ``to_json`` output."""
        return cls([Op.from_json(item) for item in items])
