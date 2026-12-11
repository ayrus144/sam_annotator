"""One open image: layers, op log, metadata record and completion review. No Qt."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..classes import ClassSet
from .cleanup import CleanupItem, suggest
from .dataset import Dataset, file_sha1, load_rgb
from .io import Metadata, load_state, now_iso, save_label_png, save_state
from .layers import LabelLayers
from .masks import representative_point
from .ops import ALL_LABELS, Op, OpLog

DECISIONS = ("accept", "reject")


class SessionError(RuntimeError):
    """An action is not allowed in the session's current state."""


@dataclass
class CleanupLimits:
    """Size limits of the completion cleanup.

    Attributes:
        min_area: Label components smaller than this are suggested.
        fill_holes_below: Enclosed unlabelled holes smaller than this are filled.
    """

    min_area: int
    fill_holes_below: int


@dataclass
class ImageSession:
    """The editable state of one image.

    Create it with ``open``. Every edit marks it dirty; ``save`` persists it.

    Attributes:
        dataset: The dataset the image belongs to.
        metadata: The dataset's ``metadata.json``.
        classes: The class set.
        stem: The image stem.
        rgb: H x W x 3 uint8 image.
        sha1: Digest of the image file.
        layers: Per-class provenance layers.
        ops: Op log of the image.
        status: ``new``, ``in_progress`` or ``complete``.
        incomplete: Names of the classes the user marked incomplete.
        review: Cleanup suggestions while a completion review is open, else None.
        dirty: True if there are unsaved changes.
        warning: Message for the user when saved work had to be reset.
    """

    dataset: Dataset
    metadata: Metadata
    classes: ClassSet
    stem: str
    rgb: np.ndarray
    sha1: str
    layers: LabelLayers
    ops: OpLog
    status: str = "new"
    incomplete: set[str] = field(default_factory=set)
    review: list[CleanupItem] | None = None
    dirty: bool = False
    warning: str = ""

    # ------------------------------------------------------------------ open / save
    @classmethod
    def open(
        cls,
        dataset: Dataset,
        metadata: Metadata,
        classes: ClassSet,
        stem: str,
        strip_px: int,
    ) -> ImageSession:
        """Load an image and its saved work.

        Saved work is reset (with ``warning`` set) when the state file is corrupt
        or the image changed on disk since it was saved.

        Args:
            dataset: The dataset.
            metadata: The dataset's metadata.
            classes: The class set.
            stem: The image to open.
            strip_px: Height of the ignore strip.

        Returns:
            The session.

        Raises:
            KeyError: If ``stem`` is not in the dataset.
            OSError: If the image cannot be read.
        """
        path = dataset.image_path(stem)
        rgb = load_rgb(path)
        sha1 = file_sha1(path)
        record = metadata.image(stem) or {}
        layers, ops, warning = _load_saved_work(
            dataset, classes, stem, record, rgb.shape[:2], sha1, strip_px
        )
        if warning:
            status, incomplete = "in_progress", set()
        else:
            status = record.get("status", "new")
            incomplete = set(record.get("incomplete_labels", [])) & set(classes.names)
        return cls(
            dataset,
            metadata,
            classes,
            stem,
            rgb,
            sha1,
            layers,
            ops,
            status,
            incomplete,
            dirty=bool(warning),
            warning=warning,
        )

    @property
    def shape(self) -> tuple[int, int]:
        """Image ``(height, width)``."""
        return self.layers.shape

    def save(self) -> None:
        """Write the state npz (if there is anything to keep) and the metadata.

        Raises:
            OSError: If a file cannot be written.
        """
        if not self.dirty:
            return
        if self._has_content():
            names = {c.id: c.name for c in self.classes}
            save_state(
                self.dataset.state_path(self.stem),
                self.layers.to_arrays(names),
                self.shape,
                self.layers.strip_px,
                self.sha1,
            )
            if self.status == "new":
                self.status = "in_progress"
            self.metadata.put_image(self.stem, self._record())
        self.metadata.save()
        self.dirty = False

    def _has_content(self) -> bool:
        """True if there is work worth saving."""
        return bool(
            not self.layers.is_empty()
            or len(self.ops)
            or self.incomplete
            or self.status == "complete"
        )

    def _record(self) -> dict:
        """The metadata record of the image."""
        height, width = self.shape
        labels = {}
        for c in self.classes:
            area = self.layers.area(c.id)
            touching = [op.seq for op in self.ops if _op_touches(op, c.name)]
            if area or touching:
                labels[c.name] = {"class_id": c.id, "area_px": area, "ops": touching}
        return {
            "image": self.dataset.relpath(self.dataset.image_path(self.stem)),
            "width": width,
            "height": height,
            "image_sha1": self.sha1,
            "status": self.status,
            "updated": now_iso(),
            "incomplete_labels": sorted(
                self.incomplete, key=lambda name: self.classes.by_name(name).id
            ),
            "ops": self.ops.to_json(),
            "labels": labels,
        }

    # ------------------------------------------------------------------ edits
    def auto_label(
        self, masks: dict[str, np.ndarray], auto_resolve_below: int = 0
    ) -> int:
        """Replace the layers of the given classes with their masks, as one op.

        Conflict slivers smaller than ``auto_resolve_below`` are then resolved
        (see ``LabelLayers.resolve_small_conflicts``); their number is stored in
        the op as ``resolved_slivers``.

        Args:
            masks: H x W bool mask by class name.
            auto_resolve_below: Size limit of the slivers to resolve (0 = none).

        Returns:
            Number of slivers resolved.

        Raises:
            SessionError: If a completion review is open.
        """
        self._check_not_reviewing()
        found = [name for name, mask in masks.items() if mask.any()]
        op = self.ops.append(ALL_LABELS, "auto_label", variant="objects", labels=found)
        for name, mask in masks.items():
            self.layers.replace(self.classes.by_name(name).id, mask, op.seq)
        resolved = self.layers.resolve_small_conflicts(auto_resolve_below)
        op.data["resolved_slivers"] = resolved
        self._touch()
        return resolved

    def conflicts(self) -> tuple[np.ndarray, int]:
        """Conflict areas: ``(int32 label image, number of areas)``."""
        return self.layers.conflict_blobs()

    def resolve(self, blob: np.ndarray, winner: str) -> None:
        """Keep the pixels of a conflict area only in ``winner``.

        Args:
            blob: H x W bool mask of the conflict area.
            winner: Name of the class that keeps the pixels.

        Raises:
            SessionError: If a completion review is open.
        """
        self._check_not_reviewing()
        winner_id = self.classes.by_name(winner).id
        involved = self.layers.classes_in(blob)
        loser_ids = [cid for cid in involved if cid != winner_id]
        x, y = representative_point(blob)
        op = self.ops.append(
            ALL_LABELS,
            "resolve",
            point=[x, y],
            winner=winner,
            losers=[self.classes.by_id(cid).name for cid in loser_ids],
        )
        for class_id in loser_ids:
            self.layers.remove(class_id, blob)
        if winner_id in involved:  # the winner now owns the pixels through this op
            winner_layer = self.layers.maps[winner_id]
            winner_layer[blob & (winner_layer > 0)] = op.seq
        self._touch()

    def relabel_component(self, mask: np.ndarray, from_id: int, to_id: int) -> None:
        """Move a piece of one class to another class (a ``relabel`` op).

        Args:
            mask: H x W bool mask of the piece.
            from_id: Class that loses the pixels.
            to_id: Class that gains them.

        Raises:
            SessionError: If a completion review is open.
            ValueError: If both classes are the same.
        """
        self._check_not_reviewing()
        if from_id == to_id:
            raise ValueError("The piece already has this class")
        piece = mask & self.layers.mask(from_id)
        x, y = representative_point(piece)
        op = self.ops.append(
            self.classes.by_id(to_id).name,
            "relabel",
            from_label=self.classes.by_id(from_id).name,
            point=[x, y],
            area_px=int(np.count_nonzero(piece)),
        )
        self.layers.remove(from_id, piece)
        self.layers.add(to_id, piece, op.seq)
        self._touch()

    def discard_component(self, mask: np.ndarray, class_id: int) -> None:
        """Remove a piece from a class (a ``discard`` op).

        Args:
            mask: H x W bool mask of the piece.
            class_id: Class that loses the pixels.

        Raises:
            SessionError: If a completion review is open.
        """
        self._check_not_reviewing()
        piece = mask & self.layers.mask(class_id)
        x, y = representative_point(piece)
        self.ops.append(
            self.classes.by_id(class_id).name,
            "discard",
            point=[x, y],
            area_px=int(np.count_nonzero(piece)),
        )
        self.layers.remove(class_id, piece)
        self._touch()

    def set_incomplete(self, name: str, flag: bool) -> None:
        """Mark or unmark a class as incompletely labelled.

        Args:
            name: Class name.
            flag: True to mark it incomplete.
        """
        if flag:
            self.incomplete.add(name)
        else:
            self.incomplete.discard(name)
        self._touch()

    def _touch(self) -> None:
        """Any edit: the image is dirty and (again) in progress."""
        self.dirty = True
        if self.status in ("new", "complete"):
            self.status = "in_progress"

    # ------------------------------------------------------------------ completion
    def start_completion(self, limits: CleanupLimits) -> list[CleanupItem]:
        """Open the completion review.

        Args:
            limits: Cleanup size limits.

        Returns:
            The cleanup suggestions (also kept in ``review``).

        Raises:
            SessionError: If conflicts remain.
        """
        if self.layers.conflict_mask().any():
            raise SessionError(
                "Resolve all conflicts before marking the image complete."
            )
        self.review = suggest(
            self.layers.compose(),
            self.layers.strip,
            limits.min_area,
            limits.fill_holes_below,
        )
        return self.review

    def pending_count(self) -> int:
        """Number of review items without a decision."""
        return len(self._pending())

    def decide(self, item: CleanupItem, decision: str) -> None:
        """Record the decision for one review item.

        Args:
            item: The item.
            decision: ``accept`` or ``reject``.

        Raises:
            ValueError: For any other decision.
        """
        if decision not in DECISIONS:
            raise ValueError(f"Unknown decision {decision!r}")
        item.decision = decision

    def decide_all_pending(self, decision: str) -> int:
        """Apply one decision to every pending review item.

        Args:
            decision: ``accept`` or ``reject``.

        Returns:
            Number of items decided.

        Raises:
            ValueError: For an unknown decision.
        """
        pending = self._pending()
        for item in pending:
            self.decide(item, decision)
        return len(pending)

    def _pending(self) -> list[CleanupItem]:
        """Review items without a decision."""
        return [item for item in self.review or [] if item.decision is None]

    def cancel_completion(self) -> None:
        """Close the review without applying anything."""
        self.review = None

    def finish_completion(self) -> Path:
        """Apply the accepted items, write the label PNG and mark complete.

        Every item is logged as a ``cleanup`` op with its decision.

        Returns:
            Path of the written ``labels/<stem>.png``.

        Raises:
            SessionError: If no review is open or items are still pending.
            OSError: If a file cannot be written.
        """
        if self.review is None:
            raise SessionError("No completion in progress")
        if pending := self.pending_count():
            raise SessionError(f"{pending} cleanup suggestions are still pending")
        for item in self.review:
            self._apply_cleanup(item)
        label_path = self.dataset.label_path(self.stem)
        save_label_png(label_path, self.layers.compose(), self.classes.palette())
        self.review = None
        self.status = "complete"
        self.dirty = True
        self.save()
        return label_path

    def _apply_cleanup(self, item: CleanupItem) -> None:
        """Log one decided item and apply it if accepted."""
        from_name = self.classes.by_id(item.from_id).name if item.from_id else None
        to_name = self.classes.by_id(item.to_id).name if item.to_id else None
        extra = {"from_label": from_name} if from_name and to_name else {}
        op = self.ops.append(
            to_name or from_name,
            "cleanup",
            kind=item.kind,
            point=list(item.point),
            area_px=item.area,
            decision=item.decision,
            **extra,
        )
        if item.decision != "accept":
            return
        mask = item.full_mask(self.shape)
        if item.from_id:
            self.layers.remove(item.from_id, mask)
        if item.to_id:
            self.layers.add(item.to_id, mask, op.seq)

    def _check_not_reviewing(self) -> None:
        """Raise SessionError while a completion review is open."""
        if self.review is not None:
            raise SessionError("Finish or cancel the cleanup review first")


def _load_saved_work(
    dataset: Dataset,
    classes: ClassSet,
    stem: str,
    record: dict,
    shape: tuple[int, int],
    sha1: str,
    strip_px: int,
) -> tuple[LabelLayers, OpLog, str]:
    """Load the layers and ops of an image, or empty ones with a reason.

    Returns:
        ``(layers, ops, warning)``; ``warning`` is empty when the saved work
        (if any) was restored.
    """
    empty = LabelLayers(shape[0], shape[1], classes.ids, strip_px), OpLog()
    try:
        state = load_state(dataset.state_path(stem))
    except Exception as exc:  # a corrupt npz: start over, but say so
        reason = f"The saved work for {stem} could not be read and was reset ({exc})."
        return *empty, reason
    if state is None:
        return *empty, ""
    meta, arrays = state
    if (
        meta.get("image_sha1") != sha1
        or (meta.get("height"), meta.get("width")) != shape
    ):
        reason = f"{stem} changed on disk since it was annotated: its work was reset."
        return *empty, reason
    ids = {c.name: c.id for c in classes}
    layers = LabelLayers.from_arrays(arrays, ids, strip_px, shape)
    return layers, OpLog.from_json(record.get("ops", [])), ""


def _op_touches(op: Op, name: str) -> bool:
    """True if ``op`` changed the layer of class ``name``."""
    if op.label == name:
        return True
    if op.type == "auto_label":
        return name in op.data.get("labels", [])
    if op.type == "resolve":
        return op.data.get("winner") == name or name in op.data.get("losers", [])
    return op.data.get("from_label") == name  # cleanup reassign, relabel
