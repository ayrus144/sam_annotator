"""One open image: masks, op history, small-area suggestions, metadata. No Qt."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from ..classes import ClassSet
from .cleanup import SLIVER, Area, SmallArea, connected_areas, small_areas
from .dataset import Dataset, image_phash, load_rgb
from .history import History, MaskDiff
from .ignore_artifact import IgnoreArtifactRule, build_ignore_artifact_mask, mask_digest
from .io import (
    Metadata,
    load_image_state,
    now_iso,
    save_image_state,
    save_label_png,
)
from .layers import LabelLayers
from .masks import bbox
from .ops import ALL_LABELS, Op

IGNORE_ARTIFACT_UPDATE = "ignore_artifact_update"
DECISIONS = {"accept": "cleanup_accept", "reject": "cleanup_reject"}
MAX_CLEANUP_PASSES = 5


class SessionError(RuntimeError):
    """An action is not allowed in the session's current state."""


@dataclass
class ImageSession:
    """The editable state of one image.

    Create it with ``open``. Every change of the masks is an op committed
    through ``_commit``, so it can be undone and is saved with its exact mask
    change. ``save`` persists the session.

    Attributes:
        dataset: The dataset the image belongs to.
        metadata: The dataset's ``metadata.json``.
        classes: The class set.
        stem: The image stem.
        rgb: H x W x 3 uint8 image.
        phash: Perceptual hash of the image.
        layers: Per-class masks.
        history: Committed ops with their mask changes, and the redo stack.
        small_area_below: Size limit of small areas (0 = none).
        status: ``new``, ``in_progress`` or ``complete``.
        incomplete: Names of the classes the user marked incomplete.
        dirty: True if there are unsaved changes.
        reset_reason: Message for the user when saved work had to be reset.
    """

    dataset: Dataset
    metadata: Metadata
    classes: ClassSet
    stem: str
    rgb: np.ndarray
    phash: str
    layers: LabelLayers
    history: History
    small_area_below: int = 0
    status: str = "new"
    incomplete: set[str] = field(default_factory=set)
    dirty: bool = False
    reset_reason: str = ""
    _areas: list[SmallArea] | None = field(default=None, repr=False)
    _conflicts: list[Area] | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ open / save
    @classmethod
    def open(
        cls,
        dataset: Dataset,
        metadata: Metadata,
        classes: ClassSet,
        stem: str,
        ignore_artifact_rules: Sequence[IgnoreArtifactRule] = (),
        small_area_below: int = 0,
    ) -> ImageSession:
        """Load an image and its saved work.

        Saved work is reset (with ``reset_reason`` set) when its file is corrupt
        or when the image changed since it was saved. When the ignored-artifact region
        changed since then, labels inside the new region are cleared with an
        ``ignore_artifact_update`` op (and a complete image is in progress again).

        Args:
            dataset: The dataset.
            metadata: The dataset's metadata.
            classes: The class set.
            stem: The image to open.
            ignore_artifact_rules: The ignore-artifact rules.
            small_area_below: Size limit of small areas (0 = none).

        Returns:
            The session.

        Raises:
            KeyError: If ``stem`` is not in the dataset.
            OSError: If the image cannot be read.
            IgnoreArtifactRuleError: If an ignore-artifact rule does not fit the image.
        """
        rgb = load_rgb(dataset.image_path(stem))
        phash = image_phash(rgb)
        record = metadata.image(stem) or {}
        ignore_artifact = build_ignore_artifact_mask(
            ignore_artifact_rules, *rgb.shape[:2]
        )
        layers, history, reason = _load_saved_work(
            dataset, classes, stem, record, ignore_artifact, phash
        )
        if reason:
            status, incomplete = "in_progress", set()
        else:
            status = record.get("status", "new")
            incomplete = set(record.get("incomplete_labels", [])) & set(classes.names)
        session = cls(
            dataset,
            metadata,
            classes,
            stem,
            rgb,
            phash,
            layers,
            history,
            small_area_below,
            status,
            incomplete,
            dirty=bool(reason),
            reset_reason=reason,
        )
        saved_digest = record.get("ignore_artifact_digest")
        if not reason and saved_digest and saved_digest != mask_digest(ignore_artifact):
            session._update_ignore_artifact()
        return session

    @property
    def shape(self) -> tuple[int, int]:
        """Image ``(height, width)``."""
        return self.layers.shape

    @property
    def ops(self) -> list[Op]:
        """The committed ops, oldest first."""
        return self.history.ops

    def save(self) -> None:
        """Write the image record npz and the metadata, if anything changed.

        An image without work has no record: its npz is removed.

        Raises:
            OSError: If a file cannot be written.
        """
        if not self.dirty:
            return
        state_path = self.dataset.state_path(self.stem)
        if self._has_work():
            save_image_state(state_path, self.history.entries, self._named_masks())
            if self.status == "new":
                self.status = "in_progress"
            self.metadata.put_image(self.stem, self._record())
        else:
            state_path.unlink(missing_ok=True)
            self.metadata.drop_image(self.stem)
        self.metadata.save()
        self.dirty = False

    def _has_work(self) -> bool:
        """True if there is work worth saving."""
        return bool(len(self.history) or self.incomplete or self.status == "complete")

    def _record(self) -> dict:
        """The overview record of the image in ``metadata.json``."""
        height, width = self.shape
        return {
            "image": self.dataset.relpath(self.dataset.image_path(self.stem)),
            "width": width,
            "height": height,
            "image_phash": self.phash,
            "ignore_artifact_digest": mask_digest(self.layers.ignore_artifact),
            "status": self.status,
            "updated": now_iso(),
            "incomplete_labels": sorted(
                self.incomplete, key=lambda name: self.classes.by_name(name).id
            ),
            "op_count": len(self.history),
            "classes": [c.name for c in self.classes if not self.layers.is_empty(c.id)],
        }

    def _named_masks(self) -> dict[str, np.ndarray]:
        """The live masks by name (classes and ``cleanup_rejects``)."""
        return self.layers.named_masks({c.id: c.name for c in self.classes})

    # ------------------------------------------------------------------ edits
    def auto_label(self, masks: dict[str, np.ndarray]) -> Op:
        """Replace the masks of the given classes, as one ``auto_label`` op.

        Args:
            masks: H x W bool mask by class name.

        Returns:
            The op.
        """

        def edit():
            for name, mask in masks.items():
                self.layers.replace(self.classes.by_name(name).id, mask)

        height, width = self.shape
        return self._commit(
            "auto_label", ALL_LABELS, (0, 0, width, height), edit, variant="semantic"
        )

    def assign(self, area: np.ndarray, class_id: int, op_type: str = "assign") -> Op:
        """Give an area to one class only, so it never causes a conflict.

        Used for a conflict area given to one of its classes and for "Change
        class" of a piece, a conflict area or a suggestion. Every edit-mode tool
        that adds pixels to the edited class has to use it too.

        Args:
            area: H x W bool mask.
            class_id: The class that gets the pixels.
            op_type: The op type to record, e.g. ``fill_holes``.

        Returns:
            The op.
        """
        name = self.classes.by_id(class_id).name
        edit = partial(self.layers.assign, area, class_id)
        return self._commit(op_type, name, bbox(area), edit)

    def apply_prompt(
        self,
        area: np.ndarray,
        class_id: int,
        action: str,
        op_type: str,
        **fields,
    ) -> Op:
        """Add a prompt result to a class, or remove it from the class, as one op.

        Add gives the pixels to the class only (see ``assign``), so it never
        causes a conflict; Remove takes them from that class only.

        Args:
            area: H x W bool mask.
            class_id: The edited class.
            action: ``add`` or ``remove``.
            op_type: ``track``, ``text`` or ``exemplar``.
            **fields: The prompt fields of the op (see ``ops.py``).

        Returns:
            The op.

        Raises:
            ValueError: For an unknown action.
        """
        if action == "add":
            edit = partial(self.layers.assign, area, class_id)
        elif action == "remove":
            edit = partial(self.layers.remove, class_id, area)
        else:
            raise ValueError(f"Unknown prompt action {action!r}")
        name = self.classes.by_id(class_id).name
        return self._commit(op_type, name, bbox(area), edit, action=action, **fields)

    def discard(self, area: np.ndarray, class_id: int | None = None) -> Op:
        """Clear an area from one class, or from every class (a ``discard`` op).

        Args:
            area: H x W bool mask.
            class_id: The class losing the pixels; None for every class.

        Returns:
            The op.
        """
        if class_id is None:
            label, edit = ALL_LABELS, partial(self.layers.assign, area, 0)
        else:
            label = self.classes.by_id(class_id).name
            edit = partial(self.layers.remove, class_id, area)
        return self._commit("discard", label, bbox(area), edit)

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

    def undo(self) -> Op | None:
        """Undo the newest op; returns it, or None if there is none.

        Undo stops at an ``ignore_artifact_update`` op: going past it would put labels
        back into the ignored-artifact region.
        """
        if self.ops and self.ops[-1].type == IGNORE_ARTIFACT_UPDATE:
            return None
        return self._step(self.history.undo)

    def redo(self) -> Op | None:
        """Redo the last undone op; returns it, or None if there is none."""
        return self._step(self.history.redo)

    def _step(self, action: Callable) -> Op | None:
        """Run an undo or redo step and mark the session changed."""
        op = action(self._named_masks())
        if op is not None:
            self._changed()
        return op

    def _commit(
        self,
        op_type: str,
        label: str | None,
        extent: tuple[int, int, int, int] | None,
        edit: Callable[[], None],
        **fields,
    ) -> Op:
        """Apply ``edit`` as one op and record its exact mask change.

        Args:
            op_type: The op type.
            label: Class name, ``ALL_LABELS`` or None.
            extent: ``(x1, y1, x2, y2)`` containing every pixel ``edit`` changes;
                None if it changes nothing.
            edit: Function that changes the layers.
            **fields: Type-specific op fields.

        Returns:
            The committed op.
        """
        op = Op(self.history.next_seq, op_type, label, fields)
        diff = (
            MaskDiff()
            if extent is None
            else MaskDiff.record(self._named_masks(), extent, edit)
        )
        self.history.push(op, diff)
        self._changed()
        return op

    def _update_ignore_artifact(self) -> None:
        """The ignored-artifact region changed: clear labels inside it, as one op."""
        ignore_artifact = self.layers.ignore_artifact
        masks = self._named_masks().values()
        if not any((mask & ignore_artifact).any() for mask in masks):
            self._touch()  # a complete image's PNG is out of date
            return

        def edit():
            for mask in self._named_masks().values():
                mask &= ~ignore_artifact

        self._commit(IGNORE_ARTIFACT_UPDATE, None, self._full_box(), edit)

    def _changed(self) -> None:
        """The masks changed: drop cached areas and mark the session edited."""
        self._areas = self._conflicts = None
        self._touch()

    def _touch(self) -> None:
        """Any edit: the image is dirty and (again) in progress."""
        self.dirty = True
        if self.status in ("new", "complete"):
            self.status = "in_progress"

    # ------------------------------------------------------------------ conflicts
    @property
    def conflicts(self) -> list[Area]:
        """Areas in two or more classes, cached until the next change."""
        if self._conflicts is None:
            self._conflicts = connected_areas(self.layers.conflict_mask())
        return self._conflicts

    @property
    def large_conflicts(self) -> list[Area]:
        """The conflicts that the small-area cleanup does not handle."""
        return [area for area in self.conflicts if area.area >= self.small_area_below]

    def union(self, areas: Iterable[Area]) -> np.ndarray:
        """Full-image bool mask of several areas."""
        union = np.zeros(self.shape, bool)
        for area in areas:
            height, width = area.crop.shape
            union[area.y0 : area.y0 + height, area.x0 : area.x0 + width] |= area.crop
        return union

    # ------------------------------------------------------------------ small areas

    @property
    def suggestions(self) -> list[SmallArea]:
        """Small areas waiting for the user's decision (case 3), cached."""
        return [area for area in self._small_areas() if not area.auto]

    def _small_areas(self) -> list[SmallArea]:
        """Every small area of the current masks, cached until the next change."""
        if self._areas is None:
            self._areas = small_areas(self.layers, self.small_area_below)
        return self._areas

    def cleanup_auto(self) -> int:
        """Apply the automatic small-area fixes (cases 1 and 2) as one op.

        Returns:
            Number of areas fixed (no op when 0).
        """
        fixes = [area for area in self._small_areas() if area.auto]
        if not fixes:
            return 0
        fixed = 0

        def edit():
            nonlocal fixed
            fixed = self._fix_until_stable(fixes)

        self._commit("cleanup_auto", None, self._full_box(), edit)
        return fixed

    def decide(self, areas: list[SmallArea], decision: str) -> int:
        """Accept or reject suggestions, as one op.

        Accept gives each area to its target, then applies the automatic fixes
        this enables (e.g. a sliver next to an accepted speck may then touch one
        class only). Reject adds the areas to ``cleanup_rejects``, so they are
        never suggested again.

        Args:
            areas: The suggestions.
            decision: ``accept`` or ``reject``.

        Returns:
            Number of suggestions decided.

        Raises:
            ValueError: For an unknown decision.
        """
        if decision not in DECISIONS:
            raise ValueError(f"Unknown decision {decision!r}")
        if not areas:
            return 0
        if decision == "accept":
            self._commit(
                "cleanup_accept",
                None,
                self._full_box(),
                partial(self._fix_until_stable, areas),
            )
        else:
            edit = partial(self._mark_rejected, areas)
            self._commit("cleanup_reject", None, _union_box(areas), edit)
        return len(areas)

    def _fix_until_stable(self, areas: list[SmallArea]) -> int:
        """Apply ``areas``, then the automatic fixes, until none is left.

        Fixing one area can make a neighbour automatic (a sliver next to a fixed
        speck may then touch one class only), so passes repeat, up to
        ``MAX_CLEANUP_PASSES``. Within a pass, an area whose ring touches pixels
        changed in that pass waits for the next pass (with fresh targets):
        otherwise two touching specks would swap classes forever.

        Returns:
            Number of areas applied.
        """
        applied = 0
        for _ in range(MAX_CLEANUP_PASSES):
            if not areas:
                break
            changed = np.zeros(self.shape, bool)
            for area in areas:
                height, width = area.crop.shape
                window = np.s_[area.y0 : area.y0 + height, area.x0 : area.x0 + width]
                if changed[window][_grow(area.crop)].any():
                    continue
                self.layers.assign_crop(area.crop, area.x0, area.y0, area.target_id)
                changed[window] |= area.crop
                applied += 1
            found = small_areas(self.layers, self.small_area_below)
            areas = [area for area in found if area.auto]
        return applied

    def _full_box(self) -> tuple[int, int, int, int]:
        """Box ``(x1, y1, x2, y2)`` of the whole image."""
        height, width = self.shape
        return 0, 0, width, height

    def _mark_rejected(self, areas: list[SmallArea]) -> None:
        """Add the areas to ``cleanup_rejects``."""
        self.layers.cleanup_rejects |= self.union(areas)

    # ------------------------------------------------------------------ completion
    def complete(self) -> Path:
        """Fix small areas, then write the label PNG and mark the image complete.

        Nothing is fixed while large conflicts remain: resolving them changes
        the small areas around them.

        Returns:
            Path of the written ``labels/<stem>.png``.

        Raises:
            SessionError: If large conflicts remain, or, after the automatic
                fixes, any suggestion or conflict (e.g. a rejected sliver).
            OSError: If a file cannot be written.
        """
        if large := len(self.large_conflicts):
            raise SessionError(f"Conflicts left to resolve first: {large}.")
        self.cleanup_auto()
        pending = self.suggestions
        slivers = sum(area.kind == SLIVER for area in pending)
        conflicts = len(self.conflicts) - slivers  # slivers are conflicts too
        if conflicts or pending:
            raise SessionError(
                f"Suggestions left to decide: {len(pending)}. "
                f"Other conflicts left: {conflicts}."
            )
        label_path = self.dataset.label_path(self.stem)
        save_label_png(label_path, self.layers.compose(), self.classes.palette())
        self.status = "complete"
        self.dirty = True
        self.save()
        return label_path


def _load_saved_work(
    dataset: Dataset,
    classes: ClassSet,
    stem: str,
    record: dict,
    ignore_artifact: np.ndarray,
    phash: str,
) -> tuple[LabelLayers, History, str]:
    """Load the layers and history of an image, or empty ones with a reason.

    Returns:
        ``(layers, history, reason)``; ``reason`` is empty when the saved work
        (if any) was restored.
    """
    shape = ignore_artifact.shape
    empty = LabelLayers(shape[0], shape[1], classes.ids, ignore_artifact), History()
    try:
        state = load_image_state(dataset.state_path(stem))
    except Exception as exc:  # a corrupt npz: start over, but say so
        return *empty, f"The saved work for {stem} could not be read ({exc})."
    if state is None:
        return *empty, ""
    entries, current = state
    saved_phash = record.get("image_phash")
    shapes = {mask.shape for mask in current.values()}
    if (saved_phash and saved_phash != phash) or shapes - {shape}:
        reason = f"{stem} changed on disk since it was annotated: its work was reset."
        return *empty, reason
    ids = {c.name: c.id for c in classes}
    layers = LabelLayers.from_named(current, ids, ignore_artifact)
    return layers, History(entries), ""


def _grow(crop: np.ndarray) -> np.ndarray:
    """A crop and its 1-pixel ring (8-connectivity), within the same crop."""
    return cv2.dilate(crop.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def _union_box(areas: list[SmallArea]) -> tuple[int, int, int, int]:
    """Bounding box ``(x1, y1, x2, y2)`` of several areas."""
    x1 = min(area.x0 for area in areas)
    y1 = min(area.y0 for area in areas)
    x2 = max(area.x0 + area.crop.shape[1] for area in areas)
    y2 = max(area.y0 + area.crop.shape[0] for area in areas)
    return x1, y1, x2, y2
