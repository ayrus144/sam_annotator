"""Per-class label masks.

Each class has an ``H x W`` bool mask. Masks may overlap; an overlap is a
conflict. The ignored-artifact region (``core/ignore_artifact.py``) never holds
label pixels and is 255 in the composed map. ``cleanup_rejects`` marks the pixels
of cleanup suggestions the user rejected, so they are not suggested again.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..classes import IGNORE_VALUE

CLEANUP_REJECTS = "cleanup_rejects"


class ConflictError(RuntimeError):
    """Layers overlap where a single label per pixel is required."""


class LabelLayers:
    """One bool mask per class for one image, plus the rejected-suggestion mask.

    Args:
        height: Image height.
        width: Image width.
        class_ids: Ids of the classes to hold masks for.
        ignore_artifact: H x W bool mask of the ignored-artifact region; None =
            nothing ignored.
    """

    def __init__(
        self,
        height: int,
        width: int,
        class_ids: Iterable[int],
        ignore_artifact: np.ndarray | None = None,
    ):
        self.height, self.width = height, width
        self.ignore_artifact = (
            np.zeros((height, width), bool)
            if ignore_artifact is None
            else ignore_artifact
        )
        self.masks: dict[int, np.ndarray] = {
            class_id: np.zeros((height, width), bool) for class_id in class_ids
        }
        self.cleanup_rejects = np.zeros((height, width), bool)

    # ------------------------------------------------------------------ queries
    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)``."""
        return self.height, self.width

    @property
    def class_ids(self) -> list[int]:
        """Ids of the classes with a mask."""
        return list(self.masks)

    def mask(self, class_id: int) -> np.ndarray:
        """The live bool mask of a class (do not modify it directly)."""
        return self.masks[class_id]

    def area(self, class_id: int) -> int:
        """Number of pixels of a class."""
        return int(np.count_nonzero(self.masks[class_id]))

    def is_empty(self, class_id: int | None = None) -> bool:
        """True if the class (or every class, when ``class_id`` is None) is empty."""
        class_ids = self.masks if class_id is None else [class_id]
        return not any(self.masks[i].any() for i in class_ids)

    def count(self) -> np.ndarray:
        """Number of classes covering each pixel, as H x W uint8."""
        counts = np.zeros(self.shape, np.uint8)
        for mask in self.masks.values():
            counts += mask
        return counts

    def conflict_mask(self) -> np.ndarray:
        """Bool mask of the pixels covered by two or more classes."""
        return self.count() >= 2

    def classes_in(self, region: np.ndarray) -> list[int]:
        """Ids of the classes with at least one pixel inside ``region``."""
        return [cid for cid, mask in self.masks.items() if mask[region].any()]

    def classes_at(self, x: int, y: int) -> list[int]:
        """Ids of the classes covering pixel ``(x, y)``, in id order."""
        return [cid for cid, mask in self.masks.items() if mask[y, x]]

    def compose(self, allow_conflicts: bool = False) -> np.ndarray:
        """Flatten the masks into one label map.

        Args:
            allow_conflicts: For display only: overlapping pixels take the
                higher class id instead of raising.

        Returns:
            H x W uint8: 0 unlabelled, class ids, 255 in the ignored-artifact region.

        Raises:
            ConflictError: If masks overlap and ``allow_conflicts`` is False.
        """
        if not allow_conflicts and self.conflict_mask().any():
            raise ConflictError("Unresolved conflicts")
        composed = np.zeros(self.shape, np.uint8)
        for class_id in sorted(self.masks):
            composed[self.masks[class_id]] = class_id
        composed[self.ignore_artifact] = IGNORE_VALUE
        return composed

    def named_masks(self, names: dict[int, str]) -> dict[str, np.ndarray]:
        """Every live mask by name: the classes, then ``cleanup_rejects``.

        Args:
            names: Class name by id.

        Returns:
            ``{name: mask}``; changing a returned array changes the layers.
        """
        named = {names[cid]: mask for cid, mask in self.masks.items()}
        named[CLEANUP_REJECTS] = self.cleanup_rejects
        return named

    # ------------------------------------------------------------------ edits
    def add(self, class_id: int, mask: np.ndarray) -> None:
        """Union ``mask`` (minus the ignored-artifact region) into a class."""
        self.masks[class_id] |= mask & ~self.ignore_artifact

    def remove(self, class_id: int, mask: np.ndarray) -> None:
        """Remove ``mask`` from a class."""
        self.masks[class_id] &= ~mask

    def assign(self, mask: np.ndarray, class_id: int) -> None:
        """Give the pixels of ``mask`` to one class only.

        Args:
            mask: H x W bool mask.
            class_id: The class that keeps the pixels; 0 leaves them unlabelled.
        """
        for other_id in self.masks:
            if other_id != class_id:
                self.remove(other_id, mask)
        if class_id:
            self.add(class_id, mask)

    def assign_crop(self, crop: np.ndarray, x0: int, y0: int, class_id: int) -> None:
        """``assign`` for a mask crop placed at ``(x0, y0)`` (faster for small areas).

        Args:
            crop: Bool mask of the pixels, inside its bounding box.
            x0: Column of the crop's left edge.
            y0: Row of the crop's top edge.
            class_id: The class that keeps the pixels; 0 leaves them unlabelled.
        """
        height, width = crop.shape
        window = np.s_[y0 : y0 + height, x0 : x0 + width]
        for other_id, mask in self.masks.items():
            if other_id != class_id:
                mask[window] &= ~crop
        if class_id:
            self.masks[class_id][window] |= crop & ~self.ignore_artifact[window]

    def replace(self, class_id: int, mask: np.ndarray) -> None:
        """Set a class to exactly ``mask`` (minus the ignored-artifact region)."""
        self.masks[class_id][:] = mask & ~self.ignore_artifact

    # ------------------------------------------------------------------ persistence
    @classmethod
    def from_named(
        cls,
        named: dict[str, np.ndarray],
        ids: dict[str, int],
        ignore_artifact: np.ndarray,
    ) -> LabelLayers:
        """Rebuild layers from saved masks keyed by name (``named_masks`` output).

        Masks of classes no longer in ``ids`` are dropped.

        Args:
            named: Saved masks; missing names stay empty.
            ids: Class id by name.
            ignore_artifact: H x W bool ignore-artifact mask; also gives the
                expected shape.

        Returns:
            The layers.

        Raises:
            ValueError: If a saved mask has the wrong shape.
        """
        shape = ignore_artifact.shape
        layers = cls(shape[0], shape[1], ids.values(), ignore_artifact)
        for name, array in named.items():
            if array.shape != shape:
                raise ValueError(f"mask {name} has shape {array.shape}, not {shape}")
            if name == CLEANUP_REJECTS:
                layers.cleanup_rejects[:] = array
            elif name in ids:
                layers.masks[ids[name]][:] = array
        return layers
