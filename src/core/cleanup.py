"""Completion cleanup: suggestions the user accepts or rejects at "Mark complete".

Ported from ``replace_surrounded_masks_opencv`` (old preprocessing script), which
reassigned a small mask to the single label on its bounding-box border. Here the
neighbourhood is the exact 1-pixel ring around the component (8-connectivity), and
a component touching the image edge or the ignore strip is never "enclosed".

Suggestions, computed on the composed map (no conflicts):

* ``reassign``: a small component of label A fully enclosed by one label B -> B.
* ``remove_small``: any other small component of a label -> unlabelled.
* ``fill_hole``: a small unlabelled component fully enclosed by label B -> B.

Items are disjoint pixel sets, so any subset can be applied in any order.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from ..classes import IGNORE_VALUE
from .masks import representative_point

_RING_KERNEL = np.ones((3, 3), np.uint8)


@dataclass
class CleanupItem:
    """One cleanup suggestion.

    Attributes:
        kind: ``reassign``, ``remove_small`` or ``fill_hole``.
        from_id: Class losing the pixels (0 for ``fill_hole``).
        to_id: Class gaining the pixels (0 for ``remove_small``).
        x0: Crop origin column, in image coordinates.
        y0: Crop origin row, in image coordinates.
        crop: Bool mask of the item inside its bounding box.
        point: ``(x, y)`` of a pixel inside the item.
        area: Number of pixels.
        decision: None while pending, then ``accept`` or ``reject``.
    """

    kind: str
    from_id: int
    to_id: int
    x0: int
    y0: int
    crop: np.ndarray
    point: tuple[int, int]
    area: int
    decision: str | None = None

    @property
    def is_addition(self) -> bool:
        """True if accepting the item labels pixels (rather than clearing them)."""
        return self.to_id != 0

    def full_mask(self, shape: tuple[int, int]) -> np.ndarray:
        """The item as a full-image bool mask of ``shape``."""
        mask = np.zeros(shape, bool)
        crop_height, crop_width = self.crop.shape
        mask[self.y0 : self.y0 + crop_height, self.x0 : self.x0 + crop_width] = (
            self.crop
        )
        return mask

    def contains(self, x: int, y: int) -> bool:
        """True if image pixel ``(x, y)`` belongs to the item."""
        crop_x, crop_y = x - self.x0, y - self.y0
        crop_height, crop_width = self.crop.shape
        if not (0 <= crop_x < crop_width and 0 <= crop_y < crop_height):
            return False
        return bool(self.crop[crop_y, crop_x])


def suggest(
    composed: np.ndarray, strip: np.ndarray, min_area: int, fill_holes_below: int
) -> list[CleanupItem]:
    """Compute the cleanup suggestions for a conflict-free label map.

    Args:
        composed: H x W uint8 label map (0 unlabelled, 255 strip).
        strip: H x W bool mask of the ignore strip.
        min_area: Label components smaller than this are suggested.
        fill_holes_below: Enclosed unlabelled holes smaller than this are filled.

    Returns:
        The suggestions, sorted top-to-bottom, then left-to-right.
    """
    items = []
    class_ids = [int(v) for v in np.unique(composed) if v not in (0, IGNORE_VALUE)]
    for class_id in class_ids:
        for x, y, crop, area, enclosed in _small_components(
            composed, class_id, min_area, strip
        ):
            owner = _ring_owner(composed, crop, x, y) if enclosed else None
            kind = "remove_small" if owner is None else "reassign"
            items.append(
                CleanupItem(
                    kind, class_id, owner or 0, x, y, crop, _point(crop, x, y), area
                )
            )

    holes = composed.copy()
    holes[strip] = IGNORE_VALUE  # strip pixels are never holes
    for x, y, crop, area, enclosed in _small_components(
        holes, 0, fill_holes_below, strip
    ):
        owner = _ring_owner(composed, crop, x, y) if enclosed else None
        if owner is not None:
            items.append(
                CleanupItem("fill_hole", 0, owner, x, y, crop, _point(crop, x, y), area)
            )

    items.sort(key=lambda item: (item.point[1], item.point[0]))
    return items


def _small_components(
    composed: np.ndarray, value: int, max_area: int, strip: np.ndarray
) -> Iterator[tuple[int, int, np.ndarray, int, bool]]:
    """Yield the components of ``composed == value`` smaller than ``max_area``.

    Yields:
        ``(x0, y0, crop, area, enclosed)``: ``crop`` is the component inside its
        bounding box; ``enclosed`` is False when it touches the image border or
        the strip.
    """
    mask = (composed == value).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8, ltype=cv2.CV_32S
    )
    image_height, image_width = composed.shape
    for index in range(1, count):
        x, y, width, height, area = (int(v) for v in stats[index])
        if area >= max_area:
            continue
        crop = labels[y : y + height, x : x + width] == index
        on_border = x == 0 or y == 0 or x + width == image_width
        on_border = on_border or y + height == image_height
        below_touches_strip = not on_border and bool(
            strip[y + height, x : x + width].any()
        )
        yield x, y, crop, area, not (on_border or below_touches_strip)


def _ring_owner(composed: np.ndarray, crop: np.ndarray, x0: int, y0: int) -> int | None:
    """Return the single label on the 1-pixel ring around a component.

    The component must not touch the image border, so the ring is inside the
    image.

    Args:
        composed: H x W label map.
        crop: Component inside its bounding box at ``(x0, y0)``.
        x0: Crop origin column.
        y0: Crop origin row.

    Returns:
        The surrounding class id, or None if the ring holds several labels,
        unlabelled pixels or the strip.
    """
    padded = np.pad(crop, 1)
    ring = cv2.dilate(padded.astype(np.uint8), _RING_KERNEL).astype(bool) & ~padded
    height, width = padded.shape
    window = composed[y0 - 1 : y0 - 1 + height, x0 - 1 : x0 - 1 + width]
    values = np.unique(window[ring])
    if len(values) != 1 or values[0] in (0, IGNORE_VALUE):
        return None
    return int(values[0])


def _point(crop: np.ndarray, x0: int, y0: int) -> tuple[int, int]:
    """Representative point of a crop, in image coordinates."""
    x, y = representative_point(crop)
    return x + x0, y + y0
