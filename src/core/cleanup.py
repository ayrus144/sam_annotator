"""Small areas: specks, conflict slivers and holes, and where each should go.

An area is *small* below ``max_area`` pixels. There are three kinds, all
8-connected and disjoint from each other:

* ``speck``: a piece of one class outside any conflict, not joined to more of
  its class through a conflict (the fringe of a large conflict is no speck).
* ``sliver``: a conflict area (pixels in two or more classes).
* ``hole``: unlabelled pixels (outside the ignored-artifact region).

The 1-pixel ring around an area (``Ring``) decides its target, through one rule
function per kind (``RULES``), so each kind can be changed on its own:

1. The ring touches no class: the speck or sliver is cleared; the hole stays.
2. The ring touches exactly one class (other than a speck's own), whether or
   not it also touches unlabelled pixels, the image edge or the ignored-artifact region:
   the area goes to that class.
3. Otherwise the area should go to the class with the largest piece touching it
   (for a sliver: among its overlapping classes; on a tie, the lower id).

Cases 1 and 2 are applied automatically (``auto``); case 3 is a suggestion for
the user to accept or reject. Areas overlapping ``cleanup_rejects`` (rejected
before) are skipped. Ported in spirit from ``replace_surrounded_masks_opencv`` of
the old preprocessing script.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from .layers import LabelLayers
from .masks import component_sizes, representative_point

SPECK, SLIVER, HOLE = "speck", "sliver", "hole"
_RING_KERNEL = np.ones((3, 3), np.uint8)


@dataclass
class Area:
    """A connected area of the image.

    Attributes:
        x0: Crop origin column, in image coordinates.
        y0: Crop origin row, in image coordinates.
        crop: Bool mask of the area inside its bounding box.
        point: ``(x, y)`` of a pixel inside the area.
        area: Number of pixels.
    """

    x0: int
    y0: int
    crop: np.ndarray
    point: tuple[int, int]
    area: int

    def contains(self, x: int, y: int) -> bool:
        """True if image pixel ``(x, y)`` belongs to the area."""
        crop_x, crop_y = x - self.x0, y - self.y0
        height, width = self.crop.shape
        if not (0 <= crop_x < width and 0 <= crop_y < height):
            return False
        return bool(self.crop[crop_y, crop_x])


@dataclass
class SmallArea(Area):
    """One small area and its target.

    Attributes:
        kind: ``speck``, ``sliver`` or ``hole``.
        class_ids: Classes covering the area now (none for a hole).
        target_id: Class the area should go to; 0 clears it.
        auto: True for cases 1 and 2 (applied without asking).
    """

    kind: str
    class_ids: tuple[int, ...]
    target_id: int
    auto: bool


@dataclass(frozen=True)
class Ring:
    """What the 1-pixel ring around a small area touches.

    Attributes:
        classes: Classes on the ring, in id order (a speck's own class left out).
        is_open: True if the ring also touches unlabelled pixels, the image edge
            or the ignored-artifact region (the area is not enclosed by its ring
            classes).
    """

    classes: tuple[int, ...]
    is_open: bool


# A rule gets the ring, the classes covering the area, and a function giving the
# class with the largest piece touching the area among some candidates. It
# returns ``(target class, auto)`` (target 0 clears the area), or None to leave
# the area alone.
Decision = tuple[int, bool] | None
Rule = Callable[[Ring, tuple[int, ...], Callable[[tuple[int, ...]], int]], Decision]


def _speck_rule(ring: Ring, covering, largest) -> Decision:
    """A piece of one class: cleared when alone, else joins its neighbours."""
    if not ring.classes:
        return 0, True
    if len(ring.classes) == 1:
        return ring.classes[0], True
    return largest(ring.classes), False


def _sliver_rule(ring: Ring, covering, largest) -> Decision:
    """A conflict area: cleared when alone, else one of its overlapping classes."""
    if not ring.classes:
        return 0, True
    if len(ring.classes) == 1:
        return ring.classes[0], True
    return largest(covering), False


def _hole_rule(ring: Ring, covering, largest) -> Decision:
    """Unlabelled pixels: left alone when no class touches them, else filled."""
    if not ring.classes:
        return None
    if len(ring.classes) == 1:
        return ring.classes[0], True
    return largest(ring.classes), False


RULES: dict[str, Rule] = {SPECK: _speck_rule, SLIVER: _sliver_rule, HOLE: _hole_rule}


def connected_areas(mask: np.ndarray, connectivity: int = 8) -> list[Area]:
    """Split a mask into its connected areas, of any size.

    Args:
        mask: H x W bool mask, e.g. of one class or of the conflicts.
        connectivity: 8, or 4 to keep areas that only touch diagonally apart.

    Returns:
        The areas, sorted top-to-bottom, then left-to-right.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=connectivity, ltype=cv2.CV_32S
    )
    areas = []
    for index in range(1, count):
        x, y, width, height, size = (int(v) for v in stats[index])
        crop = labels[y : y + height, x : x + width] == index
        areas.append(Area(x, y, crop, _point(crop, x, y), size))
    return sorted(areas, key=_reading_order)


def enclosed_holes(layers: LabelLayers, class_id: int) -> list[Area]:
    """Find the holes of a class: areas completely surrounded by its pixels.

    A hole can have any size and can hold labels of other classes. Areas that
    reach the image edge or the ignored-artifact region are not enclosed.

    Args:
        layers: The label layers.
        class_id: The class.

    Returns:
        The holes, sorted top-to-bottom, then left-to-right.
    """
    height, width = layers.shape
    # Pieces are 8-connected, so what they enclose is 4-connected. The class
    # never covers the ignored-artifact region, so areas reaching it include some of it.
    outside = connected_areas(~layers.mask(class_id), connectivity=4)
    return [
        area
        for area in outside
        if area.x0 > 0
        and area.y0 > 0
        and area.x0 + area.crop.shape[1] < width
        and area.y0 + area.crop.shape[0] < height
        and not _window_of(layers.ignore_artifact, area)[area.crop].any()
    ]


def small_areas(layers: LabelLayers, max_area: int) -> list[SmallArea]:
    """Find every small area of the layers and its target.

    Args:
        layers: The label layers.
        max_area: Areas with fewer pixels than this are small; 0 or less finds
            nothing.

    Returns:
        The areas, sorted top-to-bottom, then left-to-right.
    """
    if max_area <= 0:
        return []
    finder = _AreaFinder(layers, max_area)
    conflicts = layers.conflict_mask()
    regions = [(SLIVER, None, conflicts)]
    regions += [(SPECK, cid, mask & ~conflicts) for cid, mask in layers.masks.items()]
    regions.append((HOLE, None, (finder.coverage == 0) & ~layers.ignore_artifact))
    areas = [
        area
        for kind, class_id, region in regions
        for area in finder.areas(kind, class_id, region)
    ]
    return sorted(areas, key=_reading_order)


class _AreaFinder:
    """Measures small components and decides their targets (one pass)."""

    def __init__(self, layers: LabelLayers, max_area: int):
        self.layers = layers
        self.max_area = max_area
        self.coverage = layers.count()
        self._pieces: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def areas(self, kind: str, class_id: int | None, region: np.ndarray):
        """Yield the small areas of one region mask."""
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            region.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
        )
        height, width = region.shape
        for index in range(1, count):
            x, y, w, h, size = (int(v) for v in stats[index])
            if size >= self.max_area:
                continue
            x0, y0 = max(x - 1, 0), max(y - 1, 0)
            x1, y1 = min(x + w + 1, width), min(y + h + 1, height)
            window = np.s_[y0:y1, x0:x1]
            crop = labels[window] == index
            if self.layers.cleanup_rejects[window][crop].any():
                continue
            if kind == SLIVER:
                involved = tuple(
                    cid
                    for cid, mask in self.layers.masks.items()
                    if mask[window][crop].any()
                )
            else:
                involved = () if class_id is None else (class_id,)
            on_edge = x == 0 or y == 0 or x + w == width or y + h == height
            decision = self._target(kind, involved, window, crop, on_edge)
            if decision is None:
                continue
            target_id, auto = decision
            point = _point(crop, x0, y0)
            yield SmallArea(x0, y0, crop, point, size, kind, involved, target_id, auto)

    def _target(self, kind, involved, window, crop, on_edge) -> Decision:
        """Measure the ring of one area and apply the rule of its kind."""
        layers = self.layers
        ring_mask = cv2.dilate(crop.astype(np.uint8), _RING_KERNEL).astype(bool)
        ring_mask &= ~crop
        own = involved if kind == SPECK else ()
        if any(layers.masks[cid][window][ring_mask].any() for cid in own):
            return None  # joined to a larger piece of its class through a conflict
        ring = Ring(
            classes=tuple(
                cid
                for cid in layers.class_ids
                if cid not in own and layers.masks[cid][window][ring_mask].any()
            ),
            is_open=bool(
                on_edge
                or layers.ignore_artifact[window][ring_mask].any()
                or (self.coverage[window][ring_mask] == 0).any()
            ),
        )
        touch = crop | ring_mask

        def largest(candidates: tuple[int, ...]) -> int:
            sizes = {c: self._largest_piece(c, window, touch) for c in candidates}
            return max(sizes, key=lambda cid: (sizes[cid], -cid))

        return RULES[kind](ring, involved, largest)

    def _largest_piece(self, class_id: int, window, touch: np.ndarray) -> int:
        """Size of the largest piece of a class inside ``touch`` of ``window``."""
        if class_id not in self._pieces:
            self._pieces[class_id] = component_sizes(self.layers.masks[class_id])
        labels, sizes = self._pieces[class_id]
        touching = labels[window][touch]
        touching = touching[touching > 0]
        return int(sizes[touching].max()) if touching.size else 0


def _window_of(mask: np.ndarray, area: Area) -> np.ndarray:
    """The part of a full-image mask under an area's crop."""
    height, width = area.crop.shape
    return mask[area.y0 : area.y0 + height, area.x0 : area.x0 + width]


def _reading_order(area: Area) -> tuple[int, int]:
    """Sort key: top-to-bottom, then left-to-right."""
    x, y = area.point
    return y, x


def _point(crop: np.ndarray, x0: int, y0: int) -> tuple[int, int]:
    """Representative point of a crop, in image coordinates."""
    x, y = representative_point(crop)
    return x + x0, y + y0
