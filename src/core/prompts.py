"""Edit-mode prompts and the previews they produce. No Qt.

``Prompts`` holds the points and the box of a tracker request. A
``PromptPreview`` holds a model result as variants the user cycles with Up/Down:

* tracker (points/box): the 3 candidate masks, each one area;
* detector (text/exemplar): **Objects** (the union of the instances) and
  **Region** (the thresholded semantic map), each split into its connected
  objects, so they can be accepted or rejected one by one.

Ignored-artifact pixels are removed before splitting.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .cleanup import Area, connected_areas
from .masks import bbox, objects_mask, region_mask, representative_point

POSITIVE, NEGATIVE = 1, 0
TRACK, TEXT, EXEMPLAR = "track", "text", "exemplar"
OBJECTS, REGION = "Objects", "Region"

Point = tuple[float, float, int]  # x, y, label
Box = tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class Prompts:
    """Points and one box for the tracker.

    Attributes:
        points: ``(x, y, label)`` in image pixels; label 1 positive, 0 negative.
        box: ``(x1, y1, x2, y2)`` or None.
    """

    points: list[Point] = field(default_factory=list)
    box: Box | None = None

    def click(self, x: float, y: float, radius: float) -> None:
        """Add a positive point, or cycle the point within ``radius`` of the click.

        The cycle is positive -> negative -> removed.

        Args:
            x: Click column, image pixels.
            y: Click row, image pixels.
            radius: Hit radius in image pixels (a fixed screen distance / zoom).
        """
        hit = self.point_at(x, y, radius)
        if hit is None:
            self.points.append((round(x, 1), round(y, 1), POSITIVE))
            return
        px, py, label = self.points[hit]
        if label == POSITIVE:
            self.points[hit] = (px, py, NEGATIVE)
        else:
            del self.points[hit]

    def point_at(self, x: float, y: float, radius: float) -> int | None:
        """Index of the point nearest to ``(x, y)`` within ``radius``, if any."""
        distances = [np.hypot(px - x, py - y) for px, py, _ in self.points]
        if not distances or min(distances) > radius:
            return None
        return int(np.argmin(distances))

    def box_contains(self, x: float, y: float) -> bool:
        """True if ``(x, y)`` is inside the box."""
        if self.box is None:
            return False
        x1, y1, x2, y2 = self.box
        return x1 <= x <= x2 and y1 <= y <= y2

    def is_ready(self) -> bool:
        """True if the tracker can run: a box or at least one positive point."""
        return self.box is not None or any(p[2] == POSITIVE for p in self.points)

    def is_empty(self) -> bool:
        """True without points and box."""
        return not self.points and self.box is None

    def clear(self) -> None:
        """Forget the points and the box."""
        self.points, self.box = [], None

    def request(self) -> dict[str, Any]:
        """The tracker request and op fields: ``points`` and ``box``."""
        box = None if self.box is None else [round(v, 1) for v in self.box]
        return {"points": [list(p) for p in self.points], "box": box}


@dataclass
class PromptPreview:
    """A model result waiting for Accept / Reject, as variants of areas.

    Attributes:
        op_type: ``track``, ``text`` or ``exemplar``.
        prompt: The prompt fields recorded in the op (e.g. ``points``, ``box``,
            ``prompt``).
        names: Variant names: ``Candidate 1..3``, or Objects / Region.
        variants: The areas of each variant, still undecided.
        index: The variant shown.
    """

    op_type: str
    prompt: dict[str, Any]
    names: list[str]
    variants: list[list[Area]]
    index: int = 0

    @property
    def areas(self) -> list[Area]:
        """The undecided areas of the shown variant."""
        return self.variants[self.index]

    def cycle(self, step: int) -> None:
        """Show the next (+1) or previous (-1) variant."""
        self.index = (self.index + step) % len(self.variants)

    def drop(self, decided: Iterable[Area]) -> None:
        """Remove decided areas from the shown variant."""
        done = {id(area) for area in decided}
        self.variants[self.index] = [a for a in self.areas if id(a) not in done]

    def describe(self) -> str:
        """Status text, e.g. ``Candidate 2 of 3 (Up/Down)``; two lines for objects."""
        if self.op_type == TRACK:
            return f"Candidate {self.index + 1} of {len(self.variants)} (Up/Down)"
        other = self.names[(self.index + 1) % len(self.names)]
        count = len(self.areas)
        noun = "object" if count == 1 else "objects"
        return f"{self.names[self.index]}: {count} {noun}\nUp/Down: {other}"

    def op_fields(self) -> dict[str, Any]:
        """The prompt and the shown variant, for the op record."""
        if self.op_type == TRACK:
            return {**self.prompt, "candidate": self.index}
        return {**self.prompt, "variant": self.names[self.index].lower()}


def track_preview(
    masks: np.ndarray,
    iou: np.ndarray,
    ignore_artifact: np.ndarray,
    prompt: dict[str, Any],
) -> PromptPreview:
    """Preview of the tracker's candidates, starting at the best predicted IoU.

    Args:
        masks: 3 x H x W bool candidate masks.
        iou: Predicted IoU per candidate.
        ignore_artifact: H x W bool ignore-artifact mask.
        prompt: The ``points`` / ``box`` request.

    Returns:
        One variant per candidate, each holding the whole mask as one area (or
        nothing if the mask is empty).
    """
    variants = [_whole_area(mask & ~ignore_artifact) for mask in masks]
    names = [f"Candidate {i + 1}" for i in range(len(masks))]
    return PromptPreview(
        TRACK,
        prompt,
        names,
        [[area] if area else [] for area in variants],
        int(np.argmax(iou)),
    )


def detect_preview(
    op_type: str,
    instances: np.ndarray,
    semantic: np.ndarray,
    mask_threshold: float,
    ignore_artifact: np.ndarray,
    prompt: dict[str, Any],
) -> PromptPreview:
    """Preview of a text or exemplar query: Objects and Region, as objects.

    Args:
        op_type: ``text`` or ``exemplar``.
        instances: N x H x W bool instance masks.
        semantic: H x W semantic probabilities.
        mask_threshold: Region threshold.
        ignore_artifact: H x W bool ignore-artifact mask.
        prompt: The op fields (``prompt`` or ``box``).

    Returns:
        The preview, showing Objects unless it is empty and Region is not.
    """
    objects = objects_mask(instances, ignore_artifact.shape) & ~ignore_artifact
    region = region_mask(semantic, mask_threshold) & ~ignore_artifact
    variants = [connected_areas(objects), connected_areas(region)]
    index = 1 if not variants[0] and variants[1] else 0
    return PromptPreview(op_type, prompt, [OBJECTS, REGION], variants, index)


def _whole_area(mask: np.ndarray) -> Area | None:
    """A mask, with all its pieces, as one area; None if it is empty."""
    box = bbox(mask)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    crop = mask[y1:y2, x1:x2]
    x, y = representative_point(crop)
    return Area(x1, y1, crop, (x + x1, y + y1), int(np.count_nonzero(crop)))
