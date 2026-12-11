"""Label overlay: one Indexed8 QImage whose colour table holds colours and alphas.

Index map: 0 transparent | 1..247 class ids | 248..251 cleanup outlines |
252/253 conflict hatch | 254 highlighted piece outline | 255 ignore strip.
"""

from __future__ import annotations

import cv2
import numpy as np
from PyQt5.QtGui import QColor, QImage

from ..classes import IGNORE_VALUE, ClassSet
from ..core.cleanup import CleanupItem
from ..core.layers import LabelLayers
from ..core.masks import bbox

OUTLINE_ADD, OUTLINE_REMOVE, OUTLINE_ACCEPTED, OUTLINE_REJECTED = 248, 249, 250, 251
HATCH_A, HATCH_B = 252, 253
OUTLINE_HIGHLIGHT = 254

ALPHA_NORMAL = 140
ALPHA_SELECTED = 170
HATCH_PERIOD = 8  # image pixels per diagonal stripe
OUTLINE_PX = 3
# Colour-table entries that do not depend on the classes: index -> (rgb, alpha).
FIXED_COLORS = {
    OUTLINE_ADD: ((40, 255, 40), 255),
    OUTLINE_REMOVE: ((255, 40, 40), 255),
    OUTLINE_ACCEPTED: ((255, 255, 255), 230),
    OUTLINE_REJECTED: ((60, 60, 60), 200),
    HATCH_A: ((255, 0, 255), 220),
    HATCH_B: ((20, 20, 20), 200),
    OUTLINE_HIGHLIGHT: ((255, 230, 0), 255),
    IGNORE_VALUE: ((128, 128, 128), 120),
}


class OverlayRenderer:
    """Turns layers (plus review items) into the overlay image.

    Args:
        classes: The class set (colours).
    """

    def __init__(self, classes: ClassSet):
        self.classes = classes

    def render(
        self,
        layers: LabelLayers,
        selected: int | None = None,
        review: list[CleanupItem] | None = None,
        highlight: np.ndarray | None = None,
    ) -> QImage:
        """Draw the overlay.

        Args:
            layers: The layers to draw; conflicts are hatched.
            selected: The only class shown (edit mode), without the hatch;
                None shows every class.
            review: Cleanup items to outline.
            highlight: H x W bool mask of a piece to outline.

        Returns:
            Indexed8 image of the layers' size.
        """
        indices = layers.compose(allow_conflicts=True)
        if selected is None:
            _hatch(indices, layers.conflict_mask())
        else:
            indices[layers.mask(selected)] = selected
        for item in review or []:
            _ring(indices, item.crop, item.x0, item.y0, _outline_index(item))
        if highlight is not None and (box := bbox(highlight)) is not None:
            x1, y1, x2, y2 = box
            _ring(indices, highlight[y1:y2, x1:x2], x1, y1, OUTLINE_HIGHLIGHT)
        return _indexed_qimage(indices, self.color_table(selected))

    def color_table(self, selected: int | None) -> list[int]:
        """The 256-entry ARGB colour table.

        Args:
            selected: The only class shown, at full alpha (the others are
                transparent); None for all at normal alpha.

        Returns:
            ARGB values by index.
        """
        table = [QColor(0, 0, 0, 0).rgba()] * 256
        for c in self.classes:
            if selected is None:
                alpha = ALPHA_NORMAL
            else:
                alpha = ALPHA_SELECTED if c.id == selected else 0
            table[c.id] = _rgba(c.rgb, alpha)
        for index, (rgb, alpha) in FIXED_COLORS.items():
            table[index] = _rgba(rgb, alpha)
        return table


def _hatch(indices: np.ndarray, conflicts: np.ndarray) -> None:
    """Paint diagonal stripes over the conflict pixels, in place."""
    if not conflicts.any():
        return
    rows, cols = np.indices(indices.shape, dtype=np.int32)
    stripe = ((cols + rows) // HATCH_PERIOD) % 2 == 0
    indices[conflicts & stripe] = HATCH_A
    indices[conflicts & ~stripe] = HATCH_B


def _ring(indices: np.ndarray, crop: np.ndarray, x0: int, y0: int, index: int) -> None:
    """Draw a ring of colour ``index`` around a mask crop placed at ``(x0, y0)``."""
    kernel = np.ones((2 * OUTLINE_PX + 1, 2 * OUTLINE_PX + 1), np.uint8)
    crop = np.pad(crop, OUTLINE_PX)
    ring = cv2.dilate(crop.astype(np.uint8), kernel).astype(bool) & ~crop
    x0, y0 = x0 - OUTLINE_PX, y0 - OUTLINE_PX
    image_height, image_width = indices.shape
    left, top = max(0, -x0), max(0, -y0)
    right = min(ring.shape[1], image_width - x0)
    bottom = min(ring.shape[0], image_height - y0)
    window = indices[y0 + top : y0 + bottom, x0 + left : x0 + right]
    window[ring[top:bottom, left:right]] = index


def _outline_index(item: CleanupItem) -> int:
    """Colour index of an item's outline."""
    if item.decision == "accept":
        return OUTLINE_ACCEPTED
    if item.decision == "reject":
        return OUTLINE_REJECTED
    return OUTLINE_ADD if item.is_addition else OUTLINE_REMOVE


def _rgba(rgb: tuple[int, int, int], alpha: int) -> int:
    """ARGB int of a colour with ``alpha``."""
    return QColor(*rgb, alpha).rgba()


def _indexed_qimage(indices: np.ndarray, table: list[int]) -> QImage:
    """Indexed8 QImage owning a copy of ``indices``."""
    indices = np.ascontiguousarray(indices)
    height, width = indices.shape
    image = QImage(
        indices.data, width, height, indices.strides[0], QImage.Format_Indexed8
    )
    image.setColorTable(table)
    return image.copy()  # detach from the numpy buffer


def rgb_qimage(rgb: np.ndarray) -> QImage:
    """Convert an H x W x 3 uint8 array to an RGB888 QImage (a copy).

    Args:
        rgb: The image.

    Returns:
        The QImage.
    """
    rgb = np.ascontiguousarray(rgb)
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()
