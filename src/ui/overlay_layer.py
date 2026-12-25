"""Label overlay: one Indexed8 QImage whose colour table holds colours and alphas.

Index map: 0 transparent | 1..251 class ids | 252/253 conflict hatch |
255 ignored-artifact strip. Outlines are vector paths (``outline_path``), drawn by the
scene with a pen of constant screen width.
"""

from __future__ import annotations

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF
from PyQt5.QtGui import QColor, QImage, QPainterPath, QPolygonF

from ..classes import IGNORE_VALUE, ClassSet
from ..core.layers import LabelLayers

HATCH_A, HATCH_B = 252, 253

ALPHA_NORMAL = 140
ALPHA_SELECTED = 170
HATCH_PERIOD = 8  # image pixels per diagonal stripe
# Colour-table entries that do not depend on the classes: index -> (rgb, alpha).
FIXED_COLORS = {
    HATCH_A: ((255, 0, 255), 220),
    HATCH_B: ((20, 20, 20), 200),
    IGNORE_VALUE: ((128, 128, 128), 120),
}


class OverlayRenderer:
    """Turns layers into the overlay image (outlines are drawn by the scene).

    Args:
        classes: The class set (colours).
    """

    def __init__(self, classes: ClassSet):
        self.classes = classes

    def render(self, layers: LabelLayers, selected: int | None = None) -> QImage:
        """Draw the overlay.

        Args:
            layers: The layers to draw; conflicts are hatched.
            selected: The only class shown (edit mode), without the hatch;
                None shows every class.

        Returns:
            Indexed8 image of the layers' size.
        """
        indices = layers.compose(allow_conflicts=True)
        if selected is None:
            _hatch(indices, layers.conflict_mask())
        else:
            indices[layers.mask(selected)] = selected
        return indexed_qimage(indices, self.color_table(selected))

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


def outline_path(crop: np.ndarray, x0: int, y0: int) -> QPainterPath:
    """Outline of a mask crop placed at ``(x0, y0)``, in image coordinates.

    Args:
        crop: Bool mask.
        x0: Column of the crop's left edge.
        y0: Row of the crop's top edge.

    Returns:
        A path through the centres of the boundary pixels; areas of one or two
        pixels across become small rectangles so they stay visible.
    """
    contours, _ = cv2.findContours(
        crop.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    path = QPainterPath()
    for contour in contours:
        points = contour[:, 0] + (x0, y0)
        if len(points) < 3:
            (left, top), (right, bottom) = points.min(axis=0), points.max(axis=0)
            path.addRect(QRectF(left, top, right - left + 1, bottom - top + 1))
            continue
        path.addPolygon(QPolygonF([QPointF(x + 0.5, y + 0.5) for x, y in points]))
        path.closeSubpath()
    return path


def _rgba(rgb: tuple[int, int, int], alpha: int) -> int:
    """ARGB int of a colour with ``alpha``."""
    return QColor(*rgb, alpha).rgba()


def indexed_qimage(indices: np.ndarray, table: list[int]) -> QImage:
    """Indexed8 QImage owning a copy of ``indices``.

    Args:
        indices: H x W uint8 colour-table indices.
        table: ARGB colour per index.

    Returns:
        The image.
    """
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
