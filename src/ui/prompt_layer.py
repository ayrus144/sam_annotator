"""Edit-mode prompt drawing: points, the box and the preview fill.

Every item is a child of the overlay item, so hiding the labels (Ctrl+H) hides
them too. Points and the box keep their screen size at any zoom.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
)

from ..core.cleanup import Area
from ..core.prompts import POSITIVE, Box, Point
from .canvas_scene import CanvasScene
from .overlay_layer import indexed_qimage

POINT_RING_PX = 10  # screen pixels: the ring is also the click target
POINT_DOT_PX = 2.5
POSITIVE_COLOR, NEGATIVE_COLOR = QColor(40, 255, 40), QColor(255, 40, 40)
BOX_COLOR = QColor(0, 220, 255)
PREVIEW_RGBA = (0, 220, 255, 110)


class PromptLayer:
    """Draws the prompts and the preview fill on a canvas scene.

    Args:
        scene: The canvas scene.
    """

    def __init__(self, scene: CanvasScene):
        self.scene = scene
        self.fill_item = QGraphicsPixmapItem(scene.overlay_item)
        self.fill_item.setTransformationMode(Qt.FastTransformation)
        self.box_item = QGraphicsRectItem(scene.overlay_item)
        pen = QPen(BOX_COLOR, 2)
        pen.setCosmetic(True)
        self.box_item.setPen(pen)
        self.box_item.setVisible(False)
        self.point_items: list[QGraphicsPathItem] = []

    def show(
        self,
        points: Sequence[Point],
        box: Box | None,
        preview: Sequence[Area],
        shape: tuple[int, int],
    ) -> None:
        """Redraw everything.

        Args:
            points: ``(x, y, label)`` in image pixels.
            box: ``(x1, y1, x2, y2)`` or None.
            preview: The preview areas to fill.
            shape: Image ``(height, width)``.
        """
        self._show_points(points)
        self.box_item.setVisible(box is not None)
        if box is not None:
            x1, y1, x2, y2 = box
            self.box_item.setRect(QRectF(x1, y1, x2 - x1, y2 - y1))
        self._show_fill(preview, shape)

    def _show_points(self, points: Sequence[Point]) -> None:
        """Replace the point markers: a ring with a dot, green or red."""
        for item in self.point_items:
            self.scene.removeItem(item)
        self.point_items = []
        path = QPainterPath()
        path.addEllipse(QPointF(0, 0), POINT_RING_PX, POINT_RING_PX)
        path.addEllipse(QPointF(0, 0), POINT_DOT_PX, POINT_DOT_PX)
        for x, y, label in points:
            color = POSITIVE_COLOR if label == POSITIVE else NEGATIVE_COLOR
            item = QGraphicsPathItem(path, self.scene.overlay_item)
            item.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            item.setPos(x, y)
            pen = QPen(color, 2)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setBrush(QBrush(Qt.NoBrush))
            self.point_items.append(item)

    def _show_fill(self, areas: Sequence[Area], shape: tuple[int, int]) -> None:
        """Fill the preview areas semi-transparently (nothing without areas)."""
        if not areas:
            self.fill_item.setPixmap(QPixmap())
            return
        indices = np.zeros(shape, np.uint8)
        for area in areas:
            height, width = area.crop.shape
            window = np.s_[area.y0 : area.y0 + height, area.x0 : area.x0 + width]
            indices[window][area.crop] = 1
        table = [QColor(0, 0, 0, 0).rgba(), QColor(*PREVIEW_RGBA).rgba()]
        self.fill_item.setPixmap(QPixmap.fromImage(indexed_qimage(indices, table)))
