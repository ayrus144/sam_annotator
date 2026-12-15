"""Scene: the image with the label overlay and outlines on top (same pixel grid)."""

from __future__ import annotations

from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QColor, QImage, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsScene

OUTLINE_WIDTH_PX = 2  # screen pixels, at any zoom


class CanvasScene(QGraphicsScene):
    """Holds the image item, its overlay child item and the outline items.

    Outlines are children of the overlay, so hiding the labels hides them too.

    Args:
        parent: Optional Qt parent.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_item = QGraphicsPixmapItem()
        self.overlay_item = QGraphicsPixmapItem(self.image_item)
        for item in (self.image_item, self.overlay_item):
            item.setTransformationMode(Qt.FastTransformation)  # crisp when zoomed
        self.addItem(self.image_item)
        self.outline_items: list[QGraphicsPathItem] = []

    def set_image(self, image: QImage) -> None:
        """Show a new image and clear the overlay."""
        self.image_item.setPixmap(QPixmap.fromImage(image))
        self.overlay_item.setPixmap(QPixmap())
        self.setSceneRect(QRectF(0, 0, image.width(), image.height()))

    def set_overlay(self, image: QImage) -> None:
        """Replace the overlay image (same size as the image)."""
        self.overlay_item.setPixmap(QPixmap.fromImage(image))

    def set_overlay_visible(self, visible: bool) -> None:
        """Show or hide the overlay."""
        self.overlay_item.setVisible(visible)

    def set_outlines(self, outlines: list[tuple[QPainterPath, QColor]]) -> None:
        """Replace the outlines drawn over the overlay.

        Args:
            outlines: ``(path, colour)`` pairs in image coordinates.
        """
        for item in self.outline_items:
            self.removeItem(item)
        self.outline_items = []
        for path, color in outlines:
            item = QGraphicsPathItem(path, self.overlay_item)
            pen = QPen(color, OUTLINE_WIDTH_PX)
            pen.setCosmetic(True)
            item.setPen(pen)
            self.outline_items.append(item)
