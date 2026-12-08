"""Scene: the image with the label overlay on top (same pixel grid)."""

from __future__ import annotations

from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QGraphicsPixmapItem, QGraphicsScene


class CanvasScene(QGraphicsScene):
    """Holds the image item and its overlay child item.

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
