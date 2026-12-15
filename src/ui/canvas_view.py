"""Zoomable canvas (from the old graphics_view.py).

Wheel zooms at the cursor. Left-drag past 5 px, middle-drag and the scroll bars
(shown when zoomed in) pan. A right click without movement asks for a context
menu; a right drag past 5 px draws a box (a dashed rubber band) and reports it
on release. Arrow keys never scroll the view (they are left to the window, for
variant cycling in edit mode).
"""

from __future__ import annotations

from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QWheelEvent,
)
from PyQt5.QtWidgets import QFrame, QGraphicsRectItem, QGraphicsView

from .canvas_scene import CanvasScene

PAN_THRESHOLD_PX = 5
ZOOM_STEP = 1.25
MIN_ZOOM, MAX_ZOOM = 0.05, 40.0
BACKGROUND = QColor(50, 50, 50)
BOX_COLOR = QColor(255, 230, 0)
WINDOW_KEYS = {
    Qt.Key_Up,
    Qt.Key_Down,
    Qt.Key_Left,
    Qt.Key_Right,
    Qt.Key_PageUp,
    Qt.Key_PageDown,
}


class CanvasView(QGraphicsView):
    """The image view; reports clicks in image pixel coordinates.

    Signals:
        clicked(QPointF): Left click without dragging (a left drag pans).
        double_clicked(QPointF): Left double click.
        context_requested(QPointF, QPoint): Right click without dragging, with
            the scene position and the global screen position.
        box_drawn(QRectF): Right drag finished; the box in scene coordinates.

    Args:
        parent: Optional Qt parent.
    """

    clicked = pyqtSignal(QPointF)
    double_clicked = pyqtSignal(QPointF)
    context_requested = pyqtSignal(QPointF, QPoint)
    box_drawn = pyqtSignal(QRectF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = CanvasScene(self)
        self.setScene(self.canvas)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setBackgroundBrush(QBrush(BACKGROUND))
        self.setFrameShape(QFrame.NoFrame)
        self.setRenderHint(QPainter.SmoothPixmapTransform, False)
        self.setAlignment(Qt.AlignCenter)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setFocusPolicy(Qt.StrongFocus)
        self._press_button = Qt.NoButton
        self._press_pos = QPoint()
        self._last_pos = QPoint()
        self._panning = False
        self._dragged = False
        self._box_item: QGraphicsRectItem | None = None

    # ------------------------------------------------------------------ zoom
    def fit(self) -> None:
        """Zoom so the whole image is visible."""
        self.resetTransform()
        self.fitInView(self.canvas.image_item, Qt.KeepAspectRatio)

    def zoom(self) -> float:
        """Current scale factor (screen pixels per image pixel)."""
        return self.transform().m11()

    def center_on_image_point(self, x: float, y: float, min_zoom: float = 2.0) -> None:
        """Center the view on an image pixel, zooming in to at least ``min_zoom``.

        Args:
            x: Image column.
            y: Image row.
            min_zoom: Minimum scale factor after the call.
        """
        if self.zoom() < min_zoom:
            factor = min_zoom / self.zoom()
            self.scale(factor, factor)
        self.centerOn(x, y)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom at the cursor within ``[MIN_ZOOM, MAX_ZOOM]``."""
        factor = ZOOM_STEP if event.angleDelta().y() > 0 else 1 / ZOOM_STEP
        if MIN_ZOOM <= self.zoom() * factor <= MAX_ZOOM:
            self.scale(factor, factor)

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Remember the press; the middle button starts panning at once."""
        self._press_button = event.button()
        self._press_pos = self._last_pos = event.pos()
        self._dragged = False
        self._panning = event.button() == Qt.MiddleButton
        if self._panning:
            self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Pan or draw the box once a drag passes the threshold."""
        if self._press_button != Qt.NoButton and self._moved_since_press(event.pos()):
            self._dragged = True
        if self._press_button == Qt.LeftButton and self._dragged and not self._panning:
            self._panning = True
            self.setCursor(Qt.ClosedHandCursor)
        if self._panning:
            self._pan_by(event.pos() - self._last_pos)
            self._last_pos = event.pos()
        elif self._press_button == Qt.RightButton and self._dragged:
            self._draw_box(event.pos())
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Emit ``clicked``, ``context_requested`` or ``box_drawn``."""
        button = self._press_button
        dragged = self._dragged or self._moved_since_press(event.pos())
        self._press_button, self._panning, self._dragged = Qt.NoButton, False, False
        self.unsetCursor()
        event.accept()
        box = self._take_box()
        if event.button() != button:
            return
        if dragged:
            if button == Qt.RightButton and box is not None:
                self.box_drawn.emit(box)
            return
        scene_pos = self.mapToScene(event.pos())
        if button == Qt.RightButton:
            self.context_requested.emit(scene_pos, event.globalPos())
        elif button == Qt.LeftButton:
            self.clicked.emit(scene_pos)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """Emit ``double_clicked`` for the left button."""
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit(self.mapToScene(event.pos()))
        event.accept()

    def contextMenuEvent(self, event) -> None:
        """Swallow Qt's menu event: menus open on right-button release instead."""
        event.accept()

    def _draw_box(self, pos: QPoint) -> None:
        """Show the rubber band from the press position to ``pos``."""
        rect = QRectF(
            self.mapToScene(self._press_pos), self.mapToScene(pos)
        ).normalized()
        if self._box_item is None:
            pen = QPen(BOX_COLOR, 1, Qt.DashLine)
            pen.setCosmetic(True)
            self._box_item = self.canvas.addRect(rect, pen)
        self._box_item.setRect(rect)

    def _take_box(self) -> QRectF | None:
        """Remove the rubber band; return its rectangle, if one was drawn."""
        if self._box_item is None:
            return None
        rect = self._box_item.rect()
        self.canvas.removeItem(self._box_item)
        self._box_item = None
        return rect

    def _moved_since_press(self, pos: QPoint) -> bool:
        """True if ``pos`` is farther than the pan threshold from the press."""
        return (pos - self._press_pos).manhattanLength() > PAN_THRESHOLD_PX

    def _pan_by(self, delta: QPoint) -> None:
        """Scroll by ``delta`` screen pixels."""
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        horizontal, vertical = self.horizontalScrollBar(), self.verticalScrollBar()
        horizontal.setValue(horizontal.value() - delta.x())
        vertical.setValue(vertical.value() - delta.y())
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    # ------------------------------------------------------------------ keys
    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Leave arrow and page keys to the window instead of scrolling."""
        if event.key() in WINDOW_KEYS:
            event.ignore()
            return
        super().keyPressEvent(event)
