"""Zoomable canvas (from the old graphics_view.py).

Wheel zooms at the cursor; middle-drag, or right-drag past 5 px, pans. A right
click without movement asks for a context menu instead. Arrow keys never scroll
the view (they are left to the window, for variant cycling in edit mode).
"""

from __future__ import annotations

from PyQt5.QtCore import QPoint, QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QKeyEvent, QMouseEvent, QPainter, QWheelEvent
from PyQt5.QtWidgets import QFrame, QGraphicsView

from .canvas_scene import CanvasScene

PAN_THRESHOLD_PX = 5
ZOOM_STEP = 1.25
MIN_ZOOM, MAX_ZOOM = 0.05, 40.0
BACKGROUND = QColor(50, 50, 50)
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
        clicked(QPointF): Left click without dragging.
        double_clicked(QPointF): Left double click.
        context_requested(QPointF, QPoint): Right click without dragging, with
            the scene position and the global screen position.

    Args:
        parent: Optional Qt parent.
    """

    clicked = pyqtSignal(QPointF)
    double_clicked = pyqtSignal(QPointF)
    context_requested = pyqtSignal(QPointF, QPoint)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = CanvasScene(self)
        self.setScene(self.canvas)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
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
        self._panning = event.button() == Qt.MiddleButton
        if self._panning:
            self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Pan; a right drag becomes a pan once it passes the threshold."""
        right_drag = self._press_button == Qt.RightButton and not self._panning
        if right_drag and self._moved_since_press(event.pos()):
            self._panning = True
            self.setCursor(Qt.ClosedHandCursor)
        if self._panning:
            self._pan_by(event.pos() - self._last_pos)
            self._last_pos = event.pos()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Emit ``clicked`` or ``context_requested`` for presses that did not pan."""
        button, was_panning = self._press_button, self._panning
        self._press_button, self._panning = Qt.NoButton, False
        self.unsetCursor()
        event.accept()
        if event.button() != button:
            return
        scene_pos = self.mapToScene(event.pos())
        if button == Qt.RightButton and not was_panning:
            self.context_requested.emit(scene_pos, event.globalPos())
        elif button == Qt.LeftButton and not self._moved_since_press(event.pos()):
            self.clicked.emit(scene_pos)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """Emit ``double_clicked`` for the left button."""
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit(self.mapToScene(event.pos()))
        event.accept()

    def contextMenuEvent(self, event) -> None:
        """Swallow Qt's menu event: menus open on right-button release instead."""
        event.accept()

    def _moved_since_press(self, pos: QPoint) -> bool:
        """True if ``pos`` is farther than the pan threshold from the press."""
        return (pos - self._press_pos).manhattanLength() > PAN_THRESHOLD_PX

    def _pan_by(self, delta: QPoint) -> None:
        """Scroll by ``delta`` screen pixels (scroll bars are hidden but active)."""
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
