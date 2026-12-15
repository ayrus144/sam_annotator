"""Class list: colour swatch, shortcut key, name, incomplete marker."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPixmap
from PyQt5.QtWidgets import QListWidget, QListWidgetItem

from ..classes import ClassSet

INCOMPLETE_MARK = "  (incomplete)"
NO_SHORTCUT = "     "


def swatch(color: str, size: int = 16) -> QIcon:
    """A square icon filled with ``color``.

    Args:
        color: Any colour Qt understands, e.g. ``"#RRGGBB"``.
        size: Edge length in pixels.

    Returns:
        The icon.
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


class ClassPanel(QListWidget):
    """List of the classes; clicking one activates it.

    Never takes keyboard focus, so the digit keys stay global shortcuts.

    Signals:
        class_activated(int): The id of the clicked class.

    Args:
        classes: The class set.
        parent: Optional Qt parent.
    """

    class_activated = pyqtSignal(int)

    def __init__(self, classes: ClassSet, parent=None):
        super().__init__(parent)
        self.classes = classes
        self.setFocusPolicy(Qt.NoFocus)
        self.setSelectionMode(QListWidget.SingleSelection)
        for c in classes:
            item = QListWidgetItem(swatch(c.color), "")
            item.setData(Qt.UserRole, c.id)
            self.addItem(item)
        self.set_state(set(), {})
        self.itemClicked.connect(
            lambda item: self.class_activated.emit(item.data(Qt.UserRole))
        )

    def set_state(self, incomplete: set[str], has_pixels: dict[int, bool]) -> None:
        """Refresh the rows: labelled classes in bold, incomplete ones marked.

        Args:
            incomplete: Names of the classes marked incomplete.
            has_pixels: Whether each class (by id) has labelled pixels.
        """
        for row, c in enumerate(self.classes):
            key = f"[{c.shortcut}] " if c.shortcut else NO_SHORTCUT
            mark = INCOMPLETE_MARK if c.name in incomplete else ""
            labelled = has_pixels.get(c.id, False)
            item = self.item(row)
            item.setText(f"{key}{c.name}{mark}")
            font = item.font()
            font.setBold(labelled)
            item.setFont(font)
            item.setToolTip("Has labelled pixels" if labelled else "Empty")

    def select_class(self, class_id: int | None) -> None:
        """Highlight a class row, or clear the selection when None."""
        if class_id is None:
            self.clearSelection()
            self.setCurrentRow(-1)
            return
        for row in range(self.count()):
            if self.item(row).data(Qt.UserRole) == class_id:
                self.setCurrentRow(row)
                return
