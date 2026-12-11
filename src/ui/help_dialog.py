"""Help window: every mouse gesture and keyboard shortcut, by mode."""

from __future__ import annotations

from html import escape

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMessageBox, QWidget

# (where, gesture, effect).
GESTURES = (
    ("Anywhere", "Mouse wheel", "Zoom in / out at the cursor"),
    ("Anywhere", "Left-drag or middle-drag", "Pan (move the image)"),
    ("Anywhere", "Scroll bars", "Pan when zoomed in"),
    ("Anywhere", "Space", "Fit the whole image"),
    ("Anywhere", "Ctrl+H or Show labels", "Hide / show the labels"),
    ("Anywhere", "Ctrl+S", "Save"),
    ("Anywhere", "F1", "This help"),
    ("Overview", "Class list click, number key, double-click", "Edit that class"),
    ("Overview", "Right-click a hatched area", "Choose the class that keeps it"),
    ("Overview", "Right-click a label piece", "Change its class, or discard it"),
    ("Change class", "Class list click or number key", "New class of the piece"),
    ("Change class", "Esc", "Cancel"),
    ("Edit", "Esc", "Back to the overview"),
    ("Review", "Right-click an outlined area", "Accept or reject the suggestion"),
    ("Review", "N", "Show the next suggestion"),
)


def help_html() -> str:
    """The gesture table as HTML."""
    rows = "".join(
        f"<tr><td><b>{escape(where)}</b></td><td>{escape(gesture)}</td>"
        f"<td>{escape(effect)}</td></tr>"
        for where, gesture, effect in GESTURES
    )
    return (
        "<table cellpadding='4'>"
        "<tr><th align='left'>Where</th><th align='left'>Gesture</th>"
        f"<th align='left'>Effect</th></tr>{rows}</table>"
    )


def show_help(parent: QWidget) -> None:
    """Show the gesture table in a dialog.

    Args:
        parent: Parent widget.
    """
    box = QMessageBox(QMessageBox.NoIcon, "SAMAT help", help_html(), parent=parent)
    box.setTextFormat(Qt.RichText)
    box.exec_()
