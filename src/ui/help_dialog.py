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
    ("Anywhere", "Ctrl+H or Toggle labels", "Hide / show the labels"),
    ("Anywhere", "Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z)", "Undo / redo"),
    ("Anywhere", "Ctrl+S", "Save"),
    ("Anywhere", "F1", "This help"),
    ("Anywhere", "Class list click or number key", "Edit that class"),
    (
        "Overview",
        "Right-click an outlined suggestion",
        "Accept, reject, change class or discard it",
    ),
    (
        "Anywhere",
        "Accept / Reject / Resolve buttons",
        "Decide every suggestion, conflict or preview (or the selected ones)",
    ),
    ("Overview", "N", "Show the next conflict or suggestion"),
    ("Overview", "Double-click a label", "Edit that class"),
    (
        "Overview",
        "Right-click a hatched area",
        "Choose its class, change class or discard it",
    ),
    ("Overview", "Right-click a label piece", "Change its class, or discard it"),
    ("Overview", "Right-drag a box", "Select the conflicts or suggestions inside it"),
    ("Overview", "Esc", "Clear the selection"),
    ("Edit", "Point / Box / Text buttons", "Choose the prompt tool"),
    (
        "Edit",
        "Point tool: left click",
        "Add a point (green); click it again: negative (red); again: removed",
    ),
    ("Edit", "Box tool: right-drag", "Draw a box around one object"),
    ("Edit", "Text tool: type, then Run or Enter", "Find every match of the text"),
    (
        "Edit",
        "Right-click inside the box",
        "Find similar objects (exemplar), or remove the box",
    ),
    ("Edit", "Up / Down", "Next / previous candidate; Objects / Region"),
    (
        "Edit",
        "Right-click a preview",
        "Accept (add it to the class), reject it, or remove it from the class",
    ),
    ("Edit", "Right-click a piece of the class", "Change its class, or discard it"),
    (
        "Edit",
        "Point or Text tool: right-drag a box",
        "Select the previews inside it, or without previews the pieces of the class",
    ),
    ("Edit", "Fill holes", "Preview the holes of the class, to accept or reject"),
    ("Edit", "N", "Show the next preview"),
    ("Edit", "Back to overview", "Leave edit mode; clear small areas are fixed"),
    (
        "Edit",
        "Right-click a selected piece, or Change / discard selected",
        "Change the class of every selected piece, or discard them",
    ),
    (
        "Edit",
        "Esc",
        "Clear the selection, then the previews and prompts, then back to the overview",
    ),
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
