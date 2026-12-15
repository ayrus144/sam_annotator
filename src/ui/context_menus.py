"""Right-click menu: one builder for label pieces, conflict areas and suggestions.

Every action carries its meaning in ``data()``: ``("assign", class_id)``,
``("discard",)``, ``("accept",)`` or ``("reject",)``.
"""

from __future__ import annotations

from collections.abc import Iterable

from PyQt5.QtWidgets import QMenu, QWidget

from ..classes import ClassDef
from .class_panel import swatch

CHANGE_CLASS = "Change class"


def area_menu(
    parent: QWidget,
    header: str,
    classes: Iterable[ClassDef],
    choices: Iterable[ClassDef] = (),
    accept_text: str = "",
    can_discard: bool = True,
) -> QMenu:
    """Menu for one area, with the same entries and wording in every mode.

    Layout: the header; Accept / Reject (suggestions only); quick class choices
    (e.g. the classes of a conflict area); the "Change class" submenu with every
    class; Discard.

    Args:
        parent: Parent widget.
        header: Description of the area (shown disabled).
        classes: Every class, for the "Change class" submenu.
        choices: Classes offered directly.
        accept_text: Label of the Accept entry; empty for no Accept / Reject.
        can_discard: Whether to offer Discard.

    Returns:
        The menu.
    """
    menu = QMenu(parent)
    menu.addAction(header).setEnabled(False)
    menu.addSeparator()
    if accept_text:
        menu.addAction(accept_text).setData(("accept",))
        menu.addAction("Reject (keep as it is)").setData(("reject",))
        menu.addSeparator()
    choices = list(choices)
    for c in choices:
        menu.addAction(swatch(c.color), c.name).setData(("assign", c.id))
    if choices:
        menu.addSeparator()
    submenu = menu.addMenu(CHANGE_CLASS)
    for c in classes:
        key = f"[{c.shortcut}]  " if c.shortcut else ""
        submenu.addAction(swatch(c.color), f"{key}{c.name}").setData(("assign", c.id))
    if can_discard:
        menu.addAction("Discard").setData(("discard",))
    return menu
