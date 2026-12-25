"""Right-click menu: one builder for pieces, conflict areas, suggestions, previews.

Every action carries its meaning in ``data()``: ``("assign", class_id)``,
``("discard",)``, ``("accept",)``, ``("reject",)``, or the data of an extra
entry (e.g. ``("remove",)``, ``("exemplar",)``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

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
    can_change: bool = True,
    extras: Sequence[tuple[str, tuple]] = (),
) -> QMenu:
    """Menu for one area, with the same entries and wording in every mode.

    Layout: the header; Accept / Reject (suggestions and previews); quick class
    choices (e.g. the classes of a conflict area); the "Change class" submenu
    with every class; Discard; the extra entries.

    Args:
        parent: Parent widget.
        header: Description of the area (shown disabled).
        classes: Every class, for the "Change class" submenu.
        choices: Classes offered directly.
        accept_text: Label of the Accept entry; empty for no Accept / Reject.
        can_discard: Whether to offer Discard.
        can_change: Whether to offer the "Change class" submenu.
        extras: ``(text, data)`` entries added at the end, e.g. prompt actions.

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
    if can_change:
        submenu = menu.addMenu(CHANGE_CLASS)
        for c in classes:
            key = f"[{c.shortcut}]  " if c.shortcut else ""
            action = submenu.addAction(swatch(c.color), f"{key}{c.name}")
            action.setData(("assign", c.id))
    if can_discard:
        menu.addAction("Discard").setData(("discard",))
    for text, data in extras:
        menu.addAction(text).setData(data)
    return menu
