"""Right-click menus. Each action carries its meaning in ``data()``."""

from __future__ import annotations

from PyQt5.QtWidgets import QMenu, QWidget

from ..classes import ClassDef
from ..core.cleanup import CleanupItem
from .class_panel import swatch

KIND_TEXT = {
    "reassign": "Small piece of {source} inside {target}: make it {target}",
    "remove_small": "Small piece of {source}: remove it",
    "fill_hole": "Small unlabelled hole inside {target}: fill it",
}


def conflict_menu(parent: QWidget, involved: list[ClassDef]) -> QMenu:
    """Menu to choose which class keeps the pixels of a conflict area.

    Args:
        parent: Parent widget.
        involved: The overlapping classes.

    Returns:
        The menu; each class action has data ``("resolve", class_name)``.
    """
    menu = QMenu(parent)
    menu.addAction("This area belongs to...").setEnabled(False)
    for c in involved:
        menu.addAction(swatch(c.color), c.name).setData(("resolve", c.name))
    return menu


def component_menu(parent: QWidget, owner: ClassDef, area: int) -> QMenu:
    """Menu for one piece (connected component) of a class in overview mode.

    Args:
        parent: Parent widget.
        owner: The class the piece belongs to.
        area: Size of the piece in pixels.

    Returns:
        The menu; actions have data ``("piece", "change" | "discard")``.
    """
    menu = QMenu(parent)
    menu.addAction(swatch(owner.color), f"{owner.name} piece ({area} px)").setEnabled(
        False
    )
    menu.addSeparator()
    menu.addAction("Change class...").setData(("piece", "change"))
    menu.addAction("Discard").setData(("piece", "discard"))
    return menu


def cleanup_menu(
    parent: QWidget, item: CleanupItem, source: ClassDef | None, target: ClassDef | None
) -> QMenu:
    """Menu to accept or reject one cleanup suggestion.

    Args:
        parent: Parent widget.
        item: The suggestion; its current decision is shown checked.
        source: Class losing the pixels, if any.
        target: Class gaining the pixels, if any.

    Returns:
        The menu; actions have data ``("cleanup", "accept" | "reject")``.
    """
    menu = QMenu(parent)
    text = KIND_TEXT[item.kind].format(
        source=source.name if source else "", target=target.name if target else ""
    )
    menu.addAction(f"{text} ({item.area} px)").setEnabled(False)
    menu.addSeparator()
    for decision in ("accept", "reject"):
        action = menu.addAction(decision.capitalize())
        action.setData(("cleanup", decision))
        if item.decision == decision:
            action.setCheckable(True)
            action.setChecked(True)
    return menu
