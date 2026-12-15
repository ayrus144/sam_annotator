"""Main window: overview and edit modes, suggestions, undo, navigation, autosave."""

from __future__ import annotations

from enum import Enum

import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QCloseEvent, QColor, QFont, QKeySequence
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLayout,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QShortcut,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..classes import ClassSet
from ..config import AppConfig, resource_path
from ..core.cleanup import HOLE, SLIVER, SPECK, SmallArea
from ..core.dataset import Dataset
from ..core.io import Metadata, ensure_classes_copy
from ..core.masks import bbox, component_at
from ..core.session import ImageSession, SessionError
from .canvas_view import CanvasView
from .class_panel import ClassPanel
from .context_menus import area_menu
from .help_dialog import show_help
from .overlay_layer import OverlayRenderer, outline_path, rgb_qimage

PANEL_WIDTH = 300
STATUS_TEXT = {
    "new": "Not started",
    "in_progress": "In progress",
    "complete": "Complete",
}
AUTO_LABEL_TIP = "Label every class automatically with SAM3"
COMPLETE_TIP = "Fix small areas and save the labels (needs 0 conflicts, 0 suggestions)"
MESSAGE_MS = 8000
NOTE_MS = 15000
# Help texts break lines explicitly: wrapped labels get clipped in the stacked pages.
OVERVIEW_HELP = (
    "Right-click a hatched area, a label\npiece or an outlined suggestion\n"
    "for its options. Right-drag a box\nto select suggestions. Click a\n"
    "class (or press its number) to\nedit it. More: F1."
)
EDIT_HELP = (
    "Other labels are hidden. Right-click\na piece to change its class or\n"
    "discard it. Prompting tools arrive\nin the next phase."
)
SUGGESTION_HELP = "Outlines: green = add, red = clear,\nyellow = selected."
ADD_COLOR, CLEAR_COLOR = QColor(40, 255, 40), QColor(255, 40, 40)
SELECTED_COLOR = QColor(255, 230, 0)
ZERO_WIDTH_SPACE = "​"


class Mode(Enum):
    """Window modes; the value is the index of the side-panel page."""

    OVERVIEW = 0
    EDIT = 1


class MainWindow(QMainWindow):
    """The annotation window for one dataset.

    The model worker is attached after the window is shown (``attach_worker``),
    because importing torch is slow; without it the window still works except
    for Auto label.

    Args:
        dataset: The dataset to annotate.
        classes: The class set.
        cfg: Application settings.

    Raises:
        OSError: If the dataset's metadata or classes copy cannot be read/written.
        ValueError: If ``metadata.json`` is invalid.
    """

    def __init__(self, dataset: Dataset, classes: ClassSet, cfg: AppConfig):
        super().__init__()
        self.dataset, self.classes, self.cfg = dataset, classes, cfg
        self.worker = None
        self.metadata = Metadata.load(dataset.metadata_path)
        ensure_classes_copy(
            resource_path("assets/configs/classes.json"), dataset.classes_path
        )
        self.metadata.set_ignore(cfg.strip_px)
        self.renderer = OverlayRenderer(classes)
        self.session: ImageSession | None = None
        self.mode = Mode.OVERVIEW
        self.edit_class_id: int | None = None
        self.model_ready = False
        self.model_error = ""
        self.last_timings: dict[str, float] = {}
        self._generation = 0
        self._auto_pending: str | None = None
        self._conflict_areas: tuple[np.ndarray, int] | None = None
        self._selected: list[SmallArea] = []
        self._menu_area: np.ndarray | None = None  # outlined while its menu is open
        self._next_index = -1
        self.loading_dialog: QProgressDialog | None = None

        self.setWindowTitle(f"SAMAT - {dataset.root.name}")
        self.resize(1500, 950)
        self._build_ui()
        self._build_shortcuts()

    # ================================================================== UI
    def _build_ui(self) -> None:
        """Create the canvas, the side panel and the status bar."""
        self.view = CanvasView(self)
        self.view.clicked.connect(lambda _pos: self.clear_selection())
        self.view.double_clicked.connect(self._on_double_click)
        self.view.context_requested.connect(self._on_context)
        self.view.box_drawn.connect(self._on_box)
        self.title_font = QFont()
        self.title_font.setBold(True)
        self.title_font.setPointSize(self.title_font.pointSize() + 2)

        self.pages = QStackedWidget()
        self.pages.addWidget(_widget(self._build_overview_page()))
        self.pages.addWidget(_widget(self._build_edit_page()))
        self.class_panel = ClassPanel(self.classes)
        self.class_panel.class_activated.connect(self.enter_edit)

        self.image_title = QLabel()
        self.image_title.setFont(self.title_font)
        self.image_title.setWordWrap(True)  # long names: see _breakable
        self.image_counter = QLabel()
        self.status_text = QLabel()
        self.labels_btn = QPushButton("Toggle labels (Ctrl+H)")
        self.labels_btn.setCheckable(True)
        self.labels_btn.setChecked(True)
        self.labels_btn.setToolTip("Hide or show the labels to see the image")
        self.labels_btn.toggled.connect(self.view.canvas.set_overlay_visible)
        side = QVBoxLayout()
        side.addWidget(self.image_title)
        side.addWidget(self.image_counter)
        side.addWidget(self.status_text)
        side.addLayout(self._build_navigation())
        side.addWidget(_button("Help (F1)", self.show_help, "Mouse and keyboard"))
        side.addSpacing(8)
        side.addWidget(self.pages)
        side.addLayout(self._build_suggestion_box())
        side.addWidget(self.labels_btn)
        side.addWidget(QLabel("Classes"))
        side.addWidget(self.class_panel, stretch=1)
        panel = _widget(side)
        panel.setFixedWidth(PANEL_WIDTH)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view, stretch=1)
        layout.addWidget(panel)
        self.setCentralWidget(central)
        self._build_status_bar()

    def _build_navigation(self) -> QLayout:
        """Previous / Next buttons."""
        self.prev_btn = _button("<  Previous", lambda: self.go(-1), "Previous image")
        self.next_btn = _button("Next  >", lambda: self.go(+1), "Next image")
        layout = QHBoxLayout()
        layout.addWidget(self.prev_btn)
        layout.addWidget(self.next_btn)
        return layout

    def _build_overview_page(self) -> QLayout:
        """Auto label, Mark complete and the conflict counter."""
        self.auto_btn = _button("Auto label", self.auto_label, AUTO_LABEL_TIP)
        self.complete_btn = _button("Mark complete", self.mark_complete, COMPLETE_TIP)
        self.conflict_hint = QLabel()
        self.conflict_hint.setStyleSheet("color: #b0329b; font-weight: bold;")
        return _column(
            self.auto_btn, self.complete_btn, self.conflict_hint, _hint(OVERVIEW_HELP)
        )

    def _build_edit_page(self) -> QLayout:
        """Title of the edited class, Mark incomplete and Back."""
        self.edit_title = QLabel()
        self.edit_title.setFont(self.title_font)
        self.incomplete_btn = QPushButton("Mark incomplete")
        self.incomplete_btn.setCheckable(True)
        self.incomplete_btn.setToolTip(
            "This label could not be finished with the available tools"
        )
        self.incomplete_btn.toggled.connect(self._on_incomplete_toggled)
        back = _button("Back to overview", self.back_to_overview, "Esc")
        return _column(self.edit_title, self.incomplete_btn, back, _hint(EDIT_HELP))

    def _build_suggestion_box(self) -> QLayout:
        """Suggestion counter and buttons, shared by both modes."""
        self.suggestion_count = QLabel()
        self.next_item_btn = _button("Show next suggestion", self.show_next_item, "N")
        self.accept_btn = _button("", lambda: self.decide_suggestions("accept"))
        self.reject_btn = _button("", lambda: self.decide_suggestions("reject"))
        self.reject_btn.setToolTip("Keep these areas as they are")
        decisions = QHBoxLayout()
        decisions.addWidget(self.accept_btn)
        decisions.addWidget(self.reject_btn)
        layout = QVBoxLayout()
        for widget in (self.suggestion_count, _hint(SUGGESTION_HELP)):
            layout.addWidget(widget)
        layout.addWidget(self.next_item_btn)
        layout.addLayout(decisions)
        return layout

    def _build_status_bar(self) -> None:
        """Busy indicator and model/device label."""
        self.device_label = QLabel("SAM3: loading...")
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setMaximumWidth(140)
        self.busy_bar.setVisible(False)
        self.busy_label = QLabel()
        for widget in (self.busy_label, self.busy_bar, self.device_label):
            self.statusBar().addPermanentWidget(widget)

    def _build_shortcuts(self) -> None:
        """Window-wide keyboard shortcuts."""
        bindings = [
            (Qt.Key_Escape, self._on_escape),
            (QKeySequence.Save, self.save),
            (Qt.Key_Space, self.view.fit),
            (Qt.Key_N, self.show_next_item),
            (Qt.Key_F1, self.show_help),
            (Qt.CTRL + Qt.Key_H, self.labels_btn.toggle),
            (Qt.CTRL + Qt.Key_Z, self.undo),
            (Qt.CTRL + Qt.Key_Y, self.redo),
            (Qt.CTRL + Qt.SHIFT + Qt.Key_Z, self.redo),
        ]
        for c in self.classes:
            if c.shortcut:
                key = getattr(Qt, f"Key_{c.shortcut}")
                bindings.append((key, lambda cid=c.id: self.enter_edit(cid)))
        for key, action in bindings:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(action)

    # ================================================================== navigation
    def start(self) -> None:
        """Open the first image that is not complete (or the first image)."""
        stems = [entry.stem for entry in self.dataset.entries]
        first = next((s for s in stems if self.metadata.status(s) != "complete"), None)
        self.open_image(first or stems[0])

    def open_image(self, stem: str) -> None:
        """Save the current image, then open ``stem`` in overview mode.

        Args:
            stem: The image to open.
        """
        if self.session is not None:
            self.save()
        self._generation += 1
        self._auto_pending = None
        self.session = ImageSession.open(
            self.dataset,
            self.metadata,
            self.classes,
            stem,
            self.cfg.strip_px,
            self.cfg.small_area_below,
        )
        self.mode, self.edit_class_id = Mode.OVERVIEW, None
        self._conflict_areas, self._selected, self._next_index = None, [], -1
        self.view.canvas.set_image(rgb_qimage(self.session.rgb))
        self.view.fit()
        self._refresh()
        self._encode_current()
        if reason := self.session.reset_reason:
            QTimer.singleShot(
                0, lambda: QMessageBox.warning(self, "Saved work reset", reason)
            )

    def go(self, step: int) -> None:
        """Open the image ``step`` positions away, if it exists."""
        if self.session is None:
            return
        index = self.dataset.index_of(self.session.stem) + step
        if 0 <= index < len(self.dataset):
            self.open_image(self.dataset.entries[index].stem)

    def save(self) -> None:
        """Save the current image; report failures in a dialog."""
        if self.session is None:
            return
        try:
            self.session.save()
        except OSError as exc:
            QMessageBox.critical(self, "Could not save", f"Saving failed:\n{exc}")

    def closeEvent(self, event: QCloseEvent) -> None:
        """Save and stop the worker before closing."""
        self.save()
        if self.worker is not None:
            self.worker.stop()
        super().closeEvent(event)

    # ================================================================== model
    def attach_worker(self, worker) -> None:
        """Connect the model worker, start it and load SAM3 in the background.

        A modal loading window shows the load stages until the model is ready
        or has failed.

        Args:
            worker: A ``ModelWorker`` (not yet started).
        """
        self.worker = worker
        self._show_loading_dialog()
        worker.progress.connect(self._on_load_progress)
        worker.loaded.connect(self._on_model_loaded)
        worker.load_failed.connect(self.set_model_unavailable)
        worker.result.connect(self._on_result)
        worker.failed.connect(self._on_job_failed)
        worker.busy.connect(self._on_busy)
        worker.notice.connect(self._on_notice)
        worker.progress.connect(self.statusBar().showMessage)
        worker.start()
        prompts = [p for c in self.cfg.classes.values() for p in c.prompts]
        worker.submit("load", prompts=prompts)

    def _show_loading_dialog(self) -> None:
        """Open the modal "Loading SAM3" window (no cancel, no close button)."""
        dialog = QProgressDialog("Starting...", "", 0, 0, self)
        dialog.setWindowTitle("Loading SAM3")
        dialog.setCancelButton(None)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setWindowFlags(
            (dialog.windowFlags() | Qt.CustomizeWindowHint) & ~Qt.WindowCloseButtonHint
        )
        dialog.setMinimumDuration(0)
        dialog.setMinimumWidth(360)
        dialog.show()
        self.loading_dialog = dialog

    def _on_load_progress(self, text: str) -> None:
        """Show a load stage in the loading window, while it is open."""
        if self.loading_dialog is not None:
            self.loading_dialog.setLabelText(text)

    def _close_loading_dialog(self) -> None:
        """Close the loading window and clear its last stage from the status bar."""
        self.statusBar().clearMessage()
        if self.loading_dialog is not None:
            self.loading_dialog.close()
            self.loading_dialog.deleteLater()
            self.loading_dialog = None

    def set_model_unavailable(self, message: str) -> None:
        """Disable Auto label and explain why.

        Args:
            message: Why the model cannot be used.
        """
        self._close_loading_dialog()
        self.model_ready = False
        self.model_error = message
        self.device_label.setText("SAM3 unavailable")
        self.device_label.setToolTip(message)
        self._refresh()
        if self.isVisible():
            QMessageBox.critical(
                self,
                "SAM3 model not available",
                f"{message}\n\nYou can still review and complete images, "
                "but Auto label is disabled.",
            )

    def auto_label(self) -> None:
        """Ask the worker to label every class (confirming before replacing)."""
        session = self.session
        if session is None or not self.model_ready or self._auto_pending:
            return
        if not session.layers.is_empty() and not self._confirm(
            "Replace labels?",
            "Auto label replaces the current labels of every class. Continue?",
        ):
            return
        classes = [
            {
                "name": c.name,
                "prompts": c.prompts,
                "det_threshold": c.det_threshold,
                "mask_threshold": c.mask_threshold,
            }
            for c in self.cfg.classes.values()
        ]
        self._auto_pending = session.stem
        self.worker.submit(
            "auto_label",
            self._generation,
            channel="auto",
            key=session.stem,
            rgb=session.rgb,
            classes=classes,
        )
        self._refresh()

    def _encode_current(self) -> None:
        """Encode the current image and prefetch the next one."""
        if self.worker is None or not self.model_ready or self.session is None:
            return
        stem = self.session.stem
        self.worker.submit(
            "encode", self._generation, channel="encode", key=stem, rgb=self.session.rgb
        )
        next_index = self.dataset.index_of(stem) + 1
        if next_index < len(self.dataset):
            entry = self.dataset.entries[next_index]
            self.worker.submit("encode", prefetch=True, key=entry.stem, path=entry.path)

    def _on_model_loaded(self, info) -> None:
        """Show the device, record the model in the metadata, start encoding."""
        self._close_loading_dialog()
        self.model_ready = True
        where = f"GPU ({info.name})" if info.device == "cuda" else "CPU"
        self.device_label.setText(f"SAM3 on {where}")
        self.device_label.setToolTip(info.note)
        if info.note:
            self.statusBar().showMessage(info.note, NOTE_MS)
        self.last_timings.update(info.timings)
        self.metadata.set_model(
            {
                "id": info.model_id,
                "transformers": info.transformers,
                "device": info.device,
                "dtype": info.dtype,
            }
        )
        self._encode_current()
        self._refresh()

    def _on_busy(self, busy: bool, what: str) -> None:
        """Show or hide the busy indicator."""
        self.busy_bar.setVisible(busy)
        self.busy_label.setText(what if busy else "")

    def _on_notice(self, message: str) -> None:
        """The engine fell back to the CPU."""
        self.device_label.setText("SAM3 on CPU")
        QMessageBox.information(self, "Switched to CPU", message)

    def _on_job_failed(self, kind: str, generation: int, message: str) -> None:
        """Report a failed job of the current generation."""
        if kind == "auto_label":
            self._auto_pending = None
            self._refresh()
        if generation == self._generation and kind != "encode":
            QMessageBox.warning(
                self, "Something went wrong", f"{kind} failed:\n{message}"
            )

    def _on_result(self, kind: str, generation: int, payload: dict) -> None:
        """Apply a worker result unless it is stale."""
        if "seconds" in payload:
            self.last_timings[kind] = payload["seconds"]
        if kind != "auto_label":
            return
        if self._auto_pending == payload["key"]:
            self._auto_pending = None
        is_current = (
            generation == self._generation
            and self.session is not None
            and payload["key"] == self.session.stem
        )
        if not is_current:
            return
        self.session.auto_label(payload["masks"])
        fixed = self.session.cleanup_auto()
        self._after_change()
        message = f"Auto label finished in {payload['seconds']:.1f} s"
        self.statusBar().showMessage(message + self._fixed_text(fixed), MESSAGE_MS)

    # ================================================================== modes
    def enter_edit(self, class_id: int) -> None:
        """Edit one class (from the list, its number key or a double-click)."""
        if self.session is None:
            return
        self.mode, self.edit_class_id = Mode.EDIT, class_id
        self._selected = []
        self._refresh()

    def back_to_overview(self) -> None:
        """Leave edit mode, fixing small areas automatically."""
        if self.mode != Mode.EDIT:
            return
        self.mode, self.edit_class_id = Mode.OVERVIEW, None
        fixed = self.session.cleanup_auto()
        self._after_change()
        if fixed:
            message = self._fixed_text(fixed).lstrip("; ").capitalize()
            self.statusBar().showMessage(message, MESSAGE_MS)

    def show_help(self) -> None:
        """Show every gesture and shortcut."""
        show_help(self)

    def undo(self) -> None:
        """Undo the newest op of the image (Ctrl+Z)."""
        self._undo_step("undo")

    def redo(self) -> None:
        """Redo the last undone op of the image (Ctrl+Y)."""
        self._undo_step("redo")

    def _undo_step(self, which: str) -> None:
        """Run ``undo`` or ``redo`` on the session and say which op it was."""
        if self.session is None:
            return
        op = getattr(self.session, which)()
        if op is None:
            self.statusBar().showMessage(f"Nothing to {which}", MESSAGE_MS)
            return
        self._after_change()
        done = f"{which.capitalize()}: {op.type.replace('_', ' ')}"
        self.statusBar().showMessage(done, MESSAGE_MS)

    def _on_escape(self) -> None:
        """Esc: clear the selection, else leave edit mode."""
        if self._selected:
            self.clear_selection()
        else:
            self.back_to_overview()

    def _on_incomplete_toggled(self, flag: bool) -> None:
        """Mark incomplete button: store the flag of the edited class."""
        if self.session is None or self.edit_class_id is None:
            return
        name = self.classes.by_id(self.edit_class_id).name
        if (name in self.session.incomplete) != flag:
            self.session.set_incomplete(name, flag)
            self._refresh()

    # ================================================================== canvas events
    def _on_double_click(self, pos: QPointF) -> None:
        """Overview: edit the class under the cursor (the topmost one)."""
        pixel = self._pixel(pos)
        if pixel is None or self.mode != Mode.OVERVIEW:
            return
        if hits := self.session.layers.classes_at(*pixel):
            self.enter_edit(hits[-1])

    def _on_context(self, pos: QPointF, global_pos: QPoint) -> None:
        """Right click: the menu of the suggestion, conflict area or piece there."""
        pixel = self._pixel(pos)
        if pixel is None:
            return
        x, y = pixel
        suggestion = next((a for a in self._suggestions() if a.contains(x, y)), None)
        if suggestion is not None:
            self._suggestion_menu(suggestion, global_pos)
            return
        areas, count = self._conflicts()
        if self.mode == Mode.OVERVIEW and count and areas[y, x]:
            self._conflict_menu(areas == areas[y, x], global_pos)
            return
        self._piece_menu(x, y, global_pos)

    def _suggestion_menu(self, area: SmallArea, global_pos: QPoint) -> None:
        """Accept / Reject / Change class / Discard for one suggestion."""
        target = self.classes.by_id(area.target_id).name if area.target_id else ""
        menu = area_menu(
            self,
            self._describe(area),
            self.classes,
            accept_text=f"Accept: {target}" if target else "Accept: clear it",
            can_discard=area.kind != HOLE,
        )
        self._run_menu(menu, area.full_mask(self.session.shape), global_pos, [area])

    def _conflict_menu(self, area: np.ndarray, global_pos: QPoint) -> None:
        """The overlapping classes, Change class and Discard for a conflict area."""
        involved = [self.classes.by_id(c) for c in self.session.layers.classes_in(area)]
        header = f"Conflict area ({int(np.count_nonzero(area))} px) belongs to..."
        menu = area_menu(self, header, self.classes, choices=involved)
        self._run_menu(menu, area, global_pos)

    def _piece_menu(self, x: int, y: int, global_pos: QPoint) -> None:
        """Change class / Discard for the piece of a class at ``(x, y)``."""
        layers = self.session.layers
        if self.mode == Mode.EDIT:
            in_edited = layers.mask(self.edit_class_id)[y, x]
            class_id = self.edit_class_id if in_edited else 0
        else:
            class_id = next(iter(layers.classes_at(x, y)), 0)
        if not class_id:
            return
        piece = component_at(layers.mask(class_id), x, y)
        owner = self.classes.by_id(class_id)
        header = f"{owner.name} piece ({int(np.count_nonzero(piece))} px)"
        self._run_menu(
            area_menu(self, header, self.classes), piece, global_pos, class_id=class_id
        )

    def _run_menu(
        self,
        menu: QMenu,
        area: np.ndarray,
        global_pos: QPoint,
        suggestions: list[SmallArea] = (),
        class_id: int | None = None,
    ) -> None:
        """Show a menu with its area outlined, then apply the chosen action.

        Args:
            menu: The menu (see ``area_menu``).
            area: H x W bool mask the menu acts on.
            global_pos: Where to open the menu.
            suggestions: The suggestion(s) behind the area, for Accept / Reject.
            class_id: For Discard: the only class losing the area (None = all).
        """
        self._menu_area = area
        self._refresh_outlines()
        action = menu.exec_(global_pos)
        self._menu_area = None
        choice = action.data() if action is not None else None
        if not choice:
            self._refresh_outlines()
            return
        if choice[0] == "assign":
            self.session.assign(area, choice[1])
        elif choice[0] == "discard":
            self.session.discard(area, class_id)
        else:
            self.session.decide(list(suggestions), choice[0])
        self._after_change()

    def _on_box(self, rect: QRectF) -> None:
        """Right-drag box (overview): select the suggestions inside it."""
        if self.mode != Mode.OVERVIEW or self.session is None:
            return
        self._selected = [
            area for area in self._suggestions() if rect.contains(QPointF(*area.point))
        ]
        self._refresh()

    def clear_selection(self) -> None:
        """Forget the box selection."""
        if self._selected:
            self._selected = []
            self._refresh()

    def _pixel(self, pos: QPointF) -> tuple[int, int] | None:
        """Image pixel under a scene position, or None outside the image."""
        if self.session is None:
            return None
        x, y = int(pos.x()), int(pos.y())
        height, width = self.session.shape
        return (x, y) if 0 <= x < width and 0 <= y < height else None

    def _conflicts(self) -> tuple[np.ndarray, int]:
        """Cached conflict areas of the current image."""
        if self._conflict_areas is None:
            self._conflict_areas = self.session.conflicts()
        return self._conflict_areas

    # ================================================================== suggestions
    def _suggestions(self) -> list[SmallArea]:
        """The suggestions shown in the current mode."""
        suggestions = self.session.suggestions
        if self.mode == Mode.EDIT:
            return [area for area in suggestions if area.involves(self.edit_class_id)]
        return suggestions

    def decide_suggestions(self, decision: str) -> None:
        """Accept or reject the selected suggestions, else every one shown."""
        areas = self._selected or self._suggestions()
        if self.session is not None and self.session.decide(areas, decision):
            self._after_change()

    def show_next_item(self) -> None:
        """Zoom to the next suggestion."""
        suggestions = self._suggestions() if self.session else []
        if not suggestions:
            return
        self._next_index = (self._next_index + 1) % len(suggestions)
        area = suggestions[self._next_index]
        zoom = max(2.0, min(8.0, 40 / max(area.crop.shape)))
        self.view.center_on_image_point(*area.point, min_zoom=zoom)

    def _describe(self, area: SmallArea) -> str:
        """Menu header of a suggestion."""
        names = ", ".join(self.classes.by_id(cid).name for cid in area.class_ids)
        text = {
            SPECK: f"Small {names} piece",
            SLIVER: f"Small overlap of {names}",
            HOLE: "Small unlabelled hole",
        }[area.kind]
        return f"{text} ({area.area} px)"

    @staticmethod
    def _fixed_text(fixed: int) -> str:
        """Status text for small areas fixed automatically."""
        if not fixed:
            return ""
        return f"; {fixed} small {_plural(fixed, 'area')} fixed automatically"

    # ================================================================== completion
    def mark_complete(self) -> None:
        """Fix small areas, then write the label PNG if nothing is left."""
        if self.session is None:
            return
        try:
            label_path = self.session.complete()
        except SessionError as exc:
            self._after_change()
            QMessageBox.information(self, "Not yet", str(exc))
            return
        except OSError as exc:
            QMessageBox.warning(self, "Could not save", str(exc))
            return
        self._after_change()
        self.statusBar().showMessage(
            f"Saved {self.dataset.relpath(label_path)}", MESSAGE_MS
        )

    def _confirm(self, title: str, question: str) -> bool:
        """Yes/No dialog."""
        return QMessageBox.question(self, title, question) == QMessageBox.Yes

    # ================================================================== refresh
    def _after_change(self) -> None:
        """The masks changed: drop the caches and the selection, then redraw."""
        self._conflict_areas, self._selected = None, []
        self._refresh()

    def _refresh(self) -> None:
        """Redraw the overlay and update every widget to the current state."""
        session = self.session
        if session is None:
            return
        selected = self.edit_class_id if self.mode == Mode.EDIT else None
        self.view.canvas.set_overlay(self.renderer.render(session.layers, selected))
        self._refresh_outlines()
        index = self.dataset.index_of(session.stem)
        self.image_title.setText(_breakable(session.stem))
        self.image_title.setToolTip(session.stem)
        self.image_counter.setText(f"Image {index + 1} / {len(self.dataset)}")
        self.status_text.setText(f"Status: {STATUS_TEXT[session.status]}")
        self.prev_btn.setEnabled(index > 0)
        self.next_btn.setEnabled(index < len(self.dataset) - 1)
        self.pages.setCurrentIndex(self.mode.value)
        has_pixels = {
            cid: not session.layers.is_empty(cid) for cid in session.layers.masks
        }
        self.class_panel.set_state(session.incomplete, has_pixels)
        self.class_panel.select_class(self.edit_class_id)
        self._refresh_suggestion_box()
        if self.mode == Mode.OVERVIEW:
            self._refresh_overview()
        else:
            self._refresh_edit()

    def _refresh_outlines(self) -> None:
        """Outline the suggestions, the selection and the area of an open menu."""
        selected = {id(area) for area in self._selected}
        outlines = []
        for area in self._suggestions():
            if id(area) in selected:
                color = SELECTED_COLOR
            else:
                color = ADD_COLOR if area.target_id else CLEAR_COLOR
            outlines.append((outline_path(area.crop, area.x0, area.y0), color))
        if self._menu_area is not None and (box := bbox(self._menu_area)) is not None:
            x1, y1, x2, y2 = box
            crop = self._menu_area[y1:y2, x1:x2]
            outlines.append((outline_path(crop, x1, y1), SELECTED_COLOR))
        self.view.canvas.set_outlines(outlines)

    def _refresh_suggestion_box(self) -> None:
        """Suggestion counter and the Accept / Reject buttons."""
        count = len(self._suggestions())
        self.suggestion_count.setText(
            f"{count} {_plural(count, 'suggestion')}" if count else "No suggestions"
        )
        which = f"selected ({len(self._selected)})" if self._selected else "all"
        self.accept_btn.setText(f"Accept {which}")
        self.reject_btn.setText(f"Reject {which}")
        for button in (self.accept_btn, self.reject_btn, self.next_item_btn):
            button.setEnabled(count > 0)

    def _refresh_overview(self) -> None:
        """Conflict counter, Mark complete and Auto label states."""
        _, conflicts = self._conflicts()
        self.conflict_hint.setText(
            f"{conflicts} {_plural(conflicts, 'conflict')} left" if conflicts else ""
        )
        auto_running = self._auto_pending is not None
        self.complete_btn.setEnabled(not auto_running)
        self.auto_btn.setEnabled(self.model_ready and not auto_running)
        self.auto_btn.setText("Auto labelling..." if auto_running else "Auto label")
        self.auto_btn.setToolTip(self.model_error or AUTO_LABEL_TIP)

    def _refresh_edit(self) -> None:
        """Edited class title and its incomplete flag."""
        edited = self.classes.by_id(self.edit_class_id)
        self.edit_title.setText(f"Editing: {edited.name}")
        self.incomplete_btn.blockSignals(True)
        self.incomplete_btn.setChecked(edited.name in self.session.incomplete)
        self.incomplete_btn.blockSignals(False)


def _button(text: str, on_click, tooltip: str = "") -> QPushButton:
    """Push button connected to ``on_click``."""
    button = QPushButton(text)
    button.setToolTip(tooltip)
    button.clicked.connect(on_click)
    return button


def _column(*widgets: QWidget) -> QVBoxLayout:
    """Top-aligned vertical layout of ``widgets``."""
    layout = QVBoxLayout()
    for widget in widgets:
        layout.addWidget(widget)
    layout.addStretch()
    return layout


def _widget(layout: QLayout) -> QWidget:
    """Plain widget holding ``layout``."""
    widget = QWidget()
    widget.setLayout(layout)
    return widget


def _hint(text: str) -> QLabel:
    """Grey help text (no word wrap)."""
    label = QLabel(text)
    label.setStyleSheet("color: #777;")
    return label


def _breakable(text: str) -> str:
    """Let a word-wrapped label break ``text`` anywhere.

    A zero-width space follows each character, so a long file name wraps instead
    of widening the side panel.
    """
    return ZERO_WIDTH_SPACE.join(text)


def _plural(count: int, noun: str) -> str:
    """``noun`` with an ``s`` unless ``count`` is 1."""
    return noun if count == 1 else f"{noun}s"
