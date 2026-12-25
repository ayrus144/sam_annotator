"""Main window: overview and edit modes, suggestions, undo, navigation, autosave."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QCloseEvent, QColor, QFont, QKeySequence
from PyQt5.QtWidgets import (
    QButtonGroup,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QShortcut,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..classes import ClassSet
from ..config import AppConfig, resource_path
from ..core.cleanup import (
    HOLE,
    SLIVER,
    SPECK,
    Area,
    SmallArea,
    connected_areas,
    enclosed_holes,
)
from ..core.dataset import Dataset, ignore_artifact_problem
from ..core.io import Metadata, ensure_classes_copy
from ..core.masks import bbox, component_at
from ..core.session import ImageSession, SessionError
from .canvas_view import CanvasView
from .class_panel import ClassPanel
from .context_menus import area_menu
from .help_dialog import show_help
from .interaction import BOX, POINT, TEXT_TOOL, TOOLS, PromptController
from .overlay_layer import OverlayRenderer, outline_path, rgb_qimage
from .prompt_layer import PromptLayer

PANEL_WIDTH = 300
STATUS_TEXT = {
    "new": "Not started",
    "in_progress": "In progress",
    "complete": "Complete",
}
AUTO_LABEL_TIP = "Label every class automatically with SAM3"
COMPLETE_TIP = "Clean up small areas, then save the labels"
MESSAGE_MS = 8000
NOTE_MS = 15000
# Help texts break lines explicitly: wrapped labels get clipped in the stacked pages.
OVERVIEW_HELP = (
    "Right-click a hatched area or a\nlabel piece for its options. Click a\n"
    "class (or press its number) to\nedit it. Mark complete lists the\n"
    "small areas to decide. More: F1."
)
EDIT_HELP = "Other labels are hidden. Right-click\na piece to change or discard it."
TOOL_HELP = {
    POINT: "Click: add a point. Click a point:\nnegative, again: removed.",
    BOX: "Right-drag: draw a box. Right-\nclick it: find similar objects.",
    TEXT_TOOL: "Type what to find, then Run.",
}
TOOL_NAMES = {POINT: "Point", BOX: "Box", TEXT_TOOL: "Text"}
SUGGESTION_HELP = (
    "Outlines: green = add, red = clear,\nyellow = selected (right-drag a box).\n"
    "Then press Mark complete again."
)
PREVIEW_HELP = (
    "Accept fills them, also where other\nclasses have labels. Right-drag a box\n"
    "to select some. Esc cancels."
)
PROMPT_HELP = (
    "Accept adds them to the class, also\nwhere other classes have labels.\n"
    "Right-click one to remove it from\nthe class instead. Esc cancels."
)
CONFLICT_HELP = "Hatched areas. Right-drag a box to\nselect some (outlined yellow)."
ADD_COLOR, CLEAR_COLOR = QColor(40, 255, 40), QColor(255, 40, 40)
SELECTED_COLOR = QColor(255, 230, 0)
ZERO_WIDTH_SPACE = "​"
PROMPT_JOBS = ("track", "detect")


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
        self.metadata.set_ignore_artifact(
            [rule.to_json() for rule in cfg.ignore_artifact_rules]
        )
        self.renderer = OverlayRenderer(classes)
        self.session: ImageSession | None = None
        self.mode = Mode.OVERVIEW
        self.edit_class_id: int | None = None
        self.model_ready = False
        self.model_error = ""
        self.last_timings: dict[str, float] = {}
        self._generation = 0
        self._auto_pending: str | None = None
        self._reviewing = False  # suggestions are shown (started by Mark complete)
        self._selected: list[Area] = []
        self._holes: list[Area] = []  # edit mode: holes that could be filled
        self.prompt = PromptController(self)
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
        self.view.clicked.connect(self._on_click)
        self.view.double_clicked.connect(self._on_double_click)
        self.view.context_requested.connect(self._on_context)
        self.view.box_drawn.connect(self._on_box)
        self.prompt_layer = PromptLayer(self.view.canvas)
        self.title_font = QFont()
        self.title_font.setBold(True)
        self.title_font.setPointSize(self.title_font.pointSize() + 2)

        self.pages = QStackedWidget()
        self.pages.addWidget(_widget(self._build_overview_page()))
        self.pages.addWidget(_widget(self._build_edit_page()))
        # Never squeeze the pages: their labels would overlap.
        self.pages.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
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
        side.addWidget(self._build_review_box())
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
        """Auto label and Mark complete."""
        self.auto_btn = _button("Auto label", self.auto_label, AUTO_LABEL_TIP)
        self.complete_btn = _button("Mark complete", self.mark_complete, COMPLETE_TIP)
        return _column(self.auto_btn, self.complete_btn, _hint(OVERVIEW_HELP))

    def _build_edit_page(self) -> QLayout:
        """Edited class, its selected pieces, Mark incomplete and Back."""
        self.edit_title = QLabel()
        self.edit_title.setFont(self.title_font)
        self.incomplete_btn = QPushButton("Mark incomplete")
        self.incomplete_btn.setCheckable(True)
        self.incomplete_btn.setToolTip(
            "This label could not be finished with the available tools"
        )
        self.incomplete_btn.toggled.connect(self._on_incomplete_toggled)
        back = _button("Back to overview", self.back_to_overview, "Esc")
        self.fill_btn = _button(
            "Fill holes...", self.preview_holes, "Preview the holes in this class"
        )
        self.pieces_btn = _button("", self.change_selected_pieces)
        self.pieces_btn.setToolTip("Change the class of these pieces, or discard them")
        return _column(
            self.edit_title,
            self._build_prompts_box(),
            self.incomplete_btn,
            self.fill_btn,
            back,
            _hint(EDIT_HELP),
            self.pieces_btn,
        )

    def _build_prompts_box(self) -> QGroupBox:
        """The prompt tools (Point / Box / Text), the text query, the preview."""
        self.tool_buttons = QButtonGroup(self)
        tools = QHBoxLayout()
        for tool in TOOLS:
            button = QPushButton(TOOL_NAMES[tool])
            button.setCheckable(True)
            button.setChecked(tool == POINT)
            button.clicked.connect(lambda _on, t=tool: self.set_tool(t))
            self.tool_buttons.addButton(button)
            tools.addWidget(button)
        self.tool_hint = _hint(TOOL_HELP[POINT])
        self.text_field = QLineEdit()
        self.text_field.setPlaceholderText("e.g. tree trunk")
        self.text_field.returnPressed.connect(self.run_text)
        run = _button("Run", self.run_text, "Find every match (Enter)")
        text_row = QHBoxLayout()
        text_row.setContentsMargins(0, 0, 0, 0)
        text_row.addWidget(self.text_field)
        text_row.addWidget(run)
        self.text_row = _widget(text_row)
        self.preview_label = QLabel()
        layout = QVBoxLayout()
        layout.addLayout(tools)
        for widget in (self.tool_hint, self.text_row, self.preview_label):
            layout.addWidget(widget)
        self.prompts_box = QGroupBox("Prompts")
        self.prompts_box.setLayout(layout)
        return self.prompts_box

    def _build_review_box(self) -> QWidget:
        """Counter and buttons for the conflicts, suggestions or previews."""
        self.item_count = QLabel()
        self.item_count.setStyleSheet("color: #b0329b; font-weight: bold;")
        self.item_hint = _hint("")
        self.next_item_btn = _button("", self.show_next_item, "N")
        self.accept_btn = _button("", lambda: self.decide_items("accept"))
        self.reject_btn = _button("", lambda: self.decide_items("reject"))
        self.reject_btn.setToolTip("Keep these areas as they are")
        self.resolve_btn = _button("", self.resolve_conflicts)
        self.resolve_btn.setToolTip(
            "Give all of these areas to one class, or clear them"
        )
        decisions = QHBoxLayout()
        for button in (self.accept_btn, self.reject_btn, self.resolve_btn):
            decisions.addWidget(button)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        for widget in (self.item_count, self.item_hint, self.next_item_btn):
            layout.addWidget(widget)
        layout.addLayout(decisions)
        self.review_box = _widget(layout)
        return self.review_box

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
            (Qt.Key_Up, lambda: self.cycle_preview(+1)),
            (Qt.Key_Down, lambda: self.cycle_preview(-1)),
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
    def start(self) -> bool:
        """Open the first image that is not complete (or the first image).

        Returns:
            False if the ignored-artifact region covers every image.
        """
        stems = [entry.stem for entry in self.dataset.entries]
        status = self.metadata.status
        first = next((i for i, s in enumerate(stems) if status(s) != "complete"), 0)
        return self._open_first_usable(stems[first:] + stems[:first])

    def _open_first_usable(self, stems: Sequence[str]) -> bool:
        """Open the first image that the ignored-artifact region leaves something of.

        Skipped images are reported in one dialog, before any image is loaded.

        Args:
            stems: The images to try, in order.

        Returns:
            False if none can be opened (the current image then stays open).
        """
        problems, usable = [], None
        for stem in stems:
            path = self.dataset.image_path(stem)
            problem = ignore_artifact_problem(path, self.cfg.ignore_artifact_rules)
            if not problem:
                usable = stem
                break
            problems.append(problem)
        if problems:
            more = len(problems) - 1
            note = f"\n\nThe same goes for {more} more." if more else ""
            QMessageBox.critical(self, "Image skipped", problems[0] + note)
        if usable is None:
            return False
        self.open_image(usable)
        return True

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
            self.cfg.ignore_artifact_rules,
            self.cfg.small_area_below,
        )
        self.mode, self.edit_class_id = Mode.OVERVIEW, None
        self._reviewing, self._next_index = False, -1
        self._selected, self._holes = [], []
        self.prompt.clear()
        self.view.canvas.set_image(rgb_qimage(self.session.rgb))
        self.view.fit()
        self._refresh()
        self._encode_current()
        if reason := self.session.reset_reason:
            QTimer.singleShot(
                0, lambda: QMessageBox.warning(self, "Saved work reset", reason)
            )

    def go(self, step: int) -> None:
        """Open the next (+1) or previous (-1) usable image, if there is one."""
        if self.session is None:
            return
        index = self.dataset.index_of(self.session.stem)
        entries = self.dataset.entries
        ahead = entries[index + 1 :] if step > 0 else entries[:index][::-1]
        self._open_first_usable([entry.stem for entry in ahead])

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
            {"name": c.name, "prompts": c.prompts} for c in self.cfg.classes.values()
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
        """Report a failed job of the current generation (or prompt token)."""
        if kind in PROMPT_JOBS:
            if self.prompt.on_failed(generation):
                QMessageBox.warning(
                    self, "Something went wrong", f"The prompt failed:\n{message}"
                )
            return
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
        if kind in PROMPT_JOBS:
            if self.prompt.on_result(kind, generation, payload):
                self._selected, self._next_index = [], -1
                self._refresh()
            return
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
        self._reviewing = False
        fixed = self.session.cleanup_auto()
        self._after_change()
        message = f"Auto label finished in {payload['seconds']:.1f} s"
        if fixed:
            message += f"; {_fixed_text(fixed)}"
        self.statusBar().showMessage(message, MESSAGE_MS)

    # ================================================================== modes
    def enter_edit(self, class_id: int) -> None:
        """Edit one class (from the list, its number key or a double-click).

        This ends a running review: Mark complete starts it again.
        """
        if self.session is None:
            return
        self.mode, self.edit_class_id = Mode.EDIT, class_id
        self._reviewing, self._selected, self._holes = False, [], []
        self.prompt.clear()
        self._refresh()

    def back_to_overview(self) -> None:
        """Leave edit mode, fixing the clear small areas automatically.

        The suggestions wait for Mark complete.
        """
        if self.mode != Mode.EDIT:
            return
        self.mode, self.edit_class_id = Mode.OVERVIEW, None
        self._holes = []
        self.prompt.clear()
        fixed = self.session.cleanup_auto()
        self._after_change()
        if fixed:
            self.statusBar().showMessage(_fixed_text(fixed), MESSAGE_MS)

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
        """Esc: clear the selection, else the previews and prompts, else go back."""
        if self._selected:
            self.clear_selection()
        elif self._holes or self.prompt.has_state():
            self._holes = []
            self.prompt.clear()
            self._refresh()
        else:
            self.back_to_overview()

    # ================================================================== prompts
    def set_tool(self, tool: str) -> None:
        """Choose the prompt tool: Point, Box or Text."""
        self.prompt.tool = tool
        for button in self.tool_buttons.buttons():
            button.setChecked(button.text() == TOOL_NAMES[tool])
        if tool == TEXT_TOOL:
            self.text_field.setFocus()
        self._refresh()

    def run_text(self) -> None:
        """Run the text query (Run button or Enter); focus returns to the canvas."""
        if self.mode != Mode.EDIT:
            return
        self._start_prompt()
        self.prompt.run_text(self.text_field.text())
        self.view.setFocus()
        self._refresh()

    def cycle_preview(self, step: int) -> None:
        """Up/Down: the next or previous candidate, or Objects / Region."""
        if self.mode == Mode.EDIT and self.prompt.cycle(step):
            self._selected, self._next_index = [], -1
            self._refresh()

    def notify(self, message: str) -> None:
        """Show a short message in the status bar.

        Args:
            message: The message.
        """
        self.statusBar().showMessage(message, MESSAGE_MS)

    def _start_prompt(self) -> None:
        """A prompt starts: drop the hole previews and the selection."""
        self._holes, self._selected = [], []

    def _on_click(self, pos: QPointF) -> None:
        """Left click: clear the selection, else (Point tool) add or cycle a point."""
        if self._selected:
            self.clear_selection()
            return
        pixel = self._pixel(pos)
        if self.mode != Mode.EDIT or self.prompt.tool != POINT or pixel is None:
            return
        self._start_prompt()
        self.prompt.click(pos.x(), pos.y())
        self._refresh()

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
        """Overview: edit the class under the cursor. Edit mode: a second click."""
        if self.mode == Mode.EDIT:
            self._on_click(pos)
            return
        pixel = self._pixel(pos)
        if pixel is None:
            return
        if hits := self.session.layers.classes_at(*pixel):
            self.enter_edit(hits[-1])

    def _on_context(self, pos: QPointF, global_pos: QPoint) -> None:
        """Right click: the menu of the preview, suggestion, conflict or piece there.

        In edit mode, a selected area opens the menu of the whole selection.
        """
        pixel = self._pixel(pos)
        if pixel is None:
            return
        x, y = pixel
        suggestion = next((a for a in self._suggestions() if a.contains(x, y)), None)
        if suggestion is not None:
            self._suggestion_menu(suggestion, global_pos)
            return
        if self.mode == Mode.OVERVIEW:
            conflicts = self.session.conflicts
            conflict = next((a for a in conflicts if a.contains(x, y)), None)
            if conflict is not None:
                self._conflict_menu([conflict], global_pos)
                return
        in_selection = any(area.contains(x, y) for area in self._selected)
        preview = next((a for a in self._previews if a.contains(x, y)), None)
        box_entries = self._box_entries(pos)
        if preview is not None:
            items = self._selected if in_selection else [preview]
            self._preview_menu(items, global_pos, box_entries)
            return
        if self.mode == Mode.EDIT and in_selection:
            self._selected_pieces_menu(global_pos)
            return
        if not self._piece_menu(x, y, global_pos, box_entries) and box_entries:
            menu = area_menu(self, "Box", (), extras=box_entries, can_change=False)
            self._run_menu(menu, np.zeros(self.session.shape, bool), global_pos)

    def _box_entries(self, pos: QPointF) -> list[tuple[str, tuple]]:
        """Menu entries of the box prompt, if ``pos`` is inside it (edit mode)."""
        if self.mode != Mode.EDIT or not self.prompt.prompts.box_contains(
            pos.x(), pos.y()
        ):
            return []
        return [
            ("Find similar (exemplar)", ("exemplar",)),
            ("Remove box", ("remove_box",)),
        ]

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
        self._run_menu(menu, self.session.union([area]), global_pos, [area])

    def _preview_menu(
        self,
        items: list[Area],
        global_pos: QPoint,
        box_entries: Sequence[tuple[str, tuple]] = (),
    ) -> None:
        """Accept / Reject (and more) for previewed holes or prompt objects."""
        area = self.session.union(items)
        count, pixels = len(items), sum(item.area for item in items)
        edited = self.classes.by_id(self.edit_class_id).name
        is_prompt = self.prompt.preview is not None
        noun = self._preview_noun() if is_prompt else "hole"
        header = f"{count} {_plural(count, noun)} ({pixels} px)"
        if not is_prompt:
            header = f"{count} {_plural(count, 'hole')} in {edited} ({pixels} px)"
        if inside := self.session.layers.classes_in(area):
            names = ", ".join(self.classes.by_id(cid).name for cid in inside)
            header += f", now {names}"
        extras = [(f"Remove from {edited}", ("remove",))] if is_prompt else []
        menu = area_menu(
            self,
            header,
            self.classes,
            accept_text=f"Accept: {edited}",
            can_discard=False,
            can_change=not is_prompt,
            extras=extras + list(box_entries),
        )
        self._run_menu(menu, area, global_pos, items)

    def _conflict_menu(self, conflicts: list[Area], global_pos: QPoint) -> None:
        """The overlapping classes, Change class and Discard for conflict areas."""
        area = self.session.union(conflicts)
        involved = [self.classes.by_id(c) for c in self.session.layers.classes_in(area)]
        count, pixels = len(conflicts), sum(c.area for c in conflicts)
        what = "Conflict area" if count == 1 else f"{count} conflict areas"
        verb = "belongs" if count == 1 else "belong"
        header = f"{what} ({pixels} px) {verb} to..."
        menu = area_menu(self, header, self.classes, choices=involved)
        self._run_menu(menu, area, global_pos)

    def _piece_menu(
        self,
        x: int,
        y: int,
        global_pos: QPoint,
        box_entries: Sequence[tuple[str, tuple]] = (),
    ) -> bool:
        """Change class / Discard for the piece of a class at ``(x, y)``.

        Returns:
            False if there is no piece there (no menu was shown).
        """
        layers = self.session.layers
        if self.mode == Mode.EDIT:
            in_edited = layers.mask(self.edit_class_id)[y, x]
            class_id = self.edit_class_id if in_edited else 0
        else:
            class_id = next(iter(layers.classes_at(x, y)), 0)
        if not class_id:
            return False
        piece = component_at(layers.mask(class_id), x, y)
        owner = self.classes.by_id(class_id)
        header = f"{owner.name} piece ({int(np.count_nonzero(piece))} px)"
        menu = area_menu(self, header, self.classes, extras=box_entries)
        self._run_menu(menu, piece, global_pos, class_id=class_id)
        return True

    def _selected_pieces_menu(self, global_pos: QPoint) -> None:
        """Change class / Discard for the selected pieces of the edited class."""
        owner = self.classes.by_id(self.edit_class_id)
        count, pixels = len(self._selected), sum(p.area for p in self._selected)
        header = f"{count} {owner.name} {_plural(count, 'piece')} ({pixels} px)"
        self._run_menu(
            area_menu(self, header, self.classes),
            self.session.union(self._selected),
            global_pos,
            class_id=owner.id,
        )

    def change_selected_pieces(self) -> None:
        """Open the menu of the selected pieces below their button (edit mode)."""
        if self.mode == Mode.EDIT and self._selected and not self._previews:
            self._selected_pieces_menu(_below(self.pieces_btn))

    def _run_menu(
        self,
        menu: QMenu,
        area: np.ndarray,
        global_pos: QPoint,
        items: Sequence[Area] = (),
        class_id: int | None = None,
    ) -> None:
        """Show a menu with its area outlined, then apply the chosen action.

        Args:
            menu: The menu (see ``area_menu``).
            area: H x W bool mask the menu acts on.
            global_pos: Where to open the menu.
            items: The suggestions or previews behind the area, if any.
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
        elif choice[0] in ("exemplar", "remove_box"):
            self._box_action(choice[0])
            return
        else:
            self._decide(items, choice[0])
            return
        self._after_change(decided=items)

    def _box_action(self, action: str) -> None:
        """Find similar objects to the box, or remove the box."""
        self._start_prompt()
        if action == "exemplar":
            self.prompt.find_similar()
        else:
            self.prompt.remove_box()
        self._refresh()

    def _on_box(self, rect: QRectF) -> None:
        """Right-drag box: the box prompt (Box tool), else select areas inside it.

        Selection takes the areas whose innermost point is inside. Overview:
        conflicts or suggestions. Edit mode: previews if there are any, else
        pieces of the edited class.
        """
        if self.session is None:
            return
        if self.mode == Mode.EDIT and self.prompt.tool == BOX:
            self._start_prompt()
            self.prompt.set_box(rect)
            self._refresh()
            return
        if self.mode == Mode.EDIT and not self._previews:
            areas = connected_areas(self.session.layers.mask(self.edit_class_id))
        else:
            areas = self._items()
        self._selected = [a for a in areas if rect.contains(QPointF(*a.point))]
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

    # ================================================================== review
    def _suggestions(self) -> list[SmallArea]:
        """The suggestions to decide; none until Mark complete starts the review."""
        return self.session.suggestions if self._reviewing else []

    def _items(self) -> Sequence[Area]:
        """What the review box goes through.

        Edit mode: the previews. Overview: the suggestions, else the conflicts.
        """
        if self.session is None:
            return []
        if self.mode == Mode.EDIT:
            return self._previews
        return self._suggestions() or self.session.conflicts

    @property
    def _previews(self) -> list[Area]:
        """Edit mode's preview areas: the prompt objects, else the holes."""
        if self.prompt.preview is not None:
            return self.prompt.preview.areas
        return self._holes

    def preview_holes(self) -> None:
        """Outline every hole of the edited class, to accept or reject.

        This drops the prompts and returns to the Point tool, so a right drag
        selects holes.
        """
        if self.session is None or self.mode != Mode.EDIT:
            return
        self.prompt.clear()
        self.set_tool(POINT)
        self._holes = enclosed_holes(self.session.layers, self.edit_class_id)
        self._selected, self._next_index = [], -1
        if not self._holes:
            name = self.classes.by_id(self.edit_class_id).name
            self.statusBar().showMessage(f"No holes in {name}", MESSAGE_MS)
        self._refresh()

    def decide_items(self, decision: str) -> None:
        """Accept or reject the selected suggestions or previews, else every one."""
        if items := self._previews or (self.session and self._suggestions()):
            self._decide(self._selected or items, decision)

    def _decide(self, items: Sequence[Area], decision: str) -> None:
        """Accept or reject suggestions (overview) or previews (edit mode).

        Prompt objects can also be removed from the edited class (``remove``).
        """
        preview = self.prompt.preview
        if self.mode == Mode.OVERVIEW:
            self.session.decide(list(items), decision)
        elif preview is not None:
            if decision in ("accept", "remove"):
                self.session.apply_prompt(
                    self.session.union(items),
                    self.edit_class_id,
                    "add" if decision == "accept" else "remove",
                    preview.op_type,
                    **preview.op_fields(),
                )
            self.prompt.drop(items)
        elif decision == "accept":
            holes = self.session.union(items)
            self.session.assign(holes, self.edit_class_id, op_type="fill_holes")
        self._after_change(decided=items)

    def resolve_conflicts(self) -> None:
        """Menu giving the selected conflicts, else every one, to one class."""
        if conflicts := self._selected or self._items():
            self._conflict_menu(conflicts, _below(self.resolve_btn))

    def show_next_item(self) -> None:
        """Zoom to the next conflict or suggestion."""
        items = self._items()
        if not items:
            return
        self._next_index = (self._next_index + 1) % len(items)
        area = items[self._next_index]
        extent = max(area.crop.shape)
        # Tiny areas get a close-up; large ones only enough zoom to stay in view.
        zoom = max(min(2.0, 400 / extent), min(8.0, 40 / extent))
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

    # ================================================================== completion
    def mark_complete(self) -> None:
        """Clean up small areas, then write the label PNG if nothing is left.

        Otherwise the suggestions are shown for review, and Mark complete is
        pressed again once they are decided. Large conflicts come first.
        """
        if self.session is None:
            return
        try:
            label_path = self.session.complete()
        except SessionError as exc:
            self._reviewing, self._next_index = not self.session.large_conflicts, -1
            self._after_change()
            hint = "Then press Mark complete again."
            QMessageBox.information(self, "Not yet", f"{exc}\n\n{hint}")
            return
        except OSError as exc:
            QMessageBox.warning(self, "Could not save", str(exc))
            return
        self._reviewing = False
        self._after_change()
        self.statusBar().showMessage(
            f"Saved {self.dataset.relpath(label_path)}", MESSAGE_MS
        )

    def _confirm(self, title: str, question: str) -> bool:
        """Yes/No dialog."""
        return QMessageBox.question(self, title, question) == QMessageBox.Yes

    # ================================================================== refresh
    def _after_change(self, decided: Sequence[Area] = ()) -> None:
        """The masks changed: drop the selection and stale previews, then redraw.

        Args:
            decided: The items just decided. The other previews stay, because
                holes do not affect each other. Without it every preview goes:
                the change may have opened or moved the holes.
        """
        done = {id(area) for area in decided}
        self._holes = [h for h in self._holes if done and id(h) not in done]
        self._selected = []
        self._refresh()

    def _refresh(self) -> None:
        """Redraw the overlay and update every widget to the current state."""
        session = self.session
        if session is None:
            return
        selected = self.edit_class_id if self.mode == Mode.EDIT else None
        self.view.canvas.set_overlay(self.renderer.render(session.layers, selected))
        self._refresh_outlines()
        prompts, preview = self.prompt.prompts, self.prompt.preview
        self.prompt_layer.show(
            prompts.points,
            prompts.box,
            preview.areas if preview is not None else [],
            session.shape,
        )
        index = self.dataset.index_of(session.stem)
        self.image_title.setText(_breakable(session.stem))
        self.image_title.setToolTip(session.stem)
        self.image_counter.setText(f"Image {index + 1} / {len(self.dataset)}")
        self.status_text.setText(f"Status: {STATUS_TEXT[session.status]}")
        self.prev_btn.setEnabled(index > 0)
        self.next_btn.setEnabled(index < len(self.dataset) - 1)
        has_pixels = {
            cid: not session.layers.is_empty(cid) for cid in session.layers.masks
        }
        self.class_panel.set_state(session.incomplete, has_pixels)
        self.class_panel.select_class(self.edit_class_id)
        self._refresh_review_box()
        if self.mode == Mode.OVERVIEW:
            self._refresh_overview()
        else:
            self._refresh_edit()
        self._show_page(self.mode.value)  # after the page contents changed

    def _show_page(self, index: int) -> None:
        """Show one side-panel page, sized to its own content only."""
        for i in range(self.pages.count()):
            policy = QSizePolicy.Minimum if i == index else QSizePolicy.Ignored
            self.pages.widget(i).setSizePolicy(QSizePolicy.Preferred, policy)
        self.pages.setCurrentIndex(index)
        self.pages.updateGeometry()

    def _refresh_outlines(self) -> None:
        """Outline the selection, the suggestions and the area of an open menu."""
        selected = {id(area) for area in self._selected}
        colored = [(area, SELECTED_COLOR) for area in self._selected]
        colored += [
            (area, ADD_COLOR if area.target_id else CLEAR_COLOR)
            for area in self._suggestions()
            if id(area) not in selected
        ]
        colored += [(a, ADD_COLOR) for a in self._previews if id(a) not in selected]
        outlines = [
            (outline_path(area.crop, area.x0, area.y0), color)
            for area, color in colored
        ]
        if self._menu_area is not None and (box := bbox(self._menu_area)) is not None:
            x1, y1, x2, y2 = box
            crop = self._menu_area[y1:y2, x1:x2]
            outlines.append((outline_path(crop, x1, y1), SELECTED_COLOR))
        self.view.canvas.set_outlines(outlines)

    def _refresh_review_box(self) -> None:
        """Counter and buttons for the current items; hidden without items."""
        count = len(self._items())
        self.review_box.setVisible(count > 0)
        if self.prompt.preview is not None:
            noun, hint = self._preview_noun(), PROMPT_HELP
        elif self._previews:
            noun, hint = "hole", PREVIEW_HELP
        elif self._suggestions():
            noun, hint = "suggestion", SUGGESTION_HELP
        else:
            noun, hint = "conflict", CONFLICT_HELP
        is_conflict = noun == "conflict"
        self.item_count.setText(f"{count} {_plural(count, noun)} left")
        self.item_hint.setText(hint)
        self.next_item_btn.setText(f"Show next {noun}")
        selected = len(self._selected)
        which = f"({selected})" if selected else "all"  # short: two buttons in a row
        self.accept_btn.setText(f"Accept {which}")
        self.reject_btn.setText(f"Reject {which}")
        which = f"selected ({selected})" if selected else "all"
        self.resolve_btn.setText(f"Resolve {which}...")
        self.accept_btn.setVisible(not is_conflict)
        self.reject_btn.setVisible(not is_conflict)
        self.resolve_btn.setVisible(is_conflict)

    def _refresh_overview(self) -> None:
        """Mark complete and Auto label states."""
        auto_running = self._auto_pending is not None
        self.complete_btn.setEnabled(not auto_running)
        self.auto_btn.setEnabled(self.model_ready and not auto_running)
        self.auto_btn.setText("Auto labelling..." if auto_running else "Auto label")
        self.auto_btn.setToolTip(self.model_error or AUTO_LABEL_TIP)

    def _preview_noun(self) -> str:
        """What a prompt preview holds: a candidate mask or objects."""
        preview = self.prompt.preview
        return "candidate" if preview and preview.op_type == "track" else "object"

    def _refresh_edit(self) -> None:
        """Edited class title, prompts, incomplete flag and the selection button."""
        self.prompts_box.setEnabled(self.model_ready)
        self.prompts_box.setToolTip(
            "" if self.model_ready else self.model_error or "SAM3 is still loading"
        )
        tool = self.prompt.tool
        self.tool_hint.setText(TOOL_HELP[tool])
        self.text_row.setVisible(tool == TEXT_TOOL)
        preview = self.prompt.preview
        self.preview_label.setText(preview.describe() if preview else "")
        self.preview_label.setVisible(preview is not None)
        count = len(self._selected)
        self.pieces_btn.setVisible(count > 0 and not self._previews)
        self.pieces_btn.setText(f"Change / discard selected ({count})...")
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


def _below(button: QPushButton) -> QPoint:
    """Screen position just below a button, to open its menu."""
    return button.mapToGlobal(button.rect().bottomLeft())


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


def _fixed_text(count: int) -> str:
    """Status text for small areas fixed automatically."""
    return f"{count} small {_plural(count, 'area')} fixed automatically"


def _plural(count: int, noun: str) -> str:
    """``noun`` with an ``s`` unless ``count`` is 1."""
    return noun if count == 1 else f"{noun}s"
