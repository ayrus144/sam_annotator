"""Main window: overview / edit / completion-review modes, navigation, autosave."""

from __future__ import annotations

from enum import Enum

import numpy as np
from PyQt5.QtCore import QPoint, QPointF, Qt, QTimer
from PyQt5.QtGui import QCloseEvent, QFont, QKeySequence
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLayout,
    QMainWindow,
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
from ..core.dataset import Dataset
from ..core.io import Metadata, ensure_classes_copy
from ..core.masks import component_at
from ..core.session import CleanupLimits, ImageSession, SessionError
from .canvas_view import CanvasView
from .class_panel import ClassPanel
from .context_menus import cleanup_menu, component_menu, conflict_menu
from .help_dialog import show_help
from .overlay_layer import OverlayRenderer, rgb_qimage

PANEL_WIDTH = 300
STATUS_TEXT = {
    "new": "Not started",
    "in_progress": "In progress",
    "complete": "Complete",
}
AUTO_LABEL_TIP = "Label every class automatically with SAM3"
MESSAGE_MS = 8000
NOTE_MS = 15000
# Help texts break lines explicitly: wrapped labels get clipped in the stacked pages.
OVERVIEW_HELP = (
    "Right-click a hatched area to\nchoose its class, or a label\n"
    "piece to change or discard it.\nClick a class (or press its\n"
    "number) to edit it. More: F1."
)
EDIT_HELP = (
    "Other labels are hidden.\nPrompting tools (points, box, text)\n"
    "arrive in the next phase."
)
REVIEW_HELP = (
    "Outlines: green = add,\nred = remove, white = accepted,\ndark = rejected.\n"
    "Right-click an outlined area to\naccept or reject it."
)
RELABEL_HELP = "Click the new class in the list\nor press its number.\nEsc cancels."
ZERO_WIDTH_SPACE = "\u200b"


class Mode(Enum):
    """Window modes; the value is the index of the side-panel page."""

    OVERVIEW = 0
    EDIT = 1
    REVIEW = 2
    RELABEL = 3  # choosing the new class of a piece (overview "Change class")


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
        self.edit_cid: int | None = None
        self.model_ready = False
        self.model_error = ""
        self.last_timings: dict[str, float] = {}
        self._gen = 0
        self._auto_pending: str | None = None
        self._blobs: tuple[np.ndarray, int] | None = None
        self._review_cursor = -1
        self._relabel: tuple[int, np.ndarray] | None = None  # (class id, piece)
        self.loading_dialog: QProgressDialog | None = None

        self.setWindowTitle(f"SAMAT - {dataset.root.name}")
        self.resize(1500, 950)
        self._build_ui()
        self._build_shortcuts()

    # ================================================================== UI
    def _build_ui(self) -> None:
        """Create the canvas, the side panel and the status bar."""
        self.view = CanvasView(self)
        self.view.double_clicked.connect(self._on_double_click)
        self.view.context_requested.connect(self._on_context)
        self.title_font = QFont()
        self.title_font.setBold(True)
        self.title_font.setPointSize(self.title_font.pointSize() + 2)

        self.pages = QStackedWidget()
        for layout in (
            self._build_overview_page(),
            self._build_edit_page(),
            self._build_review_page(),
            self._build_relabel_page(),
        ):
            self.pages.addWidget(_widget(layout))
        self.class_panel = ClassPanel(self.classes)
        self.class_panel.class_activated.connect(self.choose_class)

        self.image_title = QLabel()
        self.image_title.setFont(self.title_font)
        self.image_title.setWordWrap(True)  # long names: see _breakable
        self.image_counter = QLabel()
        self.status_text = QLabel()
        self.labels_btn = QPushButton("Show labels (Ctrl+H)")
        self.labels_btn.setCheckable(True)
        self.labels_btn.setChecked(True)
        self.labels_btn.setToolTip("Hide the labels to see the original image")
        self.labels_btn.toggled.connect(self.view.canvas.set_overlay_visible)
        side = QVBoxLayout()
        side.addWidget(self.image_title)
        side.addWidget(self.image_counter)
        side.addWidget(self.status_text)
        side.addLayout(self._build_navigation())
        side.addWidget(_button("Help (F1)", self.show_help, "Mouse and keyboard"))
        side.addSpacing(8)
        side.addWidget(self.pages)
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
        self.complete_btn = _button("Mark complete", self.mark_complete)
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

    def _build_review_page(self) -> QLayout:
        """Cleanup review: counter, navigation, bulk decisions, save and cancel."""
        self.review_count = QLabel()
        self.review_count.setFont(self.title_font)
        self.next_item_btn = _button("Show next suggestion", self.show_next_item, "N")
        self.accept_all_btn = _button(
            "Accept all remaining", lambda: self.decide_all("accept")
        )
        self.reject_all_btn = _button(
            "Reject all remaining", lambda: self.decide_all("reject")
        )
        self.finish_btn = _button("Save labels", self.finish_review)
        return _column(
            self.review_count,
            _hint(REVIEW_HELP),
            self.next_item_btn,
            self.accept_all_btn,
            self.reject_all_btn,
            self.finish_btn,
            _button("Cancel", self.cancel_review),
        )

    def _build_relabel_page(self) -> QLayout:
        """Change class of a piece: title, hint and Cancel."""
        self.relabel_title = QLabel()
        self.relabel_title.setFont(self.title_font)
        self.relabel_title.setWordWrap(True)
        return _column(
            self.relabel_title,
            _hint(RELABEL_HELP),
            _button("Cancel", self.cancel_relabel, "Esc"),
        )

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
            ([Qt.Key_Escape], self._on_escape),
            ([QKeySequence.Save], self.save),
            ([Qt.Key_Space], self.view.fit),
            ([Qt.Key_N], self.show_next_item),
            ([Qt.Key_F1], self.show_help),
            ([Qt.CTRL + Qt.Key_H], self.labels_btn.toggle),
        ]
        for c in self.classes:
            if c.shortcut:
                key = getattr(Qt, f"Key_{c.shortcut}")
                bindings.append(([key], lambda cid=c.id: self.choose_class(cid)))
        for keys, action in bindings:
            for key in keys:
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
            if self.mode == Mode.REVIEW:
                self.session.cancel_completion()
            self.save()
        self._gen += 1
        self._auto_pending = None
        self.session = ImageSession.open(
            self.dataset, self.metadata, self.classes, stem, self.cfg.strip_px
        )
        self.mode, self.edit_cid, self._relabel = Mode.OVERVIEW, None, None
        self._blobs = None
        self.view.canvas.set_image(rgb_qimage(self.session.rgb))
        self.view.fit()
        self._refresh()
        self._encode_current()
        if warning := self.session.warning:
            QTimer.singleShot(
                0, lambda: QMessageBox.warning(self, "Saved work reset", warning)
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
        if self.session is not None and self.mode == Mode.REVIEW:
            self.session.cancel_completion()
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
        """Close the loading window, if it is open."""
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
            self._gen,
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
            "encode", self._gen, channel="encode", key=stem, rgb=self.session.rgb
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

    def _on_job_failed(self, kind: str, gen: int, message: str) -> None:
        """Report a failed job of the current generation."""
        if kind == "auto_label":
            self._auto_pending = None
            self._refresh()
        if gen == self._gen and kind != "encode":
            QMessageBox.warning(
                self, "Something went wrong", f"{kind} failed:\n{message}"
            )

    def _on_result(self, kind: str, gen: int, payload: dict) -> None:
        """Apply a worker result unless it is stale."""
        if "seconds" in payload:
            self.last_timings[kind] = payload["seconds"]
        if kind != "auto_label":
            return
        if self._auto_pending == payload["key"]:
            self._auto_pending = None
        is_current = (
            gen == self._gen
            and self.session is not None
            and payload["key"] == self.session.stem
        )
        if not is_current or self.mode == Mode.REVIEW:
            return
        if self.mode == Mode.RELABEL:  # the chosen piece no longer exists
            self.mode, self._relabel = Mode.OVERVIEW, None
        resolved = self.session.auto_label(
            payload["masks"], self.cfg.auto_resolve_below
        )
        self._blobs = None
        message = f"Auto label finished in {payload['seconds']:.1f} s"
        if resolved:
            message += f"; {resolved} small {_plural(resolved, 'conflict')} resolved"
        self.statusBar().showMessage(message, MESSAGE_MS)
        self._refresh()

    # ================================================================== modes
    def choose_class(self, class_id: int) -> None:
        """A class was clicked in the list or its number key pressed.

        While changing the class of a piece it becomes the piece's new class;
        otherwise the class is edited.

        Args:
            class_id: The chosen class.
        """
        if self.mode == Mode.RELABEL:
            self.finish_relabel(class_id)
        else:
            self.enter_edit(class_id)

    def enter_edit(self, class_id: int) -> None:
        """Edit one class (not during the review or a class change)."""
        if self.session is None or self.mode in (Mode.REVIEW, Mode.RELABEL):
            return
        self.mode, self.edit_cid = Mode.EDIT, class_id
        self._refresh()

    def back_to_overview(self) -> None:
        """Leave edit mode."""
        if self.mode != Mode.EDIT:
            return
        self.mode, self.edit_cid = Mode.OVERVIEW, None
        self._refresh()

    def start_relabel(self, class_id: int, piece: np.ndarray) -> None:
        """Outline a piece and wait for its new class (``choose_class``).

        Args:
            class_id: The piece's current class.
            piece: H x W bool mask of the piece.
        """
        self.mode, self._relabel = Mode.RELABEL, (class_id, piece)
        self._refresh()

    def finish_relabel(self, new_class_id: int) -> None:
        """Move the outlined piece to ``new_class_id`` (same class: cancel)."""
        if self.mode != Mode.RELABEL:
            return
        class_id, piece = self._relabel
        if new_class_id != class_id:
            self.session.relabel_component(piece, class_id, new_class_id)
            self._blobs = None
        self.cancel_relabel()

    def cancel_relabel(self) -> None:
        """Back to the overview without changing the piece."""
        if self.mode != Mode.RELABEL:
            return
        self.mode, self._relabel = Mode.OVERVIEW, None
        self._refresh()

    def show_help(self) -> None:
        """Show every gesture and shortcut."""
        show_help(self)

    def _on_escape(self) -> None:
        """Esc: cancel a class change, or leave edit mode."""
        self.cancel_relabel()
        self.back_to_overview()

    def _on_incomplete_toggled(self, flag: bool) -> None:
        """Mark incomplete button: store the flag of the edited class."""
        if self.session is None or self.edit_cid is None:
            return
        name = self.classes.by_id(self.edit_cid).name
        if (name in self.session.incomplete) != flag:
            self.session.set_incomplete(name, flag)
            self._refresh()

    # ================================================================== canvas events
    def _on_double_click(self, pos: QPointF) -> None:
        """Overview: edit the class under the cursor (the topmost one)."""
        pixel = self._pixel(pos)
        if pixel is None or self.mode != Mode.OVERVIEW:
            return
        x, y = pixel
        hits = [cid for cid, layer in self.session.layers.maps.items() if layer[y, x]]
        if hits:
            self.enter_edit(hits[-1])

    def _on_context(self, pos: QPointF, global_pos: QPoint) -> None:
        """Right click: resolve a conflict (overview) or decide an item (review)."""
        pixel = self._pixel(pos)
        if pixel is None:
            return
        if self.mode == Mode.OVERVIEW:
            self._resolve_at(*pixel, global_pos)
        elif self.mode == Mode.REVIEW:
            self._decide_at(*pixel, global_pos)

    def _resolve_at(self, x: int, y: int, global_pos: QPoint) -> None:
        """Conflict area under ``(x, y)``: ask which class keeps it; else the piece."""
        blob_labels, count = self._conflicts()
        if not count or not blob_labels[y, x]:
            self._piece_at(x, y, global_pos)
            return
        blob = blob_labels == blob_labels[y, x]
        involved = [self.classes.by_id(c) for c in self.session.layers.classes_in(blob)]
        action = conflict_menu(self, involved).exec_(global_pos)
        if action and action.data():
            self.session.resolve(blob, action.data()[1])
            self._blobs = None
            self._refresh()

    def _piece_at(self, x: int, y: int, global_pos: QPoint) -> None:
        """Offer to change the class of, or discard, the label piece at a pixel."""
        layers = self.session.layers
        hits = [cid for cid, layer in layers.maps.items() if layer[y, x]]
        if not hits:
            return
        class_id = hits[0]  # not a conflict pixel, so the only class there
        piece = component_at(layers.mask(class_id), x, y)
        area = int(np.count_nonzero(piece))
        owner = self.classes.by_id(class_id)
        action = component_menu(self, owner, area).exec_(global_pos)
        if not (action and action.data()):
            return
        if action.data()[1] == "change":
            self.start_relabel(class_id, piece)
            return
        self.session.discard_component(piece, class_id)
        self._blobs = None
        self._refresh()

    def _decide_at(self, x: int, y: int, global_pos: QPoint) -> None:
        """Ask to accept or reject the review item under ``(x, y)``."""
        item = next((it for it in self.session.review if it.contains(x, y)), None)
        if item is None:
            return
        source = self.classes.by_id(item.from_id) if item.from_id else None
        target = self.classes.by_id(item.to_id) if item.to_id else None
        action = cleanup_menu(self, item, source, target).exec_(global_pos)
        if action and action.data():
            self.session.decide(item, action.data()[1])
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
        if self._blobs is None:
            self._blobs = self.session.conflicts()
        return self._blobs

    # ================================================================== completion
    def mark_complete(self) -> None:
        """Start the cleanup review (or save at once when there is nothing)."""
        session = self.session
        if session is None or self.mode != Mode.OVERVIEW:
            return
        limits = CleanupLimits(self.cfg.min_area, self.cfg.fill_holes_below)
        try:
            items = session.start_completion(limits)
        except SessionError as exc:
            QMessageBox.information(self, "Not yet", str(exc))
            return
        if not items:
            self.finish_review()
            return
        self.mode = Mode.REVIEW
        self._review_cursor = -1
        self._refresh()
        self.show_next_item()

    def show_next_item(self) -> None:
        """Zoom to the next pending review item (or the next item if none)."""
        review = self.session.review if self.session else None
        if self.mode != Mode.REVIEW or not review:
            return
        count = len(review)
        order = [(self._review_cursor + k) % count for k in range(1, count + 1)]
        pending = [i for i in order if review[i].decision is None]
        self._review_cursor = (pending or order)[0]
        item = review[self._review_cursor]
        zoom = max(2.0, min(8.0, 40 / max(item.crop.shape)))
        self.view.center_on_image_point(*item.point, min_zoom=zoom)

    def decide_all(self, decision: str) -> None:
        """Accept or reject every pending review item."""
        if self.mode == Mode.REVIEW and self.session.decide_all_pending(decision):
            self._refresh()

    def finish_review(self) -> None:
        """Apply the decisions and write the label PNG."""
        try:
            label_path = self.session.finish_completion()
        except (SessionError, OSError) as exc:
            QMessageBox.warning(self, "Cannot save yet", str(exc))
            return
        self.mode = Mode.OVERVIEW
        self._blobs = None
        self.view.fit()
        self.statusBar().showMessage(
            f"Saved {self.dataset.relpath(label_path)}", MESSAGE_MS
        )
        self._refresh()

    def cancel_review(self) -> None:
        """Close the review without applying anything."""
        if self.mode != Mode.REVIEW:
            return
        self.session.cancel_completion()
        self.mode = Mode.OVERVIEW
        self.view.fit()
        self._refresh()

    def _confirm(self, title: str, question: str) -> bool:
        """Yes/No dialog."""
        return QMessageBox.question(self, title, question) == QMessageBox.Yes

    # ================================================================== refresh
    def _refresh(self) -> None:
        """Redraw the overlay and update every widget to the current state."""
        session = self.session
        if session is None:
            return
        review = session.review if self.mode == Mode.REVIEW else None
        selected = self.edit_cid if self.mode == Mode.EDIT else None
        highlight = self._relabel[1] if self.mode == Mode.RELABEL else None
        self.view.canvas.set_overlay(
            self.renderer.render(session.layers, selected, review, highlight)
        )
        index = self.dataset.index_of(session.stem)
        self.image_title.setText(_breakable(session.stem))
        self.image_title.setToolTip(session.stem)
        self.image_counter.setText(f"Image {index + 1} / {len(self.dataset)}")
        self.status_text.setText(f"Status: {STATUS_TEXT[session.status]}")
        self.prev_btn.setEnabled(index > 0)
        self.next_btn.setEnabled(index < len(self.dataset) - 1)
        self.pages.setCurrentIndex(self.mode.value)
        areas = {cid: int(layer.any()) for cid, layer in session.layers.maps.items()}
        self.class_panel.set_state(session.incomplete, areas)
        self.class_panel.select_class(self.edit_cid)
        refresh_page = {
            Mode.OVERVIEW: self._refresh_overview,
            Mode.EDIT: self._refresh_edit,
            Mode.REVIEW: self._refresh_review,
            Mode.RELABEL: self._refresh_relabel,
        }[self.mode]
        refresh_page()

    def _refresh_overview(self) -> None:
        """Conflict counter, Mark complete and Auto label states."""
        _, conflicts = self._conflicts()
        self.conflict_hint.setText(
            f"{conflicts} {_plural(conflicts, 'conflict')} left" if conflicts else ""
        )
        auto_running = self._auto_pending is not None
        self.complete_btn.setEnabled(conflicts == 0 and not auto_running)
        self.complete_btn.setToolTip(
            "Resolve all conflicts first"
            if conflicts
            else "Review cleanup suggestions and save"
        )
        self.auto_btn.setEnabled(self.model_ready and not auto_running)
        self.auto_btn.setText("Auto labelling..." if auto_running else "Auto label")
        self.auto_btn.setToolTip(self.model_error or AUTO_LABEL_TIP)

    def _refresh_edit(self) -> None:
        """Edited class title and its incomplete flag."""
        edited = self.classes.by_id(self.edit_cid)
        self.edit_title.setText(f"Editing: {edited.name}")
        self.incomplete_btn.blockSignals(True)
        self.incomplete_btn.setChecked(edited.name in self.session.incomplete)
        self.incomplete_btn.blockSignals(False)

    def _refresh_relabel(self) -> None:
        """Title naming the piece's current class."""
        name = self.classes.by_id(self._relabel[0]).name
        self.relabel_title.setText(f"Change class of the {name} piece")

    def _refresh_review(self) -> None:
        """Pending counter and button states."""
        left = self.session.pending_count()
        self.review_count.setText(
            f"{left} {_plural(left, 'suggestion')} left"
            if left
            else "All suggestions decided"
        )
        self.finish_btn.setEnabled(left == 0)
        self.accept_all_btn.setEnabled(left > 0)
        self.reject_all_btn.setEnabled(left > 0)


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
