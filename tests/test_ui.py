"""Offscreen UI test without the model: a synthetic auto-label result drives it."""

import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PyQt5.QtCore import QPoint, QPointF
from PyQt5.QtWidgets import QApplication, QMenu, QMessageBox

from src.classes import ClassSet
from src.config import load_config
from src.core.dataset import Dataset
from src.ui.main_window import MainWindow, Mode

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    root = tmp_path / "ds"
    shutil.copytree(REPO / "example_dataset" / "images", root / "images")
    for name in ("question", "information", "warning", "critical"):
        monkeypatch.setattr(
            QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Yes)
        )
    classes = ClassSet.load(REPO / "assets/configs/classes.json")
    w = MainWindow(Dataset(root), classes, load_config(classes))
    w.start()
    yield w
    w.close()


def _pick(monkeypatch, chooser):
    monkeypatch.setattr(
        QMenu,
        "exec_",
        lambda self, *a: chooser([x for x in self.actions() if x.data()]),
    )


def test_full_flow_without_model(window, monkeypatch):
    w = window
    assert w.session.stem == "000001" and w.mode == Mode.OVERVIEW
    assert not w.auto_btn.isEnabled()  # no model
    h, wd = w.session.shape
    road = np.zeros((h, wd), bool)
    road[600:, :] = True
    snow = np.zeros((h, wd), bool)
    snow[550:650, 100:400] = True  # overlaps road
    snow[800:808, 1000:1008] = True  # 64 px speck inside road: a manual conflict
    snow[900:903, 1500:1503] = True  # 9 px sliver: auto-resolved to road
    w._on_result(
        "auto_label",
        w._gen,
        {"key": "000001", "masks": {"road": road, "snow": snow}, "seconds": 0.1},
    )
    assert w._conflicts()[1] == 2
    layers = w.session.layers
    assert layers.mask(1)[901, 1501] and not layers.mask(7)[901, 1501]
    assert w.session.ops.ops[-1].data["resolved_slivers"] == 1
    assert "1 small conflict resolved" in w.statusBar().currentMessage()
    assert not w.complete_btn.isEnabled() and "2 conflicts" in w.conflict_hint.text()

    _pick(monkeypatch, lambda acts: next(a for a in acts if a.data()[1] == "road"))
    w._on_context(QPointF(200, 620), QPoint())
    _pick(monkeypatch, lambda acts: next(a for a in acts if a.data()[1] == "snow"))
    w._on_context(
        QPointF(1002, 802), QPoint()
    )  # speck stays snow -> cleanup suggests "reassign to road"
    assert w._conflicts()[1] == 0 and w.complete_btn.isEnabled()

    # stale result (old generation) is ignored
    w._on_result(
        "auto_label",
        w._gen - 1,
        {"key": "000001", "masks": {"road": ~road}, "seconds": 0.1},
    )
    assert w.session.layers.mask(1)[700, 5]

    # edit mode shell
    w.enter_edit(7)
    assert w.mode == Mode.EDIT and w.edit_title.text() == "Editing: snow"
    w.incomplete_btn.setChecked(True)
    assert "snow" in w.session.incomplete
    w._on_escape()
    assert w.mode == Mode.OVERVIEW

    w.mark_complete()
    assert w.mode == Mode.REVIEW
    assert [(it.kind, it.from_id, it.to_id) for it in w.session.review] == [
        ("reassign", 7, 1)
    ]
    assert not w.finish_btn.isEnabled()
    _pick(monkeypatch, lambda acts: acts[0])  # Accept
    for it in list(w.session.review):
        w._on_context(QPointF(it.point[0] + 0.5, it.point[1] + 0.5), QPoint())
    assert w.finish_btn.isEnabled()
    w.finish_review()
    assert w.session.status == "complete"
    lab = np.array(Image.open(w.dataset.label_path("000001")))
    assert lab.shape == (h, wd) and (lab[h - 135 :] == 255).all()
    assert lab[803, 1003] == 1  # the accepted reassign reached the PNG

    # bulk decisions: re-open the review on a fresh conflict-free speck layout
    s = w.session
    speck = np.zeros((h, wd), bool)
    speck[100:103, 100:103] = True
    speck[100:103, 300:303] = True
    s.layers.add(2, speck, s.ops.next_seq)
    w.mark_complete()
    assert (
        w.mode == Mode.REVIEW
        and w.session.pending_count() == 2
        and w.accept_all_btn.isEnabled()
    )
    w._on_context(QPointF(101.5, 101.5), QPoint())  # accept one individually
    w.decide_all("reject")
    assert [it.decision for it in w.session.review] == ["accept", "reject"]
    assert not w.reject_all_btn.isEnabled() and w.finish_btn.isEnabled()
    w.finish_review()
    lab = np.array(Image.open(w.dataset.label_path("000001")))
    assert lab[101, 101] == 0 and lab[101, 301] == 2

    # navigation autosaves; coming back restores the state
    w.go(+1)
    assert w.session.stem == "000002"
    w.go(-1)
    assert w.session.status == "complete" and "snow" in w.session.incomplete


def test_built_app_without_console_and_unexpected_error(app, monkeypatch):
    import sys

    from tqdm import tqdm

    from src import __main__ as entry

    monkeypatch.setattr(entry, "is_frozen", lambda: True)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    entry.setup_output()
    for _ in tqdm(range(3)):  # writes to stderr: would raise on None
        pass
    print("goes nowhere")
    sys.stderr.close()

    shown, exits = [], []
    monkeypatch.setattr(QMessageBox, "exec_", lambda box: shown.append(box.text()))
    monkeypatch.setattr(entry.os, "_exit", exits.append)
    try:
        raise ValueError("boom")
    except ValueError:
        entry.exit_on_unexpected_error(*sys.exc_info())
    assert "ValueError: boom" in shown[0] and exits == [1]


def test_locate_model_dir(app, tmp_path, monkeypatch):
    from PyQt5.QtCore import QSettings
    from PyQt5.QtWidgets import QFileDialog

    from src.__main__ import MODEL_DIR_KEY, locate_model_dir
    from src.config import MODEL_FILES

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    configured = tmp_path / "app" / "assets" / "sam3"
    weights = tmp_path / "elsewhere" / "assets" / "sam3"
    weights.mkdir(parents=True)
    for name in MODEL_FILES:
        (weights / name).write_text("")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a))
    picks = iter([str(tmp_path), str(tmp_path / "elsewhere"), ""])
    starts = []

    def pick_folder(parent, caption, start, *flags):
        starts.append(start)
        return next(picks)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", pick_folder)
    # First an invalid folder (a warning), then the folder above assets/sam3.
    assert locate_model_dir(None, configured, settings) == weights
    assert len(warnings) == 1
    assert starts == [str(tmp_path)] * 2  # nearest existing parent of configured
    assert settings.value(MODEL_DIR_KEY) == str(weights)
    # Next start: the remembered folder is used without a dialog.
    assert locate_model_dir(None, configured, settings) == weights
    # Cancel falls back to the configured folder (the engine reports it missing).
    settings.remove(MODEL_DIR_KEY)
    assert locate_model_dir(None, configured, settings) == configured


def test_overview_piece_actions_and_view(window, monkeypatch):
    from PyQt5.QtGui import qAlpha

    from src.ui.main_window import PANEL_WIDTH, _breakable

    w = window
    h, wd = w.session.shape
    road, snow = np.zeros((h, wd), bool), np.zeros((h, wd), bool)
    road[600:700, :] = True
    snow[100:200, 100:200] = True
    w._on_result(
        "auto_label",
        w._gen,
        {"key": "000001", "masks": {"road": road, "snow": snow}, "seconds": 0.1},
    )
    road_id, snow_id = w.classes.by_name("road").id, w.classes.by_name("snow").id

    # right-click a piece -> Discard
    _pick(monkeypatch, lambda acts: next(a for a in acts if a.data()[1] == "discard"))
    w._on_context(QPointF(150, 150), QPoint())
    assert not w.session.layers.mask(snow_id).any()
    assert w.session.ops.ops[-1].type == "discard"

    # right-click a piece -> Change class..., Esc cancels
    _pick(monkeypatch, lambda acts: next(a for a in acts if a.data()[1] == "change"))
    w._on_context(QPointF(50, 650), QPoint())
    assert w.mode == Mode.RELABEL and w.pages.currentIndex() == Mode.RELABEL.value
    assert "road" in w.relabel_title.text()
    w._on_escape()
    assert w.mode == Mode.OVERVIEW and w.session.layers.mask(road_id)[650, 50]

    # Change class... -> a class (number key or list click) moves the piece
    w._on_context(QPointF(50, 650), QPoint())
    w.choose_class(snow_id)
    assert w.mode == Mode.OVERVIEW
    assert w.session.layers.mask(snow_id)[650, 50]
    assert not w.session.layers.mask(road_id).any()
    assert w.session.ops.ops[-1].type == "relabel"

    # edit mode shows only the edited class
    table = w.renderer.color_table(road_id)
    assert qAlpha(table[snow_id]) == 0 and qAlpha(table[road_id]) > 0

    # Ctrl+H / Show labels hides the overlay
    w.labels_btn.toggle()
    assert not w.view.canvas.overlay_item.isVisible()
    w.labels_btn.toggle()
    assert w.view.canvas.overlay_item.isVisible()

    # long file names wrap instead of widening the panel
    w.image_title.setText(_breakable("x" * 120))
    assert w.image_title.minimumSizeHint().width() < PANEL_WIDTH


def test_left_drag_pans_without_click(window):
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QMouseEvent

    def send(kind, x, button, buttons):
        event = QMouseEvent(kind, QPointF(x, 200), button, buttons, Qt.NoModifier)
        QApplication.sendEvent(w.view.viewport(), event)

    def left_drag(to_x):
        send(QEvent.MouseButtonPress, 200, Qt.LeftButton, Qt.LeftButton)
        send(QEvent.MouseMove, to_x, Qt.NoButton, Qt.LeftButton)
        send(QEvent.MouseButtonRelease, to_x, Qt.LeftButton, Qt.NoButton)

    w = window
    w.show()
    w.view.fit()  # the first fit ran before the window had its size
    w.view.scale(8, 8)
    w.view.centerOn(960, 540)
    QApplication.processEvents()  # lays out the scroll bars
    clicks = []
    w.view.clicked.connect(clicks.append)
    bar = w.view.horizontalScrollBar()
    assert bar.isVisible() and bar.maximum() > 0  # scroll bars when zoomed in
    before = bar.value()
    left_drag(140)
    assert bar.value() == before + 60 and not clicks
    left_drag(202)  # within the click threshold: a click, no pan
    assert bar.value() == before + 60 and len(clicks) == 1


def test_loading_dialog_follows_the_worker(window):
    from types import SimpleNamespace

    from PyQt5.QtCore import QObject, pyqtSignal

    class FakeWorker(QObject):
        loaded = pyqtSignal(object)
        load_failed = pyqtSignal(str)
        result = pyqtSignal(str, int, object)
        failed = pyqtSignal(str, int, str)
        busy = pyqtSignal(bool, str)
        notice = pyqtSignal(str)
        progress = pyqtSignal(str)

        def start(self):
            pass

        def submit(self, *args, **kwargs):
            pass

        def stop(self):
            pass

    w = window
    w.attach_worker(FakeWorker())
    assert w.loading_dialog is not None
    w.worker.progress.emit("Importing PyTorch...")
    assert w.loading_dialog.labelText() == "Importing PyTorch..."
    w.worker.load_failed.emit("no torch")
    assert w.loading_dialog is None and not w.model_ready

    w.attach_worker(FakeWorker())
    info = SimpleNamespace(
        device="cpu",
        dtype="float32",
        name="",
        note="",
        timings={},
        model_id="m",
        transformers="t",
    )
    w.worker.loaded.emit(info)
    assert w.loading_dialog is None and w.model_ready and w.auto_btn.isEnabled()
