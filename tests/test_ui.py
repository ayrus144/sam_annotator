"""Offscreen UI test without the model: a synthetic auto-label result drives it."""

import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PyQt5.QtCore import QPoint, QPointF, QRectF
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


def _menu_actions(menu):
    """Every action with data in a menu and its submenus, in menu order."""
    found = []
    for action in menu.actions():
        if action.menu() is not None:
            found += _menu_actions(action.menu())
        elif action.data():
            found.append(action)
    return found


def _pick(monkeypatch, chooser):
    monkeypatch.setattr(QMenu, "exec_", lambda self, *a: chooser(_menu_actions(self)))


def _choose(*data):
    return lambda actions: next(a for a in actions if a.data() == data)


def _auto_label(w, masks):
    w._on_result(
        "auto_label",
        w._generation,
        {"key": w.session.stem, "masks": masks, "seconds": 0.1},
    )


def test_full_flow_without_model(window, monkeypatch):
    w = window
    assert w.session.stem == "000001" and w.mode == Mode.OVERVIEW
    assert not w.auto_btn.isEnabled()  # no model
    road_id, snow_id = w.classes.by_name("road").id, w.classes.by_name("snow").id
    h, wd = w.session.shape
    road = np.zeros((h, wd), bool)
    road[600:, :] = True
    snow = np.zeros((h, wd), bool)
    snow[550:650, 100:400] = True  # overlaps road: a large conflict
    snow[800:808, 1000:1008] = True  # 64 px inside road: fixed automatically
    snow[900:903, 1500:1503] = True  # 9 px inside road: fixed automatically
    snow[595:603, 1200:1210] = True  # at road's edge: a sliver (a suggestion) ...
    sky = np.zeros((h, wd), bool)
    sky[560:595, 1150:1300] = True  # ... whose speck above touches sky and road
    _auto_label(w, {"road": road, "snow": snow, "sky": sky})
    layers = w.session.layers
    assert [op.type for op in w.session.ops] == ["auto_label", "cleanup_auto"]
    assert "2 small areas fixed" in w.statusBar().currentMessage()
    assert layers.mask(road_id)[901, 1501] and not layers.mask(snow_id)[804, 1004]
    assert w.session.suggestions and not w._suggestions()  # for Mark complete
    assert w.item_count.text() == "2 conflicts left"
    assert not w.resolve_btn.isHidden() and w.accept_btn.isHidden()

    # edit mode has no review box; leaving it fixes the clear small areas
    w.enter_edit(road_id)
    assert w.review_box.isHidden()
    w.back_to_overview()
    assert len(w.session.ops) == 2 and not w.review_box.isHidden()  # nothing to fix
    w.enter_edit(road_id)
    speck = np.zeros((h, wd), bool)
    speck[700:705, 700:705] = True
    w.session.assign(speck, snow_id)
    w.back_to_overview()
    assert w.session.ops[-1].type == "cleanup_auto" and len(w.session.ops) == 4
    assert "1 small area fixed" in w.statusBar().currentMessage()
    assert layers.mask(road_id)[702, 702] and not w._suggestions()

    # large conflicts come first: Mark complete changes nothing
    w.mark_complete()
    assert len(w.session.ops) == 4 and not w._reviewing

    # a conflict area: its classes are offered first
    _pick(monkeypatch, _choose("assign", road_id))
    w._on_context(QPointF(200, 620), QPoint())
    assert len(w.session.conflicts) == 1 and w.session.ops[-1].type == "assign"

    # Mark complete starts the review
    w.mark_complete()
    assert w._reviewing
    assert [a.target_id for a in w._suggestions()] == [road_id]
    assert w.item_count.text() == "1 suggestion left" and w.resolve_btn.isHidden()
    assert len(w.view.canvas.outline_items) == 1  # one outline per suggestion
    assert not w.dataset.label_path("000001").exists()

    # box selection, then Accept acts on the selection only
    w._on_box(QRectF(1190, 600, 30, 3))  # holds the sliver's point only
    assert len(w._selected) == 1 and w.accept_btn.text() == "Accept (1)"
    w.decide_items("accept")
    assert w.session.ops[-1].type == "cleanup_accept"
    assert len(w._suggestions()) == 1 and not w._selected  # the freed speck
    w._on_box(QRectF(0, 0, 50, 50))  # nothing inside
    assert w.accept_btn.text() == "Accept all"
    w.decide_items("accept")
    assert not w._items() and w.review_box.isHidden()

    # undo / redo
    w.undo()
    assert len(w.session.suggestions) == 1 and "Undo: cleanup accept" in (
        w.statusBar().currentMessage()
    )
    w.redo()
    assert not w.session.suggestions

    # stale result (old generation) is ignored
    w._on_result(
        "auto_label",
        w._generation - 1,
        {"key": "000001", "masks": {"road": ~road}, "seconds": 0.1},
    )
    assert w.session.layers.mask(road_id)[700, 5]

    # edit mode: Mark incomplete, and a piece's Discard
    w.enter_edit(snow_id)
    assert w.mode == Mode.EDIT and w.edit_title.text() == "Editing: snow"
    w.incomplete_btn.setChecked(True)
    assert "snow" in w.session.incomplete
    row = [c.name for c in w.classes].index("snow")
    assert w.class_panel.item(row).text().endswith("(incomplete)")
    _pick(monkeypatch, _choose("discard"))
    w._on_context(QPointF(200, 560), QPoint())
    assert not w.session.layers.mask(snow_id).any()
    assert w.session.ops[-1].type == "discard" and w.session.ops[-1].label == "snow"
    w._on_escape()
    assert w.mode == Mode.OVERVIEW and not w._reviewing  # editing ended the review

    w.mark_complete()
    assert w.session.status == "complete" and not w._reviewing
    lab = np.array(Image.open(w.dataset.label_path("000001")))
    assert lab.shape == (h, wd) and (lab[h - 135 :] == 255).all()
    assert lab[620, 200] == road_id and lab[599, 1205] == road_id

    # navigation autosaves; coming back restores the state and the history
    w.go(+1)
    assert w.session.stem == "000002"
    w.go(-1)
    assert w.session.status == "complete" and "snow" in w.session.incomplete
    w.undo()
    assert w.session.layers.mask(snow_id).any() and w.session.status == "in_progress"


def test_next_box_and_resolve_conflicts(window, monkeypatch):
    w = window
    road_id, sky_id = w.classes.by_name("road").id, w.classes.by_name("sky").id
    road, sky = np.zeros(w.session.shape, bool), np.zeros(w.session.shape, bool)
    road[500:, :] = True
    for x in (100, 500, 900):
        sky[450:550, x : x + 100] = True  # three large conflicts with road
    _auto_label(w, {"road": road, "sky": sky})
    assert w.item_count.text() == "3 conflicts left"
    assert w.resolve_btn.text() == "Resolve all..." and not w.view.canvas.outline_items

    centers = []
    monkeypatch.setattr(
        w.view, "center_on_image_point", lambda x, y, min_zoom: centers.append(x)
    )
    for _ in range(4):
        w.show_next_item()
    assert [x // 100 for x in centers] == [1, 5, 9, 1]  # wraps around

    # two of three in the box: one op gives both to sky
    w._on_box(QRectF(0, 400, 700, 200))
    assert w.resolve_btn.text() == "Resolve selected (2)..."
    assert len(w.view.canvas.outline_items) == 2
    _pick(monkeypatch, _choose("assign", sky_id))
    w.resolve_conflicts()
    layers = w.session.layers
    assert len(w.session.ops) == 2 and len(w.session.conflicts) == 1
    assert layers.mask(sky_id)[520, 550] and not layers.mask(road_id)[520, 550]
    w._on_box(QRectF(850, 400, 300, 200))
    w._on_escape()
    assert not w._selected

    _pick(monkeypatch, _choose("assign", road_id))
    w.resolve_conflicts()  # all that are left
    assert w.review_box.isHidden() and layers.mask(road_id)[520, 950]
    w.undo()
    assert w.item_count.text() == "1 conflict left"

    w._reviewing = True  # a new Auto label ends a running review
    _auto_label(w, {"road": road, "sky": sky})
    assert not w._reviewing


def test_edit_mode_box_selects_pieces_of_the_class(window, monkeypatch):
    w = window
    road_id, sky_id = w.classes.by_name("road").id, w.classes.by_name("sky").id
    snow_id = w.classes.by_name("snow").id
    road, sky = np.zeros(w.session.shape, bool), np.zeros(w.session.shape, bool)
    for x in (100, 300, 500, 700):
        road[100:150, x : x + 50] = True
    sky[120:200, 100:150] = True  # overlaps the first road piece: a conflict
    _auto_label(w, {"road": road, "sky": sky})
    layers = w.session.layers

    # only pieces of the edited class are selected, the conflict is not shown
    w.enter_edit(road_id)
    assert w.pieces_btn.isHidden()
    w._on_box(QRectF(50, 50, 350, 200))
    assert len(w._selected) == 2 and len(w.view.canvas.outline_items) == 2
    assert w.pieces_btn.text() == "Change / discard selected (2)..."
    assert not w.pieces_btn.isHidden() and w.review_box.isHidden()

    # Discard, from a selected piece: one op, and sky keeps its pixels
    _pick(monkeypatch, _choose("discard"))
    w._on_context(QPointF(320, 120), QPoint())
    assert len(w.session.ops) == 2 and w.session.ops[-1].label == "road"
    assert not layers.mask(road_id)[:, :400].any() and layers.mask(sky_id)[130, 120]
    assert layers.mask(road_id)[120, 520] and not w._selected

    # Change class, from the button
    w._on_box(QRectF(450, 50, 350, 200))
    _pick(monkeypatch, _choose("assign", snow_id))
    w.change_selected_pieces()
    assert layers.area(snow_id) == 2 * 50 * 50 and layers.is_empty(road_id)
    w.undo()
    assert layers.area(road_id) == 2 * 50 * 50 and layers.is_empty(snow_id)

    # an unselected piece is still handled alone
    w._on_box(QRectF(450, 50, 150, 200))
    _pick(monkeypatch, _choose("discard"))
    w._on_context(QPointF(720, 120), QPoint())
    assert layers.mask(road_id)[120, 520] and not layers.mask(road_id)[120, 720]

    # Esc clears the selection first; leaving edit mode drops it
    w._on_box(QRectF(450, 50, 150, 200))
    w._on_escape()
    assert not w._selected and w.mode == Mode.EDIT
    w._on_box(QRectF(450, 50, 150, 200))
    w.back_to_overview()
    assert not w._selected and not w.view.canvas.outline_items


def test_fill_holes_previews(window, monkeypatch):
    w = window
    ids = {name: w.classes.by_name(name).id for name in ("road", "sky", "pole")}
    road, pole = np.zeros(w.session.shape, bool), np.zeros(w.session.shape, bool)
    road[100:400, 100:900] = True
    for x in (200, 400, 600, 800):
        road[200:240, x : x + 40] = False
    pole[200:240, 400:440] = True  # the second hole holds another class
    _auto_label(w, {"road": road, "pole": pole})
    layers = w.session.layers

    w.enter_edit(ids["pole"])
    w.preview_holes()
    assert "No holes in pole" in w.statusBar().currentMessage()
    w.enter_edit(ids["road"])
    w.preview_holes()
    assert w.item_count.text() == "4 holes left" and len(w.session.ops) == 1
    assert len(w.view.canvas.outline_items) == 4
    assert not w.accept_btn.isHidden() and w.resolve_btn.isHidden()
    centers = []
    monkeypatch.setattr(
        w.view, "center_on_image_point", lambda x, y, min_zoom: centers.append(x)
    )
    w.show_next_item()
    w.show_next_item()
    assert [x // 100 for x in centers] == [2, 4]

    # with previews the box selects only previews, not the road piece
    w._on_box(QRectF(0, 0, 500, 500))
    assert len(w._selected) == 2 and w.pieces_btn.isHidden()
    assert w.accept_btn.text() == "Accept (2)"
    w.decide_items("accept")
    assert w.session.ops[-1].type == "fill_holes" and w.session.ops[-1].label == "road"
    assert layers.mask(ids["road"])[220, 220] and layers.mask(ids["road"])[220, 420]
    assert layers.is_empty(ids["pole"]) and not w.session.conflicts  # taken quietly
    assert w.item_count.text() == "2 holes left"

    # right-click one: Reject leaves it, without an op
    _pick(monkeypatch, _choose("reject"))
    w._on_context(QPointF(620, 220), QPoint())
    assert len(w.session.ops) == 2 and len(w._previews) == 1
    assert not layers.mask(ids["road"])[220, 620]
    _pick(monkeypatch, _choose("assign", ids["sky"]))  # ... or give it away
    w._on_context(QPointF(820, 220), QPoint())
    assert layers.mask(ids["sky"])[220, 820] and w.review_box.isHidden()

    # without previews the box selects pieces again
    w._on_box(QRectF(0, 0, 1000, 500))
    assert len(w._selected) == 1 and not w.pieces_btn.isHidden()

    # Esc: selection, then previews, then edit mode; a mask change drops them
    w.preview_holes()
    assert len(w._previews) == 2 and not w._selected
    w._on_box(QRectF(0, 0, 1000, 500))
    w._on_escape()
    assert len(w._previews) == 2 and not w._selected
    w._on_escape()
    assert not w._previews and w.mode == Mode.EDIT
    w.preview_holes()
    w.undo()
    assert not w._previews
    w.undo()
    assert layers.mask(ids["pole"])[220, 420]
    w.preview_holes()
    w._on_escape()
    w._on_escape()
    assert w.mode == Mode.OVERVIEW and w.review_box.isHidden()


def test_images_covered_by_the_ignore_region_are_skipped(app, tmp_path, monkeypatch):
    images = tmp_path / "ds" / "images"
    images.mkdir(parents=True)
    noise = np.random.default_rng(0).integers(0, 255, (300, 200, 3), np.uint8)
    sideways = Image.Exif()
    sideways[274] = 6  # stored 300 high and 100 wide, upright only 100 high
    for name, array, options in (
        ("a_below", noise[:134], {}),
        ("b_usable", noise, {}),
        ("c_equal", noise[:135], {}),
        ("d_sideways", noise[:, :100], {"exif": sideways}),
        ("e_just_above", noise[:136], {}),
        ("f_below", noise[:50], {}),
    ):
        Image.fromarray(array).save(images / f"{name}.png", **options)
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[2]))
    classes = ClassSet.load(REPO / "assets/configs/classes.json")
    w = MainWindow(Dataset(tmp_path / "ds"), classes, load_config(classes))

    assert w.start() and w.session.stem == "b_usable"
    assert "a_below.png" in errors[0] and "134 px" in errors[0]
    w.go(+1)
    assert w.session.stem == "e_just_above"
    assert "c_equal.png" in errors[1] and "1 more" in errors[1]
    w.go(+1)  # nothing usable ahead: the current image stays open
    assert w.session.stem == "e_just_above" and "f_below.png" in errors[2]
    w.go(-1)
    assert w.session.stem == "b_usable" and "d_sideways.png" in errors[3]
    w.close()

    for name in ("b_usable", "e_just_above"):
        (images / f"{name}.png").unlink()
    w = MainWindow(Dataset(tmp_path / "ds"), classes, load_config(classes))
    assert not w.start() and w.session is None and "3 more" in errors[4]
    w.close()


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
    _auto_label(w, {"road": road, "snow": snow})
    road_id, snow_id = w.classes.by_name("road").id, w.classes.by_name("snow").id

    # right-click a piece -> Discard
    _pick(monkeypatch, _choose("discard"))
    w._on_context(QPointF(150, 150), QPoint())
    assert not w.session.layers.mask(snow_id).any()
    assert w.session.ops[-1].type == "discard"

    # right-click a piece -> Change class submenu; the piece is outlined meanwhile
    outlined = []

    def change_to_snow(actions):
        outlined.append(len(w.view.canvas.outline_items))
        return _choose("assign", snow_id)(actions)

    _pick(monkeypatch, change_to_snow)
    w._on_context(QPointF(50, 650), QPoint())
    assert outlined == [1] and not w.view.canvas.outline_items
    assert w.session.layers.mask(snow_id)[650, 50]
    assert not w.session.layers.mask(road_id).any()
    assert w.session.ops[-1].type == "assign" and w.session.ops[-1].label == "snow"

    # edit mode shows only the edited class
    table = w.renderer.color_table(road_id)
    assert qAlpha(table[snow_id]) == 0 and qAlpha(table[road_id]) > 0

    # Ctrl+H / Toggle labels hides the overlay (and the outlines with it)
    assert w.labels_btn.text() == "Toggle labels (Ctrl+H)"
    w.labels_btn.toggle()
    assert not w.view.canvas.overlay_item.isVisible()
    w.labels_btn.toggle()
    assert w.view.canvas.overlay_item.isVisible()

    # long file names wrap instead of widening the panel
    w.image_title.setText(_breakable("x" * 120))
    assert w.image_title.minimumSizeHint().width() < PANEL_WIDTH


def test_right_drag_draws_a_box(window):
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QMouseEvent

    w = window
    w.show()
    boxes, menus = [], []
    w.view.box_drawn.connect(boxes.append)
    w.view.context_requested.connect(lambda *a: menus.append(a))
    for kind, x, button, buttons in (
        (QEvent.MouseButtonPress, 100, Qt.RightButton, Qt.RightButton),
        (QEvent.MouseMove, 160, Qt.NoButton, Qt.RightButton),
        (QEvent.MouseButtonRelease, 160, Qt.RightButton, Qt.NoButton),
    ):
        event = QMouseEvent(kind, QPointF(x, 100), button, buttons, Qt.NoModifier)
        QApplication.sendEvent(w.view.viewport(), event)
    assert len(boxes) == 1 and boxes[0].width() > 0 and not menus
    assert w.view._box_item is None  # the rubber band is gone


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
    assert w.statusBar().currentMessage() == "Importing PyTorch..."
    w.worker.load_failed.emit("no torch")
    assert w.statusBar().currentMessage() == ""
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
    w.worker.progress.emit("Preparing the class prompts...")
    w.worker.loaded.emit(info)
    assert w.loading_dialog is None and w.model_ready and w.auto_btn.isEnabled()
    assert w.statusBar().currentMessage() == ""


class _RecordingWorker:
    """Stands in for the model worker: records submitted jobs."""

    def __init__(self):
        self.jobs, self.cancelled = [], []

    def submit(self, kind, gen=0, channel=None, prefetch=False, **args):
        self.jobs.append((kind, gen, args))

    def cancel(self, channel):
        self.cancelled.append(channel)

    def stop(self):
        pass


@pytest.fixture
def prompting(window):
    window.worker = _RecordingWorker()
    window.model_ready = True
    return window


def _deliver(w, kind, result, token=None):
    """Send the result of the last job of ``kind`` back to the window."""
    _, gen, args = next(job for job in reversed(w.worker.jobs) if job[0] == kind)
    request = {k: v for k, v in args.items() if k != "rgb"}
    payload = {"key": args["key"], "result": result, "request": request}
    w._on_result(kind, gen if token is None else token, payload)


def _candidates(shape, boxes):
    from types import SimpleNamespace

    masks = np.zeros((len(boxes), *shape), bool)
    for i, (y1, y2, x1, x2) in enumerate(boxes):
        masks[i, y1:y2, x1:x2] = True
    return SimpleNamespace(masks=masks, iou=np.array([0.2, 0.9, 0.5]))


def test_point_prompts_candidates_and_accept(prompting, monkeypatch):
    from src.ui.interaction import POINT

    w = prompting
    road_id, sky_id = w.classes.by_name("road").id, w.classes.by_name("sky").id
    sky = np.zeros(w.session.shape, bool)
    sky[:400] = True
    _auto_label(w, {"sky": sky})
    w.enter_edit(road_id)
    assert w.prompt.tool == POINT and w.prompts_box.isEnabled()
    assert w.text_row.isHidden()

    zoom = w.view.zoom()
    w._on_click(QPointF(300.4, 200.2))
    assert w.prompt.prompts.points == [(300.4, 200.2, 1)]
    kind, first_token, args = w.worker.jobs[-1]
    assert kind == "track" and args["points"] == [[300.4, 200.2, 1]]
    w._on_double_click(QPointF(300.4 + 5 / zoom, 200.2))  # 5 screen px: the point
    assert w.prompt.prompts.points == [(300.4, 200.2, 0)]
    assert not w.prompt.prompts.is_ready() and w.prompt.preview is None
    w._on_click(QPointF(300.4 + 15 / zoom, 200.2))  # 15 screen px: a new point
    assert len(w.prompt.prompts.points) == 2
    assert len(w.prompt_layer.point_items) == 2

    shape = w.session.shape
    stale = _candidates(shape, [(0, 9, 0, 9)] * 3)
    _deliver(w, "track", stale, token=first_token)  # an older request: dropped
    assert w.prompt.preview is None
    _deliver(
        w,
        "track",
        _candidates(
            shape, [(150, 250, 250, 350), (100, 300, 200, 400), (0, 500, 0, 600)]
        ),
    )
    assert w.prompt.preview.index == 1  # the best predicted IoU
    assert w.preview_label.text() == "Candidate 2 of 3 (Up/Down)"
    assert w.item_count.text() == "1 candidate left"
    assert len(w.view.canvas.outline_items) == 1
    assert not w.prompt_layer.fill_item.pixmap().isNull()
    w.cycle_preview(+1)
    w.cycle_preview(+1)
    w.cycle_preview(-1)
    assert w.prompt.preview.index == 2

    w.decide_items("accept")
    op = w.session.ops[-1]
    assert (op.type, op.label, op.data["action"], op.data["candidate"]) == (
        "track",
        "road",
        "add",
        2,
    )
    assert [point[2] for point in op.data["points"]] == [0, 1]
    assert op.data["points"][0] == [300.4, 200.2, 0] and op.data["box"] is None
    layers = w.session.layers
    assert layers.mask(road_id)[450, 550] and not layers.mask(sky_id)[300, 300]
    assert not w.prompt.has_state() and w.review_box.isHidden()
    assert w.prompt_layer.fill_item.pixmap().isNull() and not w.prompt_layer.point_items

    # undo keeps a prompt preview (it does not depend on the masks)
    w._on_click(QPointF(1000, 300))
    _deliver(w, "track", _candidates(shape, [(280, 320, 980, 1020)] * 3))
    w.undo()
    assert w.prompt.preview is not None and layers.is_empty(road_id)
    w._on_escape()
    assert not w.prompt.has_state() and w.mode == Mode.EDIT
    w._on_escape()
    assert w.mode == Mode.OVERVIEW


def test_box_exemplar_objects_and_remove(prompting, monkeypatch):
    from types import SimpleNamespace

    from src.ui.interaction import BOX

    w = prompting
    road_id = w.classes.by_name("road").id
    road = np.zeros(w.session.shape, bool)
    road[600:900, :] = True
    _auto_label(w, {"road": road})
    w.enter_edit(road_id)

    # Point tool: right-drag still selects pieces
    w._on_box(QRectF(0, 500, 1920, 500))
    assert len(w._selected) == 1 and w.prompt.prompts.box is None
    w._on_escape()

    w.set_tool(BOX)
    assert "Right-drag" in w.tool_hint.text()
    w._on_box(QRectF(100, 100, 200, 150))
    assert w.prompt.prompts.box == (100, 100, 300, 250) and not w._selected
    assert w.worker.jobs[-1][2]["box"] == [100, 100, 300, 250]
    assert w.prompt_layer.box_item.isVisible()
    w._on_box(QRectF(0, 1000, 1920, 80))  # inside the ignored-artifact band only
    assert w.prompt.prompts.box == (100, 100, 300, 250)
    assert "ignored" in w.statusBar().currentMessage()

    # right-click inside the box (nothing else there): Find similar
    _pick(monkeypatch, _choose("exemplar"))
    w._on_context(QPointF(150, 150), QPoint())
    kind, _, args = w.worker.jobs[-1]
    assert kind == "detect" and args["box"] == [100, 100, 300, 250]
    instances = np.zeros((3, *w.session.shape), bool)
    instances[0, 120:200, 120:200] = True
    instances[1, 650:700, 500:600] = True  # on road
    instances[2, 300:350, 1500:1600] = True
    semantic = np.zeros(w.session.shape, np.float32)
    _deliver(w, "detect", SimpleNamespace(instances=instances, semantic=semantic))
    assert w.preview_label.text() == "Objects: 3 objects\nUp/Down: Region"
    assert w.item_count.text() == "3 objects left"
    assert w.accept_btn.text() == "Accept all"

    # right-click an object on road: Remove from road (an exemplar op)
    actions = []

    def remove(found):
        actions.extend(a.data() for a in found)
        return _choose("remove")(found)

    _pick(monkeypatch, remove)
    w._on_context(QPointF(550, 675), QPoint())
    assert ("assign", road_id) not in actions  # no Change class for prompt objects
    op = w.session.ops[-1]
    assert (op.type, op.data["action"], op.data["variant"]) == (
        "exemplar",
        "remove",
        "objects",
    )
    assert op.data["box"] == [100, 100, 300, 250]
    assert not w.session.layers.mask(road_id)[675, 550]
    assert len(w.prompt.preview.areas) == 2

    # one selected object, then Accept (1); Reject all ends the preview, no op
    w.set_tool("point")
    w._on_box(QRectF(1400, 250, 300, 150))
    assert w.accept_btn.text() == "Accept (1)"
    w.decide_items("accept")
    assert w.session.layers.mask(road_id)[320, 1550] and len(w.session.ops) == 3
    w.decide_items("reject")
    assert w.prompt.preview is None and len(w.session.ops) == 3
    assert not w.prompt.prompts.points and w.prompt.prompts.box is None


def test_text_prompt_and_typing_keeps_shortcuts_away(prompting, monkeypatch):
    from types import SimpleNamespace

    from PyQt5.QtTest import QTest

    from src.ui.interaction import TEXT_TOOL

    w = prompting
    road_id = w.classes.by_name("road").id
    w.show()
    w.activateWindow()
    w.enter_edit(road_id)
    w._on_click(QPointF(500, 500))  # a point, then the text query clears it
    w.set_tool(TEXT_TOOL)
    assert not w.text_row.isHidden()
    w.text_field.setFocus()
    QTest.keyClicks(w.text_field, "n 3")  # N, space and a class number
    assert w.text_field.text() == "n 3" and w.edit_class_id == road_id
    w.text_field.setText("tree trunk")
    w.run_text()
    kind, _, args = w.worker.jobs[-1]
    assert kind == "detect" and args["text"] == "tree trunk"
    assert not w.prompt.prompts.points
    empty = np.zeros((0, *w.session.shape), bool)
    semantic = np.zeros(w.session.shape, np.float32)
    semantic[100:200, 100:300] = 0.9
    _deliver(w, "detect", SimpleNamespace(instances=empty, semantic=semantic))
    assert w.preview_label.text() == "Region: 1 object\nUp/Down: Objects"
    w.decide_items("accept")
    op = w.session.ops[-1]
    assert (op.type, op.data["prompt"], op.data["variant"]) == (
        "text",
        "tree trunk",
        "region",
    )

    _deliver(w, "detect", SimpleNamespace(instances=empty, semantic=semantic * 0))
    assert w.prompt.preview is None  # stale token anyway
    w.run_text()
    _deliver(w, "detect", SimpleNamespace(instances=empty, semantic=semantic * 0))
    assert w.prompt.preview is None and "Nothing found" in (
        w.statusBar().currentMessage()
    )
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a))
    w._on_job_failed("detect", w.prompt.token - 1, "old")
    w._on_job_failed("detect", w.prompt.token, "boom")
    assert len(warnings) == 1


def test_prompts_need_the_model_and_visible_pixels(window):
    w = window
    w.enter_edit(w.classes.by_name("road").id)
    assert not w.prompts_box.isEnabled()
    w._on_click(QPointF(500, 500))
    assert not w.prompt.prompts.points
    w.worker, w.model_ready = _RecordingWorker(), True
    w._on_click(QPointF(500, 1070))  # in the ignored-artifact band
    assert not w.prompt.prompts.points and "ignored" in (w.statusBar().currentMessage())
    # Fill holes drops the prompts and returns to the Point tool
    w.set_tool("box")
    w._on_box(QRectF(10, 10, 100, 100))
    w.preview_holes()
    assert w.prompt.tool == "point" and not w.prompt.has_state()
