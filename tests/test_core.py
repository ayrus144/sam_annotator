"""Headless tests for src/core, src/classes.py and src/config.py (no Qt, no model)."""

import json
import multiprocessing as mp
import os
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.classes import ClassSet
from src.config import ConfigError, load_config, parse_config, resource_path
from src.core.cleanup import (
    HOLE,
    SLIVER,
    SPECK,
    connected_areas,
    enclosed_holes,
    small_areas,
)
from src.core.dataset import Dataset, image_phash, image_size, load_rgb
from src.core.history import History, MaskDiff
from src.core.io import (
    Metadata,
    ensure_classes_copy,
    load_image_state,
    save_image_state,
    save_label_png,
    write_json,
)
from src.core.layers import ConflictError, LabelLayers
from src.core.ops import Op
from src.core.session import ImageSession, SessionError

REPO = Path(__file__).resolve().parent.parent
CLASSES = ClassSet.load(REPO / "assets/configs/classes.json")


# ------------------------------------------------------------------ classes / config
def test_classes_palette_and_shortcuts():
    pal = CLASSES.palette()
    assert len(pal) == 768
    assert tuple(pal[3:6]) == CLASSES.by_id(1).rgb
    assert tuple(pal[765:768]) == (128, 128, 128)
    assert CLASSES.by_shortcut("0").id == 10
    assert CLASSES.by_id(11).shortcut is None


def test_config_loads_and_falls_back():
    cfg = load_config(CLASSES)
    assert set(cfg.classes) == set(CLASSES.names)
    assert cfg.strip_px == 135
    assert cfg.small_area_below == 200
    assert parse_config({}, CLASSES).small_area_below == 200  # default
    raw = {"classes": {"pole": {"prompts": ["post"], "det_threshold": 0.3}}}
    cfg = parse_config(raw, CLASSES)
    assert cfg.classes["pole"].det_threshold == 0.3
    assert cfg.classes["tree_trunk"].prompts == [
        "tree trunk"
    ]  # fallback: name with spaces
    assert cfg.classes["tree_trunk"].det_threshold == 0.4


@pytest.mark.parametrize(
    "raw",
    [
        {"classes": {"unknown_class": {}}},
        {"classes": {"pole": {"prompts": []}}},
        {"defaults": {"det_threshold": 1.5}},
        {"ignore": {"bottom_strip_px": 1.5}},
        {"cleanup": {"small_area_below": -1}},
        {"conflicts": {}},
        {"bogus": {}},
    ],
)
def test_config_rejects_invalid(raw):
    with pytest.raises(ConfigError):
        parse_config(raw, CLASSES)


# ---------------------------------------------------------------------- dataset
def test_exif_rotated_jpeg_is_upright():
    ds = Dataset(REPO / "example_dataset")
    stems = [e.stem for e in ds.entries]
    assert stems[:3] == ["000001", "000002", "000003_exif"]
    rgb = load_rgb(ds.entries[2].path)
    ref = load_rgb(ds.entries[1].path)  # 000003_exif.jpg was made from 000002.png
    assert rgb.shape == ref.shape == (1080, 1920, 3)
    assert image_size(ds.entries[2].path) == (1080, 1920)  # from the header only
    assert np.abs(rgb.astype(int) - ref.astype(int)).mean() < 6  # JPEG loss only


def test_dataset_extensions_case_insensitive(tmp_path):
    (tmp_path / "images").mkdir()
    for n in ["a.JPG", "b.Png", "c.jpeg", "d.txt"]:
        Image.new("RGB", (4, 4)).save(
            tmp_path / "images" / n, format="PNG" if "png" in n.lower() else "JPEG"
        ) if not n.endswith(".txt") else (tmp_path / "images" / n).write_text("x")
    assert [e.stem for e in Dataset(tmp_path).entries] == ["a", "b", "c"]


# ---------------------------------------------------------------------- layers
def test_layers_strip_conflicts_compose():
    layers = LabelLayers(20, 30, [1, 2], strip_px=5)
    m = np.zeros((20, 30), bool)
    m[10:20, 0:10] = True  # reaches into the strip
    layers.add(1, m)
    assert layers.area(1) == 50 and not layers.mask(1)[15:].any()  # rows 10..14
    m2 = np.zeros_like(m)
    m2[12:14, 5:15] = True
    layers.add(2, m2)
    overlap = layers.conflict_mask()
    (conflict,) = connected_areas(overlap)
    assert conflict.area == overlap.sum() == 10
    assert conflict.contains(5, 12) and not conflict.contains(10, 12)
    with pytest.raises(ConflictError):
        layers.compose()
    layers.assign(overlap, 2)  # exclusive: class 1 loses the overlap
    out = layers.compose()
    assert out.dtype == np.uint8 and set(np.unique(out)) == {0, 1, 2, 255}
    assert (out[15:] == 255).all() and layers.classes_at(6, 12) == [2]


# ---------------------------------------------------------------------- small areas
def _layers(h=60, w=80, strip=10):
    return LabelLayers(h, w, [1, 2, 3], strip_px=strip)


def _box(y1, y2, x1, x2, shape=(60, 80)):
    mask = np.zeros(shape, bool)
    mask[y1:y2, x1:x2] = True
    return mask


def _summary(layers, max_area=50):
    return sorted(
        (a.kind, a.class_ids, a.target_id, a.auto, a.area)
        for a in small_areas(layers, max_area)
    )


def test_small_areas_three_cases():
    layers = _layers()
    layers.add(1, _box(5, 40, 5, 60))  # big class 1
    layers.assign(_box(10, 13, 10, 13), 2)  # speck of 2 inside 1: case 2
    layers.remove(1, _box(20, 22, 20, 22))  # hole inside 1: case 2
    layers.add(3, _box(45, 47, 70, 72))  # isolated speck: case 1 (cleared)
    layers.add(2, _box(30, 33, 58, 63))  # at 1's edge: a sliver (1 and 2 around
    # it: case 3); the rest of the piece joins it, so it is no speck yet
    layers.add(3, _box(0, 2, 70, 72))  # speck on the image edge: still case 1
    assert _summary(layers) == [
        (HOLE, (), 1, True, 4),
        (SLIVER, (1, 2), 1, False, 6),
        (SPECK, (2,), 1, True, 9),
        (SPECK, (3,), 0, True, 4),
        (SPECK, (3,), 0, True, 4),
    ]
    assert small_areas(layers, 0) == []


def test_small_areas_open_rings_and_largest_piece():
    layers = _layers()
    layers.add(1, _box(30, 50, 0, 80))
    layers.remove(1, _box(48, 50, 30, 33))  # hole touching the strip and 1: case 2
    layers.add(1, _box(5, 20, 5, 20))
    layers.add(2, _box(5, 20, 20, 35))
    layers.remove(1, _box(10, 12, 19, 20))  # hole between 1 and 2
    layers.remove(2, _box(10, 12, 20, 21))
    holes = [a for a in small_areas(layers, 50) if a.kind == HOLE]
    assert [(a.target_id, a.auto) for a in holes] == [(1, False), (1, True)]
    one, two = _layers(40, 60, 0), None
    one.add(1, _box(0, 20, 0, 30, (40, 60)))  # 600 px piece of 1
    one.add(2, _box(18, 22, 28, 32, (40, 60)))  # 16 px piece of 2 overlapping it
    sliver = next(a for a in small_areas(one, 50) if a.kind == SLIVER)
    assert sliver.class_ids == (1, 2) and sliver.target_id == 1 and not sliver.auto
    assert two is None


def test_enclosed_holes():
    layers = _layers(60, 80, strip=10)
    layers.add(1, _box(5, 60, 0, 60))  # reaches the left edge and the strip
    layers.remove(1, _box(10, 20, 10, 20))  # a hole ...
    layers.add(1, _box(14, 16, 14, 16))  # ... around an island
    layers.remove(1, _box(20, 22, 20, 22))  # touches that hole diagonally only
    layers.remove(1, _box(30, 35, 0, 5))  # open at the image edge
    layers.remove(1, _box(45, 50, 30, 35))  # open at the ignore strip
    layers.add(2, _box(12, 13, 12, 13))  # other classes do not matter
    assert [hole.area for hole in enclosed_holes(layers, 1)] == [96, 4]
    assert enclosed_holes(layers, 3) == []


def test_session_small_areas_ops_and_rejects(dataset):
    s = _session(dataset)
    h, w = s.shape
    road = np.zeros((h, w), bool)
    road[500:900, :] = True
    sky = np.zeros((h, w), bool)
    sky[:300, :] = True
    sky[700:705, 700:705] = True  # speck inside road: a sliver enclosed by road
    snow = np.zeros((h, w), bool)
    snow[300:495, 0:300] = True
    sky[495:503, 100:110] = True  # between snow and road: a sliver of road and
    # sky (a suggestion); its speck above joins it, so it comes up only later
    s.auto_label({"road": road, "sky": sky, "snow": snow})
    assert s.cleanup_auto() == 1
    assert [op.type for op in s.ops] == ["auto_label", "cleanup_auto"]
    assert not s.layers.mask(CLASSES.by_name("sky").id)[702, 702]
    pending = s.suggestions
    assert [(a.kind, a.target_id) for a in pending] == [(SLIVER, 1)]
    with pytest.raises(SessionError):
        s.complete()
    assert s.decide(pending, "reject") == 1
    assert s.suggestions == [] and s.ops[-1].type == "cleanup_reject"
    assert s.layers.cleanup_rejects[500, 105]
    with pytest.raises(SessionError, match="Other conflicts left: 1"):
        s.complete()  # the rejected sliver is still a conflict
    s.undo()
    assert len(s.suggestions) == 1 and not s.layers.cleanup_rejects.any()
    s.decide(s.suggestions, "accept")
    assert not s.conflicts and s.ops[-1].type == "cleanup_accept"
    # the speck is free now: it touches snow and road, so it is a suggestion
    assert [(a.kind, a.target_id) for a in s.suggestions] == [(SPECK, 1)]


# ---------------------------------------------------------------------- io
def test_label_png_is_palette_mode(tmp_path):
    c = np.zeros((60, 80), np.uint8)
    c[50:] = 255
    c[0:10, 0:10] = 3
    p = tmp_path / "labels" / "x.png"
    save_label_png(p, c, CLASSES.palette())
    im = Image.open(p)
    assert im.mode == "P" and im.size == (80, 60)
    arr = np.array(im)
    assert set(np.unique(arr)) <= set(range(len(CLASSES) + 1)) | {255}
    assert tuple(im.convert("RGB").getpixel((0, 0))) == CLASSES.by_id(3).rgb
    assert not list(p.parent.glob(".*.tmp"))


def _writer(path, n):
    big = {"images": {str(i): {"ops": list(range(200))} for i in range(n)}}
    while True:
        write_json(path, big)


def test_metadata_survives_kill_mid_write(tmp_path):
    p = tmp_path / "metadata.json"
    write_json(p, {"images": {}})
    for _ in range(5):
        proc = mp.get_context("fork").Process(target=_writer, args=(p, 3000))
        proc.start()
        time.sleep(0.15)
        os.kill(proc.pid, signal.SIGKILL)
        proc.join()
        json.loads(p.read_text())  # always a complete document


def test_classes_copy(tmp_path):
    dst = tmp_path / "classes.json"
    ensure_classes_copy(resource_path("assets/configs/classes.json"), dst)
    assert dst.read_bytes() == (REPO / "assets/configs/classes.json").read_bytes()


# ------------------------------------------------------------------ session flow
@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "ds"
    shutil.copytree(REPO / "example_dataset" / "images", root / "images")
    return Dataset(root)


def _session(dataset, stem="000003_exif"):
    md = Metadata.load(dataset.metadata_path)
    return ImageSession.open(dataset, md, CLASSES, stem, 135, small_area_below=200)


def _masks(session):
    return {k: v.copy() for k, v in session._named_masks().items()}


def _equal(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def test_history_undo_redo_exact():
    masks = {"a": np.zeros((10, 10), bool), "b": np.zeros((10, 10), bool)}
    masks["a"][2:5, 2:5] = True
    history, states = History(), [{k: v.copy() for k, v in masks.items()}]

    def commit(edit):
        diff = MaskDiff.record(masks, (0, 0, 10, 10), edit)
        history.push(Op(history.next_seq, "assign", "b"), diff)
        states.append({k: v.copy() for k, v in masks.items()})
        return diff

    diff = commit(lambda: masks["b"].__setitem__((slice(3, 7), slice(3, 7)), True))
    assert diff.box == (3, 3, 7, 7) and set(diff.added) == {"b"}
    commit(lambda: masks["a"].__setitem__((slice(0, 10), slice(0, 10)), False))
    assert MaskDiff.record(masks, (0, 0, 10, 10), lambda: None).box is None
    history.undo(masks)
    assert _equal(masks, states[1])
    history.undo(masks)
    assert _equal(masks, states[0]) and history.undo(masks) is None
    history.redo(masks)
    assert _equal(masks, states[1]) and len(history) == 1
    commit(lambda: masks["a"].__setitem__((0, 0), True))  # drops the redo tail
    assert history.redo(masks) is None and [op.seq for op in history.ops] == [1, 2]


def test_session_flow_and_restart(dataset):
    s = _session(dataset)
    h, w = s.shape
    road = np.zeros((h, w), bool)
    road[500:, :] = True
    sky = np.zeros((h, w), bool)
    sky[:300, :] = True
    sky[290:520, 100:200] = True  # overlaps road -> a large conflict
    s.auto_label({"road": road, "sky": sky})
    states = [_masks(s)]
    assert len(s.conflicts) == 1
    with pytest.raises(SessionError, match="resolve first: 1"):
        s.complete()
    assert len(s.ops) == 1  # nothing is cleaned up while large conflicts remain
    s.assign(s.union(s.conflicts), CLASSES.by_name("road").id)
    states.append(_masks(s))
    sky_id, snow_id = CLASSES.by_name("sky").id, CLASSES.by_name("snow").id
    s.assign(s.layers.mask(sky_id).copy(), snow_id)  # "Change class" of a piece
    states.append(_masks(s))
    s.discard(s.layers.mask(snow_id).copy(), snow_id)
    assert [op.type for op in s.ops] == ["auto_label", "assign", "assign", "discard"]
    assert [op.label for op in s.ops] == ["*", "road", "snow", "snow"]
    s.undo()
    assert _equal(_masks(s), states[-1])
    s.save()
    rec = json.loads(dataset.metadata_path.read_text())["images"]["000003_exif"]
    assert rec["op_count"] == 3 and rec["classes"] == ["road", "snow"]
    assert rec["image_phash"] == s.phash and "ops" not in rec

    # the npz holds every op and its mask change; replay equals the snapshot
    entries, current = load_image_state(dataset.state_path("000003_exif"))
    assert [op.to_json()["type"] for op, _ in entries] == ["auto_label", "assign"] + [
        "assign"
    ]
    names = {name for _, diff in entries for name in (*diff.added, *diff.removed)}
    replay = {name: np.zeros((h, w), bool) for name in names | set(current)}
    for _, diff in entries:
        diff.apply(replay)
    assert _equal({k: v for k, v in replay.items() if v.any()}, current)
    raw = np.load(dataset.state_path("000003_exif"))
    ops = json.loads(raw["ops"].item())
    assert ops[1] == {
        "seq": 2,
        "type": "assign",
        "label": "road",
        "bbox": ops[1]["bbox"],
    }
    assert raw["op000002/remove/sky"].any()

    # "restart": undo reaches back past the restart to the first op
    s2 = _session(dataset)
    assert _equal(_masks(s2), states[2])
    s2.undo()
    s2.undo()
    assert _equal(_masks(s2), states[0])
    s2.redo()
    assert _equal(_masks(s2), states[1])

    out = s2.complete()
    lab = np.array(Image.open(out))
    assert lab.shape == (h, w) and (lab[h - 135 :] == 255).all()
    assert lab[400, 150] == sky_id and lab[510, 150] == CLASSES.by_name("road").id
    rec = json.loads(dataset.metadata_path.read_text())["images"]["000003_exif"]
    assert rec["status"] == "complete" and rec["op_count"] == 2

    # editing again -> in progress
    s2.set_incomplete("pole", True)
    s2.save()
    rec = json.loads(dataset.metadata_path.read_text())["images"]["000003_exif"]
    assert rec["status"] == "in_progress" and rec["incomplete_labels"] == ["pole"]


def test_reset_when_image_changes_or_file_is_corrupt(dataset):
    s = _session(dataset, "000001")
    s.auto_label({"road": np.ones(s.shape, bool)})
    s.save()
    path = dataset.image_path("000001")
    Image.open(path).save(path, optimize=True)  # re-encoded: same pixels
    assert not _session(dataset, "000001").reset_reason
    shutil.copy(dataset.image_path("000002"), path)  # another picture
    changed = _session(dataset, "000001")
    assert "changed on disk" in changed.reset_reason and len(changed.history) == 0
    changed.save()  # nothing to keep: the record and npz go away
    assert not dataset.state_path("000001").exists()
    assert Metadata.load(dataset.metadata_path).image("000001") is None
    dataset.state_path("000001").write_bytes(b"not an npz")
    assert "could not be read" in _session(dataset, "000001").reset_reason


def test_phash_is_stable_and_distinct():
    ds = Dataset(REPO / "example_dataset")
    hashes = [image_phash(load_rgb(e.path)) for e in ds.entries]
    assert all(len(h) == 16 for h in hashes) and hashes[0] != hashes[1]
    assert hashes[1] == hashes[2]  # 000003_exif is 000002 rotated back upright


def _npz_writer(path):
    big = {"current/road": np.random.default_rng(0).random((900, 900)) > 0.5}
    while True:
        save_image_state(path, [], big)


def test_image_state_survives_kill_mid_write(tmp_path):
    p = tmp_path / "x.npz"
    save_image_state(p, [], {})
    for _ in range(3):
        proc = mp.get_context("fork").Process(target=_npz_writer, args=(p,))
        proc.start()
        time.sleep(0.3)
        os.kill(proc.pid, signal.SIGKILL)
        proc.join()
        load_image_state(p)  # always a complete file
