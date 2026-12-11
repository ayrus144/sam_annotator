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
from src.core import cleanup
from src.core.dataset import Dataset, load_rgb
from src.core.io import Metadata, ensure_classes_copy, save_label_png, write_json
from src.core.layers import ConflictError, LabelLayers
from src.core.session import CleanupLimits, ImageSession, SessionError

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
    assert cfg.auto_resolve_below == 50
    assert parse_config({}, CLASSES).auto_resolve_below == 50  # default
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
        {"conflicts": {"auto_resolve_below": -1}},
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
    assert layers.add(1, m, 1) == 50  # rows 10..14 only
    assert not layers.mask(1)[15:].any()
    m2 = np.zeros_like(m)
    m2[12:14, 5:15] = True
    layers.add(2, m2, 2)
    blobs, n = layers.conflict_blobs()
    assert n == 1 and (blobs > 0).sum() == 10
    with pytest.raises(ConflictError):
        layers.compose()
    layers.remove(1, blobs > 0)
    out = layers.compose()
    assert out.dtype == np.uint8 and set(np.unique(out)) == {0, 1, 2, 255}
    assert (out[15:] == 255).all()
    assert layers.op_ids(2) == [2]


def test_resolve_small_conflicts_goes_to_largest_local_piece():
    layers = LabelLayers(40, 60, [1, 2, 3], strip_px=0)
    one, two, three = (np.zeros((40, 60), bool) for _ in range(3))
    one[0:20, 0:30] = True  # 600 px piece
    two[18:22, 28:32] = True  # 16 px piece: its 4 px overlap goes to class 1
    one[35:38, 45:52] = True  # 21 px piece of class 1 ...
    three[30:40, 50:60] = True  # ... inside class 3's 112 px piece: goes to 3
    three[35:38, 45:52] = True
    one[0:10, 40:50] = True  # a 100 px conflict: above the limit, stays
    two[0:10, 40:50] = True
    for class_id, mask in ((1, one), (2, two), (3, three)):
        layers.add(class_id, mask, 1)
    assert layers.resolve_small_conflicts(0) == 0  # off
    assert layers.conflict_blobs()[1] == 3
    assert layers.resolve_small_conflicts(50) == 2
    assert layers.mask(1)[19, 29] and not layers.mask(2)[19, 29]
    assert layers.mask(3)[36, 46] and not layers.mask(1)[35:38, 45:52].any()
    assert layers.mask(2)[18, 31]  # outside the conflict: untouched
    assert layers.conflict_blobs()[1] == 1  # only the 100 px conflict is left


# ---------------------------------------------------------------------- cleanup
def _composed(h=60, w=80, strip=10):
    c = np.zeros((h, w), np.uint8)
    c[h - strip :] = 255
    s = np.zeros((h, w), bool)
    s[h - strip :] = True
    return c, s


def test_cleanup_reassign_remove_fill():
    c, s = _composed()
    c[5:40, 5:60] = 1  # big label 1
    c[10:13, 10:13] = 2  # small speck of 2 inside 1 -> reassign to 1
    c[20:22, 20:22] = 0  # small hole inside 1 -> fill with 1
    c[45:47, 70:72] = 3  # small isolated speck on background -> remove
    c[0:2, 0:2] = 2  # small, touches the edge -> remove (never enclosed)
    items = cleanup.suggest(c, s, min_area=50, fill_holes_below=50)
    kinds = sorted((it.kind, it.from_id, it.to_id, it.area) for it in items)
    assert kinds == [
        ("fill_hole", 0, 1, 4),
        ("reassign", 2, 1, 9),
        ("remove_small", 2, 0, 4),
        ("remove_small", 3, 0, 4),
    ]
    for it in items:
        assert it.contains(*it.point)


def test_cleanup_ignores_holes_touching_strip_and_mixed_rings():
    c, s = _composed()
    c[30:50, 0:80] = 1
    c[48:50, 30:33] = 0  # hole touching the strip -> not filled
    c[5:20, 5:20] = 1
    c[5:20, 20:35] = 2
    c[10:12, 19:21] = 0  # hole between 1 and 2 -> not filled
    items = cleanup.suggest(c, s, min_area=10, fill_holes_below=50)
    assert not [it for it in items if it.kind == "fill_hole"]


# ---------------------------------------------------------------------- io
def test_label_png_is_palette_mode(tmp_path):
    c, _ = _composed()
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
    write_json(p, {"version": 1, "images": {}})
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


def test_session_flow_and_restart(dataset):
    md = Metadata.load(dataset.metadata_path)
    s = ImageSession.open(dataset, md, CLASSES, "000003_exif", strip_px=135)
    h, w = s.shape
    road = np.zeros((h, w), bool)
    road[500:, :] = True
    sky = np.zeros((h, w), bool)
    sky[:300, :] = True
    sky[290:520, 100:200] = True  # overlaps road -> conflict
    sky[700:705, 700:705] = True  # speck inside road -> reassign
    s.auto_label({"road": road, "sky": sky})
    blobs, n = s.conflicts()
    assert n == 2  # the bar overlap and the speck
    with pytest.raises(SessionError):
        s.start_completion(CleanupLimits(200, 200))
    for i in range(1, n + 1):
        s.resolve(blobs == i, "road" if i == 1 else "sky")
    assert s.conflicts()[1] == 0
    s.save()

    # "restart": everything comes back from .samat + metadata.json
    md2 = Metadata.load(dataset.metadata_path)
    s2 = ImageSession.open(dataset, md2, CLASSES, "000003_exif", strip_px=135)
    assert [o.type for o in s2.ops] == ["auto_label", "resolve", "resolve"]
    for cid in s.layers.class_ids:
        assert np.array_equal(s.layers.maps[cid], s2.layers.maps[cid])

    items = s2.start_completion(CleanupLimits(200, 200))
    assert any(it.kind == "reassign" for it in items)
    with pytest.raises(SessionError):
        s2.finish_completion()
    for it in items:
        s2.decide(it, "accept")
    out = s2.finish_completion()
    lab = np.array(Image.open(out))
    assert lab.shape == (h, w) and (lab[h - 135 :] == 255).all()
    assert lab[702, 702] == CLASSES.by_name("road").id
    rec = json.loads(dataset.metadata_path.read_text())["images"]["000003_exif"]
    assert rec["status"] == "complete"
    assert [o["type"] for o in rec["ops"]][-1] == "cleanup"
    assert rec["labels"]["road"]["ops"][0] == 1

    # overview piece actions
    sky_id, road_id, snow_id = (CLASSES.by_name(n).id for n in ("sky", "road", "snow"))
    piece = s2.layers.mask(sky_id)
    s2.relabel_component(piece, sky_id, snow_id)
    assert not s2.layers.mask(sky_id).any() and s2.layers.mask(snow_id)[10, 10]
    relabel = s2.ops.ops[-1]
    assert relabel.type == "relabel" and relabel.data["from_label"] == "sky"
    assert s2.layers.maps[snow_id][10, 10] == relabel.seq
    with pytest.raises(ValueError):
        s2.relabel_component(piece, snow_id, snow_id)
    s2.discard_component(s2.layers.mask(snow_id), snow_id)
    assert not s2.layers.mask(snow_id).any() and s2.ops.ops[-1].type == "discard"
    labels = s2._record()["labels"]
    assert relabel.seq in labels["sky"]["ops"] and relabel.seq in labels["snow"]["ops"]
    assert s2.layers.mask(road_id).any()  # other classes untouched

    # editing again -> in progress
    s2.set_incomplete("pole", True)
    s2.save()
    rec = json.loads(dataset.metadata_path.read_text())["images"]["000003_exif"]
    assert rec["status"] == "in_progress" and rec["incomplete_labels"] == ["pole"]
