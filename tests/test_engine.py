"""SAM3 engine tests. The real-model test needs assets/sam3 (skipped otherwise).

Transformers is the reference: the engine's outputs must match the stock
transformers pipeline (the only change is the shared backbone pass).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.core.dataset import load_rgb  # noqa: E402
from src.core.ignore_artifact import EdgeBand  # noqa: E402
from src.model.sam3_engine import (  # noqa: E402
    MIN_REPORTED_VRAM_FRACTION,
    ClassPrompt,
    ModelLoadError,
    Sam3Engine,
    check_model_dir,
    compose_scores,
)

REPO = Path(__file__).resolve().parent.parent
WEIGHTS = REPO / "assets" / "sam3"
needs_weights = pytest.mark.skipif(
    not (WEIGHTS / "model.safetensors").is_file(), reason="SAM3 weights not present"
)


# SAMAT imports PyQt5 before torch. On Windows, torch 2.9.* - 2.14.* this fail
# with "OSError: [WinError 1114] A dynamic link library (DLL) initialization
# routine failed"; a fresh interpreter reproduces the real import order.
IMPORT_ORDER_CHECK = (
    "from PyQt5.QtWidgets import QApplication; import torch; "
    "print(torch.__version__); print(torch.cuda.is_available())"
)


def test_torch_imports_after_pyqt5():
    done = subprocess.run(
        [sys.executable, "-c", IMPORT_ORDER_CHECK],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr


def test_missing_or_incomplete_weights_give_friendly_error(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        check_model_dir(tmp_path / "nope")
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ModelLoadError, match="incomplete"):
        check_model_dir(tmp_path)
    for f in ("model.safetensors", "processor_config.json", "tokenizer.json"):
        (tmp_path / f).write_text("garbage")
    with pytest.raises(ModelLoadError, match="could not be loaded"):
        Sam3Engine(tmp_path, force_device="cpu").load()


def test_vram_fraction_accepts_real_6gb_cards_only():
    rtx_2060_reported_gib = 5934 / 1024  # CUDA total of a 6 GB RTX 2060
    assert rtx_2060_reported_gib >= 6 * MIN_REPORTED_VRAM_FRACTION
    four_gb_card_gib = 4.0
    assert four_gb_card_gib < 6 * MIN_REPORTED_VRAM_FRACTION


def test_compose_scores_highest_class_wins():
    scores = torch.tensor([[[0.9, 0.6, 0.1, 0.7]], [[0.2, 0.8, 0.3, 0.7]]])
    masks = compose_scores(scores, (1, 4))
    assert masks[:, 0].tolist() == [
        [True, False, False, True],  # a tie goes to the first class
        [False, True, False, False],  # third pixel: no class reaches 0.5
    ]
    upscaled = compose_scores(torch.rand(3, 8, 8), (50, 70))
    assert upscaled.shape == (3, 50, 70) and upscaled.sum(0).max() == 1


@pytest.fixture(scope="module")
def engine():
    eng = Sam3Engine(WEIGHTS, 6)
    eng.load()
    return eng


@needs_weights
def test_engine_matches_stock_transformers(engine):
    eng = engine
    assert eng.tracker.vision_encoder.backbone is eng.detector.vision_encoder.backbone
    assert next(eng.detector.text_encoder.parameters()).device.type == "cpu"
    rgb = load_rgb(REPO / "example_dataset/images/000003_exif.jpg")
    h, w = rgb.shape[:2]
    eng.encode("x", rgb)
    dev = eng.device

    with torch.inference_mode():
        # tracker embeddings == Sam3TrackerModel.get_image_embeddings
        pv = eng.tracker_processor(images=rgb, return_tensors="pt")["pixel_values"]
        stock_embeddings = eng.tracker.get_image_embeddings(pv.to(dev))
        for a, b in zip(stock_embeddings, eng._embeddings["x"].tracker, strict=True):
            assert torch.allclose(a, b, atol=1e-5)

        # detector: stock end-to-end call (pixels + text in, post-processed out)
        inputs = eng.detector_processor(images=rgb, text="road", return_tensors="pt")
        eng.detector.text_encoder.to(dev)
        eng.detector.text_projection.to(dev)
        stock_output = eng.detector(**inputs.to(dev))
        eng.detector.text_encoder.to("cpu")
        eng.detector.text_projection.to("cpu")
        stock_masks = (
            eng.detector_processor.post_process_instance_segmentation(
                stock_output, threshold=0.4, mask_threshold=0.5, target_sizes=[(h, w)]
            )[0]["masks"]
            .bool()
            .cpu()
            .numpy()
        )

        # tracker: stock end-to-end call
        prompt = eng.tracker_processor(
            images=rgb,
            input_points=[[[[960.0, 800.0]]]],
            input_labels=[[[1]]],
            return_tensors="pt",
        ).to(dev)
        stock_track = eng.tracker(**prompt, multimask_output=True)
        stock_track_masks = (
            eng.tracker_processor.post_process_masks(
                stock_track.pred_masks.cpu(), prompt["original_sizes"].cpu()
            )[0]
            .reshape(-1, h, w)
            .numpy()
        )

    ours = eng.detect("x", text="road", det_threshold=0.4, mask_threshold=0.5)
    assert ours.instances.shape == stock_masks.shape and len(ours.instances) >= 1
    assert _disagreement(ours.instances, stock_masks) < 1e-4
    assert ours.semantic.shape == (h, w) and 0 <= ours.semantic.min() <= 1

    track = eng.track("x", points=[(960, 800, 1)])
    assert track.masks.shape == (3, h, w) and track.iou.shape == (3,)
    assert _disagreement(track.masks, stock_track_masks) < 1e-4

    exemplar = eng.detect("x", box=[700, 0, 1000, 300])
    assert exemplar.instances.shape[1:] == (h, w)
    assert eng.detect("x", text="road", det_threshold=1.0).instances.shape == (0, h, w)


@needs_weights
@pytest.mark.parametrize(
    ("rules", "crop"),
    [
        ([EdgeBand("bottom", 135)], (0, 0, 1920, 945)),
        ([EdgeBand("top", 100), EdgeBand("left", 200)], (200, 100, 1920, 1080)),
    ],
)
def test_ignore_region_is_cropped_and_padded_back(engine, monkeypatch, rules, crop):
    rgb = load_rgb(REPO / "example_dataset/images/000003_exif.jpg")
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = crop
    classes = [
        ClassPrompt("road", ["road", "forest path"]),
        ClassPrompt("sky", ["sky"]),
    ]

    def outputs(key, dx, dy):
        auto = engine.auto_label(key, classes)
        found = engine.detect(key, text="road")
        exemplar = engine.detect(key, box=[700 - dx, 120 - dy, 1000 - dx, 400 - dy])
        track = engine.track(
            key,
            points=[(960 - dx, 800 - dy, 1)],
            box=[800 - dx, 600 - dy, 1200 - dx, 900 - dy],
        )
        return [np.stack(list(auto.values()))] + [
            found.instances,
            found.semantic,
            exemplar.instances,
            track.masks,
        ]

    monkeypatch.setattr(engine, "ignore_artifact_rules", [])
    engine.encode(f"cropped by hand {crop}", rgb[y1:y2, x1:x2].copy())
    expected = outputs(f"cropped by hand {crop}", x1, y1)
    monkeypatch.setattr(engine, "ignore_artifact_rules", rules)
    engine.encode(f"cropped by the engine {crop}", rgb)
    for ours, reference in zip(
        outputs(f"cropped by the engine {crop}", 0, 0), expected, strict=True
    ):
        assert ours.shape[-2:] == (height, width)
        outside = np.ones((height, width), bool)
        outside[y1:y2, x1:x2] = False
        assert not ours[..., outside].any()
        assert np.array_equal(ours[..., y1:y2, x1:x2], reference)
    assert expected[0].any() and expected[-1].any()
    monkeypatch.setattr(engine, "ignore_artifact_rules", [EdgeBand("top", height)])
    with pytest.raises(ValueError, match="whole image"):
        engine.encode("all ignored", rgb)


@needs_weights
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_out_of_memory_moves_the_encodings_to_the_cpu(monkeypatch):
    eng = Sam3Engine(WEIGHTS, 6)
    eng.load()
    if eng.device.type != "cuda":
        pytest.skip("the GPU is too small")
    rgb = load_rgb(REPO / "example_dataset/images/000003_exif.jpg")
    eng.encode("current", rgb)
    eng.encode("prefetched next", rgb[:, ::-1].copy())
    on_gpu = eng.detect("current", text="road")

    def no_encoding(_rgb):
        raise AssertionError("an encoded image was encoded again")

    detect_once = eng._detect

    def out_of_memory_on_gpu(*args):
        if eng.device.type == "cuda":
            raise torch.OutOfMemoryError("simulated")
        return detect_once(*args)

    monkeypatch.setattr(eng, "_encode", no_encoding)
    monkeypatch.setattr(eng, "_detect", out_of_memory_on_gpu)
    on_cpu = eng.detect("current", text="road")
    assert eng.device.type == "cpu" and eng.has_image("prefetched next")
    assert on_cpu.instances.shape == on_gpu.instances.shape
    assert _disagreement(on_cpu.instances, on_gpu.instances) < 1e-3
    assert eng.track("current", points=[(960, 800, 1)]).masks.any()


def _disagreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of pixels where two mask stacks differ (float noise only)."""
    return float(np.mean(a != b))
