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
from src.model.sam3_engine import (  # noqa: E402
    MIN_REPORTED_VRAM_FRACTION,
    ModelLoadError,
    Sam3Engine,
    check_model_dir,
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


def _disagreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of pixels where two mask stacks differ (float noise only)."""
    return float(np.mean(a != b))
