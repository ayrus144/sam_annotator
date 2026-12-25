"""SAM3 inference engine: every torch/transformers call of the app lives here.

Two transformers models are used:

* ``Sam3Model`` (the detector): text and exemplar-box prompts -> instance masks
  and a semantic map.
* ``Sam3TrackerModel``: point/box prompts -> 3 candidate masks.

Both load from the fp32 HF folder (``assets/sam3``) fully offline. The checkpoint
stores one ViT backbone (``detector_model.vision_encoder.backbone``) used by both
models, and a separate neck for each (``detector_model.vision_encoder.neck`` and
``tracker_neck``). Transformers loads the backbone into each model, so the tracker
is made to reference the detector's copy: one backbone in memory, and one backbone
pass per image whose output feeds both necks.

Outputs match the HF transformers pipeline (the reference); only the shared
 pass is done here. Transformers 5.24 differs from the original SAM3 repo
(facebookresearch/sam3) in three places, noted where they occur:
``_tracker_embeddings``, ``_detect`` and ``_track``.

Coordinates in and out are original-image pixels, ``(x, y)``, and boxes are
``[x1, y1, x2, y2]``; conversion to the processors' formats happens only here.
The models see only the bounding box of the pixels outside the ignored-artifact
region (see ``core/ignore_artifact.py``): the image is cropped to it before
encoding, prompts are shifted into it, and every returned mask is padded back to
the original image size (empty outside the box). Ignored-artifact pixels inside
the box are removed by the caller.
"""

from __future__ import annotations

import gc
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.nn.functional import interpolate
from transformers import (
    Sam3Model,
    Sam3Processor,
    Sam3TrackerModel,
    Sam3TrackerProcessor,
)
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput

from ..config import model_dir_problem
from ..core.ignore_artifact import IgnoreArtifactRule, build_ignore_artifact_mask
from ..core.masks import bbox

MODEL_ID = "facebook/sam3"
# Sam3Processor's text prompt for box-only queries (same as the HF transformers SAM3).
EXEMPLAR_TEXT = "visual"
# The driver reserves part of the memory, so CUDA reports less than the label:
# about 2-6% on consumer cards (RTX 2060 6 GB: 5.79 GiB, RTX 2080 Ti 11 GB:
# 10.75 GiB) and up to about 8% with ECC. A card passes ``min_vram_gb`` when it
# reports at least this fraction of it.
MIN_REPORTED_VRAM_FRACTION = 0.9
PROMPT_INPUT_KEYS = ("input_points", "input_labels", "input_boxes")


class ModelLoadError(RuntimeError):
    """The weights folder is missing, incomplete or unreadable."""


@dataclass
class DetectResult:
    """Output of a detector query.

    Attributes:
        instances: N x H x W bool masks of the instances above the threshold.
        semantic: H x W float32 probability map (sigmoid of ``semantic_seg``).
    """

    instances: np.ndarray
    semantic: np.ndarray


@dataclass
class TrackResult:
    """Output of a tracker query.

    Attributes:
        masks: 3 x H x W bool candidate masks.
        iou: Predicted IoU per candidate (for ordering only).
    """

    masks: np.ndarray
    iou: np.ndarray


@dataclass
class ClassPrompt:
    """Auto-label settings for one class.

    Attributes:
        name: Class name.
        prompts: Text prompts; a pixel's class score is the highest of theirs.
    """

    name: str
    prompts: list[str]


@dataclass
class DeviceInfo:
    """Where and how the model runs; recorded in ``metadata.json``.

    Attributes:
        device: ``cuda`` or ``cpu``.
        dtype: Weight dtype.
        name: GPU name, if any.
        total_gb: GPU memory, if any.
        note: Message for the user (e.g. why the CPU is used).
        timings: Named durations in seconds.
        model_id: Hugging Face id of the weights.
        transformers: transformers version.
    """

    device: str
    dtype: str = "float32"
    name: str = ""
    total_gb: float = 0.0
    note: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    model_id: str = MODEL_ID
    transformers: str = transformers.__version__


@dataclass
class _Embedding:
    """Cached image features for both models.

    Attributes:
        size: ``(height, width)`` of the encoded crop.
        detector: Detector features.
        tracker: Tracker features.
        crop: ``(x1, y1, x2, y2)`` of the crop in the full image.
        full_size: ``(height, width)`` of the full image.
    """

    size: tuple[int, int]
    detector: Sam3VisionEncoderOutput
    tracker: list[torch.Tensor]
    crop: tuple[int, int, int, int]
    full_size: tuple[int, int]

    def to_crop(self, x: float, y: float) -> tuple[float, float]:
        """Image coordinates -> crop coordinates."""
        return x - self.crop[0], y - self.crop[1]

    def box_to_crop(self, box: Sequence[float]) -> list[float]:
        """An image box ``[x1, y1, x2, y2]`` in crop coordinates, clipped to it."""
        height, width = self.size
        x1, y1 = self.to_crop(box[0], box[1])
        x2, y2 = self.to_crop(box[2], box[3])
        return [
            float(np.clip(x1, 0, width)),
            float(np.clip(y1, 0, height)),
            float(np.clip(x2, 0, width)),
            float(np.clip(y2, 0, height)),
        ]

    def paste(self, masks: np.ndarray) -> np.ndarray:
        """Pad ``(..., h, w)`` crop masks or maps to the full image (zeros)."""
        x1, y1, x2, y2 = self.crop
        height, width = self.full_size
        padding = [(0, 0)] * (masks.ndim - 2) + [(y1, height - y2), (x1, width - x2)]
        return np.pad(masks, padding)

    def cpu(self) -> _Embedding:
        """A copy of the features on the CPU."""
        features = self.detector
        return _Embedding(
            self.size,
            Sam3VisionEncoderOutput(
                last_hidden_state=features.last_hidden_state.cpu(),
                fpn_hidden_states=tuple(m.cpu() for m in features.fpn_hidden_states),
                fpn_position_encoding=tuple(
                    m.cpu() for m in features.fpn_position_encoding
                ),
            ),
            [m.cpu() for m in self.tracker],
            self.crop,
            self.full_size,
        )


class Sam3Engine:
    """SAM3 detector and tracker sharing one backbone.

    Not thread-safe: call it from one worker thread only.

    Args:
        model_dir: Folder with the HF weights.
        min_vram_gb: GPUs with less memory are not used.
        force_device: ``"cpu"`` to never use the GPU.
        max_cached_images: Number of encoded images kept (LRU).
        ignore_artifact_rules: The ignore-artifact rules; the models see only the
            bounding box of the pixels outside them, and masks are empty outside
            that box.
    """

    def __init__(
        self,
        model_dir: Path,
        min_vram_gb: float = 6,
        force_device: str | None = None,
        max_cached_images: int = 2,
        ignore_artifact_rules: Sequence[IgnoreArtifactRule] = (),
    ):
        self.model_dir = Path(model_dir)
        self.min_vram_gb = min_vram_gb
        self.force_device = force_device
        self.max_cached_images = max_cached_images
        self.ignore_artifact_rules = list(ignore_artifact_rules)
        self.info = DeviceInfo("cpu")
        self.detector: Sam3Model | None = None
        self.tracker: Sam3TrackerModel | None = None
        self.detector_processor: Sam3Processor | None = None
        self.tracker_processor: Sam3TrackerProcessor | None = None
        self.on_notice: Callable[[str], None] | None = None
        self._text_cache: dict[
            str, tuple[BaseModelOutputWithPooling, torch.Tensor]
        ] = {}
        self._embeddings: OrderedDict[str, _Embedding] = OrderedDict()

    @property
    def device(self) -> torch.device:
        """The torch device the models run on."""
        return torch.device(self.info.device)

    # ------------------------------------------------------------------ loading
    def load(self) -> DeviceInfo:
        """Load both models offline and place them on the chosen device.

        Returns:
            The device info, with ``timings["load_s"]``.

        Raises:
            ModelLoadError: If the weights are missing or cannot be loaded.
        """
        check_model_dir(self.model_dir)
        start = time.perf_counter()
        info = choose_device(self.min_vram_gb, self.force_device)
        try:
            self.detector_processor, self.tracker_processor, detector, tracker = (
                _load_models(self.model_dir)
            )
        except Exception as exc:  # corrupt or partial files, wrong versions...
            raise ModelLoadError(
                f"The SAM3 model could not be loaded from\n{self.model_dir}\n\n{exc}"
            ) from exc
        tracker.vision_encoder.backbone = detector.vision_encoder.backbone
        gc.collect()
        self.detector, self.tracker = detector, tracker
        self.info = info
        self._place_on_device()
        self.info.timings["load_s"] = time.perf_counter() - start
        return self.info

    def _place_on_device(self) -> None:
        """Move the models to ``device``, keeping the text encoder on the CPU.

        Text features are cached, so the text encoder is rarely needed; keeping
        it on the CPU saves about 1.4 GB of VRAM.
        """
        self.detector.to(self.device)
        self.tracker.to(self.device)
        self.detector.text_encoder.to("cpu")
        self.detector.text_projection.to("cpu")
        self._free_cuda_cache()

    def _run(self, function, *args, **kwargs):
        """Run ``function``; on CUDA OOM fall back to the CPU and retry once."""
        try:
            return function(*args, **kwargs)
        except torch.OutOfMemoryError as exc:
            if self.device.type != "cuda":
                raise
            self._fall_back_to_cpu(type(exc).__name__)
            return function(*args, **kwargs)

    def _fall_back_to_cpu(self, reason: str) -> None:
        """Move everything to the CPU, the encoded images included."""
        for key, embedding in self._embeddings.items():
            self._embeddings[key] = embedding.cpu()
        self._text_cache = {
            prompt: (
                BaseModelOutputWithPooling(pooler_output=features.pooler_output.cpu()),
                attention_mask.cpu(),
            )
            for prompt, (features, attention_mask) in self._text_cache.items()
        }
        self.info = DeviceInfo(
            "cpu",
            name=self.info.name,
            total_gb=self.info.total_gb,
            note=f"Out of GPU memory ({reason}): switched to the CPU for this session.",
            timings=self.info.timings,
        )
        self._place_on_device()
        gc.collect()
        torch.cuda.empty_cache()
        if self.on_notice:
            self.on_notice(self.info.note)

    def _free_cuda_cache(self) -> None:
        """Return cached CUDA blocks to the driver (no-op on the CPU)."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ text
    @torch.inference_mode()
    def prepare_texts(self, prompts: Sequence[str]) -> None:
        """Compute and cache the text features of ``prompts`` (on the CPU).

        Args:
            prompts: Text prompts; already cached ones are skipped.
        """
        for prompt in dict.fromkeys(prompts):
            if prompt in self._text_cache:
                continue
            tokens = self.detector_processor(text=prompt, return_tensors="pt")
            features = self.detector.get_text_features(
                input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"]
            )
            # Sam3Model.forward only reads ``text_embeds.pooler_output``.
            pooled = BaseModelOutputWithPooling(
                pooler_output=features.pooler_output.to(self.device)
            )
            self._text_cache[prompt] = (
                pooled,
                tokens["attention_mask"].to(self.device),
            )

    def _text(self, prompt: str) -> tuple[BaseModelOutputWithPooling, torch.Tensor]:
        """Cached ``(features, attention_mask)`` of a prompt."""
        self.prepare_texts([prompt])
        return self._text_cache[prompt]

    # ------------------------------------------------------------------ images
    def has_image(self, key: str) -> bool:
        """True if the image ``key`` is encoded."""
        return key in self._embeddings

    def encode(self, key: str, rgb: np.ndarray) -> None:
        """Encode an image once and cache it under ``key`` (LRU).

        Args:
            key: Cache key, usually the image stem.
            rgb: H x W x 3 uint8 image.

        Raises:
            ValueError: If the ignored-artifact region covers the whole image.
        """
        if key in self._embeddings:
            self._embeddings.move_to_end(key)
            return
        self._embeddings[key] = self._run(self._encode, rgb)
        while len(self._embeddings) > self.max_cached_images:
            self._embeddings.popitem(last=False)
            self._free_cuda_cache()

    @torch.inference_mode()
    def _encode(self, rgb: np.ndarray) -> _Embedding:
        """Crop to the visible box, run the shared backbone once, then both necks."""
        full_size = rgb.shape[:2]
        crop = bbox(~build_ignore_artifact_mask(self.ignore_artifact_rules, *full_size))
        if crop is None:
            raise ValueError("The ignored-artifact region covers the whole image")
        x1, y1, x2, y2 = crop
        rgb = rgb[y1:y2, x1:x2]
        pixel_values = self.detector_processor(images=rgb, return_tensors="pt")[
            "pixel_values"
        ].to(self.device)
        vision = self.detector.vision_encoder
        hidden = vision.backbone(pixel_values).last_hidden_state  # (1, h*w, C)
        patch = vision.config.backbone_config.patch_size
        grid_h, grid_w = (
            pixel_values.shape[-2] // patch,
            pixel_values.shape[-1] // patch,
        )
        spatial = hidden.view(1, grid_h, grid_w, -1).permute(0, 3, 1, 2)
        fpn, position = vision.neck(spatial)
        detector_features = Sam3VisionEncoderOutput(
            last_hidden_state=hidden,
            fpn_hidden_states=fpn,
            fpn_position_encoding=position,
        )
        return _Embedding(
            rgb.shape[:2],
            detector_features,
            self._tracker_embeddings(spatial),
            crop,
            full_size,
        )

    def _tracker_embeddings(self, spatial: torch.Tensor) -> list[torch.Tensor]:
        """``Sam3TrackerModel.get_image_embeddings``, from backbone features.

        The neck returns 4 levels (288, 144, 72, 36); the tracker uses the first
        3 (``backbone_feature_sizes``) and ``zip`` drops the 36x36 level after
        ``no_memory_embedding`` was added to it, exactly as transformers does.
        """
        tracker = self.tracker
        fpn, _ = tracker.vision_encoder.neck(spatial)
        maps = list(fpn)
        maps[0] = tracker.mask_decoder.conv_s0(maps[0])
        maps[1] = tracker.mask_decoder.conv_s1(maps[1])
        maps = [m.flatten(2).permute(2, 0, 1) for m in maps]
        # TODO: differs from the original SAM3, which drops the 36x36 level first
        # (scalp=1) and adds no_mem_embed to the 72x72 level
        # (sam1_task_predictor.set_image), so here the embedding is lost.
        # Transformers is the reference; revisit when upgrading it.
        maps[-1] = maps[-1] + tracker.no_memory_embedding
        sizes = tracker.backbone_feature_sizes
        return [
            m.permute(1, 2, 0).view(1, -1, *size)
            for m, size in zip(maps[: len(sizes)], sizes, strict=True)
        ]

    def _embedding(self, key: str) -> _Embedding:
        """The cached features of ``key``; KeyError if not encoded."""
        try:
            return self._embeddings[key]
        except KeyError:
            raise KeyError(f"image {key!r} is not encoded") from None

    # ------------------------------------------------------------------ detector
    def auto_label(
        self,
        key: str,
        classes: Sequence[ClassPrompt],
        progress: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Label every pixel with the class that scores highest there.

        Scores come from the semantic head, which rates every pixel for a
        prompt, so large areas without clear instances (ground, foliage) are
        labelled too. The masks are disjoint (see ``compose_scores``).

        Args:
            key: An encoded image.
            classes: Per-class prompts.
            progress: Called as ``progress(index, total, class_name)``.

        Returns:
            H x W bool mask by class name.

        Raises:
            KeyError: If the image is not encoded.
        """
        self.prepare_texts([p for c in classes for p in c.prompts])
        class_scores = []
        for index, class_prompt in enumerate(classes):
            if progress:
                progress(index, len(classes), class_prompt.name)
            prompt_scores = [
                self._run(self._semantic_scores, key, prompt)
                for prompt in class_prompt.prompts
            ]
            class_scores.append(torch.stack(prompt_scores).amax(0))
        embedding = self._embedding(key)
        masks = compose_scores(torch.stack(class_scores), embedding.size)
        return {
            class_prompt.name: embedding.paste(mask)
            for class_prompt, mask in zip(classes, masks, strict=True)
        }

    @torch.inference_mode()
    def _semantic_scores(self, key: str, prompt: str) -> torch.Tensor:
        """Low-res ``(h, w)`` probability map of a text prompt, on the CPU."""
        output = self._detector_output(self._embedding(key), prompt)
        return output.semantic_seg[0, 0].float().sigmoid().cpu()

    def _detector_output(self, embedding: _Embedding, text: str, **box_inputs):
        """Raw detector output for a text prompt and optional box inputs."""
        features, attention_mask = self._text(text)
        return self.detector(
            vision_embeds=embedding.detector,
            text_embeds=features,
            attention_mask=attention_mask,
            **box_inputs,
        )

    def detect(
        self,
        key: str,
        text: str | None = None,
        box: Sequence[float] | None = None,
        det_threshold: float = 0.4,
        mask_threshold: float = 0.5,
    ) -> DetectResult:
        """Find all instances matching a text prompt, an exemplar box, or both.

        Args:
            key: An encoded image.
            text: Text prompt.
            box: Exemplar box ``[x1, y1, x2, y2]`` ("find all similar").
            det_threshold: Minimum detection score.
            mask_threshold: Mask probability threshold.

        Returns:
            Instance masks and the semantic probability map.

        Raises:
            ValueError: If neither ``text`` nor ``box`` is given.
            KeyError: If the image is not encoded.
        """
        if text is None and box is None:
            raise ValueError("detect() needs a text prompt or an exemplar box")
        return self._run(self._detect, key, text, box, det_threshold, mask_threshold)

    @torch.inference_mode()
    def _detect(self, key, text, box, det_threshold, mask_threshold) -> DetectResult:
        """``detect`` without the OOM retry.

        Instance masks come from ``post_process_instance_segmentation``. It
        applies the sigmoid before upscaling; the original SAM3
        (``_forward_grounding``) upscales the logits first, which moves mask
        borders slightly. Transformers is the reference.
        """
        embedding = self._embedding(key)
        height, width = embedding.size
        box_inputs = {} if box is None else self._box_inputs(box, embedding)
        output = self._detector_output(
            embedding, text if text is not None else EXEMPLAR_TEXT, **box_inputs
        )
        result = self.detector_processor.post_process_instance_segmentation(
            output,
            threshold=det_threshold,
            mask_threshold=mask_threshold,
            target_sizes=[(height, width)],
        )[0]
        instances = result["masks"].bool().cpu().numpy().reshape(-1, height, width)
        semantic = interpolate(
            output.semantic_seg[:, :1].float(),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        semantic = semantic[0, 0].sigmoid().cpu().numpy().astype(np.float32)
        return DetectResult(
            instances=embedding.paste(instances), semantic=embedding.paste(semantic)
        )

    def _box_inputs(
        self, box: Sequence[float], embedding: _Embedding
    ) -> dict[str, torch.Tensor]:
        """Detector inputs for one positive exemplar box (image coordinates)."""
        encoded = self.detector_processor(
            original_sizes=[list(embedding.size)],
            input_boxes=[[embedding.box_to_crop(box)]],
            input_boxes_labels=[[1]],
            return_tensors="pt",
        )
        return {
            "input_boxes": encoded["input_boxes"].to(self.device),
            "input_boxes_labels": encoded["input_boxes_labels"].to(self.device),
        }

    # ------------------------------------------------------------------ tracker
    def track(
        self,
        key: str,
        points: Sequence[Sequence[float]] = (),
        box: Sequence[float] | None = None,
    ) -> TrackResult:
        """Segment one object from points and/or a box.

        Args:
            key: An encoded image.
            points: ``[(x, y, label), ...]``, label 1 positive, 0 negative.
            box: Box ``[x1, y1, x2, y2]``.

        Returns:
            Three candidate masks with their predicted IoU.

        Raises:
            ValueError: If neither points nor a box are given.
            KeyError: If the image is not encoded.
        """
        if not points and box is None:
            raise ValueError("track() needs at least one point or a box")
        return self._run(self._track, key, points, box)

    @torch.inference_mode()
    def _track(self, key, points, box) -> TrackResult:
        """``track`` without the OOM retry.

        Masks come from ``post_process_masks`` (upscale, threshold 0). The
        original SAM3 predictor also fills background areas of up to 256
        low-res pixels first (``max_hole_area``); transformers 5.24 does not
        (its ``max_hole_area`` argument is unused). Transformers is the
        reference.
        """
        embedding = self._embedding(key)
        height, width = embedding.size
        request: dict = {"original_sizes": [[height, width]], "return_tensors": "pt"}
        if points:
            request["input_points"] = [
                [[list(embedding.to_crop(float(x), float(y))) for x, y, _ in points]]
            ]
            request["input_labels"] = [[[int(label) for _, _, label in points]]]
        if box is not None:
            request["input_boxes"] = [[embedding.box_to_crop(box)]]
        encoded = self.tracker_processor(**request)
        inputs = {
            k: encoded[k].to(self.device) for k in PROMPT_INPUT_KEYS if k in encoded
        }
        output = self.tracker(
            image_embeddings=embedding.tracker, multimask_output=True, **inputs
        )
        masks = self.tracker_processor.post_process_masks(
            output.pred_masks.cpu(), encoded["original_sizes"]
        )[0]
        return TrackResult(
            masks=embedding.paste(masks.reshape(-1, height, width).bool().numpy()),
            iou=output.iou_scores.reshape(-1).float().cpu().numpy(),
        )


def compose_scores(scores: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """Give every pixel to its highest-scoring class.

    A pixel stays unlabelled where "none of the classes" (1 - the best score, taken
    at low resolution) scores higher, which is where no class reaches about 0.5.

    Args:
        scores: ``(classes, h, w)`` low-res probabilities, on the CPU.
        size: ``(height, width)`` of the result.

    Returns:
        ``(classes, height, width)`` bool masks that do not overlap. On a tie, the
        first class wins.

    Example:
        >>> scores = torch.tensor([[[0.9, 0.6, 0.1]], [[0.2, 0.8, 0.3]]])
        >>> compose_scores(scores, (1, 3)).astype(int).tolist()
        [[[1, 0, 0]], [[0, 1, 0]]]
    """
    none_score = 1 - scores.amax(0, keepdim=True)
    upscaled = interpolate(
        torch.cat([scores, none_score])[None],
        size=size,
        mode="bilinear",
        align_corners=False,
    )[0].numpy()
    class_scores, none_score = upscaled[:-1], upscaled[-1]
    winner = class_scores.argmax(0)
    is_labelled = class_scores.max(0) >= none_score
    return np.stack([(winner == i) & is_labelled for i in range(len(class_scores))])


def _load_models(model_dir: Path):
    """Load both processors and both models from ``model_dir`` (offline, fp32)."""
    detector_processor = Sam3Processor.from_pretrained(model_dir, local_files_only=True)
    tracker_processor = Sam3TrackerProcessor.from_pretrained(
        model_dir, local_files_only=True
    )
    detector = Sam3Model.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True
    ).eval()
    tracker = Sam3TrackerModel.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True
    ).eval()
    return detector_processor, tracker_processor, detector, tracker


def check_model_dir(model_dir: Path) -> None:
    """Check that the weights folder holds every required file.

    Args:
        model_dir: The weights folder.

    Raises:
        ModelLoadError: If the folder or a required file is missing.
    """
    if problem := model_dir_problem(model_dir):
        raise ModelLoadError(problem)


def choose_device(min_vram_gb: float, force: str | None = None) -> DeviceInfo:
    """Pick CUDA when a GPU with at least ``min_vram_gb`` exists, else the CPU.

    Args:
        min_vram_gb: Minimum total GPU memory.
        force: ``"cpu"`` to skip the GPU.

    Returns:
        The chosen device, with a note for the user when it is the CPU.
    """
    if force == "cpu":
        return DeviceInfo("cpu", note="CPU forced")
    if not torch.cuda.is_available():
        return DeviceInfo("cpu", note="No CUDA GPU found: running on the CPU (slower).")
    properties = torch.cuda.get_device_properties(0)
    total_gb = properties.total_memory / 1024**3
    if total_gb >= min_vram_gb * MIN_REPORTED_VRAM_FRACTION:
        return DeviceInfo("cuda", name=properties.name, total_gb=total_gb)
    return DeviceInfo(
        "cpu",
        name=properties.name,
        total_gb=total_gb,
        note=(
            f"GPU {properties.name} has {total_gb:.1f} GB "
            f"(< required {min_vram_gb} GB * {MIN_REPORTED_VRAM_FRACTION}): "
            "running on the CPU (slower)."
        ),
    )
