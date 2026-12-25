"""Ignore-artifact rules: pixels that are never labelled (255 in the label PNG).

Ignore-artifact rules remove what was *added* to the picture and is not part of
the raw scene: edge artifacts, burned-in timestamps, logos, watermarks, mostly
along the sides or in the corners. They are not meant for real objects the camera
captured, large or small (those are labelled, or the class is marked
incomplete); a fixed occluder in the scene, such as a vehicle hood, is a real
object too.

Each rule is one entry of ``ignore_artifact`` in ``annotator.json``, e.g.
``{"rule": "edge_band", "side": "bottom", "px": 135}``. The ignored-artifact
region of an image is the union of its rule masks
(``build_ignore_artifact_mask``). Adding a rule = one class with
``from_config``, ``mask`` and ``to_json``, plus one ``IGNORE_ARTIFACT_RULES``
entry.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

SIDES = ("top", "bottom", "left", "right")


class IgnoreArtifactRuleError(ValueError):
    """An ignore-artifact rule has invalid parameters or does not fit an image."""


class IgnoreArtifactRule(Protocol):
    """What every ignore-artifact rule provides."""

    def mask(self, height: int, width: int) -> np.ndarray:
        """H x W bool mask of the ignored-artifact pixels."""
        ...

    def to_json(self) -> dict[str, Any]:
        """The rule as written in the config."""
        ...


@dataclass(frozen=True)
class EdgeBand:
    """A band of ``px`` pixels along one image edge (e.g. a timestamp strip).

    Attributes:
        side: ``top``, ``bottom``, ``left`` or ``right``.
        px: Band width in pixels (0 = nothing ignored).
    """

    side: str
    px: int

    @classmethod
    def from_config(cls, params: dict[str, Any], folder: Path) -> EdgeBand:
        """Validate ``{"side": ..., "px": ...}``.

        Args:
            params: The rule's parameters (without ``rule``).
            folder: Folder of the config (unused).

        Returns:
            The rule.

        Raises:
            IgnoreArtifactRuleError: On unknown keys or invalid values.
        """
        _check_keys(params, {"side", "px"}, "edge_band")
        side, px = params.get("side"), params.get("px")
        if side not in SIDES:
            raise IgnoreArtifactRuleError(
                f"edge_band side must be one of {SIDES}, got {side!r}"
            )
        if isinstance(px, bool) or not isinstance(px, int) or px < 0:
            raise IgnoreArtifactRuleError(
                f"edge_band px must be an integer >= 0, got {px!r}"
            )
        return cls(side, px)

    def mask(self, height: int, width: int) -> np.ndarray:
        """H x W bool mask of the band."""
        mask = np.zeros((height, width), bool)
        if self.px <= 0:
            return mask
        band = {
            "top": np.s_[: self.px, :],
            "bottom": np.s_[max(0, height - self.px) :, :],
            "left": np.s_[:, : self.px],
            "right": np.s_[:, max(0, width - self.px) :],
        }[self.side]
        mask[band] = True
        return mask

    def to_json(self) -> dict[str, Any]:
        """The rule as written in the config."""
        return {"rule": "edge_band", "side": self.side, "px": self.px}


@dataclass(frozen=True)
class MaskImage:
    """A static mask image for an overlay of fixed position (a logo, a watermark).

    Attributes:
        path: The PNG as written in the config (relative to the config folder).
        pixels: H x W bool mask: True (non-zero in the PNG) = ignored.
    """

    path: str
    pixels: np.ndarray = field(repr=False, compare=False)

    @classmethod
    def from_config(cls, params: dict[str, Any], folder: Path) -> MaskImage:
        """Validate ``{"path": ...}`` and load the image.

        Args:
            params: The rule's parameters (without ``rule``).
            folder: Folder the path is relative to.

        Returns:
            The rule.

        Raises:
            IgnoreArtifactRuleError: On unknown keys, or if the image cannot be read.
        """
        _check_keys(params, {"path"}, "mask_image")
        path = params.get("path")
        if not isinstance(path, str) or not path:
            raise IgnoreArtifactRuleError(
                f"mask_image path must be a file name, got {path!r}"
            )
        try:
            with Image.open(folder / path) as image:
                pixels = np.asarray(image.convert("L")) > 0
        except OSError as exc:
            raise IgnoreArtifactRuleError(
                f"mask_image {path} cannot be read: {exc}"
            ) from exc
        return cls(path, pixels)

    def mask(self, height: int, width: int) -> np.ndarray:
        """The mask image, which must have the image's size.

        Raises:
            IgnoreArtifactRuleError: If the sizes differ.
        """
        if self.pixels.shape != (height, width):
            mask_h, mask_w = self.pixels.shape
            raise IgnoreArtifactRuleError(
                f"The ignore-artifact mask {self.path} is {mask_w} x {mask_h} px, "
                f"but the image is {width} x {height} px."
            )
        return self.pixels.copy()

    def to_json(self) -> dict[str, Any]:
        """The rule as written in the config."""
        return {"rule": "mask_image", "path": self.path}


IGNORE_ARTIFACT_RULES = {"edge_band": EdgeBand, "mask_image": MaskImage}


def parse_rules(raw: Any, folder: Path) -> list[IgnoreArtifactRule]:
    """Validate the ``ignore_artifact`` list of the config.

    Args:
        raw: The parsed ``ignore_artifact`` value.
        folder: Folder that ``mask_image`` paths are relative to.

    Returns:
        The rules, in config order.

    Raises:
        IgnoreArtifactRuleError: If the list or a rule is invalid.
    """
    if not isinstance(raw, list):
        raise IgnoreArtifactRuleError("ignore_artifact must be a list of rules")
    rules = []
    for entry in raw:
        if (
            not isinstance(entry, dict)
            or entry.get("rule") not in IGNORE_ARTIFACT_RULES
        ):
            raise IgnoreArtifactRuleError(
                "Each ignore-artifact rule needs a 'rule' of "
                f"{sorted(IGNORE_ARTIFACT_RULES)}: {entry!r}"
            )
        params = {k: v for k, v in entry.items() if k != "rule"}
        rules.append(IGNORE_ARTIFACT_RULES[entry["rule"]].from_config(params, folder))
    return rules


def build_ignore_artifact_mask(
    rules: Sequence[IgnoreArtifactRule], height: int, width: int
) -> np.ndarray:
    """The ignored-artifact region of an image: the union of the rule masks.

    Args:
        rules: The ignore-artifact rules.
        height: Image height.
        width: Image width.

    Returns:
        H x W bool mask; all False without rules.

    Raises:
        IgnoreArtifactRuleError: If a rule does not fit the image (a mask image size).
    """
    mask = np.zeros((height, width), bool)
    for rule in rules:
        mask |= rule.mask(height, width)
    return mask


def mask_digest(mask: np.ndarray) -> str:
    """Short fingerprint of an ignore-artifact mask, to notice changed rules.

    Args:
        mask: H x W bool mask.

    Returns:
        16 hex characters.
    """
    data = np.packbits(mask).tobytes() + str(mask.shape).encode()
    return hashlib.sha1(data).hexdigest()[:16]


def _check_keys(params: dict[str, Any], allowed: set[str], rule: str) -> None:
    """Reject parameters a rule does not know."""
    if unknown := set(params) - allowed:
        raise IgnoreArtifactRuleError(f"{rule} does not know {sorted(unknown)}")
