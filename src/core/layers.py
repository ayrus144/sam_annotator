"""Per-class provenance layers.

Each class has an ``H x W uint16`` map: 0 = absent, k = seq of the op that last
added the pixel. Layers may overlap; an overlap is a conflict. The ignore strip
(bottom rows) never holds label pixels and is 255 in the composed map.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..classes import IGNORE_VALUE
from .masks import components

ARRAY_PREFIX = "layer__"


class ConflictError(RuntimeError):
    """Layers overlap where a single label per pixel is required."""


class LabelLayers:
    """One provenance map per class for one image.

    Args:
        height: Image height.
        width: Image width.
        class_ids: Ids of the classes to hold layers for.
        strip_px: Height of the ignore strip at the bottom.
    """

    def __init__(
        self, height: int, width: int, class_ids: Iterable[int], strip_px: int
    ):
        self.height, self.width = height, width
        self.strip_px = strip_px
        self.strip = strip_mask(height, width, strip_px)
        self.maps: dict[int, np.ndarray] = {
            class_id: np.zeros((height, width), np.uint16) for class_id in class_ids
        }

    # ------------------------------------------------------------------ queries
    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)``."""
        return self.height, self.width

    @property
    def class_ids(self) -> list[int]:
        """Ids of the classes with a layer."""
        return list(self.maps)

    def mask(self, class_id: int) -> np.ndarray:
        """Bool mask of the pixels in a class's layer."""
        return self.maps[class_id] > 0

    def area(self, class_id: int) -> int:
        """Number of pixels in a class's layer."""
        return int(np.count_nonzero(self.maps[class_id]))

    def is_empty(self, class_id: int | None = None) -> bool:
        """True if the layer (or every layer, when ``class_id`` is None) is empty."""
        class_ids = self.maps if class_id is None else [class_id]
        return not any(self.maps[i].any() for i in class_ids)

    def op_ids(self, class_id: int) -> list[int]:
        """Seqs of the ops that still own pixels of a class's layer."""
        return [int(seq) for seq in np.unique(self.maps[class_id]) if seq]

    def count(self) -> np.ndarray:
        """Number of layers covering each pixel, as H x W uint8."""
        counts = np.zeros(self.shape, np.uint8)
        for layer in self.maps.values():
            counts += layer > 0
        return counts

    def conflict_mask(self) -> np.ndarray:
        """Bool mask of the pixels covered by two or more layers."""
        return self.count() >= 2

    def conflict_blobs(self) -> tuple[np.ndarray, int]:
        """8-connected conflict areas: ``(int32 label image, number of blobs)``."""
        return components(self.conflict_mask())

    def classes_in(self, region: np.ndarray) -> list[int]:
        """Ids of the classes with at least one pixel inside ``region``."""
        return [cid for cid, layer in self.maps.items() if (layer[region] > 0).any()]

    def compose(self, allow_conflicts: bool = False) -> np.ndarray:
        """Flatten the layers into one label map.

        Args:
            allow_conflicts: For display only: overlapping pixels take the
                higher class id instead of raising.

        Returns:
            H x W uint8: 0 unlabelled, class ids, 255 in the ignore strip.

        Raises:
            ConflictError: If layers overlap and ``allow_conflicts`` is False.
        """
        if not allow_conflicts and self.conflict_mask().any():
            raise ConflictError("Unresolved conflicts")
        composed = np.zeros(self.shape, np.uint8)
        for class_id in sorted(self.maps):
            composed[self.maps[class_id] > 0] = class_id
        composed[self.strip] = IGNORE_VALUE
        return composed

    # ------------------------------------------------------------------ edits
    def add(self, class_id: int, mask: np.ndarray, op_seq: int) -> int:
        """Union ``mask`` (minus the strip) into a layer.

        Args:
            class_id: Target class.
            mask: H x W bool mask.
            op_seq: Provenance value for the pixels.

        Returns:
            Number of pixels that were not in the layer before.
        """
        allowed = mask & ~self.strip
        layer = self.maps[class_id]
        added = int(np.count_nonzero(allowed & (layer == 0)))
        layer[allowed] = op_seq
        return added

    def remove(self, class_id: int, mask: np.ndarray) -> int:
        """Remove ``mask`` from a layer.

        Args:
            class_id: Target class.
            mask: H x W bool mask.

        Returns:
            Number of pixels removed.
        """
        layer = self.maps[class_id]
        removed = int(np.count_nonzero(mask & (layer > 0)))
        layer[mask] = 0
        return removed

    def replace(self, class_id: int, mask: np.ndarray, op_seq: int) -> None:
        """Set a layer to exactly ``mask`` (minus the strip), owned by ``op_seq``."""
        self.maps[class_id][:] = 0
        self.add(class_id, mask, op_seq)

    def clear(self) -> None:
        """Empty every layer."""
        for layer in self.maps.values():
            layer[:] = 0

    # ------------------------------------------------------------------ persistence
    def to_arrays(self, names: dict[int, str]) -> dict[str, np.ndarray]:
        """Name the layers for saving.

        Args:
            names: Class name by id.

        Returns:
            ``{"layer__<name>": map}`` for every class.
        """
        return {
            f"{ARRAY_PREFIX}{names[cid]}": layer for cid, layer in self.maps.items()
        }

    @classmethod
    def from_arrays(
        cls,
        arrays: dict[str, np.ndarray],
        ids: dict[str, int],
        strip_px: int,
        shape: tuple[int, int],
    ) -> LabelLayers:
        """Rebuild layers from ``to_arrays`` output.

        Layers of classes no longer in ``ids`` are dropped; pixels in the strip
        are cleared.

        Args:
            arrays: Saved arrays (other keys are ignored).
            ids: Class id by name.
            strip_px: Height of the ignore strip.
            shape: Expected ``(height, width)``.

        Returns:
            The layers.

        Raises:
            ValueError: If a saved layer has the wrong shape.
        """
        layers = cls(shape[0], shape[1], ids.values(), strip_px)
        for key, array in arrays.items():
            name = key.removeprefix(ARRAY_PREFIX)
            if name == key or name not in ids:
                continue
            if array.shape != shape:
                raise ValueError(
                    f"layer {name} has shape {array.shape}, expected {shape}"
                )
            layer = array.astype(np.uint16, copy=True)
            layer[layers.strip] = 0
            layers.maps[ids[name]] = layer
        return layers


def strip_mask(height: int, width: int, strip_px: int) -> np.ndarray:
    """Bool mask of the bottom ``strip_px`` rows.

    Args:
        height: Image height.
        width: Image width.
        strip_px: Strip height (0 for none).

    Returns:
        H x W bool mask.
    """
    mask = np.zeros((height, width), bool)
    if strip_px > 0:
        mask[max(0, height - strip_px) :, :] = True
    return mask
