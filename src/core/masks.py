"""Mask helpers: Objects / Region variants and 8-connected components."""

from __future__ import annotations

import cv2
import numpy as np


def component_at(mask: np.ndarray, x: int, y: int) -> np.ndarray | None:
    """Select the connected component under a pixel.

    Args:
        mask: H x W bool mask.
        x: Pixel column.
        y: Pixel row.

    Returns:
        Bool mask of the component containing ``(x, y)``, or None if the pixel
        is outside the image or not set.
    """
    height, width = mask.shape
    if not (0 <= x < width and 0 <= y < height) or not mask[y, x]:
        return None
    labels, _ = components(mask)
    return labels == labels[y, x]


def components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label the 8-connected components of a mask.

    Args:
        mask: H x W bool mask.

    Returns:
        ``(labels, count)``: an int32 label image (0 = background) and the
        number of components.
    """
    count, labels = cv2.connectedComponents(
        mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )
    return labels, count - 1


def component_sizes(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Label the 8-connected components of a mask and measure them.

    Args:
        mask: H x W bool mask.

    Returns:
        ``(labels, areas)``: an int32 label image (0 = background) and the pixel
        count of each label (``areas[0]`` is the background).
    """
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
    )
    return labels, stats[:, cv2.CC_STAT_AREA]


def objects_mask(instances: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """Objects variant: the union of thresholded instance masks.

    Args:
        instances: N x H x W bool masks, possibly empty or None.
        shape: ``(height, width)`` used when there are no instances.

    Returns:
        H x W bool mask.
    """
    if instances is None or len(instances) == 0:
        return np.zeros(shape, bool)
    return np.asarray(instances, bool).any(axis=0)


def region_mask(semantic: np.ndarray, threshold: float) -> np.ndarray:
    """Region variant: the thresholded semantic probability map.

    Args:
        semantic: H x W probabilities in ``[0, 1]``.
        threshold: Minimum probability.

    Returns:
        H x W bool mask.
    """
    return semantic >= threshold


def representative_point(mask: np.ndarray) -> tuple[int, int]:
    """Find the most interior pixel of a mask (always inside it).

    Args:
        mask: H x W bool mask with at least one set pixel.

    Returns:
        ``(x, y)`` of the pixel farthest from the mask border.
    """
    padded = np.pad(mask.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
    return int(x), int(y)


def bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box of the set pixels.

    Args:
        mask: H x W bool mask.

    Returns:
        ``(x1, y1, x2, y2)`` with exclusive ``x2``/``y2``, or None if empty.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
