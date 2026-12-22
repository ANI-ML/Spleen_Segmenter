"""Compare one MONAI mask with one radiologist mask."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from spleen_segmenter.images import grid_offset_mm, read_mask, same_grid


@dataclass(frozen=True, slots=True)
class Metrics:
    """Agreement for one case. NaN marks a measure that is undefined for that case."""

    iou: float
    dice: float
    precision: float
    recall: float
    hd95_mm: float
    assd_mm: float
    radiologist_ml: float
    monai_ml: float
    volume_error_percent: float


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else float("nan")


def _crop_to_masks(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Crop both masks to the box that holds them, plus a one-voxel empty border.

    No mask voxel is lost, so every metric is unchanged but far faster to compute.
    """
    box = ndimage.find_objects((first | second).astype(np.uint8))
    if not box:
        return first, second
    return np.pad(first[box[0]], 1), np.pad(second[box[0]], 1)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask)


def _surface_distances(
    first: np.ndarray, second: np.ndarray, spacing_mm: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Distance in mm from each surface voxel to the other surface, in both directions."""
    first_surface, second_surface = _surface(first), _surface(second)
    to_first = ndimage.distance_transform_edt(~first_surface, sampling=spacing_mm)
    to_second = ndimage.distance_transform_edt(~second_surface, sampling=spacing_mm)
    return to_second[first_surface], to_first[second_surface]


def binary_metrics(
    radiologist: np.ndarray, monai: np.ndarray, spacing_mm: tuple[float, ...]
) -> Metrics:
    """Overlap, surface-distance, and volume agreement between two boolean masks.

    - HD95 is the larger of the two directed 95th-percentile surface distances, as in
      MONAI's ``compute_hausdorff_distance(percentile=95)``.
    - ASSD is the mean of all surface distances, both directions together.
    - Surface distances need two surfaces, so they are NaN when either mask is empty.
    - If both masks are empty there is nothing to overlap: IoU and Dice are NaN.
    """
    if radiologist.shape != monai.shape or radiologist.ndim != 3:
        raise ValueError("Masks must be 3D arrays of the same shape")
    radiologist, monai = _crop_to_masks(radiologist, monai)
    n_radiologist = np.count_nonzero(radiologist)
    n_monai = np.count_nonzero(monai)
    n_both = np.count_nonzero(radiologist & monai)

    hd95 = assd = float("nan")
    if n_radiologist and n_monai:
        outward, inward = _surface_distances(radiologist, monai, spacing_mm)
        hd95 = float(max(np.percentile(outward, 95), np.percentile(inward, 95)))
        assd = float(np.concatenate((outward, inward)).mean())

    voxel_ml = float(np.prod(spacing_mm)) / 1000.0
    return Metrics(
        iou=_ratio(n_both, n_radiologist + n_monai - n_both),
        dice=_ratio(2 * n_both, n_radiologist + n_monai),
        precision=_ratio(n_both, n_monai),
        recall=_ratio(n_both, n_radiologist),
        hd95_mm=hd95,
        assd_mm=assd,
        radiologist_ml=n_radiologist * voxel_ml,
        monai_ml=n_monai * voxel_ml,
        volume_error_percent=100 * _ratio(n_monai - n_radiologist, n_radiologist),
    )


def evaluate_case(radiologist_path: str | Path, monai_path: str | Path) -> Metrics:
    """Load two mask files, check that they share a voxel grid, and compare them."""
    radiologist_image, monai_image = nib.load(radiologist_path), nib.load(monai_path)
    if not same_grid(radiologist_image, monai_image):
        raise ValueError(
            f"Geometry mismatch: radiologist mask {radiologist_image.shape} and MONAI mask "
            f"{monai_image.shape} are {grid_offset_mm(radiologist_image, monai_image):.2f} mm "
            "apart (inf = different shapes)"
        )
    return binary_metrics(
        read_mask(radiologist_path),
        read_mask(monai_path),
        nib.affines.voxel_sizes(radiologist_image.affine),
    )
