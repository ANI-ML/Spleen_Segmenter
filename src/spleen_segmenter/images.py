"""Shared NIfTI helpers: find cases, load volumes, and draw oriented slices.

Every figure and viewer uses these functions, so a dog always appears the same way
round: axial and coronal slices in radiological convention (the patient's right is on
the viewer's left), sagittal slices with anterior on the left.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, io_orientation
from PIL import Image

# Two grids are "the same" when every corner of the volume lands within this distance.
SAME_GRID_TOLERANCE_MM = 0.1
# Series with fewer slices than this are scouts/localizers, not CT volumes.
MIN_SLICES = 16
# Soft-tissue display window: centre and width in HU.
SOFT_TISSUE = (40.0, 400.0)

# The patient axis each plane cuts through, in RAS order (right, anterior, superior).
PLANE_AXIS = {"axial": 2, "coronal": 1, "sagittal": 0}
# Letters at the (left, right, top, bottom) edges of a displayed slice.
PLANE_EDGES = {"axial": "RLAP", "coronal": "RLSI", "sagittal": "APSI"}

RADIOLOGIST_RGB = (0, 217, 0)
MONAI_RGB = (242, 26, 26)
BOTH_RGB = (255, 230, 0)


def nifti_stem(path: str | Path) -> str:
    """File name without ``.nii`` or ``.nii.gz``."""
    name = Path(path).name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    raise ValueError(f"Not a NIfTI filename: {name}")


def list_nifti_cases(directory: str | Path) -> dict[str, Path]:
    """Map case ID (file name without extension) to path, sorted by case ID."""
    cases: dict[str, Path] = {}
    for path in sorted(Path(directory).glob("*.nii*")):
        if path.name.startswith(".") or not path.name.endswith((".nii", ".nii.gz")):
            continue
        case_id = nifti_stem(path)
        if case_id in cases:
            raise ValueError(f"Two files for case {case_id!r}: {cases[case_id]} and {path}")
        cases[case_id] = path
    return cases


def is_volumetric(ct_path: str | Path) -> bool:
    """False for scouts/localizers, which hold only a few slices."""
    shape = nib.load(ct_path).shape
    return len(shape) == 3 and min(shape) >= MIN_SLICES


def grid_offset_mm(first: nib.Nifti1Image, second: nib.Nifti1Image) -> float:
    """Largest distance between matching corners of two images (inf if shapes differ).

    Corners show the error in mm, including tiny spacing errors that add up over
    hundreds of slices and are easy to miss in the raw affine numbers.
    """
    if first.shape != second.shape:
        return float("inf")
    corners = np.array([(*c, 1) for c in product(*((0, n - 1) for n in first.shape[:3]))])
    offsets = corners @ (first.affine - second.affine).T
    return float(np.linalg.norm(offsets[:, :3], axis=1).max())


def same_grid(first: nib.Nifti1Image, second: nib.Nifti1Image) -> bool:
    """True when two images share a shape and every voxel sits in the same place."""
    return grid_offset_mm(first, second) <= SAME_GRID_TOLERANCE_MM


def read_mask(path: str | Path) -> np.ndarray:
    """Load a 0/1 mask as booleans; any other value (including NaN) is an error."""
    data = np.asanyarray(nib.load(path).dataobj)
    if data.ndim != 3:
        raise ValueError(f"{Path(path).name} must be 3D, got shape {data.shape}")
    mask = data == 1
    if np.count_nonzero(data) != np.count_nonzero(mask):
        raise ValueError(f"{Path(path).name} must contain only 0 and 1")
    return mask


def read_hu(path: str | Path) -> np.ndarray:
    """Load a CT in Hounsfield units (float32: half the memory of nibabel's default)."""
    return np.asarray(nib.load(path).dataobj, dtype=np.float32)


def to_ras(volume: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """View a volume with axes ordered right, anterior, superior (nothing is copied)."""
    return apply_orientation(volume, io_orientation(affine))


def ras_spacing(affine: np.ndarray) -> tuple[float, float, float]:
    """Voxel size in mm along the right, anterior, and superior axes."""
    spacing = np.empty(3)
    spacing[io_orientation(affine)[:, 0].astype(int)] = nib.affines.voxel_sizes(affine)
    return tuple(float(v) for v in spacing)


def display_slice(ras_volume: np.ndarray, plane: str, index: int) -> np.ndarray:
    """Cut one slice from a RAS volume, turned the way it should be shown."""
    # Plain indexing gives a view; np.take would copy the whole CT for every slice.
    at_index = (slice(None),) * PLANE_AXIS[plane] + (index,)
    return ras_volume[at_index].T[::-1, ::-1]


def display_spacing(spacing: tuple[float, float, float], plane: str) -> tuple[float, float]:
    """Row and column size in mm of a slice from `display_slice`."""
    column_mm, row_mm = (mm for axis, mm in enumerate(spacing) if axis != PLANE_AXIS[plane])
    return row_mm, column_mm


def largest_slice(ras_mask: np.ndarray, plane: str) -> int:
    """Index of the slice with the largest mask area (the middle slice if empty)."""
    axis = PLANE_AXIS[plane]
    areas = np.count_nonzero(ras_mask, axis=tuple(a for a in range(3) if a != axis))
    return int(areas.argmax()) if areas.any() else ras_mask.shape[axis] // 2


def draw_overlay(
    ct_slice: np.ndarray,
    radiologist: np.ndarray | None,
    monai: np.ndarray | None,
    *,
    window: tuple[float, float] = SOFT_TISSUE,
    opacity: float = 0.45,
) -> np.ndarray:
    """Colour a CT slice: green radiologist only, red MONAI only, yellow both."""
    centre, width = window
    grey = np.clip((ct_slice - centre) / max(width, 1.0) + 0.5, 0, 1) * 255
    rgb = np.repeat(grey[..., None], 3, axis=-1)
    nothing = np.zeros(ct_slice.shape, dtype=bool)
    radiologist = nothing if radiologist is None else radiologist
    monai = nothing if monai is None else monai
    for region, colour in (
        (radiologist & ~monai, RADIOLOGIST_RGB),
        (monai & ~radiologist, MONAI_RGB),
        (radiologist & monai, BOTH_RGB),
    ):
        rgb[region] = (1 - opacity) * rgb[region] + opacity * np.array(colour)
    return rgb.astype(np.uint8)


def to_picture(rgb: np.ndarray, spacing_mm: tuple[float, float], max_side: int) -> Image.Image:
    """Turn a slice into an image with square pixels, so anatomy is not stretched."""
    height_mm, width_mm = rgb.shape[0] * spacing_mm[0], rgb.shape[1] * spacing_mm[1]
    scale = max_side / max(height_mm, width_mm)
    size = (max(1, round(width_mm * scale)), max(1, round(height_mm * scale)))
    return Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
