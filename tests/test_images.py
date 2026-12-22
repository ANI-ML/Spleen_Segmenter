import nibabel as nib
import numpy as np
import pytest
from conftest import AFFINE, SHAPE, cube

from spleen_segmenter.images import (
    BOTH_RGB,
    MONAI_RGB,
    RADIOLOGIST_RGB,
    display_slice,
    display_spacing,
    draw_overlay,
    list_nifti_cases,
    ras_spacing,
    read_hu,
    read_mask,
    same_grid,
    to_ras,
)


def test_cases_are_indexed_by_name_and_duplicates_are_refused(tmp_path, save) -> None:
    save(tmp_path / "b.nii.gz", cube(2, 4))
    save(tmp_path / "a.nii", cube(2, 4))
    assert list(list_nifti_cases(tmp_path)) == ["a", "b"]
    save(tmp_path / "a.nii.gz", cube(2, 4))
    with pytest.raises(ValueError, match="Two files"):
        list_nifti_cases(tmp_path)


def test_same_grid_measures_drift_across_the_whole_volume() -> None:
    image = nib.Nifti1Image(np.zeros((10, 10, 900), np.uint8), AFFINE)
    rounding, drift = AFFINE.copy(), AFFINE.copy()
    rounding[2, 3] += 0.01
    drift[2, 2] += 0.001  # tiny per slice, but 0.9 mm by the last slice
    assert same_grid(image, nib.Nifti1Image(image.dataobj, rounding))
    assert not same_grid(image, nib.Nifti1Image(image.dataobj, drift))


def test_read_mask_accepts_only_zero_and_one(tmp_path, save) -> None:
    good = save(tmp_path / "good.nii.gz", cube(2, 4).astype(np.float32))
    assert read_mask(good).sum() == 8
    for bad_value in (2.0, 0.5, np.nan):
        data = cube(2, 4).astype(np.float32)
        data[0, 0, 0] = bad_value
        with pytest.raises(ValueError, match="only 0 and 1"):
            read_mask(save(tmp_path / "bad.nii.gz", data))


def test_read_hu_applies_the_stored_offset(tmp_path) -> None:
    image = nib.Nifti1Image(np.full(SHAPE, 1064, np.int16), AFFINE)
    image.header.set_slope_inter(1, -1024)
    nib.save(image, tmp_path / "ct.nii.gz")
    hu = read_hu(tmp_path / "ct.nii.gz")
    assert hu.dtype == np.float32 and np.all(hu == 40)


@pytest.mark.parametrize("codes", ["RPS", "LAS", "RAS", "SPL"])
def test_display_is_the_same_whatever_the_axis_order(codes: str) -> None:
    volume = np.zeros((6, 7, 8), np.uint8)
    volume[5, 6, 7] = 1  # the rightmost, most anterior, most superior voxel
    image = nib.Nifti1Image(volume, np.diag([1.0, 2.0, 3.0, 1.0]))
    transform = nib.orientations.ornt_transform(
        nib.io_orientation(image.affine), nib.orientations.axcodes2ornt(codes)
    )
    stored = image.as_reoriented(transform)
    ras = to_ras(np.asanyarray(stored.dataobj), stored.affine)

    assert ras_spacing(stored.affine) == (1.0, 2.0, 3.0)
    # Right and anterior are at the top left of an axial slice; superior is at the top.
    assert display_slice(ras, "axial", 7)[0, 0] == 1
    assert display_slice(ras, "coronal", 6)[0, 0] == 1
    assert display_slice(ras, "sagittal", 5)[0, 0] == 1
    assert display_spacing((1.0, 2.0, 3.0), "axial") == (2.0, 1.0)
    assert display_spacing((1.0, 2.0, 3.0), "sagittal") == (3.0, 2.0)


def test_overlay_colours_are_exclusive() -> None:
    radiologist, monai = np.array([[1, 0, 1]], bool), np.array([[0, 1, 1]], bool)
    rgb = draw_overlay(np.zeros((1, 3)), radiologist, monai, opacity=1.0)
    assert [tuple(pixel) for pixel in rgb[0]] == [RADIOLOGIST_RGB, MONAI_RGB, BOTH_RGB]
