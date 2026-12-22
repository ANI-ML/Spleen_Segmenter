import nibabel as nib
import numpy as np
import pytest
from conftest import AFFINE, SHAPE, cube

from spleen_segmenter.reference_masks import ingest_reference_masks, select_label

SPLEEN = cube(5, 9)


@pytest.fixture
def study(tmp_path, save):
    """An ``ingest`` function for a study with two CTs, and the folders it uses."""
    other_grid = AFFINE.copy()
    other_grid[2, 3] += 40
    save(tmp_path / "ct/case-a.nii.gz", np.zeros(SHAPE, np.int16))
    save(tmp_path / "ct/case-b.nii.gz", np.zeros(SHAPE, np.int16), other_grid)
    (tmp_path / "incoming").mkdir()

    def ingest(**options):
        rows = ingest_reference_masks(
            tmp_path / "incoming",
            tmp_path / "ct",
            tmp_path / "masks",
            log_path=tmp_path / "log.csv",
            **options,
        )
        return {row.source: row for row in rows}

    return ingest, tmp_path / "incoming", tmp_path / "masks", other_grid


def _stored(folder, case_id: str = "case-a") -> np.ndarray:
    return np.asanyarray(nib.load(folder / f"{case_id}.nii.gz").dataobj)


def test_mask_on_the_ct_grid_is_copied_as_zero_and_one(study, save) -> None:
    ingest, incoming, masks, _ = study
    save(incoming / "case-a.nii.gz", SPLEEN * 255)
    row = ingest()["case-a.nii.gz"]
    assert (row.status, row.action, row.label) == ("written", "copied", "255")
    np.testing.assert_array_equal(_stored(masks), SPLEEN)


def test_files_match_by_suffix_or_folder_and_others_get_a_hint(study, save) -> None:
    ingest, incoming, _, other_grid = study
    save(incoming / "case-a_seg.nii.gz", SPLEEN)
    save(incoming / "case-b/Segmentation.nii", SPLEEN, other_grid)
    save(incoming / "rex.nii.gz", SPLEEN, other_grid)
    rows = ingest()
    assert rows["case-a_seg.nii.gz"].case_id == "case-a"
    assert rows["case-b/Segmentation.nii"].case_id == "case-b"
    assert rows["rex.nii.gz"].status == "unmatched"
    assert "same voxel grid as case-b" in rows["rex.nii.gz"].message


def test_other_axis_order_is_rearranged_without_loss(study, save) -> None:
    ingest, incoming, masks, _ = study
    ras = nib.as_closest_canonical(nib.Nifti1Image(SPLEEN, AFFINE))
    save(incoming / "case-a.nii.gz", np.asanyarray(ras.dataobj), ras.affine)
    assert ingest()["case-a.nii.gz"].action == "reoriented"
    np.testing.assert_array_equal(_stored(masks), SPLEEN)


def test_other_grid_is_refused_unless_resampling_is_allowed(study, save) -> None:
    ingest, incoming, masks, _ = study
    shifted = AFFINE.copy()
    shifted[2, 3] += 0.7
    save(incoming / "case-a.nii.gz", SPLEEN, shifted)
    assert "geometry mismatch" in ingest()["case-a.nii.gz"].message
    assert not (masks / "case-a.nii.gz").exists()
    assert ingest(allow_resample=True)["case-a.nii.gz"].action == "resampled"


def test_corrected_masks_are_noticed_not_ignored(study, save) -> None:
    ingest, incoming, masks, _ = study
    source = save(incoming / "case-a.nii.gz", SPLEEN)
    written = ingest()["case-a.nii.gz"]
    again = ingest()["case-a.nii.gz"]
    assert again.status == "unchanged" and again.volume_ml == written.volume_ml

    save(source, cube(5, 10))
    assert "overwrite=True" in ingest()["case-a.nii.gz"].message
    np.testing.assert_array_equal(_stored(masks), SPLEEN)
    assert ingest(overwrite=True)["case-a.nii.gz"].status == "written"
    np.testing.assert_array_equal(_stored(masks), cube(5, 10))


def test_two_masks_for_one_ct_are_refused(study, save) -> None:
    ingest, incoming, _, _ = study
    save(incoming / "case-a.nii.gz", SPLEEN)
    save(incoming / "case-a_mask.nii.gz", SPLEEN)
    (row,) = ingest().values()
    assert row.status == "error" and "several masks" in row.message


def test_mapping_csv_sets_case_and_label_and_reports_typos(study, save, tmp_path) -> None:
    ingest, incoming, masks, _ = study
    save(incoming / "rex.nii.gz", SPLEEN * 2 + cube(0, 3, 7))
    mapping = tmp_path / "map.csv"
    mapping.write_text("mask_file,case_id,label\nrex.nii.gz,case-a,2\nrxe.nii.gz,case-b,\n")
    rows = ingest(mapping_csv=mapping)
    assert rows["rex.nii.gz"].status == "written"
    assert rows["rxe.nii.gz"].message == "mapped file not found"
    np.testing.assert_array_equal(_stored(masks), SPLEEN)


def test_label_rules() -> None:
    with pytest.raises(ValueError, match="several labels"):
        select_label(np.array([0, 1, 2]), None)
    with pytest.raises(ValueError, match="not in this file"):
        select_label(np.array([0, 1]), 3)
    for bad_value in (0.4, np.nan, np.inf):
        with pytest.raises(ValueError, match="fractional or NaN"):
            select_label(np.array([0.0, 1.0, bad_value]), None)
    # An empty mask means "no spleen", even when a label was asked for.
    assert not select_label(np.zeros(4, np.uint8), 1)[0].any()
