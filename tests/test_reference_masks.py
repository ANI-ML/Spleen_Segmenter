from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from spleen_segmenter.reference_masks import (
    ingest_reference_masks,
    match_sources,
    select_label,
)

# LPS-like CT grid with a flip and a non-zero origin, as dcm2niix often writes.
CT_AFFINE = np.array(
    [
        [-0.7, 0.0, 0.0, 120.0],
        [0.0, -0.7, 0.0, 95.0],
        [0.0, 0.0, 1.25, -300.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
SHAPE = (12, 10, 8)


def _save(path: Path, data: np.ndarray, affine: np.ndarray = CT_AFFINE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), path)
    return path


def _spleen() -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[3:7, 2:5, 1:4] = 1
    return mask


@pytest.fixture()
def dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    ct_dir, source, output = tmp_path / "ct", tmp_path / "incoming", tmp_path / "masks"
    _save(ct_dir / "case-a.nii.gz", np.zeros(SHAPE, dtype=np.int16))
    _save(ct_dir / "case-b.nii.gz", np.zeros(SHAPE, dtype=np.int16))
    source.mkdir()
    return ct_dir, source, output


def _written(output: Path, case_id: str) -> nib.Nifti1Image:
    image = nib.load(output / f"{case_id}.nii.gz")
    assert image.get_data_dtype() == np.uint8
    np.testing.assert_allclose(image.affine, CT_AFFINE, atol=1e-5)
    return image


def test_exact_grid_is_copied_and_0_255_is_binarised(dirs) -> None:
    ct_dir, source, output = dirs
    _save(source / "case-a.nii.gz", _spleen() * 255)

    rows = ingest_reference_masks(source, ct_dir, output)

    assert [(r.case_id, r.status, r.action) for r in rows] == [("case-a", "written", "copied")]
    data = np.asanyarray(_written(output, "case-a").dataobj)
    np.testing.assert_array_equal(data, _spleen())
    assert rows[0].voxels == int(_spleen().sum())


def test_names_match_by_export_suffix_and_by_folder(dirs) -> None:
    ct_dir, source, _ = dirs
    _save(source / "case-a_seg.nii.gz", _spleen())
    _save(source / "case-b" / "Segmentation.nii", _spleen())
    _save(source / "unrelated.nii.gz", _spleen())

    matches, unmatched = match_sources(source, ["case-a", "case-b"])

    assert sorted(matches) == ["case-a", "case-b"]
    assert [p.name for p in unmatched] == ["unrelated.nii.gz"]


def test_flipped_axis_order_is_reoriented_losslessly_in_world_space(dirs) -> None:
    ct_dir, source, output = dirs
    # Same grid stored with axis 0 reversed (RAS instead of LAS): flip data and affine.
    flipped_affine = CT_AFFINE.copy()
    flipped_affine[0, 0] *= -1
    flipped_affine[0, 3] = CT_AFFINE[0, 3] + CT_AFFINE[0, 0] * (SHAPE[0] - 1)
    _save(source / "case-a.nii.gz", _spleen()[::-1].copy(), flipped_affine)

    rows = ingest_reference_masks(source, ct_dir, output)

    assert rows[0].action == "reoriented"
    np.testing.assert_array_equal(np.asanyarray(_written(output, "case-a").dataobj), _spleen())


def test_multilabel_requires_explicit_label(dirs) -> None:
    ct_dir, source, output = dirs
    data = _spleen() * 3
    data[0:2, 0:2, 0:2] = 5  # another organ
    _save(source / "case-a.nii.gz", data)

    (row,) = ingest_reference_masks(source, ct_dir, output)
    assert row.status == "error" and "multi-label" in row.message

    (row,) = ingest_reference_masks(source, ct_dir, output, label=3)
    assert row.status == "written"
    np.testing.assert_array_equal(np.asanyarray(_written(output, "case-a").dataobj), _spleen())


def test_different_grid_errors_unless_resampling_opted_in(dirs) -> None:
    ct_dir, source, output = dirs
    shifted = CT_AFFINE.copy()
    shifted[2, 3] += 5.0
    _save(source / "case-a.nii.gz", _spleen(), shifted)

    (row,) = ingest_reference_masks(source, ct_dir, output)
    assert row.status == "error" and "geometry mismatch" in row.message
    assert not (output / "case-a.nii.gz").exists()

    (row,) = ingest_reference_masks(source, ct_dir, output, allow_resample=True)
    assert (row.status, row.action) == ("written", "resampled")
    assert "volume change" in row.message


def test_existing_masks_are_kept_and_duplicates_are_reported(dirs) -> None:
    ct_dir, source, output = dirs
    _save(source / "case-a.nii.gz", _spleen())
    _save(source / "case-a_mask.nii.gz", _spleen())
    _save(source / "case-b.nii.gz", _spleen())
    ingest_reference_masks(source, ct_dir, output)

    rows = {r.case_id: r for r in ingest_reference_masks(source, ct_dir, output)}

    assert rows["case-a"].status == "error" and "several masks" in rows["case-a"].message
    assert rows["case-b"].status == "exists"


def test_mapping_csv_assigns_names_and_labels(dirs, tmp_path: Path) -> None:
    ct_dir, source, output = dirs
    _save(source / "dog_17.nii.gz", _spleen() * 2)
    mapping = tmp_path / "map.csv"
    mapping.write_text("mask_file,case_id,label\ndog_17.nii.gz,case-b,2\n", encoding="utf-8")
    manifest = tmp_path / "reports" / "ingest.csv"

    (row,) = ingest_reference_masks(
        source, ct_dir, output, mapping_csv=mapping, manifest_path=manifest
    )

    assert (row.case_id, row.status, row.label_used) == ("case-b", "written", "2")
    assert manifest.read_text(encoding="utf-8").startswith("case_id,source,status")


def test_select_label_rejects_probability_maps() -> None:
    with pytest.raises(ValueError, match="fractional"):
        select_label(np.array([0.0, 0.4, 1.0]), None)
