import numpy as np
import pytest
from conftest import AFFINE, SHAPE, cube

from spleen_segmenter.evaluation import binary_metrics, evaluate_case


def _mask(start: int, stop: int) -> np.ndarray:
    return cube(start, stop).astype(bool)


def test_identical_masks_are_perfect() -> None:
    metrics = binary_metrics(_mask(2, 6), _mask(2, 6), (1.0, 1.0, 2.0))
    assert (metrics.iou, metrics.dice, metrics.hd95_mm, metrics.assd_mm) == (1, 1, 0, 0)
    assert metrics.radiologist_ml == pytest.approx(0.128)


def test_overlap_and_volume_match_hand_calculation() -> None:
    metrics = binary_metrics(_mask(4, 10), _mask(5, 10), (1.0, 1.0, 1.0))
    assert metrics.iou == pytest.approx(125 / 216)
    assert metrics.dice == pytest.approx(250 / 341)
    assert metrics.precision == 1 and metrics.recall == pytest.approx(125 / 216)
    assert metrics.volume_error_percent == pytest.approx(100 * (125 - 216) / 216)


def test_surface_distance_uses_voxel_spacing() -> None:
    radiologist, monai = np.zeros(SHAPE, bool), np.zeros(SHAPE, bool)
    radiologist[5, 5, 5] = monai[5, 5, 9] = True
    assert binary_metrics(radiologist, monai, (1.0, 1.0, 1.5)).hd95_mm == pytest.approx(6.0)


def test_hd95_takes_the_worse_direction() -> None:
    radiologist, monai = _mask(5, 12), _mask(5, 12)
    # About 7% of MONAI's surface, but under 5% of both surfaces pooled together.
    monai[15:17, 15:17, 15:19] = True
    assert binary_metrics(radiologist, monai, (1.0, 1.0, 1.0)).hd95_mm > 4


def test_empty_masks_give_zero_overlap_or_undefined_values() -> None:
    empty = np.zeros(SHAPE, bool)
    missed = binary_metrics(_mask(4, 8), empty, (1.0, 1.0, 1.0))
    assert missed.iou == missed.dice == 0 and np.isnan(missed.hd95_mm)
    assert np.isnan(binary_metrics(empty, empty, (1.0, 1.0, 1.0)).iou)


def test_masks_on_different_grids_are_refused(tmp_path, save) -> None:
    moved = AFFINE.copy()
    moved[0, 3] += 1
    first = save(tmp_path / "radiologist.nii.gz", cube(2, 4))
    second = save(tmp_path / "monai.nii.gz", cube(2, 4), moved)
    with pytest.raises(ValueError, match="Geometry mismatch"):
        evaluate_case(first, second)
