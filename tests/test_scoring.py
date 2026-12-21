from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from spleen_segmenter.evaluation import binary_metrics
from spleen_segmenter.overlays import case_overlay_figure, save_case_overlays
from spleen_segmenter.scoring import bootstrap_mean_ci, score_cases, summarize_scores

matplotlib.use("Agg")

SHAPE = (20, 18, 24)
AFFINE = np.diag([-0.8, -0.8, 1.5, 1.0])


def _save(path: Path, data: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, AFFINE), path)
    return path


def _cube(start: int, stop: int) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[start:stop, start:stop, start:stop] = 1
    return mask


@pytest.fixture()
def study(tmp_path: Path) -> tuple[Path, Path, Path]:
    ct, ref, pred = tmp_path / "ct", tmp_path / "ref", tmp_path / "pred"
    for case in ("good", "empty", "notrun"):
        _save(ct / f"{case}.nii.gz", np.full(SHAPE, 40, dtype=np.int16))
        _save(ref / f"{case}.nii.gz", _cube(5, 12))
    _save(ct / "scout.nii.gz", np.zeros((20, 18, 2), dtype=np.int16))
    _save(ref / "scout.nii.gz", np.zeros((20, 18, 2), dtype=np.uint8))
    _save(pred / "good.nii.gz", _cube(6, 12).astype(np.float32))
    _save(pred / "empty.nii.gz", np.zeros(SHAPE, dtype=np.float32))
    return ct, ref, pred


def test_score_cases_keeps_every_case_with_a_status(study) -> None:
    scores = score_cases(*study, progress=False).set_index("case_id")

    assert scores["status"].to_dict() == {
        "empty": "scored",
        "good": "scored",
        "notrun": "not_run",
        "scout": "non_volumetric",
    }
    assert scores.loc["empty", "jaccard"] == 0.0
    assert np.isinf(scores.loc["empty", "hausdorff95_mm"])
    assert scores.loc["good", "jaccard"] == pytest.approx(6**3 / 7**3)


def test_summary_counts_failures_and_pools_iou(study) -> None:
    scores = score_cases(*study, progress=False)
    metric_table, model_table = summarize_scores(scores, n_boot=500)
    model = dict(zip(model_table["measure"], model_table["value"], strict=True))
    iou = metric_table.set_index("metric").loc["jaccard"]

    assert model["scored"] == 2 and model["not_run"] == 1 and model["non_volumetric"] == 1
    assert model["empty_predictions"] == 1
    # Pooled IoU = total intersection / total union over both scored cases.
    assert model["pooled_iou"] == pytest.approx(6**3 / (2 * 7**3))
    assert iou["n"] == 2 and iou["mean"] == pytest.approx((6**3 / 7**3) / 2)
    hd = metric_table.set_index("metric").loc["hausdorff95_mm"]
    assert hd["n_infinite"] == 1 and np.isinf(hd["max"])


def test_empty_reference_is_kept_out_of_overlap_summary(study, tmp_path: Path) -> None:
    ct, ref, pred = study
    _save(ct / "nospleen.nii.gz", np.full(SHAPE, 40, dtype=np.int16))
    _save(ref / "nospleen.nii.gz", np.zeros(SHAPE, dtype=np.uint8))
    _save(pred / "nospleen.nii.gz", _cube(2, 4).astype(np.float32))

    scores = score_cases(ct, ref, pred, progress=False).set_index("case_id")
    assert scores.loc["nospleen", "status"] == "reference_empty"
    assert "false positive" in scores.loc["nospleen", "message"]

    metric_table, model_table = summarize_scores(scores.reset_index(), n_boot=200)
    model = dict(zip(model_table["measure"], model_table["value"], strict=True))
    assert model["reference_empty"] == 1 and model["reference_empty_false_positive"] == 1
    assert metric_table.set_index("metric").loc["jaccard", "n"] == 2


def test_group_summary_counts_each_animal_once() -> None:
    scores = pd.DataFrame(
        {
            "case_id": ["a1", "a2", "b1"],
            "status": ["scored"] * 3,
            "animal": ["A", "A", "B"],
            "jaccard": [0.2, 0.4, 0.9],
            "dice": [0.3, 0.5, 0.95],
            "reference_volume_ml": [10.0, 10.0, 20.0],
            "prediction_volume_ml": [5.0, 7.0, 19.0],
            "intersection_ml": [3.0, 5.0, 18.0],
            "union_ml": [12.0, 12.0, 21.0],
        }
    )
    metric_table, _ = summarize_scores(scores, metrics=("jaccard",), group_col="animal")
    row = metric_table.iloc[0]
    assert row["unit"] == "animal" and row["n"] == 2
    assert row["mean"] == pytest.approx((0.3 + 0.9) / 2)


def test_bootstrap_ci_is_deterministic_and_brackets_mean() -> None:
    values = np.linspace(0.2, 0.9, 15)
    first = bootstrap_mean_ci(values, n_boot=2000, seed=1)
    assert first == bootstrap_mean_ci(values, n_boot=2000, seed=1)
    assert first[0] < values.mean() < first[1]


def test_hd95_is_max_of_directed_percentiles() -> None:
    reference = _cube(5, 12).astype(bool)
    prediction = reference.copy()
    # Distant 2x2x4 false-positive blob: 16 surface voxels, ~7% of the pred->ref set
    # (moves its 95th percentile) but ~3.5% of the pooled set (would not move a pooled
    # 95th percentile). So this separates the directed-max convention from pooling.
    prediction[15:17, 15:17, 15:19] = True
    metrics = binary_metrics(reference, prediction, (1.0, 1.0, 1.0), case_id="fp")
    assert metrics.hausdorff95_mm > 4.0
    assert metrics.intersection_ml == pytest.approx(reference.sum() / 1000)


def test_overlays_render_and_save(study, tmp_path: Path) -> None:
    ct, ref, pred = study
    figure = case_overlay_figure(
        "good", ct / "good.nii.gz", ref / "good.nii.gz", pred / "good.nii.gz",
        scores={"jaccard": 0.6, "dice": 0.75},
    )
    assert len(figure.axes) == 3

    scores = score_cases(ct, ref, pred, progress=False)
    written = save_case_overlays(scores, ct, ref, pred, tmp_path / "png", progress=False)
    by_case = written.set_index("case_id")
    assert by_case.loc["scout", "error"] == "skipped"
    for case in ("good", "empty", "notrun"):
        assert Path(by_case.loc[case, "png"]).is_file()
