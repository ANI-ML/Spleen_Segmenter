import json

import numpy as np
import pandas as pd
import pytest
from conftest import AFFINE, SHAPE, cube

from spleen_segmenter.overlays import save_case_overlays, study_figure
from spleen_segmenter.run_info import write_run_info
from spleen_segmenter.scoring import (
    animal_ids,
    bootstrap_ci,
    score_cases,
    summarize_metrics,
    summarize_outcomes,
)

GOOD_IOU = 6**3 / 7**3


@pytest.fixture
def study(tmp_path, save):
    """One case of every kind. ``good`` and ``good-repeat`` share a grid: one animal."""
    folders = tmp_path / "ct", tmp_path / "radiologist", tmp_path / "monai"
    nothing = np.zeros(SHAPE, np.uint8)
    cases = {
        "good": (cube(5, 12), cube(6, 12)),
        "good-repeat": (cube(5, 12), nothing),
        "missed": (cube(5, 12), nothing),
        "misplaced": (cube(5, 12), cube(14, 17)),
        "no-spleen": (nothing, cube(2, 4)),
        "not-run": (cube(5, 12), None),
    }
    for number, (case_id, masks) in enumerate(cases.items()):
        affine = AFFINE.copy()
        affine[2, 3] += 0 if case_id == "good-repeat" else 10 * (number + 1)
        if case_id == "good":
            affine = AFFINE
        for folder, data in zip(folders, (np.full(SHAPE, 40, np.int16), *masks), strict=True):
            if data is not None:
                save(folder / f"{case_id}.nii.gz", data, affine)
    for folder in folders:
        save(folder / "scout.nii.gz", np.zeros((20, 18, 2), np.uint8))
    return folders


def test_every_case_gets_a_status_and_failures_score_zero(study) -> None:
    scores = score_cases(*study).set_index("case_id")
    assert scores["status"].to_dict() == {
        "good": "scored",
        "good-repeat": "scored",
        "missed": "scored",
        "misplaced": "scored",
        "no-spleen": "no_spleen",
        "not-run": "not_run",
        "scout": "scout",
    }
    assert scores.loc["good", "iou"] == pytest.approx(GOOD_IOU)
    assert scores.loc["missed", "iou"] == scores.loc["misplaced", "iou"] == 0
    assert scores.loc["missed", "message"] == "MONAI found nothing"
    assert scores.loc["misplaced", "message"] == "MONAI marked the wrong place"


def test_each_animal_counts_once(study) -> None:
    scores = score_cases(*study)
    iou = summarize_metrics(scores).set_index("metric").loc["iou"]
    # good and good-repeat average to one animal; missed and misplaced score 0.
    assert iou["n_animals"] == 3
    assert iou["mean"] == pytest.approx((GOOD_IOU / 2 + 0 + 0) / 3)


def test_outcomes_count_each_kind_of_failure(study) -> None:
    outcomes = summarize_outcomes(score_cases(*study)).set_index("outcome")["count"]
    assert outcomes["series with a radiologist mask"] == 7
    assert outcomes["series scored"] == 4
    assert outcomes["animals scored"] == 3
    assert outcomes["series where MONAI found nothing"] == 2
    assert outcomes["series where MONAI marked the wrong place"] == 1
    assert outcomes["series without a spleen where MONAI marked one"] == 1


def test_groups_csv_wins_over_the_grid_rule(study, tmp_path) -> None:
    groups = tmp_path / "case_groups.csv"
    groups.write_text("case_id,animal_id\ngood,rex\nmissed,rex\ngood-repeat,fido\n")
    animals = animal_ids(study[0], groups)
    assert animals["good"] == animals["missed"] == "rex"
    assert animals["good-repeat"] == "fido"
    assert animals["misplaced"] == "misplaced"


def test_bootstrap_interval_is_repeatable_and_contains_the_mean() -> None:
    values = np.linspace(0.2, 0.9, 15)
    low, high = bootstrap_ci(values)
    assert (low, high) == bootstrap_ci(values)
    assert low < values.mean() < high


def test_empty_study_does_not_crash(tmp_path) -> None:
    scores = score_cases(tmp_path, tmp_path, tmp_path)
    assert scores.empty
    assert summarize_outcomes(scores)["count"].sum() == 0
    assert (summarize_metrics(scores)["n_animals"] == 0).all()


def test_figures_are_saved(study, tmp_path) -> None:
    scores = score_cases(*study)
    saved = save_case_overlays(scores, *study, tmp_path / "overlays")
    assert set(saved) == set(scores["case_id"]) - {"scout"}
    assert all(path.stat().st_size for path in saved.values())
    study_figure(scores).savefig(tmp_path / "study.png")
    study_figure(pd.DataFrame(columns=scores.columns)).savefig(tmp_path / "empty.png")


def test_run_info_records_versions(tmp_path) -> None:
    write_run_info(tmp_path, tmp_path / "run_info.json", note="test")
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["note"] == "test" and "numpy" in info["packages"]
