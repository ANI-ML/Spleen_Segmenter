"""Score every case, then summarise how the model does across animals.

Two rules keep the numbers honest:

- Failures count. An empty or misplaced MONAI mask scores IoU = Dice = 0.
- Each animal counts once. Several scans of one dog are averaged before summarising,
  because repeat scans are not independent evidence.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from spleen_segmenter.evaluation import Metrics, evaluate_case
from spleen_segmenter.images import is_volumetric, list_nifti_cases, same_grid

METRIC_NAMES = [field.name for field in fields(Metrics)]
SUMMARY_METRICS = [name for name in METRIC_NAMES if not name.endswith("_ml")]


def animal_ids(ct_dir: str | Path, groups_csv: str | Path | None = None) -> dict[str, str]:
    """Say which animal each CT series belongs to.

    ``groups_csv`` (columns ``case_id,animal_id``) is the reliable source. CTs it does
    not list are grouped only when they share an identical voxel grid, which means one
    scanning session, such as before and after contrast. That misses repeat visits.
    """
    known: dict[str, str] = {}
    if groups_csv and Path(groups_csv).is_file():
        with Path(groups_csv).open(newline="", encoding="utf-8-sig") as stream:
            known = {row["case_id"]: row["animal_id"] for row in csv.DictReader(stream)}

    animals: dict[str, str] = {}
    seen: list[tuple[nib.Nifti1Image, str]] = []
    for case_id, path in list_nifti_cases(ct_dir).items():
        image = nib.load(path)
        if case_id in known:
            animals[case_id] = known[case_id]
        else:
            twin = next((animal for other, animal in seen if same_grid(image, other)), None)
            animals[case_id] = twin or case_id
        seen.append((image, animals[case_id]))
    return animals


def score_cases(
    ct_dir: str | Path,
    radiologist_dir: str | Path,
    monai_dir: str | Path,
    *,
    groups_csv: str | Path | None = None,
    workers: int = 4,
) -> pd.DataFrame:
    """Return one row per radiologist mask.

    ``status`` says what happened:

    - ``scored``: both masks were compared. ``message`` flags an empty or misplaced one.
    - ``no_spleen``: the radiologist drew nothing, so overlap is undefined.
    - ``not_run``: MONAI has not been run on this CT yet.
    - ``scout``: the series is a localizer, not a CT volume.
    - ``error``: the files could not be compared; see ``message``.
    """
    cts, monai = list_nifti_cases(ct_dir), list_nifti_cases(monai_dir)
    animals = animal_ids(ct_dir, groups_csv)

    def score(item: tuple[str, Path]) -> dict[str, object]:
        case_id, radiologist_path = item
        row = {"case_id": case_id, "animal_id": animals.get(case_id, case_id)}
        try:
            if case_id not in cts:
                return {**row, "status": "error", "message": "no CT for this mask"}
            if not is_volumetric(cts[case_id]):
                return {**row, "status": "scout", "message": "too few slices"}
            if case_id not in monai:
                return {**row, "status": "not_run", "message": "no MONAI mask yet"}
            metrics = evaluate_case(radiologist_path, monai[case_id])
        except Exception as exc:  # one bad case must not stop the others
            return {**row, "status": "error", "message": str(exc)}
        status, message = "scored", ""
        if metrics.radiologist_ml == 0:
            status, message = "no_spleen", f"MONAI marked {metrics.monai_ml:.1f} ml"
        elif metrics.monai_ml == 0:
            message = "MONAI found nothing"
        elif metrics.iou == 0:
            message = "MONAI marked the wrong place"
        return {**row, "status": status, "message": message, **asdict(metrics)}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(score, list_nifti_cases(radiologist_dir).items()))
    return pd.DataFrame(rows, columns=["case_id", "animal_id", "status", "message", *METRIC_NAMES])


def scores_per_animal(scores: pd.DataFrame) -> pd.DataFrame:
    """Average the scored cases of each animal, so every animal counts once."""
    scored = scores[scores["status"] == "scored"]
    return scored.groupby("animal_id")[METRIC_NAMES].mean()


def bootstrap_ci(values: np.ndarray, *, resamples: int = 10_000) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean (fixed seed, so repeatable)."""
    if len(values) < 2:
        return float("nan"), float("nan")
    draws = np.random.default_rng(0).choice(values, size=(resamples, len(values)))
    low, high = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def summarize_metrics(scores: pd.DataFrame) -> pd.DataFrame:
    """Per metric: number of animals, mean, SD, 95% CI, median, quartiles, and range.

    ``n_animals`` is smaller for precision and the surface distances, which exist only
    where MONAI marked something. Read those next to the failure counts: a model that
    finds few spleens can still have a good HD95 on the ones it finds.
    """
    animals = scores_per_animal(scores)
    rows = []
    for name in SUMMARY_METRICS:
        values = animals[name].dropna().to_numpy(dtype=float)
        if not len(values):
            rows.append({"metric": name, "n_animals": 0})
            continue
        low, high = bootstrap_ci(values)
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        rows.append(
            {
                "metric": name,
                "n_animals": len(values),
                "mean": values.mean(),
                "sd": values.std(ddof=1) if len(values) > 1 else float("nan"),
                "ci95_low": low,
                "ci95_high": high,
                "median": median,
                "q1": q1,
                "q3": q3,
                "min": values.min(),
                "max": values.max(),
            }
        )
    return pd.DataFrame(rows)


def summarize_outcomes(scores: pd.DataFrame) -> pd.DataFrame:
    """Count what happened: how many series were scored, and how MONAI failed."""
    status = scores["status"]
    scored = scores[status == "scored"]
    empty = scored["monai_ml"] == 0
    animals = scores_per_animal(scores)
    no_spleen = scores[status == "no_spleen"]
    counts = {
        "series with a radiologist mask": len(scores),
        "series scored": len(scored),
        "animals scored": len(animals),
        "series where MONAI found nothing": int(empty.sum()),
        "series where MONAI marked the wrong place": int((~empty & (scored["iou"] == 0)).sum()),
        "animals with IoU of at least 0.5": int((animals["iou"] >= 0.5).sum()),
        "animals with IoU of at least 0.7": int((animals["iou"] >= 0.7).sum()),
        "series without a spleen": len(no_spleen),
        "series without a spleen where MONAI marked one": int((no_spleen["monai_ml"] > 0).sum()),
        "not scored: MONAI not run": int((status == "not_run").sum()),
        "not scored: scout": int((status == "scout").sum()),
        "not scored: error": int((status == "error").sum()),
    }
    return pd.DataFrame(counts.items(), columns=["outcome", "count"])
