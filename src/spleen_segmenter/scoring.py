"""Score every case against radiologist masks and summarise performance across the model.

Every CT that has a radiologist mask gets a row, including failures. An empty MONAI
prediction is a model failure and is scored (Dice = IoU = 0, surface distances = inf);
errors such as geometry mismatches are kept as ``status="error"`` rows and counted in
the summary rather than silently dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from spleen_segmenter.evaluation import evaluate_case, pair_cases

SUMMARY_METRICS: tuple[str, ...] = (
    "jaccard",
    "dice",
    "precision",
    "recall",
    "hausdorff95_mm",
    "assd_mm",
    "volume_bias_percent",
)
# Spleen is several centimetres in every axis; fewer slices than this is a scout/localizer.
MIN_SLICES_FOR_VOLUME = 16


def is_volumetric(ct_path: str | Path, *, min_slices: int = MIN_SLICES_FOR_VOLUME) -> bool:
    shape = nib.load(str(ct_path)).shape
    return len(shape) == 3 and min(shape) >= min_slices


def score_cases(
    ct_dir: str | Path,
    reference_dir: str | Path,
    prediction_dir: str | Path,
    *,
    allow_resample: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """Return one row per CT with a radiologist mask.

    ``status`` is ``scored``, ``not_run`` (no prediction file: inference was not run,
    which is a pipeline gap, not a model result), ``non_volumetric`` (scout/localizer),
    ``reference_empty`` (no spleen in the radiologist mask; metrics are kept but the
    case is left out of overlap summaries), or ``error`` (with ``message``).
    """
    pairing = pair_cases(ct_dir, reference_dir, prediction_dir)
    rows: list[dict[str, object]] = []
    for index, case in enumerate(pairing.cases, start=1):
        if progress:
            print(f"score {index}/{len(pairing.cases)}  {case.case_id}", flush=True)
        base: dict[str, object] = {"case_id": case.case_id, "message": ""}
        try:
            if not is_volumetric(case.ct_path):
                rows.append({**base, "status": "non_volumetric",
                             "message": "CT has too few slices (scout/localizer?)"})
                continue
            if case.prediction_path is None:
                rows.append({**base, "status": "not_run", "message": "no MONAI prediction file"})
                continue
            metrics, _, _ = evaluate_case(
                case.case_id,
                case.reference_path,
                case.prediction_path,
                allow_resample=allow_resample,
            )
            row = {**base, "status": "scored", **metrics.to_dict()}
            if metrics.reference_volume_ml == 0:
                # No spleen in the reference: overlap is undefined (both empty would
                # give IoU 1, a prediction would give IoU 0). Report it as detection.
                row["status"] = "reference_empty"
                row["message"] = (
                    "radiologist mask is empty; MONAI "
                    + ("also empty" if metrics.prediction_volume_ml == 0
                       else f"predicted {metrics.prediction_volume_ml:.1f} ml (false positive)")
                )
            elif metrics.prediction_volume_ml == 0:
                row["message"] = "MONAI prediction is empty"
            rows.append(row)
        except Exception as exc:  # keep going; the failure is reported, not hidden
            rows.append({**base, "status": "error", "message": str(exc)})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["case_id", "status", "message", *SUMMARY_METRICS])
    leading = ["case_id", "status", "jaccard", "dice"]
    ordered = [c for c in leading if c in frame] + [c for c in frame if c not in leading]
    return frame[ordered]


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean. Deterministic for a given seed."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return float("nan"), float("nan")
    if data.size == 1:
        return float(data[0]), float(data[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(data, size=(n_boot, data.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def _describe(values: pd.Series, *, n_boot: int, seed: int) -> dict[str, float | int]:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    present = numeric[~np.isnan(numeric)]
    finite = present[np.isfinite(present)]
    ci_low, ci_high = bootstrap_mean_ci(finite, n_boot=n_boot, seed=seed)
    if present.size == 0:
        stats = dict.fromkeys(("mean", "sd", "median", "q1", "q3", "min", "max"), float("nan"))
    else:
        # Median and quartiles keep inf values (an empty prediction is the worst case).
        # Interpolating towards inf is meaningless, so with infs use the nearest
        # observed value (on a finite stand-in to avoid inf - inf = NaN internally).
        if finite.size == present.size:
            quartiles = np.quantile(present, [0.25, 0.5, 0.75])
        else:
            big = np.finfo(float).max
            quartiles = np.quantile(
                np.clip(present, -big, big), [0.25, 0.5, 0.75], method="nearest"
            )
            infinite = np.abs(quartiles) == big
            quartiles = np.where(infinite, np.copysign(np.inf, quartiles), quartiles)
        stats = {
            "mean": float(finite.mean()) if finite.size else float("nan"),
            "sd": float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
            "median": float(quartiles[1]),
            "q1": float(quartiles[0]),
            "q3": float(quartiles[2]),
            "min": float(present.min()),
            "max": float(present.max()),
        }
    return {
        "n": int(present.size),
        "n_infinite": int(present.size - finite.size),
        **stats,
        "mean_ci95_low": ci_low,
        "mean_ci95_high": ci_high,
    }


def summarize_scores(
    scores: pd.DataFrame,
    *,
    metrics: Sequence[str] = SUMMARY_METRICS,
    group_col: str | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarise per-case scores across the model.

    Returns ``(metric_table, model_table)``:

    - ``metric_table``: one row per metric with n, mean, SD, median [IQR], range and a
      bootstrap 95% CI of the mean. Infinite surface distances (empty prediction)
      are excluded from mean/SD/CI, counted in ``n_infinite``, and kept in the median.
    - ``model_table``: case counts by status, pooled IoU/Dice over all scored voxels,
      share of cases reaching IoU >= 0.5 / 0.7, and volume agreement (Bland-Altman).

    With ``group_col`` (e.g. an animal ID when one dog contributed several series),
    metrics are averaged within each group first so each animal counts once.
    """
    scored = scores[scores["status"] == "scored"].copy() if "status" in scores else scores
    unit = "case"
    if group_col is not None and not scored.empty:
        if group_col not in scored:
            raise KeyError(f"group_col {group_col!r} is not a column of scores")
        numeric_cols = [
            c for c in (*metrics, "intersection_ml", "union_ml",
                        "reference_volume_ml", "prediction_volume_ml") if c in scored
        ]
        # inf (empty prediction) propagates to the animal's mean: worst case, kept.
        scored = scored.groupby(group_col, as_index=False)[numeric_cols].mean()
        unit = group_col

    metric_rows = [
        {"metric": name, "unit": unit, **_describe(scored[name], n_boot=n_boot, seed=seed)}
        for name in metrics
        if name in scored
    ]
    metric_table = pd.DataFrame(metric_rows)

    status_counts = (
        scores["status"].value_counts().to_dict() if "status" in scores else {}
    )
    false_positives = 0
    if {"status", "prediction_volume_ml"} <= set(scores):
        no_spleen = scores[scores["status"] == "reference_empty"]
        volumes = pd.to_numeric(no_spleen["prediction_volume_ml"], errors="coerce")
        false_positives = int((volumes > 0).sum())
    model: dict[str, object] = {
        "cases_with_reference": int(len(scores)),
        "scored": int(status_counts.get("scored", 0)),
        "errors": int(status_counts.get("error", 0)),
        "not_run": int(status_counts.get("not_run", 0)),
        "non_volumetric": int(status_counts.get("non_volumetric", 0)),
        "reference_empty": int(status_counts.get("reference_empty", 0)),
        "reference_empty_false_positive": false_positives,
        "summary_unit": unit,
        "summary_n": int(len(scored)),
    }
    if not scored.empty:
        iou = pd.to_numeric(scored["jaccard"], errors="coerce")
        model["empty_predictions"] = int(
            (pd.to_numeric(scored["prediction_volume_ml"], errors="coerce") == 0).sum()
        )
        model["share_iou_ge_0.5"] = float((iou >= 0.5).mean())
        model["share_iou_ge_0.7"] = float((iou >= 0.7).mean())
        if {"intersection_ml", "union_ml"} <= set(scored):
            inter = float(scored["intersection_ml"].sum())
            union = float(scored["union_ml"].sum())
            ref = float(scored["reference_volume_ml"].sum())
            pred = float(scored["prediction_volume_ml"].sum())
            model["pooled_iou"] = inter / union if union else float("nan")
            model["pooled_dice"] = 2 * inter / (ref + pred) if ref + pred else float("nan")
        difference = (
            pd.to_numeric(scored["prediction_volume_ml"], errors="coerce")
            - pd.to_numeric(scored["reference_volume_ml"], errors="coerce")
        ).dropna()
        if len(difference) > 1:
            bias = float(difference.mean())
            sd = float(difference.std(ddof=1))
            model["volume_bias_ml"] = bias
            model["volume_loa_low_ml"] = bias - 1.96 * sd
            model["volume_loa_high_ml"] = bias + 1.96 * sd
    model_table = pd.DataFrame([{"measure": key, "value": value} for key, value in model.items()])
    return metric_table, model_table
