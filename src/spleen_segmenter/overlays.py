"""Figures: radiologist vs MONAI for each case, and scores for the whole study."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from spleen_segmenter.images import (
    BOTH_RGB,
    MONAI_RGB,
    PLANE_AXIS,
    PLANE_EDGES,
    RADIOLOGIST_RGB,
    display_slice,
    display_spacing,
    draw_overlay,
    largest_slice,
    list_nifti_cases,
    ras_spacing,
    read_hu,
    read_mask,
    to_ras,
)
from spleen_segmenter.scoring import scores_per_animal

BLUE = "#4073d9"
RED = "#d62728"


@dataclass(frozen=True, slots=True)
class Panel:
    """One plane of a case, ready to draw."""

    plane: str
    index: int
    picture: np.ndarray
    spacing_mm: tuple[float, float]


def _zoom(
    masks: list[np.ndarray], spacing_mm: tuple[float, float], margin_mm: float
) -> tuple[slice, ...]:
    """Slices that crop to the masks plus a margin (the whole picture if all are empty)."""
    marked = np.logical_or.reduce(masks)
    if not marked.any():
        return slice(None), slice(None)
    return tuple(
        slice(max(0, hits[0] - round(margin_mm / mm)), hits[-1] + round(margin_mm / mm) + 1)
        for hits, mm in zip(
            (np.flatnonzero(marked.any(axis=1)), np.flatnonzero(marked.any(axis=0))),
            spacing_mm,
            strict=True,
        )
    )


def case_panels(
    ct_path: str | Path,
    radiologist_path: str | Path | None,
    monai_path: str | Path | None,
    *,
    margin_mm: float = 40.0,
) -> list[Panel]:
    """Cut the three planes through the largest part of the radiologist's spleen.

    MONAI's mask picks the slices when the radiologist's is missing or empty.
    """
    affine = nib.load(ct_path).affine
    ct = to_ras(read_hu(ct_path), affine)
    radiologist, monai = (
        to_ras(read_mask(path), affine) if path else np.zeros(ct.shape, dtype=bool)
        for path in (radiologist_path, monai_path)
    )
    guide = radiologist if radiologist.any() else monai
    panels = []
    for plane in PLANE_AXIS:
        index = largest_slice(guide, plane)
        spacing = display_spacing(ras_spacing(affine), plane)
        layers = [display_slice(volume, plane, index) for volume in (ct, radiologist, monai)]
        crop = _zoom(layers[1:], spacing, margin_mm)
        picture = draw_overlay(*(layer[crop] for layer in layers))
        panels.append(Panel(plane, index, picture, spacing))
    return panels


def case_figure(panels: list[Panel], title: str) -> Figure:
    """Draw the three planes of one case side by side."""
    figure = Figure(figsize=(15, 5.8))
    for ax, panel in zip(figure.subplots(1, 3), panels, strict=True):
        ax.imshow(panel.picture, aspect=panel.spacing_mm[0] / panel.spacing_mm[1])
        ax.set(title=f"{panel.plane}, slice {panel.index}", xticks=[], yticks=[])
        places = ((0.02, 0.5), (0.98, 0.5), (0.5, 0.97), (0.5, 0.03))
        for letter, (x, y) in zip(PLANE_EDGES[panel.plane], places, strict=True):
            ax.text(x, y, letter, transform=ax.transAxes, color="white", weight="bold",
                    ha="center", va="center")  # fmt: skip
    figure.suptitle(title)
    figure.legend(
        handles=[
            Patch(color=np.array(rgb) / 255, label=label)
            for rgb, label in (
                (RADIOLOGIST_RGB, "radiologist only"),
                (MONAI_RGB, "MONAI only"),
                (BOTH_RGB, "both"),
            )
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    figure.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.08, wspace=0.04)
    return figure


def _title(row: Mapping[str, object]) -> str:
    if row["status"] not in ("scored", "no_spleen"):
        return f"{row['case_id']}   {row['message']}"
    title = f"{row['case_id']}   IoU {row['iou']:.3f}   Dice {row['dice']:.3f}"
    if pd.notna(row["hd95_mm"]):
        title += f"   HD95 {row['hd95_mm']:.1f} mm"
    title += f"   radiologist {row['radiologist_ml']:.1f} ml, MONAI {row['monai_ml']:.1f} ml"
    return f"{title}\n{row['message']}" if row["message"] else title


def save_case_overlays(
    scores: pd.DataFrame,
    ct_dir: str | Path,
    radiologist_dir: str | Path,
    monai_dir: str | Path,
    output_dir: str | Path,
    *,
    workers: int = 3,
) -> dict[str, Path]:
    """Save ``<case_id>.png`` for each case that could be drawn; return the paths.

    Volumes load in parallel; drawing stays in one thread because matplotlib requires it.
    """
    cts = list_nifti_cases(ct_dir)
    radiologist, monai = list_nifti_cases(radiologist_dir), list_nifti_cases(monai_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = scores[~scores["status"].isin(["error", "scout"])].to_dict("records")

    def load(row: dict[str, object]) -> list[Panel]:
        case_id = row["case_id"]
        return case_panels(cts[case_id], radiologist.get(case_id), monai.get(case_id))

    saved: dict[str, Path] = {}
    remaining = iter(rows)
    with ThreadPoolExecutor(workers) as pool:
        while batch := list(islice(remaining, workers)):
            for row, panels in zip(batch, pool.map(load, batch), strict=True):
                path = output_dir / f"{row['case_id']}.png"
                case_figure(panels, _title(row)).savefig(path, dpi=110)
                saved[row["case_id"]] = path
    return saved


def study_figure(scores: pd.DataFrame) -> Figure:
    """IoU of every series, IoU and Dice per animal, and volume agreement per animal."""
    figure = Figure(figsize=(16, 5.2), layout="constrained")
    ranking, overlap, volume = figure.subplots(1, 3, width_ratios=[1.6, 0.9, 1.2])
    scored = scores[scores["status"] == "scored"].sort_values("iou", ascending=False)
    animals = scores_per_animal(scores)

    places = np.arange(len(scored))
    ranking.bar(places, scored["iou"], color=BLUE)
    failed = (scored["iou"] == 0).to_numpy()
    # A failed case has no bar, so mark it.
    ranking.scatter(places[failed], np.full(failed.sum(), 0.02), marker="x", color=RED, zorder=3)
    ranking.set_xticks(places, scored["case_id"].str[:8], rotation=90, fontsize=8)
    ranking.set(ylim=(0, 1), ylabel="IoU", title="IoU by series (red x = spleen missed)")

    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(animals))
    for place, name in enumerate(("iou", "dice"), start=1):
        overlap.boxplot(animals[name], positions=[place], widths=0.5, showfliers=False)
        overlap.scatter(place + jitter, animals[name], s=16, alpha=0.7, color=BLUE)
    overlap.set_xticks([1, 2], ["IoU", "Dice"])
    overlap.set(ylim=(-0.02, 1.02), title=f"Overlap by animal (n={len(animals)})")

    truth, predicted = animals["radiologist_ml"], animals["monai_ml"]
    limit = 1.05 * max(truth.max(), predicted.max()) if len(animals) else 1
    volume.plot([0, limit], [0, limit], color="grey", linewidth=1)
    volume.scatter(truth, predicted, s=22, color=BLUE)
    volume.set(
        xlabel="radiologist volume (ml)",
        ylabel="MONAI volume (ml)",
        title="Spleen volume by animal (line = perfect)",
        aspect="equal",
    )
    return figure
