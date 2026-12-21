"""Static overlays of radiologist vs MONAI masks, and score plots across the model.

Slices are shown in a fixed patient orientation whatever the NIfTI axis order:
axial and coronal in radiological convention (patient right on the viewer's left),
sagittal with anterior on the left. Orientation letters mark every panel edge.
Colours are exclusive: green = radiologist only, red = MONAI only, yellow = both.
Figures are built without pyplot so batch export does not leak memory.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from nibabel.orientations import apply_orientation, io_orientation

from spleen_segmenter.evaluation import list_nifti_cases

REFERENCE_RGB = (0.0, 0.85, 0.0)
PREDICTION_RGB = (0.95, 0.1, 0.1)
OVERLAP_RGB = (1.0, 0.9, 0.0)
# Canonical (RAS) axis that each plane cuts through.
PLANE_AXIS = {"sagittal": 0, "coronal": 1, "axial": 2}
# Edge letters (left, right, top, bottom) after _display() for each plane.
PLANE_LETTERS = {
    "axial": ("R", "L", "A", "P"),
    "coronal": ("R", "L", "S", "I"),
    "sagittal": ("A", "P", "S", "I"),
}


def _load_mask(path: Path | None, shape: tuple[int, ...]) -> np.ndarray | None:
    if path is None or not Path(path).is_file():
        return None
    image = nib.load(str(path))
    if tuple(image.shape) != tuple(shape):
        raise ValueError(f"{Path(path).name} shape {image.shape} != CT {shape}")
    return np.asanyarray(image.dataobj) > 0


def _canonical_slice(
    data: object,
    ornt: np.ndarray,
    plane: str,
    voxel_index: int,
) -> np.ndarray:
    """Cut one slice from a voxel array/proxy and return it in RAS axis order.

    Slicing the proxy reads one slab, so the full CT never has to be in memory.
    """
    canonical_axis = PLANE_AXIS[plane]
    voxel_axis = int(np.flatnonzero(ornt[:, 0] == canonical_axis)[0])
    slicer = [slice(None)] * 3
    slicer[voxel_axis] = slice(voxel_index, voxel_index + 1)
    slab = np.asanyarray(data[tuple(slicer)])
    return np.take(apply_orientation(slab, ornt), 0, axis=canonical_axis)


def _display(canonical_2d: np.ndarray, plane: str) -> np.ndarray:
    """Map a RAS-ordered 2D slice to (rows, cols) for display (see module docstring)."""
    # axial: (x=R, y=A) ; coronal: (x=R, z=S) ; sagittal: (y=A, z=S)
    image = canonical_2d.T[::-1, :]  # rows: A/S at the top
    return image[:, ::-1]  # cols: R (axial/coronal) or A (sagittal) on the left


def _plane_spacing(zooms: np.ndarray, ornt: np.ndarray, plane: str) -> tuple[float, float]:
    """(row_mm, col_mm) of the displayed slice."""
    canonical_zooms = np.empty(3)
    for voxel_axis, (canonical_axis, _flip) in enumerate(ornt):
        canonical_zooms[int(canonical_axis)] = zooms[voxel_axis]
    in_plane = [axis for axis in range(3) if axis != PLANE_AXIS[plane]]
    col_axis, row_axis = in_plane  # display rows come from the second in-plane axis
    return float(canonical_zooms[row_axis]), float(canonical_zooms[col_axis])


def _best_voxel_index(mask: np.ndarray | None, ornt: np.ndarray, plane: str, length: int) -> int:
    voxel_axis = int(np.flatnonzero(ornt[:, 0] == PLANE_AXIS[plane])[0])
    if mask is None or not mask.any():
        return length // 2
    other = tuple(axis for axis in range(3) if axis != voxel_axis)
    return int(np.argmax(mask.sum(axis=other)))


def _window(ct: np.ndarray, center: float, width: float) -> np.ndarray:
    low, high = center - width / 2, center + width / 2
    return np.clip((ct.astype(np.float32) - low) / max(high - low, 1.0), 0, 1)


def _composite(
    gray: np.ndarray,
    reference: np.ndarray | None,
    prediction: np.ndarray | None,
    opacity: float,
) -> np.ndarray:
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    ref = np.zeros(gray.shape, bool) if reference is None else reference
    pred = np.zeros(gray.shape, bool) if prediction is None else prediction
    for region, colour in (
        (ref & ~pred, REFERENCE_RGB),
        (pred & ~ref, PREDICTION_RGB),
        (ref & pred, OVERLAP_RGB),
    ):
        rgb[region] = (1 - opacity) * rgb[region] + opacity * np.asarray(colour)
    return rgb


def _crop_box(masks: list[np.ndarray | None], shape: tuple[int, int], margin_px: tuple[int, int]):
    union = np.zeros(shape, bool)
    for mask in masks:
        if mask is not None:
            union |= mask
    if not union.any():
        return slice(None), slice(None)
    rows = np.flatnonzero(union.any(axis=1))
    cols = np.flatnonzero(union.any(axis=0))
    return (
        slice(max(0, rows[0] - margin_px[0]), min(shape[0], rows[-1] + margin_px[0] + 1)),
        slice(max(0, cols[0] - margin_px[1]), min(shape[1], cols[-1] + margin_px[1] + 1)),
    )


def _format(value: object, digits: int = 3) -> str:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "n/a"
    if np.isnan(number):
        return "n/a"
    if np.isinf(number):
        return "inf"
    return f"{number:.{digits}f}"


def case_overlay_figure(
    case_id: str,
    ct_path: str | Path,
    reference_path: str | Path | None,
    prediction_path: str | Path | None,
    *,
    scores: Mapping[str, object] | None = None,
    window: tuple[float, float] = (40.0, 400.0),
    opacity: float = 0.45,
    zoom_margin_mm: float | None = 40.0,
) -> Figure:
    """Three-plane overlay at the slices with the largest radiologist mask area.

    If the radiologist mask is missing or empty the MONAI mask chooses the slices.
    ``zoom_margin_mm=None`` shows the full field of view.
    """
    ct_image = nib.load(str(ct_path))
    shape = tuple(int(v) for v in ct_image.shape[:3])
    ornt = io_orientation(ct_image.affine)
    zooms = np.asarray(ct_image.header.get_zooms()[:3], dtype=float)
    reference = _load_mask(Path(reference_path) if reference_path else None, shape)
    prediction = _load_mask(Path(prediction_path) if prediction_path else None, shape)
    chooser = reference if reference is not None and reference.any() else prediction

    figure = Figure(figsize=(15, 5.6), facecolor="white")
    axes = figure.subplots(1, 3)
    for ax, plane in zip(axes, ("axial", "coronal", "sagittal"), strict=True):
        voxel_axis = int(np.flatnonzero(ornt[:, 0] == PLANE_AXIS[plane])[0])
        index = _best_voxel_index(chooser, ornt, plane, shape[voxel_axis])
        ct2d = _display(_canonical_slice(ct_image.dataobj, ornt, plane, index), plane)
        ref2d = None if reference is None else _display(
            _canonical_slice(reference, ornt, plane, index), plane)
        pred2d = None if prediction is None else _display(
            _canonical_slice(prediction, ornt, plane, index), plane)
        row_mm, col_mm = _plane_spacing(zooms, ornt, plane)
        if zoom_margin_mm is not None:
            margin = (int(zoom_margin_mm / row_mm), int(zoom_margin_mm / col_mm))
            rows, cols = _crop_box([ref2d, pred2d], ct2d.shape, margin)
            ct2d = ct2d[rows, cols]
            ref2d = None if ref2d is None else ref2d[rows, cols]
            pred2d = None if pred2d is None else pred2d[rows, cols]
        extent = (0.0, ct2d.shape[1] * col_mm, ct2d.shape[0] * row_mm, 0.0)
        ax.imshow(
            _composite(_window(ct2d, *window), ref2d, pred2d, opacity),
            extent=extent,
            interpolation="nearest",
        )
        for mask, colour in ((ref2d, REFERENCE_RGB), (pred2d, PREDICTION_RGB)):
            if mask is not None and mask.any() and not mask.all():
                ax.contour(mask.astype(float), levels=[0.5], colors=[colour],
                           linewidths=0.9, extent=extent, origin="upper")
        left, right, top, bottom = PLANE_LETTERS[plane]
        for text, xy, align in (
            (left, (0.02, 0.5), ("left", "center")),
            (right, (0.98, 0.5), ("right", "center")),
            (top, (0.5, 0.98), ("center", "top")),
            (bottom, (0.5, 0.02), ("center", "bottom")),
        ):
            ax.text(*xy, text, transform=ax.transAxes, ha=align[0], va=align[1],
                    color="white", fontsize=10, fontweight="bold")
        ax.set_title(f"{plane}  slice {index}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    scores = scores or {}
    title = (
        f"{case_id}    IoU {_format(scores.get('jaccard'))}    "
        f"Dice {_format(scores.get('dice'))}    "
        f"HD95 {_format(scores.get('hausdorff95_mm'), 1)} mm    "
        f"volume ref {_format(scores.get('reference_volume_ml'), 1)} / "
        f"MONAI {_format(scores.get('prediction_volume_ml'), 1)} ml"
    )
    if reference is None:
        title = f"{case_id}    no radiologist mask"
    figure.suptitle(title, fontsize=12)
    figure.legend(
        handles=[
            Patch(color=REFERENCE_RGB, label="radiologist only"),
            Patch(color=PREDICTION_RGB, label="MONAI only"),
            Patch(color=OVERLAP_RGB, label="both"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    figure.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.08, wspace=0.04)
    return figure


def save_case_overlays(
    scores: pd.DataFrame,
    ct_dir: str | Path,
    reference_dir: str | Path,
    prediction_dir: str | Path,
    output_dir: str | Path,
    *,
    dpi: int = 110,
    progress: bool = True,
    **figure_kwargs: object,
) -> pd.DataFrame:
    """Write ``<case_id>.png`` for every row of ``scores``. Returns path/error per case."""
    cts = list_nifti_cases(ct_dir)
    refs = list_nifti_cases(reference_dir)
    preds = list_nifti_cases(prediction_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in enumerate(scores.to_dict("records"), start=1):
        case_id = str(row["case_id"])
        if progress:
            print(f"overlay {index}/{len(scores)}  {case_id}", flush=True)
        if row.get("status") == "non_volumetric" or case_id not in cts:
            rows.append({"case_id": case_id, "png": "", "error": "skipped"})
            continue
        try:
            figure = case_overlay_figure(
                case_id, cts[case_id], refs.get(case_id), preds.get(case_id),
                scores=row, **figure_kwargs,
            )
            path = out / f"{case_id}.png"
            figure.savefig(path, dpi=dpi)
            rows.append({"case_id": case_id, "png": str(path), "error": ""})
        except Exception as exc:
            rows.append({"case_id": case_id, "png": "", "error": str(exc)})
    return pd.DataFrame(rows)


def score_distribution_figure(scores: pd.DataFrame) -> Figure:
    """Per-case IoU ranking, IoU/Dice distributions, and Bland-Altman volume agreement."""
    scored = scores[scores["status"] == "scored"] if "status" in scores else scores
    figure = Figure(figsize=(16, 5.2), facecolor="white")
    rank_ax, dist_ax, ba_ax = figure.subplots(
        1, 3, gridspec_kw={"width_ratios": [1.6, 1.0, 1.2]}
    )
    if scored.empty:
        for ax in (rank_ax, dist_ax, ba_ax):
            ax.text(0.5, 0.5, "no scored cases", ha="center", va="center")
            ax.set_axis_off()
        return figure

    ranked = scored.sort_values("jaccard", ascending=False)
    labels = [str(case)[:8] for case in ranked["case_id"]]
    rank_ax.bar(range(len(ranked)), ranked["jaccard"], color=(0.25, 0.45, 0.85))
    # Empty predictions have IoU 0 (no bar), so mark them explicitly.
    empty = np.flatnonzero(ranked["prediction_volume_ml"].to_numpy(dtype=float) == 0)
    if empty.size:
        rank_ax.scatter(empty, np.full(empty.size, 0.03), marker="x", s=40,
                        color=PREDICTION_RGB, zorder=3)
    for threshold in (0.5, 0.7):
        rank_ax.axhline(threshold, color="grey", linestyle=":", linewidth=1)
    rank_ax.set_xticks(range(len(ranked)), labels, rotation=90, fontsize=7)
    rank_ax.set_ylim(0, 1)
    rank_ax.set_ylabel("IoU (Jaccard)")
    rank_ax.set_title(f"Per-case IoU (n={len(ranked)}; red x = empty MONAI prediction)")

    data = [scored["jaccard"].astype(float), scored["dice"].astype(float)]
    dist_ax.boxplot(data, tick_labels=["IoU", "Dice"], widths=0.5, showfliers=False)
    rng = np.random.default_rng(0)
    for position, values in enumerate(data, start=1):
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        dist_ax.scatter(position + jitter, values, s=16, alpha=0.7, color=(0.25, 0.45, 0.85))
    dist_ax.set_ylim(0, 1)
    dist_ax.set_title("Overlap across the model")

    reference = scored["reference_volume_ml"].astype(float)
    prediction = scored["prediction_volume_ml"].astype(float)
    mean = (reference + prediction) / 2
    difference = prediction - reference
    ba_ax.scatter(mean, difference, s=18, color=(0.25, 0.45, 0.85))
    handles = []
    if len(difference) > 1:
        bias = float(difference.mean())
        sd = float(difference.std(ddof=1))
        for value, style in ((bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")):
            ba_ax.axhline(value, color="grey", linestyle=style, linewidth=1)
        handles = [
            Line2D([], [], color="grey", label=f"bias {bias:+.1f} ml"),
            Line2D([], [], color="grey", linestyle="--",
                   label=f"95% LoA {bias - 1.96 * sd:+.1f} to {bias + 1.96 * sd:+.1f}"),
        ]
    ba_ax.axhline(0, color="black", linewidth=0.6)
    ba_ax.set_xlabel("mean of radiologist and MONAI volume (ml)")
    ba_ax.set_ylabel("MONAI - radiologist (ml)")
    ba_ax.set_title("Volume agreement (Bland-Altman)")
    if handles:
        ba_ax.legend(handles=handles, fontsize=8, loc="best")
    figure.tight_layout()
    return figure
