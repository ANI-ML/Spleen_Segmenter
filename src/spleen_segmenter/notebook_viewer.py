"""Interactive viewer: pick a case from a menu and slide through its slices."""

from __future__ import annotations

import base64
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from spleen_segmenter.images import (
    PLANE_AXIS,
    display_slice,
    display_spacing,
    draw_overlay,
    is_volumetric,
    list_nifti_cases,
    ras_spacing,
    read_hu,
    read_mask,
    to_picture,
    to_ras,
)


def _slices_to_show(masks: np.ndarray, plane: str, max_slices: int) -> np.ndarray:
    """Evenly spaced slices across both masks plus a margin (the whole CT if empty)."""
    axis = PLANE_AXIS[plane]
    marked = np.flatnonzero(masks.any(axis=tuple(a for a in range(3) if a != axis)))
    first, last = (marked[0], marked[-1]) if marked.size else (0, masks.shape[axis] - 1)
    margin = max(1, (last - first) // 5)
    first, last = max(0, first - margin), min(masks.shape[axis] - 1, last + margin)
    return np.unique(np.linspace(first, last, min(max_slices, last - first + 1), dtype=int))


def _case_frames(
    ct_path: Path,
    radiologist_path: Path | None,
    monai_path: Path,
    plane: str,
    max_side: int,
    max_slices: int,
) -> list[tuple[int, str]]:
    """Draw one case as ``(slice index, embedded JPEG)`` pairs."""
    affine = nib.load(ct_path).affine
    ct = to_ras(read_hu(ct_path), affine)
    monai = to_ras(read_mask(monai_path), affine)
    radiologist = (
        to_ras(read_mask(radiologist_path), affine) if radiologist_path else np.zeros_like(monai)
    )
    spacing = display_spacing(ras_spacing(affine), plane)
    frames = []
    for index in _slices_to_show(radiologist | monai, plane, max_slices):
        layers = (display_slice(volume, plane, index) for volume in (ct, radiologist, monai))
        buffer = io.BytesIO()
        to_picture(draw_overlay(*layers), spacing, max_side).save(buffer, "JPEG", quality=60)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        frames.append((int(index), f"data:image/jpeg;base64,{encoded}"))
    return frames


def _slider(frames: list[tuple[int, str]]) -> dict[str, object]:
    return {
        "active": len(frames) // 2,
        "currentvalue": {"prefix": "Slice "},
        "steps": [
            {"label": str(index), "method": "restyle", "args": [{"source": [picture]}, [0]]}
            for index, picture in frames
        ],
    }


def overlay_viewer_figure(
    ct_dir: str | Path,
    monai_dir: str | Path,
    radiologist_dir: str | Path,
    *,
    plane: str = "axial",
    max_side: int = 256,
    max_slices: int = 48,
    workers: int = 3,
):
    """Build a Plotly figure with a case menu and a slice slider.

    Every picture is embedded, so the saved HTML opens anywhere without this package.
    """
    import plotly.graph_objects as go

    if plane not in PLANE_AXIS:
        raise ValueError(f"plane must be one of {', '.join(PLANE_AXIS)}, not {plane!r}")
    cts, monai = list_nifti_cases(ct_dir), list_nifti_cases(monai_dir)
    radiologist = list_nifti_cases(radiologist_dir)
    case_ids = [case for case in cts if case in monai and is_volumetric(cts[case])]
    if not case_ids:
        raise FileNotFoundError("No CT has a MONAI mask yet")

    def load(case_id: str) -> list[tuple[int, str]]:
        paths = cts[case_id], radiologist.get(case_id), monai[case_id]
        return _case_frames(*paths, plane, max_side, max_slices)

    with ThreadPoolExecutor(workers) as pool:
        cases = dict(zip(case_ids, pool.map(load, case_ids), strict=True))

    menu = [
        {
            "label": f"{number:02d}  {case_id[:17]}",
            "method": "update",
            "args": [
                {"source": [frames[len(frames) // 2][1]]},
                {"title.text": f"{case_id}, {plane}", "sliders": [_slider(frames)]},
            ],
        }
        for number, (case_id, frames) in enumerate(cases.items())
    ]
    first_id, first_frames = next(iter(cases.items()))
    figure = go.Figure(go.Image(source=first_frames[len(first_frames) // 2][1], hoverinfo="skip"))
    figure.update_layout(
        title={"text": f"{first_id}, {plane}"},
        sliders=[_slider(first_frames)],
        updatemenus=[{"buttons": menu, "x": 0, "xanchor": "left", "y": 1.12}],
        height=760,
        margin={"l": 10, "r": 10, "t": 110, "b": 70},
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False, scaleanchor="x")
    return figure
