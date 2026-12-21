"""Interactive notebook CT / mask overlay viewer using Plotly."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from spleen_segmenter.slice_server import _index_dir, _slice_2d, _window_uint8


def list_paired_case_ids(ct_dir: str | Path, pred_dir: str | Path) -> list[str]:
    cts = _index_dir(Path(ct_dir))
    preds = _index_dir(Path(pred_dir))
    return sorted(case_id for case_id in cts if case_id in preds)


def resolve_case_id(case: str | int | None, case_ids: list[str]) -> str:
    if not case_ids:
        raise FileNotFoundError("No CT/prediction pairs found in data/ct and data/predictions.")
    if case is None or case == "":
        return case_ids[0]
    if isinstance(case, (int, np.integer)) or (isinstance(case, str) and case.strip().isdigit()):
        index = int(case)
        if index < 0 or index >= len(case_ids):
            raise IndexError(f"VIEW_CASE index {index} is outside 0..{len(case_ids) - 1}")
        return case_ids[index]
    case_s = str(case)
    if case_s in case_ids:
        return case_s
    matches = [item for item in case_ids if item.startswith(case_s)]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"Unknown VIEW_CASE {case_s!r}. Valid indices: 0..{len(case_ids) - 1}")


def _stride_xy(shape: tuple[int, int, int], max_xy: int) -> tuple[int, int]:
    nx, ny, _nz = shape
    step_xy = max(1, int(np.ceil(max(nx, ny) / max_xy)))
    return step_xy, step_xy


def _slice_indices(mask: np.ndarray, plane: str, max_slices: int) -> np.ndarray:
    axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
    length = mask.shape[axis]
    if mask.any():
        occupied = np.any(mask, axis=tuple(i for i in range(3) if i != axis))
        loc = np.flatnonzero(occupied)
        start, stop = int(loc[0]), int(loc[-1])
        pad = max(1, (stop - start) // 5)
        start = max(0, start - pad)
        stop = min(length - 1, stop + pad)
    else:
        start, stop = 0, length - 1
    count = min(max_slices, stop - start + 1)
    return np.unique(np.linspace(start, stop, num=max(1, count), dtype=int))


def _blend_masks(
    rgb: np.ndarray,
    ref_slice: np.ndarray | None,
    pred_slice: np.ndarray | None,
    opacity: float,
) -> None:
    """Exclusive colours: green radiologist only, red MONAI only, yellow both."""
    ref = np.zeros(rgb.shape[:2], bool) if ref_slice is None else ref_slice
    pred = np.zeros(rgb.shape[:2], bool) if pred_slice is None else pred_slice
    for region, colour in (
        (ref & ~pred, (0, 255, 0)),
        (pred & ~ref, (255, 0, 0)),
        (ref & pred, (255, 255, 0)),
    ):
        rgb[region] = (1.0 - opacity) * rgb[region] + opacity * np.array(colour)


def _overlay_jpeg(
    ct: np.ndarray,
    pred: np.ndarray,
    ref: np.ndarray | None,
    plane: str,
    index: int,
    *,
    quality: int,
) -> str:
    gray = _window_uint8(_slice_2d(ct, plane, index), 40, 400)
    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    pred_slice = _slice_2d(pred, plane, index)
    ref_slice = None if ref is None else _slice_2d(ref, plane, index)
    _blend_masks(rgb, ref_slice, pred_slice, 0.45)
    image = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _load_downsampled(
    ct_path: Path,
    pred_path: Path,
    ref_path: Path | None,
    max_xy: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    ct = np.asanyarray(nib.load(str(ct_path)).dataobj)
    pred = np.asanyarray(nib.load(str(pred_path)).dataobj) > 0
    if pred.shape != ct.shape:
        raise ValueError(f"{ct_path.name} prediction shape {pred.shape} != CT {ct.shape}")
    ref = None
    if ref_path is not None and ref_path.is_file():
        ref_arr = np.asanyarray(nib.load(str(ref_path)).dataobj) > 0
        if ref_arr.shape == ct.shape:
            ref = ref_arr
        else:
            print(
                f"warning: {ref_path.name} shape {ref_arr.shape} != CT {ct.shape}; "
                "radiologist mask not shown",
                flush=True,
            )
    sx, sy = _stride_xy(tuple(int(v) for v in ct.shape), max_xy)
    ct_ds = np.ascontiguousarray(ct[::sx, ::sy, :])
    pred_ds = np.ascontiguousarray(pred[::sx, ::sy, :])
    ref_ds = None if ref is None else np.ascontiguousarray(ref[::sx, ::sy, :])
    return ct_ds, pred_ds, ref_ds


def _slider(steps: list[dict[str, object]], active: int) -> dict[str, object]:
    return {
        "active": int(active),
        "pad": {"t": 35, "b": 10},
        "currentvalue": {"prefix": "Slice ", "font": {"size": 14}},
        "len": 0.92,
        "x": 0.04,
        "steps": steps,
    }


def overlay_viewer_figure(
    ct_dir: str | Path,
    pred_dir: str | Path,
    ref_dir: str | Path | None = None,
    *,
    max_xy: int = 176,
    max_slices: int = 64,
    jpeg_quality: int = 45,
    plane: str = "axial",
    max_cases: int | None = None,
):
    """Plotly figure with a case dropdown and a slice slider."""
    import plotly.graph_objects as go

    if plane not in {"axial", "coronal", "sagittal"}:
        raise ValueError(f"Unsupported plane {plane!r}")

    ct_dir = Path(ct_dir)
    pred_dir = Path(pred_dir)
    ref_dir = Path(ref_dir) if ref_dir is not None else Path()
    case_ids = list_paired_case_ids(ct_dir, pred_dir)
    if max_cases is not None:
        case_ids = case_ids[: max(0, max_cases)]
    if not case_ids:
        raise FileNotFoundError("No CT/prediction pairs found in data/ct and data/predictions.")
    cts = _index_dir(ct_dir)
    preds = _index_dir(pred_dir)
    refs = _index_dir(ref_dir) if ref_dir.is_dir() else {}

    series: list[tuple[str, list[str], int]] = []
    for index, case_id in enumerate(case_ids):
        print(f"viewer {index + 1}/{len(case_ids)}  {case_id}", flush=True)
        ct, pred, ref = _load_downsampled(
            cts[case_id],
            preds[case_id],
            refs.get(case_id),
            max_xy,
        )
        indices = _slice_indices(pred if ref is None else pred | ref, plane, max_slices)
        uris = [
            _overlay_jpeg(ct, pred, ref, plane, int(idx), quality=jpeg_quality) for idx in indices
        ]
        series.append((case_id, uris, len(uris) // 2))

    buttons = []
    for index, (case_id, uris, active) in enumerate(series):
        steps = [
            {
                "label": str(slice_i),
                "method": "restyle",
                "args": [{"source": [uri]}, [0]],
            }
            for slice_i, uri in enumerate(uris)
        ]
        title = f"{index:02d}  {case_id}  ·  {plane}"
        buttons.append(
            {
                "label": f"{index:02d}  {case_id[:32]}",
                "method": "update",
                "args": [
                    {"source": [uris[active]]},
                    {
                        "title": {"text": title},
                        "sliders": [_slider(steps, active)],
                    },
                ],
            }
        )

    first_id, first_uris, first_active = series[0]
    first_steps = [
        {
            "label": str(slice_i),
            "method": "restyle",
            "args": [{"source": [uri]}, [0]],
        }
        for slice_i, uri in enumerate(first_uris)
    ]
    figure = go.Figure(go.Image(source=first_uris[first_active], hoverinfo="skip"))
    figure.update_layout(
        title={"text": f"00  {first_id}  ·  {plane}"},
        sliders=[_slider(first_steps, first_active)],
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "x": 0.0,
                "y": 1.15,
                "xanchor": "left",
                "showactive": True,
                "active": 0,
                "pad": {"r": 10},
                "bgcolor": "#222222",
                "font": {"color": "#eeeeee"},
            }
        ],
        margin={"l": 10, "r": 10, "t": 80, "b": 70},
        height=760,
        paper_bgcolor="#111111",
        plot_bgcolor="#000000",
        font={"color": "#eeeeee"},
        annotations=[
            {
                "text": (
                    "Select a CT, then drag the slice slider. "
                    "Red = MONAI only. Green = radiologist only. Yellow = both."
                ),
                "x": 0.0,
                "y": 1.24,
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
                "xanchor": "left",
                "font": {"size": 12, "color": "#cccccc"},
            }
        ],
    )
    figure.update_xaxes(visible=False, showgrid=False)
    figure.update_yaxes(visible=False, showgrid=False, scaleanchor="x")
    return figure
