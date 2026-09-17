from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from spleen_segmenter.notebook_viewer import overlay_viewer_figure, resolve_case_id


def _save(path: Path, data: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), path)


def test_overlay_viewer_figure_has_case_menu_and_slider(tmp_path: Path) -> None:
    plotly = pytest.importorskip("plotly")
    del plotly
    ct_dir = tmp_path / "ct"
    pred_dir = tmp_path / "pred"
    ref_dir = tmp_path / "ref"
    ct_dir.mkdir()
    pred_dir.mkdir()
    ref_dir.mkdir()
    ct = np.zeros((12, 10, 8), dtype=np.float32)
    ct[4:8, 3:7, 2:6] = 80
    pred = np.zeros((12, 10, 8), dtype=np.uint8)
    pred[5:7, 4:6, 3:5] = 1
    _save(ct_dir / "case-a.nii.gz", ct)
    _save(pred_dir / "case-a.nii.gz", pred)
    _save(ct_dir / "case-b.nii.gz", ct)
    _save(pred_dir / "case-b.nii.gz", pred)

    figure = overlay_viewer_figure(
        ct_dir,
        pred_dir,
        ref_dir,
        max_xy=12,
        max_slices=4,
    )

    assert figure.layout.sliders
    assert figure.layout.updatemenus
    buttons = figure.layout.updatemenus[0].buttons
    assert len(buttons) == 2
    assert "case-a" in buttons[0].label
    assert "case-b" in buttons[1].label
    assert len(figure.layout.sliders[0].steps) >= 1


def test_resolve_case_id_accepts_index_and_prefix() -> None:
    ids = ["alpha-one", "beta-two"]
    assert resolve_case_id(None, ids) == "alpha-one"
    assert resolve_case_id(1, ids) == "beta-two"
    assert resolve_case_id("beta", ids) == "beta-two"
