import json
import socket
import urllib.request

import numpy as np
import pytest
from conftest import SHAPE, cube

from spleen_segmenter.notebook_viewer import overlay_viewer_figure
from spleen_segmenter.slice_server import start_overlay_server


@pytest.fixture
def folders(tmp_path, save):
    for case_id in ("case-a", "case-b"):
        save(tmp_path / f"ct/{case_id}.nii.gz", np.full(SHAPE, 40, np.int16))
        save(tmp_path / f"monai/{case_id}.nii.gz", cube(5, 8))
    save(tmp_path / "radiologist/case-a.nii.gz", cube(12, 15))
    return tmp_path / "ct", tmp_path / "monai", tmp_path / "radiologist"


def test_notebook_viewer_has_a_case_menu_and_covers_both_masks(folders) -> None:
    pytest.importorskip("plotly")
    figure = overlay_viewer_figure(*folders)
    menu = figure.layout.updatemenus[0].buttons
    assert [button.label[4:] for button in menu] == ["case-a", "case-b"]
    shown = [int(step.label) for step in figure.layout.sliders[0].steps]
    # MONAI marks slices 5-7 and the radiologist 12-14: both must be reachable.
    assert min(shown) <= 5 and max(shown) >= 14


def test_browser_viewer_serves_cases_and_slices(folders) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = start_overlay_server(*folders, port=port)

    def get(path: str) -> bytes:
        return urllib.request.urlopen(url + path).read()

    cases = json.loads(get("cases"))
    assert [case["has_reference"] for case in cases] == [True, False]
    assert json.loads(get("info?case=case-a"))["shape"] == list(SHAPE)
    for plane in ("axial", "coronal", "sagittal"):
        assert get(f"slice?case=case-a&plane={plane}&index=6").startswith(b"\xff\xd8")
