from collections.abc import Callable
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

SHAPE = (20, 18, 24)
# Same axis order as the study CTs (right, posterior, superior), with a shifted origin.
AFFINE = np.array([[0.8, 0, 0, -50], [0, -0.8, 0, 70], [0, 0, 1.5, -300], [0, 0, 0, 1.0]])


def cube(start: int, stop: int, value: int = 1) -> np.ndarray:
    volume = np.zeros(SHAPE, dtype=np.uint8)
    volume[start:stop, start:stop, start:stop] = value
    return volume


@pytest.fixture
def save() -> Callable[..., Path]:
    def write(path: Path, data: np.ndarray, affine: np.ndarray = AFFINE) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(data, affine), path)
        return path

    return write
