from pathlib import Path

import cv2
import numpy as np
import pytest

from disks2 import find_disks, perspective_crop

_IMG_PATHS = list(Path(__file__).parent.glob("*.JPG"))


@pytest.mark.parametrize("img_path", _IMG_PATHS)
def test_perspective_crop(img_path: Path) -> None:
    img = cv2.imread(str(img_path))
    assert img is not None
    cropped = perspective_crop(img)
    assert cropped.shape[0] > 0
    assert cropped.shape[1] > 0
    assert cropped.shape[0] < img.shape[0]
    assert cropped.shape[1] < img.shape[1]


@pytest.mark.parametrize("img_path", _IMG_PATHS)
def test_find_disks(img_path: Path) -> None:
    img = cv2.imread(str(img_path))
    assert img is not None
    img = perspective_crop(img)
    circles = find_disks(img)
    assert np.shape(circles) == (20, 3)
