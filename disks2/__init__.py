import math

import cv2
import numpy as np
from scipy.spatial.distance import pdist

_ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
_ARUCO_IDS = np.array([13, 10, 7], dtype=np.int32)

_ARUCO_MARKER_SIZE = 19.00e-3
_ARUCO_MARKER_DISTANCE_V = 1.47e-3
_ARUCO_MARKER_DISTANCE_H = 87.68e-3

_ARUCO_MARKER_CORNERS = np.array(
    [
        [
            [0.0, 0.0, 0.0],
            [_ARUCO_MARKER_SIZE, 0.0, 0.0],
            [_ARUCO_MARKER_SIZE, _ARUCO_MARKER_SIZE, 0.0],
            [0.0, _ARUCO_MARKER_SIZE, 0.0],
        ],
        [
            [0.0, _ARUCO_MARKER_SIZE + _ARUCO_MARKER_DISTANCE_V, 0.0],
            [_ARUCO_MARKER_SIZE, _ARUCO_MARKER_SIZE + _ARUCO_MARKER_DISTANCE_V, 0.0],
            [
                _ARUCO_MARKER_SIZE,
                _ARUCO_MARKER_SIZE * 2 + _ARUCO_MARKER_DISTANCE_V,
                0.0,
            ],
            [0.0, _ARUCO_MARKER_SIZE * 2 + _ARUCO_MARKER_DISTANCE_V, 0.0],
        ],
        [
            [_ARUCO_MARKER_SIZE + _ARUCO_MARKER_DISTANCE_H, 0.0, 0.0],
            [_ARUCO_MARKER_SIZE * 2 + _ARUCO_MARKER_DISTANCE_H, 0.0, 0.0],
            [
                _ARUCO_MARKER_SIZE * 2 + _ARUCO_MARKER_DISTANCE_H,
                _ARUCO_MARKER_SIZE,
                0.0,
            ],
            [_ARUCO_MARKER_SIZE + _ARUCO_MARKER_DISTANCE_H, _ARUCO_MARKER_SIZE, 0.0],
        ],
    ],
    dtype=np.float32,
)

_ARUCO_BOARD = cv2.aruco.Board(_ARUCO_MARKER_CORNERS, _ARUCO_DICT, _ARUCO_IDS)

_ARUCO_DETECTOR_PARAMS = cv2.aruco.DetectorParameters()
_ARUCO_DETECTOR_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
_ARUCO_DETECTOR_PARAMS.cornerRefinementWinSize = 5
_ARUCO_DETECTOR_PARAMS.cornerRefinementMaxIterations = 1_000
_ARUCO_DETECTOR_PARAMS.cornerRefinementMinAccuracy = 0.1

_ARUCO_DETECTOR = cv2.aruco.ArucoDetector(_ARUCO_DICT, _ARUCO_DETECTOR_PARAMS)


_DISK_RADIUS = 3.37e-3 / 2
_FIRST_DISK_CENTER = np.array(
    [_ARUCO_MARKER_SIZE + 17.38e-3 + _DISK_RADIUS, 3.50e-3 + _DISK_RADIUS],
    dtype=np.float32,
)
_DISK_OFFSET = np.array([20.79e-3, 7.41e-3], dtype=np.float32)
_DISK_ROWS = 5
_DISK_COLS = 4
_DISK_CENTERS = np.array(
    [
        [
            _FIRST_DISK_CENTER[0] + col * _DISK_OFFSET[0],
            _FIRST_DISK_CENTER[1] + row * _DISK_OFFSET[1],
        ]
        for col in range(_DISK_COLS)
        for row in range(_DISK_ROWS)
    ],
    dtype=np.float32,
)


def perspective_crop(img: np.ndarray, /) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    corners, ids, rejected = _ARUCO_DETECTOR.detectMarkers(
        blurred, _ARUCO_MARKER_CORNERS, _ARUCO_IDS
    )
    corners, ids, rejected, _ = _ARUCO_DETECTOR.refineDetectedMarkers(
        gray, _ARUCO_BOARD, corners, ids, rejected
    )

    if ids is None:
        msg = "No ArUco markers detected."
        raise ValueError(msg)

    ids = np.ravel(ids)

    if len(ids) == 1:
        msg = "Only one ArUco marker detected (need at least two)."
        raise ValueError(msg)

    dst, src = _ARUCO_BOARD.matchImagePoints(corners, ids)

    src = src.reshape((-1, src.shape[-1]))
    dst = dst.reshape((-1, dst.shape[-1]))

    pixel_density = np.median(pdist(src) / pdist(dst))

    dst *= pixel_density

    homography, _ = cv2.findHomography(src, dst[..., :2])

    return cv2.warpPerspective(
        img,
        homography,
        (
            math.ceil(
                (_ARUCO_MARKER_SIZE * 2 + _ARUCO_MARKER_DISTANCE_H) * pixel_density
            ),
            math.ceil(
                (_ARUCO_MARKER_SIZE * 2 + _ARUCO_MARKER_DISTANCE_V) * pixel_density
            ),
        ),
    )


def find_disks(img: np.ndarray, /) -> np.ndarray:
    pixel_density = img.shape[0] / (_ARUCO_MARKER_SIZE * 2 + _ARUCO_MARKER_DISTANCE_V)

    centers = _DISK_CENTERS * pixel_density
    radius = _DISK_RADIUS * pixel_density

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    gray = cv2.medianBlur(gray, 9)

    ret = np.empty((centers.shape[0], 3), dtype=np.float32)

    for i, center in enumerate(centers, start=1):
        circles = cv2.HoughCircles(
            gray[
                round(center[1] - radius * 2) : round(center[1] + radius * 2),
                round(center[0] - radius * 2) : round(center[0] + radius * 2),
            ],
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=np.inf,
            param1=100,
            param2=10,
            minRadius=round(radius * 0.9),
            maxRadius=round(radius * 1.2),
        )

        if circles is None:
            msg = f"Failed to detect disk #{i}."
            raise ValueError(msg)

        (x, y, r) = circles[0][0]
        ret[i - 1, 0] = x + center[0] - radius * 2
        ret[i - 1, 1] = y + center[1] - radius * 2
        ret[i - 1, 2] = 0.8 * r

    return ret
