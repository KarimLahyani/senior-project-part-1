"""Alignment check of the RoadScene pairs (scripts/check_roadscene_alignment.py)."""
import cv2
import numpy as np

from scripts.check_roadscene_alignment import GRID, align
from scripts.match_pairs import warp_points


def shapes():
    rng = np.random.default_rng(0)
    img = np.full((480, 640), 90, np.uint8)
    for _ in range(40):
        centre, size = rng.integers([0, 0], [640, 480]), rng.integers(15, 60, 2)
        cv2.ellipse(img, centre.tolist(), size.tolist(), float(rng.uniform(0, 180)), 0, 360, int(rng.integers(0, 255)), -1)
    return img


def test_known_homography_is_recovered_from_edges():
    rgb = shapes()
    T = np.array([[1.01, 0.004, -5.0], [-0.003, 0.995, 3.0], [1e-5, -5e-6, 1.0]])  # thermal pixel -> RGB pixel
    thermal = 255 - cv2.warpPerspective(rgb, T, (640, 480), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REFLECT)  # inverted: only the edges agree
    A = align(rgb, thermal)
    assert np.linalg.norm(warp_points(A, GRID) - warp_points(T, GRID), axis=1).mean() < 0.2


def test_image_without_edges_is_not_measured():
    assert align(shapes(), np.full((480, 640), 100, np.uint8)) is None
