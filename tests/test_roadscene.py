"""RoadScene preparation (scripts/prepare_roadscene.py) and the unlabelled split."""
import cv2
import numpy as np
import pytest

from scripts.eval_homography import summarise
from scripts.prepare_roadscene import centred_region, cut


@pytest.mark.parametrize('w, h', [(520, 301), (351, 339), (597, 161), (640, 480)])
def test_region_is_centred_and_4_by_3(w, h):
    x0, y0, x1, y1 = centred_region(w, h)
    assert (x1 - x0) * w / ((y1 - y0) * h) == pytest.approx(4 / 3)
    assert x0 + x1 == pytest.approx(1) and y0 + y1 == pytest.approx(1)
    assert min(x0, y0) == pytest.approx(0) and max(x1, y1) <= 1


def test_stretched_high_resolution_image_lands_on_the_same_pixels():
    # The same blob, drawn at the same relative position in a small and in a larger, stretched image.
    def blob(w, h):
        y, x = np.mgrid[:h, :w]
        u, v = (x + 0.5) / w - 0.6, (y + 0.5) / h - 0.4
        return (255 * np.exp(-(u ** 2 + v ** 2) / (2 * 0.04 ** 2))).astype(np.uint8)

    def centre(img):
        m = cv2.moments(img)
        return np.array([m['m10'], m['m01']]) / m['m00']
    region = centred_region(500, 329)
    a, b = cut(blob(500, 329), region), cut(blob(1404, 1026), region)
    assert a.shape == b.shape == (480, 640)
    assert np.abs(centre(a) - centre(b)).max() < 0.1


def test_pairs_without_a_day_night_label_are_summarised():
    row = {'name': 'a.png', 'warp_id': 0, 'corner_error': 1.0, 'day_night': '', 'n_matches': 5,
           'inlier_ratio': 1.0, 'window_error': 1.0}
    assert list(summarise([row], 0, 0)) == ['all']
