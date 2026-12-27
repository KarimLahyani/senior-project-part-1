"""Corrected reference for the camera offset (scripts/check_camera_offset.py)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_camera_offset import X, Y, corrected_reference, offset_at  # noqa: E402
from scripts.eval_homography import corner_error  # noqa: E402

FIELD = np.array(json.loads((ROOT / 'results/camera_offset/field.json').read_text())['offset'])
H = np.array(json.loads((ROOT / 'data/msrs/test_warps.json').read_text())['H']['01277N.png'][1])


def test_offset_is_the_measured_value_at_the_box_centres():
    centres = np.array([[x, y] for y in Y for x in X], float)
    assert np.allclose(offset_at(centres, FIELD), FIELD.reshape(-1, 2))
    assert np.allclose(offset_at(np.array([[0.0, 0.0]]), FIELD), FIELD[0, 0])  # constant outside the grid


def test_no_offset_gives_the_dataset_reference():
    assert corner_error(corrected_reference(H, np.zeros_like(FIELD)), H) < 0.01


def test_uniform_offset_shifts_the_reference():
    shifted = corrected_reference(H, np.full_like(FIELD, 3.0))
    p = np.array([300.0, 200.0, 1.0])
    a, b = shifted @ (p + [3, 3, 0]), H @ p
    assert np.allclose(a / a[2], b / b[2], atol=1e-6)
