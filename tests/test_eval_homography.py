import math

import numpy as np
import pytest

from scripts.eval_homography import (RANSAC_V1, auc, bootstrap_ci, corner_error, estimate, group_by_pair,
                                     json_safe, metrics, summarise, window_error)
from scripts.match_pairs import H_IMG, W, sample_homography, warp_points


def test_auc_toy():
    # Half the cases perfect, half failed: recall is 0.5 at every error, so AUC = 0.5.
    a = auc([0, 0, math.inf, math.inf])
    assert all(v == pytest.approx(0.5) for v in a.values())


def test_auc_values():
    assert auc([0.0])[5] == pytest.approx(1.0)
    assert auc([math.inf])[5] == 0.0
    assert auc([10.0])[5] == 0.0  # beyond the threshold
    # One case at 2.5 px: recall rises linearly from 0 to 1 over [0, 2.5], then stays at 1.
    assert auc([2.5])[5] == pytest.approx((0.5 * 2.5 + 2.5) / 5)


def test_corner_error():
    rng = np.random.default_rng(0)
    H = sample_homography(rng, W, H_IMG)
    assert corner_error(H, H) == pytest.approx(0.0, abs=1e-9)
    shift = np.array([[1, 0, 3], [0, 1, 4], [0, 0, 1]], dtype=np.float64)
    assert corner_error(shift @ H, H) == pytest.approx(5.0)
    assert corner_error(None, H) == math.inf


def test_window_error():
    rng = np.random.default_rng(0)
    H = sample_homography(rng, W, H_IMG)
    corners1 = np.array([[0, 0], [383, 0], [383, 255], [0, 255]], dtype=np.float64)
    assert window_error(H, H, corners1) == pytest.approx(0.0, abs=1e-9)
    shift = np.array([[1, 0, 3], [0, 1, 4], [0, 0, 1]], dtype=np.float64)
    assert window_error(shift @ H, H, corners1) == pytest.approx(5.0)  # measured in image1 pixels
    assert window_error(None, H, corners1) == math.inf


def test_estimate_recovers_h():
    rng = np.random.default_rng(1)
    H = sample_homography(rng, W, H_IMG)
    pts0 = rng.uniform([0, 0], [W, H_IMG], size=(200, 2))
    pts1 = warp_points(H, pts0)
    pts1[:40] += rng.uniform(-100, 100, size=(40, 2))  # 20% outliers
    for ransac in (None, RANSAC_V1):  # protocol default and the first protocol's plain RANSAC
        H_est, n_inliers = estimate(pts0, pts1) if ransac is None else estimate(pts0, pts1, ransac)
        assert corner_error(H_est, H) < 1e-3
        assert n_inliers >= 160
    assert estimate(pts0[:3], pts1[:3]) == (None, 0)


def test_metrics_and_bootstrap():
    errors = np.array([[0.5, 2.0], [4.0, math.inf], [12.0, 30.0]])
    m = metrics(errors.ravel())
    assert m['n'] == 6 and m['n_estimated'] == 5
    assert m['success3'] == pytest.approx(2 / 6)
    assert m['success10'] == pytest.approx(3 / 6)
    ci = bootstrap_ci(errors, n_boot=200)
    for k, (lo, hi) in ci.items():
        assert 0 <= lo <= hi <= 1


def test_group_by_pair():
    rows = [{'name': 'b.png', 'warp_id': 1, 'corner_error': 2.0},
            {'name': 'a.png', 'warp_id': 0, 'corner_error': 1.0},
            {'name': 'b.png', 'warp_id': 0, 'corner_error': 3.0},
            {'name': 'a.png', 'warp_id': 1, 'corner_error': math.inf}]
    names, errs = group_by_pair(rows)
    assert names == ['a.png', 'b.png']
    assert errs.tolist() == [[1.0, math.inf], [3.0, 2.0]]


def test_pick_checkpoint_ties_go_to_earlier_step():
    from scripts.select_checkpoint import pick
    rows = [{'step': 366, 'auc10': 0.1}, {'step': 732, 'auc10': 0.3}, {'step': 1098, 'auc10': 0.3}]
    assert pick(rows)['step'] == 732


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        auc([])
    with pytest.raises(ValueError):
        auc([1.0, math.nan])
    with pytest.raises(ValueError):
        group_by_pair([{'name': 'a.png', 'warp_id': 0, 'corner_error': 1.0},
                       {'name': 'a.png', 'warp_id': 0, 'corner_error': 2.0}])
    with pytest.raises(ValueError):
        summarise([{'name': 'a.png', 'warp_id': 0, 'corner_error': 1.0, 'day_night': 'X',
                    'n_matches': 10, 'inlier_ratio': 0.5}], n_boot=0, seed=0)
    from scripts.select_checkpoint import pick
    with pytest.raises(ValueError):
        pick([{'step': 366, 'auc10': math.nan}, {'step': 732, 'auc10': 0.8}])


def test_bootstrap_custom_keys_and_strict_json():
    ci = bootstrap_ci(np.array([[1.0], [20.0], [math.inf]]), n_boot=50, keys=['auc15', 'success5'])
    assert set(ci) == {'auc15', 'success5'}
    assert json_safe({'a': [math.inf, 1.0], 'b': math.nan}) == {'a': [None, 1.0], 'b': None}
