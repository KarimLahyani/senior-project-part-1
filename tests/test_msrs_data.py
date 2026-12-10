import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.make_msrs_splits import BLOCKS, block_split, day_night, frame_id, make_splits
from scripts.make_warps import make_warps
from scripts.match_pairs import H_IMG, W, sample_homography, warp_points
from src.datasets.msrs_homography import (CROP_WH, MARGIN, RHO_EVAL, RHO_TRAIN, MSRSHomographyDataset,
                                          MIN_CORNER_W, crop_inside, homography_from_points,
                                          image_corner_w, place_window,
                                          sample_corner_warp, window_corners)

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / 'data/msrs/splits'
RAW = REPO / 'data/msrs/raw'


def test_day_night_label():
    assert day_night('00480D.png') == 'D'
    assert day_night('00683N.png') == 'N'
    with pytest.raises(ValueError):
        day_night('00001.png')


def test_block_split():
    assert frame_id('00881N.png') == 881
    # Block edges.
    assert [block_split(f'{i:05d}D.png') for i in (1, 497, 498, 677, 678, 1001)] == \
        ['train', 'train', 'val', 'val', 'train', 'train']
    assert [block_split(f'{i:05d}N.png') for i in (1002, 1188, 1189, 1376, 1377, 1401, 1402, 1606)] == \
        ['val', 'val', 'test', 'test', 'val', 'val', 'test', 'test']
    with pytest.raises(ValueError):
        block_split('01607D.png')
    # The blocks cover 1..1606 once each.
    ids = sorted(i for blocks in BLOCKS.values() for a, b in blocks for i in range(a, b + 1))
    assert ids == list(range(1, 1607))


def test_make_splits_keeps_official_test_apart():
    official = {'train': ['00001D.png', '00600D.png', '01200N.png'],
                'test': ['00002D.png', '01500D.png']}
    splits = make_splits(official)
    assert splits == {'train': ['00001D.png', '00002D.png'], 'val': ['00600D.png'],
                      'test': ['01200N.png', '01500D.png'],
                      'official_test': ['00002D.png', '01500D.png']}


def test_make_warps_matches_sampler_order():
    names = ['b.png', 'a.png', 'c.png']
    warps = make_warps(names, 0, n_warps=5)
    rng = np.random.default_rng(0)
    for name in sorted(names):
        assert len(warps['H'][name]) == len(warps['origin'][name]) == 5
        for H, origin, corners in zip(warps['H'][name], warps['origin'][name], warps['corners'][name]):
            H_ref, origin_ref, corners_ref = sample_corner_warp(rng, RHO_EVAL)
            np.testing.assert_array_equal(H, H_ref)
            np.testing.assert_array_equal(origin, origin_ref)
            np.testing.assert_array_equal(corners, corners_ref)


def make_raw(tmp_path, names, folder):
    for mod in ('vi', 'ir'):
        (tmp_path / 'raw' / folder / mod).mkdir(parents=True, exist_ok=True)
    for name in names:
        img = np.zeros((H_IMG, W), np.uint8)
        cv2.rectangle(img, (316, 236), (324, 244), 255, -1)  # bright square around (320, 240)
        for mod in ('vi', 'ir'):
            cv2.imwrite(str(tmp_path / 'raw' / folder / mod / name), img)


def fixed_warp(seed=3):
    return sample_corner_warp(np.random.default_rng(seed), RHO_EVAL)


def write_test_split(tmp_path, names, warp):
    H, origin, corners = warp
    (tmp_path / 'splits').mkdir()
    (tmp_path / 'splits/test.txt').write_text('\n'.join(names))
    eye = homography_from_points(window_corners() + [MARGIN, MARGIN], window_corners())  # undeformed window
    (tmp_path / 'test_warps.json').write_text(json.dumps({
        'n_warps': 2, 'crop_wh': list(CROP_WH),
        'H': {n: [eye.tolist(), H.tolist()] for n in names},
        'origin': {n: [[MARGIN, MARGIN], origin.tolist()] for n in names}}))


def test_homography_from_points():
    rng = np.random.default_rng(0)
    H = sample_homography(rng, W, H_IMG)
    src = rng.uniform(0, 400, size=(4, 2))
    H_fit = homography_from_points(src, warp_points(H, src))
    np.testing.assert_allclose(warp_points(H_fit, src), warp_points(H, src), atol=1e-6)
    w = np.c_[src, np.ones(4)] @ H_fit.T
    assert w[:, 2].min() > 0  # src maps on the positive side
    # RGB origin on the vanishing line: H[2,2] = 0, which a solve with H[2,2] = 1 cannot give.
    quad = np.array([[130, 131], [390, 4], [390, 385], [130, 258]], np.float64)
    H_fit = homography_from_points(quad, window_corners())
    np.testing.assert_allclose(warp_points(H_fit, quad), window_corners(), atol=1e-6)
    assert abs(H_fit[2, 2]) < 1e-9


def test_corner_warps_stay_inside_and_convex():
    rng = np.random.default_rng(0)
    cw, ch = CROP_WH
    for rho in (RHO_TRAIN, RHO_EVAL):
        for _ in range(5000):
            H, origin, corners = sample_corner_warp(rng, rho)
            assert crop_inside(H)  # no empty pixels in the window
            assert cv2.isContourConvex(corners.astype(np.float32))
            np.testing.assert_allclose(warp_points(H, corners), window_corners(), atol=1e-6)
            assert MARGIN <= origin[0] <= W - cw - MARGIN and MARGIN <= origin[1] <= H_IMG - ch - MARGIN
            assert np.abs(corners - window_corners() - origin).max() <= rho
            assert image_corner_w(H).min() >= MIN_CORNER_W  # RGB corners well away from the vanishing line
    with pytest.raises(ValueError):
        sample_corner_warp(rng, MARGIN)  # corners could leave the image
    with pytest.raises(ValueError):
        sample_corner_warp(rng, RHO_TRAIN, crop_wh=(520, 256))  # no room for the margin
    with pytest.raises(ValueError):
        sample_corner_warp(rng, RHO_TRAIN, crop_wh=(128, 128))  # corners could fold the window
    # A window pulled far to the side leaves empty pixels.
    assert not crop_inside(np.array([[1.0, 0, 200], [0, 1, 0], [0, 0, 1]]))


def test_window_positions_cover_the_range():
    # The window position must not sit at the centre (docs/protocol.md, position check).
    rng = np.random.default_rng(0)
    xs = np.array([sample_corner_warp(rng, RHO_TRAIN)[1][0] for _ in range(2000)])
    lo, hi = MARGIN, W - CROP_WH[0] - MARGIN
    assert xs.min() < lo + 0.05 * (hi - lo) and xs.max() > hi - 0.05 * (hi - lo)


def test_dataset_full_canvas_convention(tmp_path):
    names = ['00001D.png', '00002N.png']
    make_raw(tmp_path, names[:1], 'train')  # a split can mix MSRS's train and test folders
    make_raw(tmp_path, names[1:], 'test')
    warp = fixed_warp()
    write_test_split(tmp_path, names, warp)

    ds = MSRSHomographyDataset(tmp_path, 'test', crop=None)  # full canvas
    assert len(ds) == 4
    assert ds[0]['day_night'] == 'D' and ds[0]['warp_id'] == 0
    np.testing.assert_allclose(ds[0]['H_0to1'].numpy(), np.eye(3), atol=1e-6)  # undeformed window
    item = ds[3]  # second pair, second warp
    assert item['image0'].shape == item['image1'].shape == (1, H_IMG, W)
    assert item['day_night'] == 'N' and item['warp_id'] == 1
    H = place_window(warp[0], warp[1])
    np.testing.assert_allclose(item['H_0to1'].numpy(), H, rtol=1e-5, atol=1e-4)
    # The square centred at p in image0 must appear centred at H p in image1.
    x, y = warp_points(H, np.array([[320.0, 240.0]]))[0]
    ys, xs = np.nonzero(item['image1'][0].numpy() > 0.5)
    assert abs(xs.mean() - x) < 1 and abs(ys.mean() - y) < 1


def test_dataset_window_has_no_border(tmp_path):
    names = ['00001D.png']
    make_raw(tmp_path, names, 'train')
    img = np.full((H_IMG, W), 100, np.uint8)  # thermal with no black pixels of its own
    cv2.rectangle(img, (316, 236), (324, 244), 255, -1)
    cv2.imwrite(str(tmp_path / 'raw/train/ir' / names[0]), img)
    warp = fixed_warp()
    write_test_split(tmp_path, names, warp)

    item = MSRSHomographyDataset(tmp_path, 'test')[1]
    cw, ch = CROP_WH
    assert item['image0'].shape == (1, H_IMG, W) and item['image1'].shape == (1, ch, cw)
    np.testing.assert_allclose(item['H_0to1'].numpy(), warp[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(item['origin'].numpy(), warp[1], atol=1e-3)
    assert item['image1'].min() > 0  # no empty pixels
    x, y = warp_points(warp[0], np.array([[320.0, 240.0]]))[0]
    ys, xs = np.nonzero(item['image1'][0].numpy() > 0.8)
    assert abs(xs.mean() - x) < 1 and abs(ys.mean() - y) < 1


def test_dataset_rejects_warps_for_another_window(tmp_path):
    names = ['00001D.png']
    make_raw(tmp_path, names, 'train')
    write_test_split(tmp_path, names, fixed_warp())
    with pytest.raises(ValueError):
        MSRSHomographyDataset(tmp_path, 'test', crop=(320, 224))


def test_stored_warps_fit_the_window():
    # The constructor raises if any stored warp leaves empty pixels in the window.
    for split, n_warps in (('val', 3), ('test', 5), ('official_test', 5)):
        ds = MSRSHomographyDataset(REPO / 'data/msrs', split)
        assert ds.n_warps == n_warps and len(ds) == len(ds.names) * n_warps
        doc = json.loads((REPO / f'data/msrs/{split}_warps.json').read_text())
        assert doc['rho'] == RHO_EVAL and doc['margin'] == MARGIN and doc['crop_wh'] == list(CROP_WH)
        assert doc['min_corner_w'] == MIN_CORNER_W


def test_dataset_train_draws_new_warps(tmp_path):
    names = ['00001D.png']
    make_raw(tmp_path, names, 'train')
    (tmp_path / 'splits').mkdir()
    (tmp_path / 'splits/train.txt').write_text('\n'.join(names))
    ds = MSRSHomographyDataset(tmp_path, 'train')
    assert not np.allclose(ds[0]['H_0to1'], ds[0]['H_0to1'])


def full_msrs_present():
    """True only if data/msrs/raw holds all 1,083 + 361 MSRS pairs."""
    counts = [len(list((RAW / folder / mod).glob('*.png')))
              for folder in ('train', 'test') for mod in ('vi', 'ir')]
    return counts == [1083, 1083, 361, 361]


@pytest.mark.skipif(not full_msrs_present(), reason='full MSRS data not in data/msrs/raw')
def test_committed_files_reproduce(tmp_path):
    import subprocess
    import sys
    subprocess.run([sys.executable, 'scripts/make_msrs_splits.py', '--out', str(tmp_path)],
                   cwd=REPO, check=True, capture_output=True)
    for f in ('train.txt', 'val.txt', 'test.txt', 'official_test.txt', 'day_night.csv'):
        assert (tmp_path / f).read_text() == (SPLITS / f).read_text(), f
    for split, n_warps, seed in (('val', 3, 2), ('test', 5, 0), ('official_test', 5, 1)):
        names = (SPLITS / f'{split}.txt').read_text().split()
        stored = json.loads((REPO / f'data/msrs/{split}_warps.json').read_text())
        assert stored['seed'] == seed and stored['n_warps'] == n_warps
        assert sorted(stored['H']) == sorted(names)
        fresh = make_warps(names, seed, n_warps)
        # Last-bit differences between machines are allowed.
        for key in ('H', 'origin', 'corners'):
            for n in names:
                np.testing.assert_allclose(stored[key][n], fresh[key][n], rtol=1e-12, atol=1e-9)
