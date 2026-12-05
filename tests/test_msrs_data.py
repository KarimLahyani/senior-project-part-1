import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.make_msrs_splits import day_night, pick_val
from scripts.make_warps import make_warps
from scripts.match_pairs import H_IMG, W, sample_homography, warp_points
from src.datasets.msrs_homography import MSRSHomographyDataset

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / 'data/msrs/splits'
RAW = REPO / 'data/msrs/raw'


def fake_names(n_day, n_night):
    return [f'{i:05d}{"D" if i < n_day else "N"}.png' for i in range(n_day + n_night)]


def test_day_night_label():
    assert day_night('00480D.png') == 'D'
    assert day_night('00683N.png') == 'N'
    with pytest.raises(ValueError):
        day_night('00001.png')


def test_pick_val_balanced_and_seeded():
    names = fake_names(536, 547)
    val = pick_val(names, 0)
    assert len(val) == len(set(val)) == 100
    assert sum(day_night(n) == 'D' for n in val) == 50
    assert val == pick_val(list(reversed(names)), 0)  # input order does not matter
    assert val != pick_val(names, 1)


def test_make_warps_matches_sampler_order():
    names = ['b.png', 'a.png', 'c.png']
    warps = make_warps(names, 0)
    rng = np.random.default_rng(0)
    for name in sorted(names):
        np.testing.assert_array_equal(warps[name], sample_homography(rng, W, H_IMG))


def make_raw(tmp_path, names, folder):
    for mod in ('vi', 'ir'):
        (tmp_path / 'raw' / folder / mod).mkdir(parents=True, exist_ok=True)
    for name in names:
        img = np.zeros((H_IMG, W), np.uint8)
        cv2.rectangle(img, (316, 236), (324, 244), 255, -1)  # bright square around (320, 240)
        for mod in ('vi', 'ir'):
            cv2.imwrite(str(tmp_path / 'raw' / folder / mod / name), img)


def test_dataset_warp_convention(tmp_path):
    names = ['00001D.png', '00002N.png']
    make_raw(tmp_path, names, 'test')
    (tmp_path / 'splits').mkdir()
    (tmp_path / 'splits/test.txt').write_text('\n'.join(names))
    H = np.array([[1.0, 0.05, 30], [-0.02, 0.95, -12], [1e-4, -5e-5, 1]])
    (tmp_path / 'test_warps.json').write_text(json.dumps({'H': {n: H.tolist() for n in names}}))

    item = MSRSHomographyDataset(tmp_path, 'test')[1]
    assert item['image0'].shape == item['image1'].shape == (1, H_IMG, W)
    assert item['day_night'] == 'N'
    np.testing.assert_allclose(item['H_0to1'].numpy(), H, rtol=1e-6)
    # The square centred at p in image0 must appear centred at H p in image1.
    x, y = warp_points(H, np.array([[320.0, 240.0]]))[0]
    ys, xs = np.nonzero(item['image1'][0].numpy() > 0.5)
    assert abs(xs.mean() - x) < 1 and abs(ys.mean() - y) < 1


def test_dataset_train_draws_new_warps(tmp_path):
    names = ['00001D.png']
    make_raw(tmp_path, names, 'train')
    (tmp_path / 'splits').mkdir()
    (tmp_path / 'splits/train.txt').write_text('\n'.join(names))
    ds = MSRSHomographyDataset(tmp_path, 'train')
    assert not np.allclose(ds[0]['H_0to1'], ds[0]['H_0to1'])


@pytest.mark.skipif(not (RAW / 'train/vi').is_dir(), reason='MSRS not in data/msrs/raw')
def test_committed_files_reproduce(tmp_path):
    import subprocess
    import sys
    subprocess.run([sys.executable, 'scripts/make_msrs_splits.py', '--out', str(tmp_path)],
                   cwd=REPO, check=True, capture_output=True)
    for f in ('train.txt', 'val.txt', 'test.txt', 'day_night.csv'):
        assert (tmp_path / f).read_text() == (SPLITS / f).read_text(), f
    for split in ('val', 'test'):
        names = (SPLITS / f'{split}.txt').read_text().split()
        stored = json.loads((REPO / f'data/msrs/{split}_warps.json').read_text())
        assert stored['seed'] == 0 and sorted(stored['H']) == sorted(names)
        fresh = make_warps(names, 0)
        # Last-bit differences in sin/cos between machines are allowed.
        for n in names:
            np.testing.assert_allclose(stored['H'][n], fresh[n], rtol=1e-12, atol=1e-12)
