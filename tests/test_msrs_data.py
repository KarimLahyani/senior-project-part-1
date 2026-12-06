import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.make_msrs_splits import BLOCKS, block_split, day_night, frame_id, make_splits
from scripts.make_warps import make_warps
from scripts.match_pairs import H_IMG, W, sample_homography, warp_points
from src.datasets.msrs_homography import MSRSHomographyDataset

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
        assert len(warps[name]) == 5
        for H in warps[name]:
            np.testing.assert_array_equal(H, sample_homography(rng, W, H_IMG))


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
    make_raw(tmp_path, names[:1], 'train')  # a split can mix MSRS's train and test folders
    make_raw(tmp_path, names[1:], 'test')
    (tmp_path / 'splits').mkdir()
    (tmp_path / 'splits/test.txt').write_text('\n'.join(names))
    H = np.array([[1.0, 0.05, 30], [-0.02, 0.95, -12], [1e-4, -5e-5, 1]])
    other = np.eye(3).tolist()
    (tmp_path / 'test_warps.json').write_text(json.dumps(
        {'n_warps': 2, 'H': {n: [other, H.tolist()] for n in names}}))

    ds = MSRSHomographyDataset(tmp_path, 'test')
    assert len(ds) == 4
    assert ds[0]['day_night'] == 'D' and ds[0]['warp_id'] == 0
    np.testing.assert_allclose(ds[0]['H_0to1'].numpy(), np.eye(3))
    item = ds[3]  # second pair, second warp
    assert item['image0'].shape == item['image1'].shape == (1, H_IMG, W)
    assert item['day_night'] == 'N' and item['warp_id'] == 1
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
    for split, n_warps in (('val', 1), ('test', 5), ('official_test', 5)):
        names = (SPLITS / f'{split}.txt').read_text().split()
        stored = json.loads((REPO / f'data/msrs/{split}_warps.json').read_text())
        assert stored['seed'] == 0 and stored['n_warps'] == n_warps
        assert sorted(stored['H']) == sorted(names)
        fresh = make_warps(names, 0, n_warps)
        # Last-bit differences in sin/cos between machines are allowed.
        for n in names:
            np.testing.assert_allclose(stored['H'][n], fresh[n], rtol=1e-12, atol=1e-12)
