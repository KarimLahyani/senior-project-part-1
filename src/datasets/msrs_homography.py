"""MSRS pairs for homography supervision and evaluation (docs/protocol.md).

Each item: image0 = RGB (as grayscale, 640x480), image1 = thermal warped by H_0to1, where
H_0to1 maps pixel (x, y) of image0 to image1. Train draws a new H per sample. val, test and
official_test read fixed warps from data/msrs/<split>_warps.json; with n_warps H per pair
(5 for the test sets), the dataset has n_warps items per pair.

image1 is the centred CROP_WH window of the warped thermal image, which lies fully inside
the warped image for every warp in our ranges, so it has no empty (black) pixels: their
outline would give H away (docs/protocol.md). H_0to1 includes the crop's shift. The warps
files store the warp before the crop; homography() gives the H actually used.
crop=None gives the old full 640x480 canvas with black borders.

Our splits mix pairs from MSRS's own train/ and test/ folders, so each image is looked up
in both.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.match_pairs import H_IMG, W, sample_homography, warp_points  # noqa: E402

SPLITS = ('train', 'val', 'test', 'official_test')
MSRS_FOLDERS = ('train', 'test')  # MSRS's own folders under raw/
CROP_WH = (320, 224)  # fits every warp in our ranges; sides divisible by 32 for ELoFTR


def crop_homography(H, crop_wh=CROP_WH):
    """H followed by the shift that moves the centred crop_wh window to the origin."""
    if crop_wh is None:
        return H
    cw, ch = crop_wh
    shift = np.array([[1, 0, -(W - cw) / 2], [0, 1, -(H_IMG - ch) / 2], [0, 0, 1]])
    return shift @ H


def crop_inside(H_crop, crop_wh=CROP_WH):
    """True if every pixel of the crop maps back inside the source image (no empty pixels)."""
    cw, ch = crop_wh
    corners = np.array([[0, 0], [cw - 1, 0], [0, ch - 1], [cw - 1, ch - 1]], dtype=np.float64)
    src = warp_points(np.linalg.inv(H_crop), corners)
    return bool(np.all(src >= 0) and np.all(src[:, 0] <= W - 1) and np.all(src[:, 1] <= H_IMG - 1))


def find_pair_dir(raw, name):
    """The MSRS folder (raw/train or raw/test) that holds vi/<name>."""
    for folder in MSRS_FOLDERS:
        if (Path(raw) / folder / 'vi' / name).is_file():
            return Path(raw) / folder
    raise FileNotFoundError(f'{name} not in {raw}/{{train,test}}/vi')


class MSRSHomographyDataset(Dataset):
    def __init__(self, root='data/msrs', split='train', warps=None, crop=CROP_WH):
        """
        Args:
            root: folder with raw/, splits/ and the *_warps.json files.
            split: 'train', 'val', 'test' or 'official_test'.
            warps: path to a warps JSON. Default: none for train (random H per sample),
                <root>/<split>_warps.json for the others.
            crop: (w, h) of the border-free window of the warped thermal image, or None for
                the full 640x480 canvas with black borders.
        """
        if split not in SPLITS:
            raise ValueError(f'unknown split {split!r}')
        root = Path(root)
        self.split = split
        self.crop = tuple(crop) if crop is not None else None
        self.raw = root / 'raw'
        self.names = (root / 'splits' / f'{split}.txt').read_text().split()
        if warps is None and split != 'train':
            warps = root / f'{split}_warps.json'
        self.H, self.n_warps = None, 1
        if warps is not None:
            doc = json.loads(Path(warps).read_text())
            self.H, self.n_warps = doc['H'], doc['n_warps']
            bad = [n for n in self.names if len(self.H.get(n, [])) != self.n_warps]
            if bad:
                raise ValueError(f'{len(bad)} pairs do not have {self.n_warps} H in {warps}, '
                                 f'e.g. {bad[0]}')
            if self.crop is not None:
                bad = [(n, k) for n in self.names for k in range(self.n_warps)
                       if not crop_inside(self.homography(n, k), self.crop)]
                if bad:
                    raise ValueError(f'{len(bad)} warps leave empty pixels in the crop, e.g. {bad[0]}')
        self._rng, self._rng_seed = None, None

    def __len__(self):
        # Item i = pair i // n_warps, warp i % n_warps.
        return len(self.names) * self.n_warps

    def _random_rng(self):
        # torch gives each DataLoader worker its own seed, derived from the run seed set with
        # torch.manual_seed in scripts/train_homography.py (in the main process, with
        # workers=0, it is the run seed itself). The generator is kept between calls, so warps
        # differ across workers and keep changing from epoch to epoch.
        seed = torch.initial_seed()
        if self._rng_seed != seed:
            self._rng, self._rng_seed = np.random.default_rng(seed), seed
        return self._rng

    def homography(self, name, warp_id):
        """The float64 H_0to1 of a fixed warp, crop included."""
        return crop_homography(np.asarray(self.H[name][warp_id], dtype=np.float64), self.crop)

    def _random_homography(self):
        while True:  # in our ranges the crop always fits; the loop is a safeguard
            H = crop_homography(sample_homography(self._random_rng(), W, H_IMG), self.crop)
            if self.crop is None or crop_inside(H, self.crop):
                return H

    def _read(self, pair_dir, modality, name):
        img = cv2.imread(str(pair_dir / modality / name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(pair_dir / modality / name)
        if img.shape != (H_IMG, W):
            raise ValueError(f'{modality}/{name}: expected {W}x{H_IMG}, got {img.shape[::-1]}')
        return img

    def __getitem__(self, idx):
        name, warp_id = self.names[idx // self.n_warps], idx % self.n_warps
        pair_dir = find_pair_dir(self.raw, name)
        rgb = self._read(pair_dir, 'vi', name)
        thermal = self._read(pair_dir, 'ir', name)
        H = self.homography(name, warp_id) if self.H is not None else self._random_homography()
        warped = cv2.warpPerspective(thermal, H, self.crop or (W, H_IMG), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return {
            'image0': torch.from_numpy(rgb).float()[None] / 255,     # (1, 480, 640)
            'image1': torch.from_numpy(warped).float()[None] / 255,  # (1, h, w) of the crop
            'H_0to1': torch.from_numpy(H).float(),                   # (3, 3)
            'scale0': torch.ones(2),  # images are used at their original size
            'scale1': torch.ones(2),
            'dataset_name': 'MSRS',
            'split': self.split,
            'day_night': Path(name).stem[-1],
            'pair_id': idx,
            'warp_id': warp_id,
            'pair_names': (f'vi/{name}', f'ir/{name}'),
        }
