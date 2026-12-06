"""MSRS pairs for homography supervision and evaluation (docs/protocol.md).

Each item: image0 = RGB (as grayscale), image1 = thermal warped by H_0to1, where H_0to1
maps pixel (x, y) of image0 to image1. Train draws a new H per sample; val/test read the
fixed H from data/msrs/{val,test}_warps.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.match_pairs import H_IMG, W, sample_homography  # noqa: E402

# Our split -> folder of the official MSRS split it comes from.
MSRS_FOLDER = {'train': 'train', 'val': 'train', 'test': 'test'}


class MSRSHomographyDataset(Dataset):
    def __init__(self, root='data/msrs', split='train', warps=None):
        """
        Args:
            root: folder with raw/, splits/ and the *_warps.json files.
            split: 'train', 'val' or 'test'.
            warps: path to a warps JSON. Default: none for train (random H per sample),
                <root>/<split>_warps.json for val and test.
        """
        if split not in MSRS_FOLDER:
            raise ValueError(f'unknown split {split!r}')
        root = Path(root)
        self.split = split
        self.image_dir = root / 'raw' / MSRS_FOLDER[split]
        self.names = (root / 'splits' / f'{split}.txt').read_text().split()
        if warps is None and split != 'train':
            warps = root / f'{split}_warps.json'
        self.H = None
        if warps is not None:
            self.H = json.loads(Path(warps).read_text())['H']
            missing = [n for n in self.names if n not in self.H]
            if missing:
                raise ValueError(f'{len(missing)} pairs have no H in {warps}, e.g. {missing[0]}')
        self._rng, self._rng_seed = None, None

    def __len__(self):
        return len(self.names)

    def _random_rng(self):
        # torch gives each DataLoader worker its own seed, redrawn every epoch and derived from
        # the run seed (pl.seed_everything), so warps differ across workers and epochs.
        seed = torch.initial_seed()
        if self._rng_seed != seed:
            self._rng, self._rng_seed = np.random.default_rng(seed), seed
        return self._rng

    def _read(self, modality, name):
        img = cv2.imread(str(self.image_dir / modality / name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.image_dir / modality / name)
        if img.shape != (H_IMG, W):
            raise ValueError(f'{modality}/{name}: expected {W}x{H_IMG}, got {img.shape[::-1]}')
        return img

    def __getitem__(self, idx):
        name = self.names[idx]
        rgb = self._read('vi', name)
        thermal = self._read('ir', name)
        if self.H is not None:
            H = np.asarray(self.H[name], dtype=np.float64)
        else:
            H = sample_homography(self._random_rng(), W, H_IMG)
        warped = cv2.warpPerspective(thermal, H, (W, H_IMG), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return {
            'image0': torch.from_numpy(rgb).float()[None] / 255,     # (1, h, w)
            'image1': torch.from_numpy(warped).float()[None] / 255,  # (1, h, w)
            'H_0to1': torch.from_numpy(H).float(),                   # (3, 3)
            'scale0': torch.ones(2),  # images are used at their original size
            'scale1': torch.ones(2),
            'dataset_name': 'MSRS',
            'split': self.split,
            'day_night': Path(name).stem[-1],
            'pair_id': idx,
            'pair_names': (f'vi/{name}', f'ir/{name}'),
        }
