"""MSRS pairs for homography supervision and evaluation (docs/protocol.md).

Each item: image0 = RGB (as grayscale, 640x480), image1 = a CROP_WH window of the thermal
image warped by H_0to1, where H_0to1 maps pixel (x, y) of image0 to image1. Train draws a
new warp per sample. val, test and official_test read fixed warps from
data/msrs/<split>_warps.json; with n_warps warps per pair, the dataset has n_warps items per
pair.

Warps (sample_corner_warp): a CROP_WH window at a random position in the image, each of its
4 corners moved independently by up to rho px; H_0to1 maps the moved corners onto the window.
The moved corners always lie inside the image, so image1 has no empty (black) pixels, whose
outline would give H away; the random position stops the model from learning where matches
usually are (docs/protocol.md). Train uses RHO_TRAIN, the stored warps RHO_EVAL, both with
the same window positions. A warp that brings an RGB image corner close to the line H sends to
infinity is drawn again: the corner error is measured at those corners.

augment='photometric' or 'tone' (training only) applies photometric changes to each image
independently (photometric_augment, AUGMENT_MODES); the warp and H_0to1 are not affected.

crop=None gives image1 as the full 640x480 canvas with black borders (H_0to1 then places the
window back at its position), only for comparisons with published full-canvas numbers.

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
from scripts.match_pairs import H_IMG, W, warp_points  # noqa: E402

SPLITS = ('train', 'val', 'test', 'official_test', 'roadscene')
MSRS_FOLDERS = ('train', 'test')  # MSRS's own folders under raw/
CROP_WH = (384, 256)  # sides divisible by 32 for ELoFTR
RHO_TRAIN = 64        # max corner move in px, training
RHO_EVAL = 48         # max corner move in px, stored val/test warps
MARGIN = RHO_TRAIN + 2  # window kept this far from the image edge, train and eval alike
MIN_CORNER_W = 0.2     # min w of the RGB image corners under H (w = 1 at the mean of the moved corners)
MAX_DRAWS = 1000
# Photometric augmentation, each change applied with probability p, independently per image
AUGMENT = {
    'contrast': (0.5, (0.7, 1.3)),    # (p, range of the contrast factor about the image mean)
    'brightness': (0.5, (0.75, 1.33)),  # gain (exposure), drawn log-uniform
    'gamma': (0.5, (0.7, 1.5)),       # exponent, drawn log-uniform
    'blur': (0.3, (0.5, 1.5)),        # Gaussian sigma in px
    'noise': (0.3, (0.0, 0.03)),      # Gaussian noise std
}
# Changes each mode applies; every mode draws the same random values, so 'tone' gets the same
# contrast, brightness and gamma as 'photometric' for each sample, without blur and noise
AUGMENT_MODES = {
    'photometric': ('contrast', 'brightness', 'gamma', 'blur', 'noise'),
    'tone': ('contrast', 'brightness', 'gamma'),
}


def window_corners(crop_wh=CROP_WH):
    """Corners of a crop_wh image, clockwise from the top left."""
    cw, ch = crop_wh
    return np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float64)


def homography_from_points(src, dst):
    """The H that maps 4 points src onto dst (float64).

    Solved with src centred on its mean, which a strong perspective cannot send to infinity
    (H[2,2] can be ~0 when the RGB origin lies near the vanishing line). Scaled so the mean of
    src maps with w = 1: points on the side of dst have w > 0, as the supervision expects.
    """
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    c = src.mean(axis=0)
    A, b = [], []
    for (x, y), (u, v) in zip(src - c, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    H = np.append(np.linalg.solve(np.array(A), np.array(b)), 1.0).reshape(3, 3)
    return H @ np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1.0]])


def sample_corner_warp(rng, rho, crop_wh=CROP_WH, margin=MARGIN):
    """One random warp: (H_0to1, window origin (x, y), moved corners (4, 2)).

    The window's top-left corner is drawn uniformly in [margin, W - w - margin] x
    [margin, H - h - margin], then each corner moves by U(-rho, rho) in x and y. H_0to1 maps
    the moved corners (RGB/thermal pixels) onto the window's corners. Draw order: x, y, then
    the 8 corner moves (corner by corner, x before y). If an RGB image corner gets w <
    MIN_CORNER_W under H, all 10 values are drawn again. w is proportional to the signed
    distance from the line H sends to infinity, so the rule keeps every RGB corner on the
    window's side of that line and at least 1/5 as far from it as the mean of the moved corners.
    """
    if rho > margin - 2:
        raise ValueError(f'rho {rho} needs a margin of at least {rho + 2}, got {margin}')
    cw, ch = crop_wh
    if 2 * margin > min(W - cw, H_IMG - ch):
        raise ValueError(f'window {crop_wh} with margin {margin} does not fit in {W}x{H_IMG}')
    if 2 * rho * (cw + ch - 2) >= (cw - 1) * (ch - 1):  # a corner could cross a diagonal
        raise ValueError(f'rho {rho} can make a {crop_wh} window non-convex')
    for _ in range(MAX_DRAWS):
        origin = np.array([rng.uniform(margin, W - cw - margin), rng.uniform(margin, H_IMG - ch - margin)])
        corners = window_corners(crop_wh) + origin + rng.uniform(-rho, rho, size=(4, 2))
        H = homography_from_points(corners, window_corners(crop_wh))
        if image_corner_w(H).min() >= MIN_CORNER_W:
            return H, origin, corners
    raise RuntimeError(f'no warp with RGB corner w >= {MIN_CORNER_W} in {MAX_DRAWS} draws')


def image_corner_w(H):
    """w of the 4 RGB image corners under H (homogeneous coordinate before division)."""
    corners = np.array([[0, 0, 1], [W - 1, 0, 1], [W - 1, H_IMG - 1, 1], [0, H_IMG - 1, 1.0]])
    return (corners @ np.asarray(H).T)[:, 2]


def photometric_augment(img, rng, ops=AUGMENT_MODES['photometric']):
    """Random contrast, brightness, gamma, blur and noise (AUGMENT) on a float32 image in [0, 1].

    Only the changes in ops can be applied. Draws all random values in a fixed order whatever is
    applied, so one image's draws do not depend on which changes the previous one got or on ops.
    """
    keys = AUGMENT_MODES['photometric']
    use = {k: rng.random() < AUGMENT[k][0] and k in ops for k in keys}
    val = {k: float(np.exp(rng.uniform(*np.log(AUGMENT[k][1])))) if k in ('gamma', 'brightness')
           else float(rng.uniform(*AUGMENT[k][1])) for k in keys}
    noise = rng.standard_normal(img.shape).astype(np.float32)
    out = img
    if use['contrast']:
        mean = out.mean()  # about the mean, so dark (night) images are not pushed to 0
        out = (out - mean) * val['contrast'] + mean
    if use['brightness']:
        out = out * val['brightness']
    out = np.clip(out, 0, 1)
    if use['gamma']:
        out = out ** val['gamma']
    if use['blur']:
        out = cv2.GaussianBlur(out, (0, 0), val['blur'])
    if use['noise']:
        out = out + noise * val['noise']
    return np.clip(out, 0, 1).astype(np.float32)


def place_window(H, origin):
    """H_0to1 of a window, as a map into the full canvas with the window at origin."""
    return np.array([[1, 0, origin[0]], [0, 1, origin[1]], [0, 0, 1.0]]) @ H


def crop_inside(H, crop_wh=CROP_WH):
    """True if every pixel of the window maps back inside the source image (no empty pixels)."""
    src = warp_points(np.linalg.inv(H), window_corners(crop_wh))
    return bool(np.all(src >= 0) and np.all(src[:, 0] <= W - 1) and np.all(src[:, 1] <= H_IMG - 1))


def find_pair_dir(raw, name):
    """The MSRS folder (raw/train or raw/test) that holds vi/<name>."""
    for folder in MSRS_FOLDERS:
        if (Path(raw) / folder / 'vi' / name).is_file():
            return Path(raw) / folder
    raise FileNotFoundError(f'{name} not in {raw}/{{train,test}}/vi')


class MSRSHomographyDataset(Dataset):
    def __init__(self, root='data/msrs', split='train', warps=None, crop=CROP_WH, rho=RHO_TRAIN,
                 augment=None):
        """
        Args:
            root: folder with raw/, splits/ and the *_warps.json files.
            split: 'train', 'val', 'test', 'official_test' or 'roadscene' (root data/roadscene,
                scripts/prepare_roadscene.py).
            warps: path to a warps JSON (scripts/make_warps.py). Default: none for train (a
                new warp per sample), <root>/<split>_warps.json for the others.
            crop: (w, h) of the window, or None for the full 640x480 canvas with black
                borders. The stored warps must have been made for this window size.
            rho: max corner move of the training warps.
            augment: None, or an AUGMENT_MODES name for photometric augmentation; training only.
        """
        if split not in SPLITS:
            raise ValueError(f'unknown split {split!r}')
        root = Path(root)
        if augment is not None and augment not in AUGMENT_MODES:
            raise ValueError(f'unknown augmentation {augment!r}')
        if augment and split != 'train':
            raise ValueError('augmentation is for the train split only')
        if augment and crop is None:
            raise ValueError('augmentation would change the black borders of the full canvas')
        self.split = split
        self.augment = augment
        self.crop = tuple(crop) if crop is not None else None
        self.window_wh = self.crop or CROP_WH
        self.rho = rho
        self.raw = root / 'raw'
        self.names = (root / 'splits' / f'{split}.txt').read_text().split()
        if warps is None and split != 'train':
            warps = root / f'{split}_warps.json'
        self.H, self.origins, self.n_warps = None, None, 1
        if warps is not None:
            doc = json.loads(Path(warps).read_text())
            if self.crop is not None and tuple(doc['crop_wh']) != self.crop:
                raise ValueError(f'{warps} has warps for a {doc["crop_wh"]} window, not {self.crop}')
            self.window_wh = tuple(doc['crop_wh'])
            self.H, self.origins, self.n_warps = doc['H'], doc['origin'], doc['n_warps']
            bad = [n for n in self.names if len(self.H.get(n, [])) != self.n_warps
                   or len(self.origins.get(n, [])) != self.n_warps]
            if bad:
                raise ValueError(f'{len(bad)} pairs do not have {self.n_warps} warps in {warps}, '
                                 f'e.g. {bad[0]}')
            bad = [(n, k) for n in self.names for k in range(self.n_warps)
                   if not crop_inside(np.asarray(self.H[n][k], dtype=np.float64), self.window_wh)]
            if bad:
                raise ValueError(f'{len(bad)} warps leave empty pixels in the window, e.g. {bad[0]}')
        self._rng, self._aug_rng, self._rng_seed = None, None, None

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
            # separate stream, so the warps are the same with and without augmentation
            self._aug_rng = np.random.default_rng([seed, 1])
        return self._rng

    def origin(self, name, warp_id):
        """Top-left corner (x, y) of a fixed warp's window in the image."""
        return np.asarray(self.origins[name][warp_id], dtype=np.float64)

    def homography(self, name, warp_id):
        """The float64 H_0to1 of a fixed warp (into the full canvas if crop is None)."""
        H = np.asarray(self.H[name][warp_id], dtype=np.float64)
        return H if self.crop is not None else place_window(H, self.origin(name, warp_id))

    def _random_warp(self):
        H, origin, _ = sample_corner_warp(self._random_rng(), self.rho, self.window_wh)
        return (H if self.crop is not None else place_window(H, origin)), origin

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
        if self.H is not None:
            H, origin = self.homography(name, warp_id), self.origin(name, warp_id)
        else:
            H, origin = self._random_warp()
        warped = cv2.warpPerspective(thermal, H, self.crop or (W, H_IMG), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rgb, warped = rgb.astype(np.float32) / 255, warped.astype(np.float32) / 255
        if self.augment:
            self._random_rng()
            ops = AUGMENT_MODES[self.augment]
            rgb = photometric_augment(rgb, self._aug_rng, ops)
            warped = photometric_augment(warped, self._aug_rng, ops)
        return {
            'image0': torch.from_numpy(rgb)[None],     # (1, 480, 640)
            'image1': torch.from_numpy(warped)[None],  # (1, h, w) of the window
            'H_0to1': torch.from_numpy(H).float(),                   # (3, 3)
            'origin': torch.from_numpy(origin).float(),              # window's top left in image0
            'scale0': torch.ones(2),  # images are used at their original size
            'scale1': torch.ones(2),
            'dataset_name': 'MSRS',
            'split': self.split,
            'day_night': Path(name).stem[-1] if self.split != 'roadscene' else '',  # no labels
            'pair_id': idx,
            'warp_id': warp_id,
            'pair_names': (f'vi/{name}', f'ir/{name}'),
        }
