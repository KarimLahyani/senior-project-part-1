"""Why does the fine-tuned model fail on RoadScene? The same cases with modified inputs (docs/results.md).

110 pairs of the MSRS test and 110 of RoadScene, spread evenly over each set, with their first stored
homography and the fixed settings:

  normal     the images as they are
  soft       both images scaled down by 1.6 and up again (RoadScene's thermal images are enlarged 1.6x)
  inverted   warm objects dark instead of bright
  tone       both images with the grey-level distribution of the other dataset
  rgb        the RGB image instead of the thermal image

  python scripts/check_inputs.py --ckpt weights/r5/step_02928.pt --name r5
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_homography import auc, corner_error, eloftr_matcher, estimate, window_error  # noqa: E402
from src.datasets.msrs_homography import CROP_WH, find_pair_dir, window_corners  # noqa: E402

SETS = {'test': Path('data/msrs'), 'roadscene': Path('data/roadscene')}
VARIANTS = {'test': ('normal', 'soft', 'inverted', 'tone', 'rgb'), 'roadscene': ('normal', 'inverted', 'tone', 'rgb')}


def load(split, name):
    pair = find_pair_dir(SETS[split] / 'raw', name)
    return [cv2.imread(str(pair / m / name), cv2.IMREAD_GRAYSCALE) for m in ('vi', 'ir')]


def soften(img, factor=1.6):
    small = cv2.resize(img, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, img.shape[::-1], interpolation=cv2.INTER_LINEAR)


def grey_levels(split, names):
    """Cumulative grey-level distribution of the RGB and the thermal images."""
    counts = np.zeros((2, 256))
    for name in names[::3]:
        for k, img in enumerate(load(split, name)):
            counts[k] += np.bincount(img.ravel(), minlength=256)
    return counts.cumsum(1) / counts.sum(1, keepdims=True)


def modify(variant, rgb, thermal, own, other):
    if variant == 'soft':
        return soften(rgb), soften(thermal)
    if variant == 'inverted':
        return rgb, 255 - thermal
    if variant == 'tone':
        return [np.interp(own[k], other[k], np.arange(256)).round().astype(np.uint8)[img]
                for k, img in enumerate((rgb, thermal))]
    if variant == 'rgb':
        return rgb, rgb
    return rgb, thermal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--name', required=True, help='name of the model in the result file')
    ap.add_argument('--pairs', type=int, default=110)
    ap.add_argument('--out', type=Path, default=Path('results/input_checks.csv'))
    args = ap.parse_args()

    names = {}
    for split, root in SETS.items():
        every = (root / 'splits' / f'{split}.txt').read_text().split()
        names[split] = [every[i] for i in np.linspace(0, len(every) - 1, args.pairs).astype(int)]
    levels = {split: grey_levels(split, names[split]) for split in SETS}
    match, rows = eloftr_matcher(args.ckpt), []
    for split, other in (('test', 'roadscene'), ('roadscene', 'test')):
        warps = json.loads((SETS[split] / f'{split}_warps.json').read_text())['H']
        for i, variant in enumerate(VARIANTS[split], 1):
            corner, window, n = [], [], []
            for name in names[split]:
                H = np.array(warps[name][0])
                a, b = modify(variant, *load(split, name), levels[split], levels[other])
                p0, p1 = match(a, cv2.warpPerspective(b, H, CROP_WH, flags=cv2.INTER_LINEAR))
                H_est, _ = estimate(p0, p1)
                corner.append(corner_error(H_est, H))
                window.append(window_error(H_est, H, window_corners(CROP_WH)))
                n.append(len(p0))
            rows.append([args.name, split, variant, len(n), round(100 * auc(corner)[10], 2),
                         round(float(np.median(corner)), 2), round(float(np.median(window)), 2), round(float(np.mean(n)))])
            print(f'{split} {i}/{len(VARIANTS[split])} {variant:9s} AUC@10 {rows[-1][4]:5.1f}  median error '
                  f'{rows[-1][5]:6.1f} px  window {rows[-1][6]:5.1f} px  matches {rows[-1][7]}', flush=True)

    head = ['model', 'split', 'input', 'cases', 'auc10', 'median', 'window_median', 'matches']
    old = []
    if args.out.is_file():
        with open(args.out, newline='') as fh:
            old = [r for r in list(csv.reader(fh))[1:] if r[0] != args.name]
    with open(args.out, 'w', newline='') as fh:
        csv.writer(fh).writerows([head, *old, *rows])


if __name__ == '__main__':
    main()
