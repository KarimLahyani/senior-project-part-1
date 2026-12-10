"""Does a matcher read H from the black border of the warped thermal image?

Warping the thermal image into the full 640x480 canvas leaves black areas where no thermal
pixel lands; their outline is the image frame mapped by H. This script evaluates ELoFTR
checkpoints on val with four versions of the warped image. It reproduces the first protocol,
before the window was introduced: the first val warps (sample_homography in
scripts/match_pairs.py, default_rng(0), one per pair in sorted name order), the full canvas,
upstream's coarse threshold 0.2 and plain RANSAC at 3 px.

  black    the warped thermal image as it is, black empty areas
  gray     a constant gray image warped the same way: no thermal content, only the outline
  reflect  the thermal image warped with reflected borders: content everywhere, no outline
  noise    the empty areas filled with uniform noise: thermal content, no clean outline

A matcher that matches RGB to thermal does about as well on reflect and noise as on black,
and nothing on gray. A matcher that reads the outline does well on gray and drops on
reflect and noise.

  python scripts/check_border_shortcut.py --ckpt weights/eloftr_outdoor.ckpt weights/r1/step_04758.pt
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_homography import (H_IMG, RANSAC_V1, W, corner_error, eloftr_matcher,  # noqa: E402
                                     estimate, json_safe, metrics)
from scripts.match_pairs import sample_homography  # noqa: E402
from src.datasets.msrs_homography import find_pair_dir  # noqa: E402

VARIANTS = ('black', 'gray', 'reflect', 'noise')


def first_val_warps(names):
    """The first protocol's val warps: {name: H}, one sample_homography draw per pair."""
    rng = np.random.default_rng(0)
    return {name: sample_homography(rng, W, H_IMG) for name in sorted(names)}


def warp_variant(thermal, H, variant, seed):
    """The full-canvas warped image for one variant (uint8, 480x640)."""
    size = (W, H_IMG)
    if variant == 'gray':
        return cv2.warpPerspective(np.full_like(thermal, 128), H, size, borderValue=0)
    if variant == 'reflect':
        return cv2.warpPerspective(thermal, H, size, borderMode=cv2.BORDER_REFLECT_101)
    warped = cv2.warpPerspective(thermal, H, size, borderValue=0)
    if variant == 'noise':
        empty = cv2.warpPerspective(np.ones_like(thermal), H, size, flags=cv2.INTER_NEAREST) == 0
        warped[empty] = np.random.default_rng(seed).integers(0, 256, int(empty.sum()))
    elif variant != 'black':
        raise ValueError(f'unknown variant {variant!r}')
    return warped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', type=Path, nargs='+', required=True)
    parser.add_argument('--data', type=Path, default=Path('data/msrs'))
    parser.add_argument('--limit', type=int, help='only the first N val pairs')
    parser.add_argument('--out', type=Path, default=Path('dump/border_check'))
    args = parser.parse_args()

    raw = args.data / 'raw'
    all_names = (args.data / 'splits/val.txt').read_text().split()
    warps = first_val_warps(all_names)
    names = all_names[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    for ckpt in args.ckpt:
        match = eloftr_matcher(ckpt, coarse_thr=0.2)
        for variant in VARIANTS:
            errors, n_matches = [], []
            for i, name in enumerate(names):
                pair_dir = find_pair_dir(raw, name)
                rgb = cv2.imread(str(pair_dir / 'vi' / name), cv2.IMREAD_GRAYSCALE)
                thermal = cv2.imread(str(pair_dir / 'ir' / name), cv2.IMREAD_GRAYSCALE)
                H = warps[name]
                pts0, pts1 = match(rgb, warp_variant(thermal, H, variant, seed=i))
                H_est, _ = estimate(pts0, pts1, RANSAC_V1)
                errors.append(corner_error(H_est, H))
                n_matches.append(len(pts0))
                rows.append({'ckpt': ckpt.name, 'variant': variant, 'name': name,
                             'n_matches': len(pts0), 'corner_error': errors[-1]})
            m = metrics(errors, n_matches)
            summary.append({'ckpt': str(ckpt), 'variant': variant, 'n_pairs': len(names), **m})
            print(f'{ckpt.name:24} {variant:8} AUC@5 {100 * m["auc5"]:6.2f} AUC@10 {100 * m["auc10"]:6.2f} '
                  f'median {m["median_error"]:8.2f} matches {m["mean_matches"]:7.1f}', flush=True)

    with open(args.out / 'per_pair.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / 'summary.json').write_text(json.dumps(json_safe(summary), indent=1, allow_nan=False) + '\n')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
