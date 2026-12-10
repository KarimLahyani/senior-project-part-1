"""Can a matcher score without matching RGB to thermal? Checks on val (docs/protocol.md).

Same warps, windows, matcher and RANSAC settings as scripts/eval_homography.py; only image1
changes. A matcher that really matches gets about 0 on all of these:

  gray     a constant gray window: no content, no outline
  noise    a window of uniform noise: no content
  swap     the window cut from another pair's thermal image (another scene), same warp
  nowarp   no matching: H_est = the window at the centre of its position range, undeformed

Position: AUC@10 by the distance of the window centre from the image centre, from per_warp.csv
files of scripts/eval_homography.py (--per-warp). A matcher that learned where matches
usually are does better near the centre.

  python scripts/check_shortcuts.py --ckpt weights/eloftr_outdoor.ckpt weights/r3/step_02928.pt \\
      --per-warp results/eloftr_r3_val/per_warp.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_homography import (H_IMG, W, corner_error, eloftr_matcher, estimate,  # noqa: E402
                                     json_safe, metrics, read_csv)
from src.datasets.msrs_homography import MARGIN, MSRSHomographyDataset, find_pair_dir  # noqa: E402

VARIANTS = ('gray', 'noise', 'swap')
OFFSET_BINS = (0, 25, 50, np.inf)  # px from the image centre


def window_image(variant, thermal, other, H, wh, seed):
    if variant == 'gray':
        return np.full((wh[1], wh[0]), 128, np.uint8)
    if variant == 'noise':
        return np.random.default_rng(seed).integers(0, 256, (wh[1], wh[0]), dtype=np.uint8)
    if variant == 'swap':
        return cv2.warpPerspective(other, H, wh, flags=cv2.INTER_LINEAR)
    raise ValueError(variant)


def nowarp_errors(dataset, names):
    """Corner errors of H_est = the undeformed window at the centre of the position range."""
    cw, ch = dataset.window_wh
    H_est = np.array([[1, 0, -(W - cw) / 2], [0, 1, -(H_IMG - ch) / 2], [0, 0, 1.0]])
    return [corner_error(H_est, dataset.homography(n, k)) for n in names for k in range(dataset.n_warps)]


def position_bins(path):
    rows = read_csv(path)
    out = []
    for lo, hi in zip(OFFSET_BINS[:-1], OFFSET_BINS[1:]):
        sub = [r['corner_error'] for r in rows if lo <= r['window_offset'] < hi]
        if sub:
            out.append({'per_warp': str(path), 'offset_px': f'{lo}-{hi}', 'n': len(sub),
                        'auc10': metrics(sub)['auc10']})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ckpt', type=Path, nargs='*', default=[])
    parser.add_argument('--per-warp', type=Path, nargs='*', default=[])
    parser.add_argument('--data', type=Path, default=Path('data/msrs'))
    parser.add_argument('--limit', type=int, help='only the first N val pairs')
    parser.add_argument('--out', type=Path, default=Path('dump/shortcut_check'))
    args = parser.parse_args()

    dataset = MSRSHomographyDataset(args.data, split='val')
    # Thermal from half the split away: another scene, also with --limit (frames come in sequences).
    n_all = len(dataset.names)
    others = {n: dataset.names[(i + n_all // 2) % n_all] for i, n in enumerate(dataset.names)}
    names = dataset.names[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []

    m = metrics(nowarp_errors(dataset, names))
    summary.append({'check': 'nowarp', 'auc10': m['auc10'], 'median_error': m['median_error']})
    print(f'{"no matching":24} nowarp   AUC@10 {100 * m["auc10"]:6.2f} median {m["median_error"]:8.2f}', flush=True)

    rows = []
    for ckpt in args.ckpt:
        match = eloftr_matcher(ckpt)
        for variant in VARIANTS:
            errors, n_matches = [], []
            for i, name in enumerate(names):
                pair_dir = find_pair_dir(dataset.raw, name)
                rgb = cv2.imread(str(pair_dir / 'vi' / name), cv2.IMREAD_GRAYSCALE)
                thermal = cv2.imread(str(pair_dir / 'ir' / name), cv2.IMREAD_GRAYSCALE)
                other = cv2.imread(str(find_pair_dir(dataset.raw, others[name]) / 'ir' / others[name]),
                                   cv2.IMREAD_GRAYSCALE)
                for k in range(dataset.n_warps):
                    H = dataset.homography(name, k)
                    img1 = window_image(variant, thermal, other, H, dataset.window_wh, seed=i * 10 + k)
                    pts0, pts1 = match(rgb, img1)
                    H_est, _ = estimate(pts0, pts1)
                    errors.append(corner_error(H_est, H))
                    n_matches.append(len(pts0))
                    rows.append({'ckpt': ckpt.name, 'variant': variant, 'name': name, 'warp_id': k,
                                 'n_matches': len(pts0), 'corner_error': errors[-1]})
            m = metrics(errors, n_matches)
            summary.append({'check': variant, 'ckpt': str(ckpt), 'auc10': m['auc10'],
                            'median_error': m['median_error'], 'mean_matches': m['mean_matches']})
            print(f'{ckpt.name:24} {variant:8} AUC@10 {100 * m["auc10"]:6.2f} median {m["median_error"]:8.2f} '
                  f'matches {m["mean_matches"]:7.1f}', flush=True)

    for path in args.per_warp:
        for b in position_bins(path):
            summary.append({'check': 'position', **b})
            print(f'{path.parent.name:24} offset {b["offset_px"]:>9} px  n {b["n"]:4}  AUC@10 {100 * b["auc10"]:6.2f}')

    if rows:
        with open(args.out / 'per_case.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    (args.out / 'summary.json').write_text(json.dumps(json_safe(
        {'margin': MARGIN, 'window_wh': list(dataset.window_wh), 'n_pairs': len(names),
         'results': summary}), indent=1, allow_nan=False) + '\n')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
