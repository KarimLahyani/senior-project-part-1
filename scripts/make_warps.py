"""Make the fixed warps for a split (docs/protocol.md).

  python scripts/make_warps.py --split test           # 5 per pair -> data/msrs/test_warps.json
  python scripts/make_warps.py --split official_test  # 5 per pair -> data/msrs/official_test_warps.json
  python scripts/make_warps.py --split val            # 3 per pair -> data/msrs/val_warps.json
  python scripts/make_warps.py --split train          # 3 per pair, only to score the training pairs
  (RoadScene: scripts/prepare_roadscene.py)

n_warps warps per pair, drawn with sample_corner_warp (src/datasets/msrs_homography.py,
rho = RHO_EVAL) from numpy default_rng(seed), seed 0 for test, 1 for official_test, 2 for
val, 3 for roadscene, 4 for train: pairs in sorted file-name order, and for each pair its n_warps draws in a row. Each warp stores H (maps RGB pixels to the window image:
window = cv2.warpPerspective(thermal, H, crop_wh)), the window's top-left corner in the
image and the 4 moved corners.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.match_pairs import H_IMG, W  # noqa: E402
from src.datasets.msrs_homography import CROP_WH, MARGIN, MIN_CORNER_W, RHO_EVAL, sample_corner_warp  # noqa: E402

DEFAULT_N_WARPS = {'val': 3, 'test': 5, 'official_test': 5, 'roadscene': 5, 'train': 3}
DEFAULT_SEED = {'test': 0, 'official_test': 1, 'val': 2, 'roadscene': 3, 'train': 4}  # each split its own warps


def make_warps(names, seed, n_warps=1, rho=RHO_EVAL, crop_wh=CROP_WH, margin=MARGIN):
    """{'H': {name: [H, ...]}, 'origin': {name: [(x, y), ...]}, 'corners': {name: [4x2, ...]}}."""
    rng = np.random.default_rng(seed)
    out = {'H': {}, 'origin': {}, 'corners': {}}
    for name in sorted(names):
        warps = [sample_corner_warp(rng, rho, crop_wh, margin) for _ in range(n_warps)]
        out['H'][name] = [H.tolist() for H, _, _ in warps]
        out['origin'][name] = [o.tolist() for _, o, _ in warps]
        out['corners'][name] = [c.tolist() for _, _, c in warps]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=sorted(DEFAULT_N_WARPS), required=True)
    parser.add_argument('--splits', type=Path, default=Path('data/msrs/splits'))
    parser.add_argument('--seed', type=int, help='default: see DEFAULT_SEED')
    parser.add_argument('--n-warps', type=int, help='default: 5 for the test sets, 3 for val and train')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    n_warps = args.n_warps or DEFAULT_N_WARPS[args.split]
    seed = DEFAULT_SEED[args.split] if args.seed is None else args.seed
    out = args.out or Path(f'data/msrs/{args.split}_warps.json')

    names = (args.splits / f'{args.split}.txt').read_text().split()
    doc = {
        'split': args.split, 'n_pairs': len(names), 'n_warps': n_warps, 'seed': seed,
        'image_size_wh': [W, H_IMG], 'crop_wh': list(CROP_WH), 'rho': RHO_EVAL, 'margin': MARGIN,
        'min_corner_w': MIN_CORNER_W,
        'sampler': 'src/datasets/msrs_homography.py:sample_corner_warp, numpy default_rng(seed), '
                   'pairs in sorted file-name order, n_warps calls per pair in a row',
        'convention': 'H[name][k] maps RGB pixel (x, y) to window image k: '
                      'window = cv2.warpPerspective(thermal, H, crop_wh); origin[name][k] is the '
                      "window's top-left corner in the image, corners[name][k] the moved corners "
                      '(clockwise from the top left) that H maps onto the window corners',
        'definition': 'docs/protocol.md',
        **make_warps(names, seed, n_warps),
    }
    out.write_text(json.dumps(doc, indent=1) + '\n', newline='\n')
    print(f'wrote {n_warps} warps for each of {len(names)} pairs to {out}')


if __name__ == '__main__':
    main()
