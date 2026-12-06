"""Make the fixed homographies for a split (docs/protocol.md).

  python scripts/make_warps.py --split test           # 5 per pair -> data/msrs/test_warps.json
  python scripts/make_warps.py --split official_test  # 5 per pair -> data/msrs/official_test_warps.json
  python scripts/make_warps.py --split val            # 1 per pair -> data/msrs/val_warps.json

n_warps H per pair, drawn with sample_homography (scripts/match_pairs.py) from numpy
default_rng(seed): pairs in sorted file-name order, and for each pair its n_warps draws in a
row. H maps RGB pixels (image A) to the warped thermal image (image B):
warped = cv2.warpPerspective(thermal, H, (640, 480)).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.match_pairs import H_IMG, W, sample_homography  # noqa: E402

DEFAULT_N_WARPS = {'val': 1, 'test': 5, 'official_test': 5}


def make_warps(names, seed, n_warps=1):
    """{name: [H_0, ..., H_{n_warps-1}]}, each H a 3x3 nested list."""
    rng = np.random.default_rng(seed)
    return {name: [sample_homography(rng, W, H_IMG).tolist() for _ in range(n_warps)]
            for name in sorted(names)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=sorted(DEFAULT_N_WARPS), required=True)
    parser.add_argument('--splits', type=Path, default=Path('data/msrs/splits'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n-warps', type=int, help='default: 5 for the test sets, 1 for val')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    n_warps = args.n_warps or DEFAULT_N_WARPS[args.split]
    out = args.out or Path(f'data/msrs/{args.split}_warps.json')

    names = (args.splits / f'{args.split}.txt').read_text().split()
    doc = {
        'split': args.split, 'n_pairs': len(names), 'n_warps': n_warps, 'seed': args.seed,
        'image_size_wh': [W, H_IMG],
        'sampler': 'scripts/match_pairs.py:sample_homography, numpy default_rng(seed), '
                   'pairs in sorted file-name order, n_warps calls per pair in a row',
        'ranges': {'scale': [0.8, 1.2], 'rotation_deg': [-15, 15], 'perspective': [-0.15, 0.15]},
        'convention': 'H[name][k] maps RGB pixel (x, y) to warped thermal image k; '
                      'warped = cv2.warpPerspective(thermal, H, (640, 480))',
        'definition': 'docs/protocol.md',
        'H': make_warps(names, args.seed, n_warps),
    }
    out.write_text(json.dumps(doc, indent=1) + '\n', newline='\n')
    print(f'wrote {n_warps} homographies for each of {len(names)} pairs to {out}')


if __name__ == '__main__':
    main()
