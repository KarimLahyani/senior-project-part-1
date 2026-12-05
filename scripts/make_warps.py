"""Make the fixed homographies for a split (docs/protocol.md).

  python scripts/make_warps.py --split test   # -> data/msrs/test_warps.json
  python scripts/make_warps.py --split val    # -> data/msrs/val_warps.json

One H per pair, drawn with sample_homography (scripts/match_pairs.py) from numpy
default_rng(seed), in sorted file-name order. H maps RGB pixels (image A) to the warped
thermal image (image B): warped = cv2.warpPerspective(thermal, H, (640, 480)).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.match_pairs import H_IMG, W, sample_homography  # noqa: E402


def make_warps(names, seed):
    rng = np.random.default_rng(seed)
    return {name: sample_homography(rng, W, H_IMG).tolist() for name in sorted(names)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['val', 'test'], required=True)
    parser.add_argument('--splits', type=Path, default=Path('data/msrs/splits'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or Path(f'data/msrs/{args.split}_warps.json')

    names = (args.splits / f'{args.split}.txt').read_text().split()
    doc = {
        'split': args.split, 'n_pairs': len(names), 'seed': args.seed,
        'image_size_wh': [W, H_IMG],
        'sampler': 'scripts/match_pairs.py:sample_homography, numpy default_rng(seed), '
                   'one call per pair in sorted file-name order',
        'ranges': {'scale': [0.8, 1.2], 'rotation_deg': [-15, 15], 'perspective': [-0.15, 0.15]},
        'convention': 'H maps RGB pixel (x, y) to the warped thermal image; '
                      'warped = cv2.warpPerspective(thermal, H, (640, 480))',
        'definition': 'docs/protocol.md',
        'H': make_warps(names, args.seed),
    }
    out.write_text(json.dumps(doc, indent=1) + '\n', newline='\n')
    print(f'wrote {len(names)} homographies to {out}')


if __name__ == '__main__':
    main()
