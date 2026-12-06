"""Figures to check the MSRS data (not committed; written to dump/msrs_data/).

  python scripts/plot_msrs_data.py alignment   # 20 train pairs (10 day, 10 night): RGB/thermal overlays
  python scripts/plot_msrs_data.py warps       # 3 test pairs with the true corners drawn
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.match_pairs import H_IMG, W, warp_points  # noqa: E402
from src.datasets.msrs_homography import find_pair_dir  # noqa: E402

PAD = 120  # grey margin around each image in the warp figures
CORNERS = np.array([[0, 0], [W - 1, 0], [W - 1, H_IMG - 1], [0, H_IMG - 1]], dtype=np.float64)


def read(path, flags=cv2.IMREAD_GRAYSCALE):
    img = cv2.imread(str(path), flags)
    if img is None:
        raise FileNotFoundError(path)
    return img


def label(img, text):
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def alignment(args):
    names = (args.splits / 'train.txt').read_text().split()
    rng = np.random.default_rng(args.seed)
    picked = []
    for lab in ('D', 'N'):
        group = [n for n in names if Path(n).stem[-1] == lab]
        picked += sorted(group[i] for i in rng.choice(len(group), 10, replace=False))
    out = args.out / 'alignment'
    out.mkdir(parents=True, exist_ok=True)
    for name in picked:
        pair_dir = find_pair_dir(args.raw, name)
        rgb = read(pair_dir / 'vi' / name, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        ir = read(pair_dir / 'ir' / name)
        # Panel 1: false colour (magenta = thermal, green = RGB). Panel 2: thermal edges on RGB.
        false = cv2.merge([ir, gray, ir])
        edges = cv2.Canny(cv2.GaussianBlur(ir, (5, 5), 0), 40, 100)
        over = rgb.copy()
        over[edges > 0] = (0, 0, 255)
        panel = np.hstack([label(false, f'{name} false colour'), label(over, 'thermal edges (red) on RGB')])
        cv2.imwrite(str(out / name), panel)
    print(f'wrote {len(picked)} overlays to {out}')


def warps(args):
    doc = json.loads((args.root / 'test_warps.json').read_text())
    names = sorted(doc['H'])
    day = [n for n in names if n[-5] == 'D']
    night = [n for n in names if n[-5] == 'N']
    picked = args.names or [day[0], night[0], night[len(night) // 2]]
    out = args.out / 'warps'
    out.mkdir(parents=True, exist_ok=True)
    for name in picked:
        H = np.asarray(doc['H'][name][0])  # first of the pair's fixed warps
        pair_dir = find_pair_dir(args.raw, name)
        rgb = cv2.cvtColor(read(pair_dir / 'vi' / name), cv2.COLOR_GRAY2BGR)
        warped = cv2.warpPerspective(read(pair_dir / 'ir' / name), H, (W, H_IMG))
        # Pad image B so corners that fall outside it stay visible.
        warped = cv2.copyMakeBorder(cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR),
                                    PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=(60, 60, 60))
        true = warp_points(H, CORNERS)
        shown = true + PAD
        cv2.polylines(rgb, [CORNERS.round().astype(np.int32)], True, (0, 255, 0), 2)
        cv2.rectangle(warped, (PAD, PAD), (PAD + W - 1, PAD + H_IMG - 1), (200, 200, 200), 1)
        cv2.polylines(warped, [shown.round().astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
        for i, (a, b) in enumerate(zip(CORNERS, shown)):
            colour = [(0, 0, 255), (0, 255, 255), (255, 0, 0), (255, 0, 255)][i]
            cv2.circle(rgb, tuple(int(v) for v in a), 7, colour, -1)
            cv2.circle(warped, tuple(int(round(v)) for v in b), 7, colour, -1)
        rgb = cv2.copyMakeBorder(rgb, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=(60, 60, 60))
        panel = np.hstack([label(rgb, f'{name} RGB (image A)'),
                           label(warped, 'warped thermal (B), green = H * A corners')])
        cv2.imwrite(str(out / name), panel)
        print(name, 'corners in B:', np.round(true, 1).tolist())
    print(f'wrote {len(picked)} figures to {out}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('what', choices=['alignment', 'warps'])
    parser.add_argument('--root', type=Path, default=Path('data/msrs'))
    parser.add_argument('--out', type=Path, default=Path('dump/msrs_data'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--names', nargs='*')
    args = parser.parse_args()
    args.raw, args.splits = args.root / 'raw', args.root / 'splits'
    alignment(args) if args.what == 'alignment' else warps(args)


if __name__ == '__main__':
    main()
