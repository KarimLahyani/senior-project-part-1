"""Draw homography ground-truth coarse matches between an image and its warped copy."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.match_pairs import H_IMG, W, read_gray, sample_homography, warp_points  # noqa: E402
from src.config.default import get_cfg_defaults  # noqa: E402
from src.loftr.utils.supervision import spvs_coarse  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, default=Path('data/msrs/raw/train/vi/00480D.png'))
    parser.add_argument('--out', type=Path, default=Path('dump/homography_gt'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n', type=int, default=30)
    args = parser.parse_args()

    img = read_gray(args.image)
    H = sample_homography(np.random.default_rng(args.seed), W, H_IMG)
    warped = cv2.warpPerspective(img, H, (W, H_IMG))

    data = {'image0': torch.zeros(1, 1, H_IMG, W), 'image1': torch.zeros(1, 1, H_IMG, W),
            'H_0to1': torch.tensor(H, dtype=torch.float32)[None], 'pair_names': [(args.image.name,) * 2]}
    spvs_coarse(data, get_cfg_defaults())
    i_ids, j_ids = data['spv_i_ids'].numpy(), data['spv_j_ids'].numpy()

    stride, wc = 8, W // 8
    def cell_xy(idx):
        return np.stack([idx % wc, idx // wc], -1).astype(np.float64) * stride

    pick = np.linspace(0, len(i_ids) - 1, min(args.n, len(i_ids))).astype(int)
    pt0, pt1 = cell_xy(i_ids[pick]), cell_xy(j_ids[pick])
    exact = warp_points(H, pt0)
    err = np.abs(exact - pt1).max(1)

    canvas = cv2.cvtColor(np.hstack([img, warped]), cv2.COLOR_GRAY2BGR)
    colours = cv2.applyColorMap(np.linspace(0, 255, len(pick)).astype(np.uint8)[:, None], cv2.COLORMAP_HSV)[:, 0]
    for a, b, e, c in zip(pt0, pt1, exact, colours):
        c = tuple(int(v) for v in c)
        a = tuple(int(round(v)) for v in a)
        b = (int(round(b[0])) + W, int(round(b[1])))
        cv2.line(canvas, a, b, c, 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 3, c, -1, cv2.LINE_AA)
        cv2.circle(canvas, b, 3, c, -1, cv2.LINE_AA)
        cv2.drawMarker(canvas, (int(round(e[0])) + W, int(round(e[1]))), (255, 255, 255), cv2.MARKER_CROSS, 7, 1)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f'{args.image.stem}_seed{args.seed}.png'
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f'could not write {path}')
    print(f'{len(i_ids)} GT coarse matches, {len(pick)} drawn; '
          f'max |H*p - GT cell| = {err.max():.2f} px (limit 4); saved {path}')


if __name__ == '__main__':
    main()
