"""Prepare RoadScene for scripts/eval_homography.py: a test on a second dataset, never trained on.

RoadScene (github.com/hanna-xu/RoadScene, commit ab71420) has 221 RGB-thermal road pairs of different
sizes, aligned to within a few pixels (scripts/check_roadscene_alignment.py). The RGB crops have about
2.8 times the resolution of the thermal ones and are stretched against them, so a point is at the same
relative position in both, not the same pixel. Each pair is cut to the centred 4:3 region and both
images are resized to 640x480.

  git clone https://github.com/hanna-xu/RoadScene data/roadscene/original
  python scripts/prepare_roadscene.py
  python scripts/make_warps.py --split roadscene --splits data/roadscene/splits \\
      --out data/roadscene/roadscene_warps.json

Writes data/roadscene/raw/test/{vi,ir}/<name>.png, splits/roadscene.txt and pairs.csv (size of the
thermal image and how much it was enlarged).
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.match_pairs import H_IMG, W  # noqa: E402


def centred_region(w, h):
    """(x0, y0, x1, y1) of the largest centred 4:3 region, as fractions of the image size."""
    fx, fy = min(1, h * W / H_IMG / w), min(1, w * H_IMG / W / h)
    return (1 - fx) / 2, (1 - fy) / 2, (1 + fx) / 2, (1 + fy) / 2


def cut(img, region):
    """The region resized to 640x480 (sub-pixel edges; low-pass filtered when shrinking)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = np.array(region) * [w, h, w, h]
    sx, sy = (x1 - x0) / W, (y1 - y0) / H_IMG  # source pixels per output pixel
    if max(sx, sy) > 1:
        sigma = [max(0.01, 0.5 * np.sqrt(max(s * s - 1, 0))) for s in (sx, sy)]
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma[0], sigmaY=sigma[1])
    # pixel centres: output pixel i covers [i, i + 1) * s in the source
    M = np.array([[sx, 0, x0 + sx / 2 - 0.5], [0, sy, y0 + sy / 2 - 0.5]])
    return cv2.warpAffine(img, M, (W, H_IMG), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data/roadscene'))
    args = parser.parse_args()
    rgb_dir, thermal_dir = args.data / 'original/crop_HR_visible', args.data / 'original/cropinfrared'
    names = sorted(p.stem for p in thermal_dir.glob('*.jpg'))
    if not names or names != sorted(p.stem for p in rgb_dir.glob('*.jpg')):
        sys.exit(f'{rgb_dir} and {thermal_dir} must hold the same images')
    out = {m: args.data / 'raw/test' / m for m in ('vi', 'ir')}
    for folder in (*out.values(), args.data / 'splits'):
        folder.mkdir(parents=True, exist_ok=True)
    pairs = []
    for name in names:
        rgb = cv2.imread(str(rgb_dir / f'{name}.jpg'))
        thermal = cv2.imread(str(thermal_dir / f'{name}.jpg'), cv2.IMREAD_GRAYSCALE)
        h, w = thermal.shape
        region = centred_region(w, h)
        cv2.imwrite(str(out['vi'] / f'{name}.png'), cut(rgb, region))
        cv2.imwrite(str(out['ir'] / f'{name}.png'), cut(thermal, region))
        pairs.append([f'{name}.png', w, h, round(W / ((region[2] - region[0]) * w), 3)])
    (args.data / 'splits/roadscene.txt').write_text('\n'.join(p[0] for p in pairs) + '\n', newline='\n')
    with open(args.data / 'pairs.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['name', 'thermal_width', 'thermal_height', 'enlarged'])
        writer.writerows(pairs)
    print(f'{len(pairs)} pairs, {sum(p[3] > 2 for p in pairs)} enlarged more than 2x')


if __name__ == '__main__':
    main()
