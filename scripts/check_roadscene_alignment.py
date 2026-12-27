"""How well are the RoadScene pairs aligned, and how does this affect the scores? (docs/results.md)

The offset between the two images differs from pair to pair, so the median over all pairs, as used for
MSRS, would hide it. Here, one homography per pair aligns the edges of the thermal image with those of
the RGB image (ECC on gradient magnitudes). No matching network is involved. The stored homographies of
each method are then scored twice: against the reference of the dataset and against a reference
corrected with the homography of the pair (pairs that could not be measured keep the original one).

  python scripts/check_roadscene_alignment.py              # scores from results/roadscene_alignment
  python scripts/check_roadscene_alignment.py --measure    # measure the pairs first (CPU, images needed)
  python scripts/check_roadscene_alignment.py --self-test  # known homographies added to the thermal images
  python scripts/check_roadscene_alignment.py --method xoftr --ckpt weights/xoftr/weights_xoftr_640.ckpt --name xoftr
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_camera_offset import both_references, run, write_table  # noqa: E402
from scripts.check_msrs_alignment import CORNERS, H_IMG, W, grad, load  # noqa: E402
from scripts.eval_homography import MATCHERS  # noqa: E402
from scripts.match_pairs import warp_points  # noqa: E402
from src.datasets.msrs_homography import MSRSHomographyDataset  # noqa: E402

BORDER = 12
MAX_OFFSET = 15  # px; a larger mean offset is a failed measurement
WORKERS = max(1, os.cpu_count() - 4)
GRID = np.stack(np.meshgrid(np.arange(20, W, 40), np.arange(20, H_IMG, 40)), -1).reshape(-1, 2).astype(float)


def edges(img):
    """Gradient magnitude, compressed so that a few strong edges do not decide the result."""
    g = grad(img)
    return np.sqrt(np.minimum(g / (np.percentile(g, 99) + 1e-6), 1)).astype(np.float32)


def align(rgb, thermal):
    """Homography from thermal pixels to the RGB pixels that show the same edges, or None."""
    a, b = edges(rgb), edges(thermal)
    mask = np.zeros((H_IMG, W), np.uint8)
    mask[BORDER:-BORDER, BORDER:-BORDER] = 255
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    A = np.eye(2, 3, dtype=np.float32)
    try:
        for motion, blur in ((cv2.MOTION_TRANSLATION, 21), (cv2.MOTION_AFFINE, 15), (cv2.MOTION_AFFINE, 7),
                             (cv2.MOTION_AFFINE, 3)):
            _, A = cv2.findTransformECC(b, a, A, motion, stop, mask, blur)
        A = np.vstack([A, [0, 0, 1]]).astype(np.float32)
        _, A = cv2.findTransformECC(b, a, A, cv2.MOTION_HOMOGRAPHY, stop, mask, 3)
    except cv2.error:  # no convergence
        return None
    return A.astype(float) if offsets(A, thermal)[0] <= MAX_OFFSET else None


def offsets(A, thermal):
    """Mean offset (px) at the edges of the thermal image: everywhere, left third, right third."""
    d = np.linalg.norm(warp_points(A, GRID) - GRID, axis=1)
    weight = cv2.blur(edges(thermal), (40, 40))[GRID[:, 1].astype(int), GRID[:, 0].astype(int)] ** 2
    return [np.average(d[m], weights=weight[m] + 1e-9)
            for m in (GRID[:, 0] >= 0, GRID[:, 0] < W / 3, GRID[:, 0] > 2 * W / 3)]


def measure(path):
    cv2.setNumThreads(1)  # one process per core
    rgb, thermal = load(path)
    A = align(rgb, thermal)
    return A, (offsets(A, thermal) if A is not None else [np.nan] * 3)


def self_test(path):
    """Mean difference (px) between the measured and the known change after moving the image corners."""
    cv2.setNumThreads(1)
    rgb, thermal = load(path)
    rng = np.random.default_rng(int(path.stem[-5:]))
    T = cv2.getPerspectiveTransform(CORNERS.astype(np.float32),
                                    (CORNERS + rng.uniform(-6, 6, (4, 2))).astype(np.float32))
    A, B = align(rgb, thermal), align(rgb, cv2.warpPerspective(thermal, T, (W, H_IMG), borderMode=cv2.BORDER_REFLECT))
    if A is None or B is None:
        return np.nan
    return np.linalg.norm(warp_points(A, GRID) - warp_points(B @ T, GRID), axis=1).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--measure', action='store_true')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--method', choices=[m for m in MATCHERS if m != 'identity'])
    ap.add_argument('--ckpt')
    ap.add_argument('--name', help='name of the stored run')
    ap.add_argument('--warps', type=int, default=5, help='homographies per pair to run')
    ap.add_argument('--limit', type=int, help='only the first N cases')
    ap.add_argument('--data', type=Path, default=Path('data/roadscene'))
    ap.add_argument('--xoftr-code', type=Path, default=Path('../XoFTR'))
    ap.add_argument('--out', type=Path, default=Path('results/roadscene_alignment'))
    ap.set_defaults(input='thermal')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted((args.data / 'raw/test/vi').glob('*.png'))
    if args.self_test:
        with ProcessPoolExecutor(WORKERS) as pool:
            d = np.array(list(pool.map(self_test, paths[::3], chunksize=4)))
        print(f'self-test, {np.isfinite(d).sum()} pairs: a known homography is recovered to '
              f'{np.nanmedian(d):.1f} px (median), 90th pct {np.nanpercentile(d, 90):.1f} px')
        return
    if args.measure:
        with ProcessPoolExecutor(WORKERS) as pool:
            result = list(pool.map(measure, paths, chunksize=8))
        with open(args.out / 'pairs.csv', 'w', newline='') as fh:
            w = csv.writer(fh, lineterminator='\n')
            w.writerow(['name', 'offset', 'offset_left', 'offset_right', *(f'h{i}{j}' for i in range(3) for j in range(3))])
            for p, (A, d) in zip(paths, result):
                w.writerow([p.name, *(f'{v:.2f}' for v in d), *(f'{v:.8g}' for v in (np.eye(3) if A is None else A).ravel())])
    if args.method:
        run(args, MSRSHomographyDataset(args.data, 'roadscene'), args.out / f'{args.name}.npz')

    with open(args.out / 'pairs.csv') as fh:
        pairs = {r['name']: r for r in csv.DictReader(fh)}
    A = {n: np.array([[float(r[f'h{i}{j}']) for j in range(3)] for i in range(3)]) for n, r in pairs.items()}
    d = np.array([[float(r[k]) for k in ('offset', 'offset_left', 'offset_right')] for r in pairs.values()])
    d = d[np.isfinite(d[:, 0])]
    print(f'{len(d)} of {len(pairs)} pairs measured. Offset at the edges, median (90th pct): '
          + ', '.join(f'{part} {np.median(v):.1f} ({np.percentile(v, 90):.1f}) px'
                      for part, v in zip(('whole image', 'left third', 'right third'), d.T))
          + f'; more than 5 px in {100 * np.mean(d[:, 0] > 5):.0f}% of the pairs')
    warps = json.loads((args.data / 'roadscene_warps.json').read_text())['H']
    H = {(n, k): np.array(h) for n, hs in warps.items() for k, h in enumerate(hs)}
    rows, _ = both_references(args.out, H, {(n, k): h @ np.linalg.inv(A[n]) for (n, k), h in H.items()})
    write_table(rows, args.out / 'scores.csv')


if __name__ == '__main__':
    main()
