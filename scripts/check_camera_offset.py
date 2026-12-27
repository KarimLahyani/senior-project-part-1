"""How does the fixed offset between the two MSRS cameras affect the scores? (docs/msrs_alignment.md)

The ground-truth H refers to pixel coordinates, but the edges in the two MSRS images are about 3 px
apart. This script scores the stored homographies of each method twice: against H, and against a
reference corrected for the offset, which aligns the image edges. It also measures how much of the
offset the matches themselves contain (0: none, 1: all of it).

  python scripts/check_camera_offset.py      # scores from results/camera_offset (no images, no GPU)
  python scripts/check_camera_offset.py --method eloftr --ckpt weights/r5/step_02928.pt --name r5_seed1
  python scripts/check_camera_offset.py --method roma --ckpt weights/roma/minima_roma.pth --name minima_roma --warps 1

The last two match the test cases first and add the result to results/camera_offset. Two checks use
other input images (--input): `rgb` replaces the thermal window by an RGB window, where there is no
offset, and `colour` gives RoMa the RGB image in colour instead of greyscale.
"""
import argparse
import csv
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_msrs_alignment import STEP, TILE, XS, YS  # noqa: E402
from scripts.eval_homography import (COARSE_THR, DINOV2, MATCHERS, ROMA_CODE, auc, corner_error,  # noqa: E402
                                     estimate, window_error)
from scripts.match_pairs import warp_points  # noqa: E402
from src.datasets.msrs_homography import (CROP_WH, MSRSHomographyDataset, find_pair_dir,  # noqa: E402
                                          window_corners)

X, Y = XS + TILE / 2, YS + TILE / 2  # centres of the boxes in which the offset was measured


def offset_at(points, field):
    """Bilinear interpolation of the offset (rows, cols, 2) at (n, 2) points, constant outside the grid."""
    u = np.clip((points[:, 0] - X[0]) / STEP, 0, len(X) - 1)
    v = np.clip((points[:, 1] - Y[0]) / STEP, 0, len(Y) - 1)
    c, r = np.minimum(u.astype(int), len(X) - 2), np.minimum(v.astype(int), len(Y) - 2)
    fu, fv = (u - c)[:, None], (v - r)[:, None]
    return ((1 - fv) * ((1 - fu) * field[r, c] + fu * field[r, c + 1])
            + fv * ((1 - fu) * field[r + 1, c] + fu * field[r + 1, c + 1]))


def corrected_reference(H, field):
    """The homography that aligns the edges of the RGB image with those of the thermal window."""
    gx, gy = np.meshgrid(np.linspace(8, CROP_WH[0] - 9, 24), np.linspace(8, CROP_WH[1] - 9, 16))
    window = np.c_[gx.ravel(), gy.ravel()]
    thermal = warp_points(np.linalg.inv(H), window)
    return cv2.findHomography(thermal + offset_at(thermal, field), window, 0)[0]


def match_offsets(p0, q):
    """Median offset of the matches in each box: RGB point minus the pixel that H gives (15 px at most),
    and the median distance of these matches from that pixel."""
    off = p0 - q
    dist = np.linalg.norm(off, axis=1)
    near = dist < 15
    c, r = (np.floor((q[:, k] - centre[0]) / STEP + 0.5).astype(int) for k, centre in ((0, X), (1, Y)))
    out = np.full((len(Y), len(X), 2), np.nan)
    for i in range(len(Y)):
        for j in range(len(X)):
            m = near & (r == i) & (c == j)
            if m.sum() > 200:
                out[i, j] = np.median(off[m], 0)
    return out, np.median(dist[near])


def run(args, dataset, path):
    match = MATCHERS[args.method](types.SimpleNamespace(
        ckpt=args.ckpt, coarse_thr=COARSE_THR, xoftr_code=args.xoftr_code, roma_code=ROMA_CODE, dinov2=DINOV2))
    cases = [i for i in range(len(dataset)) if i % dataset.n_warps < args.warps][:args.limit]
    H, names, warps, p0, q = [], [], [], [], []
    for k, i in enumerate(cases, 1):
        item = dataset[i]
        a, b = ((item[c][0].numpy() * 255).round().astype(np.uint8) for c in ('image0', 'image1'))
        name = Path(item['pair_names'][0]).name
        if args.input == 'colour':
            a = cv2.imread(str(find_pair_dir(args.data / 'raw', name) / 'vi' / name))[..., ::-1]
        elif args.input == 'rgb':
            b = cv2.warpPerspective(a, dataset.homography(name, item['warp_id']), CROP_WH, flags=cv2.INTER_LINEAR)
        pts0, pts1 = match(a, b)
        H_est, _ = estimate(pts0, pts1)
        H.append(np.full((3, 3), np.nan) if H_est is None else H_est)
        names.append(name), warps.append(item['warp_id'])
        if len(pts0):
            p0.append(pts0), q.append(warp_points(np.linalg.inv(dataset.homography(name, item['warp_id'])), pts1))
        if k % 100 == 0 or k == len(cases):
            print(f'{args.name} {k}/{len(cases)}', flush=True)
    offset, distance = match_offsets(np.concatenate(p0), np.concatenate(q))
    np.savez_compressed(path, H=np.array(H, np.float32), names=names, warp=warps, match_offset=offset,
                        match_distance=distance, input=args.input)


def scores(H_est, H_ref):
    c1 = window_corners(CROP_WH)
    e = np.array([corner_error(None if np.isnan(a).any() else a, b) for a, b in zip(H_est, H_ref)])
    w = np.array([window_error(None if np.isnan(a).any() else a, b, c1) for a, b in zip(H_est, H_ref)])
    return [100 * auc(e)[10], 100 * np.mean(e <= 10), np.median(e), np.median(w)]


def both_references(folder, H, edge):
    """Scores of every stored run against H and against the corrected reference `edge` (case -> 3x3), as
    rows (run, cases, 4 scores, 4 corrected scores), and the stored data of each row."""
    rows = [['perfect edge alignment', len(H), *scores(edge.values(), H.values()), 100.0, 100.0, 0.0, 0.0]]
    data = [None]
    for path in sorted(folder.glob('*.npz')):
        d = np.load(path)
        for first in ((False, True) if (d['warp'] > 0).any() else (True,)):
            m = d['warp'] == 0 if first else np.ones(len(d['warp']), bool)
            keys = list(zip(d['names'][m].tolist(), d['warp'][m].tolist()))
            rows.append([path.stem, int(m.sum()), *scores(d['H'][m], [H[k] for k in keys]),
                         *scores(d['H'][m], [edge[k] for k in keys])])
            data.append(d)
    return rows, data


def write_table(rows, path, extra=()):
    """Print the rows of both_references (plus further columns) and write them to a CSV file."""
    print(f'{"":30s} | reference of the dataset{"":11s}| corrected reference')
    print(f'{"run":24s}{"cases":>6s} | ' + ('AUC@10   s@10    med  window | ' * 2) + '  '.join(extra))
    for r in rows:
        print(f'{r[0]:24s}{r[1]:6d} | ' + ' '.join(f'{v:6.1f}' for v in r[2:6]) + '    | '
              + ' '.join(f'{v:6.1f}' for v in r[6:10]) + '    | ' + ' '.join(f'{v:7.2f}' for v in r[10:]))
    head = ['auc10', 'success10', 'median', 'window_median']
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['run', 'cases', *head, *(f'{h}_corrected' for h in head), *extra])
        w.writerows([r[:2] + [round(float(v), 3) for v in r[2:]] for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', choices=[m for m in MATCHERS if m != 'identity'])
    ap.add_argument('--ckpt')
    ap.add_argument('--name', help='name of the stored run')
    ap.add_argument('--warps', type=int, default=5, help='homographies per pair to run')
    ap.add_argument('--input', choices=['thermal', 'rgb', 'colour'], default='thermal', help='see above')
    ap.add_argument('--limit', type=int, help='only the first N cases')
    ap.add_argument('--data', type=Path, default=Path('data/msrs'))
    ap.add_argument('--xoftr-code', type=Path, default=Path('../XoFTR'))
    ap.add_argument('--out', type=Path, default=Path('results/camera_offset'))
    args = ap.parse_args()
    if args.method:
        run(args, MSRSHomographyDataset(args.data, 'test'), args.out / f'{args.name}.npz')

    field = np.array(json.loads((args.out / 'field.json').read_text())['offset'])
    warps = json.loads((args.data / 'test_warps.json').read_text())['H']
    H = {(n, k): np.array(h) for n, hs in warps.items() for k, h in enumerate(hs)}
    edge = {key: corrected_reference(h, field) for key, h in H.items()}
    rows, data = both_references(args.out, H, edge)
    for r, d in zip(rows, data):
        if d is None:  # perfect edge alignment
            r += [1.0, np.nan]
            continue
        f = d['match_offset']
        g = np.isfinite(f[..., 0])
        r += [(f[g] * field[g]).sum() / (field[g] ** 2).sum() if g.any() else np.nan,
              d['match_distance'] if 'match_distance' in d.files else np.nan]
    write_table(rows, args.out / 'scores.csv', ['offset_in_matches', 'median_match_distance'])


if __name__ == '__main__':
    main()
