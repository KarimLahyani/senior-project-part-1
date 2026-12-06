"""Measure the leftover RGB-thermal misalignment in MSRS.

RGB and thermal intensities are not related in a simple way, but edges show up in both,
so we compare gradient magnitudes. The image is cut into overlapping TILE x TILE boxes
(a 6 x 9 grid). For each box of the thermal image we find the shift that best matches
the RGB image (normalised cross-correlation, search +-MAX_SHIFT px, sub-pixel by a
parabola fit). Sign: offset (dx, dy) means thermal pixel (x, y) shows the same thing as
RGB pixel (x + dx, y + dy).

One pair is too noisy to trust on its own (thermal has few edges, at night even fewer),
so we use the median over pairs. Checks done by the script:
  1. day vs night median offsets (a camera effect should be the same for both);
  2. held-out check: correct the official test pairs with the offsets measured on the
     official train pairs and count how often the edges agree better afterwards;
  3. the corner error that the best single homography leaves (a floor for any matcher
     when the ground truth assumes perfect alignment).

  python scripts/check_msrs_alignment.py              # all pairs -> dump/msrs_data/alignment_*.png/.npz
  python scripts/check_msrs_alignment.py --self-test  # shift thermal by known amounts, check recovery
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

MAX_SHIFT = 10
TILE, STEP = 96, 64
H_IMG, W = 480, 640
XS = np.arange(MAX_SHIFT, W - MAX_SHIFT - TILE + 1, STEP)  # left edge of each box
YS = np.arange(MAX_SHIFT, H_IMG - MAX_SHIFT - TILE + 1, STEP)  # top edge of each box
CORNERS = np.array([[0, 0], [W - 1, 0], [W - 1, H_IMG - 1], [0, H_IMG - 1]], dtype=np.float64)


def grad(img):
    img = cv2.GaussianBlur(img.astype(np.float32), (5, 5), 1.5)
    return cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))


def subpixel(r, i):
    """Parabolic peak refinement along one axis of the score map."""
    if 0 < i < len(r) - 1:
        den = r[i - 1] - 2 * r[i] + r[i + 1]
        if den < 0:
            return i + 0.5 * (r[i - 1] - r[i + 1]) / den
    return float(i)


def offset(g_rgb, g_ir, y0, x0):
    """(dx, dy) such that thermal[y, x] matches rgb[y + dy, x + dx] for one box."""
    m = MAX_SHIFT
    score = cv2.matchTemplate(g_rgb[y0 - m:y0 + TILE + m, x0 - m:x0 + TILE + m],
                              g_ir[y0:y0 + TILE, x0:x0 + TILE], cv2.TM_CCOEFF_NORMED)
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    return subpixel(score[iy, :], ix) - m, subpixel(score[:, ix], iy) - m


def offset_grid(rgb_gray, ir):
    g_rgb, g_ir = grad(rgb_gray), grad(ir)
    return np.array([[offset(g_rgb, g_ir, y, x) for x in XS] for y in YS])  # (rows, cols, 2)


def load(path_vi):
    rgb = cv2.imread(str(path_vi), cv2.IMREAD_GRAYSCALE)
    ir = cv2.imread(str(path_vi.parent.parent / 'ir' / path_vi.name), cv2.IMREAD_GRAYSCALE)
    return rgb, ir


def dense(field):
    """Interpolate a (rows, cols, 2) box field to every pixel (constant beyond the outer box centres)."""
    xc, yc = XS + TILE / 2, YS + TILE / 2
    out = np.empty((H_IMG, W, 2), np.float32)
    for k in range(2):
        rows = np.array([np.interp(np.arange(W), xc, r) for r in field[..., k]])
        out[..., k] = np.array([np.interp(np.arange(H_IMG), yc, c) for c in rows.T]).T
    return out


def correct(rgb, field_px):
    """Resample RGB into the thermal frame using the per-pixel offsets."""
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H_IMG, dtype=np.float32))
    return cv2.remap(rgb, gx + field_px[..., 0], gy + field_px[..., 1], cv2.INTER_LINEAR)


def edge_ncc(a, b, border=20):
    a, b = grad(a)[border:-border, border:-border].ravel(), grad(b)[border:-border, border:-border].ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def self_test(paths):
    errs = []
    for p in paths[::100]:
        rgb, ir = load(p)
        base = offset_grid(rgb, ir)
        for t in [(3, 0), (0, -2), (1.5, 2.5)]:
            moved = cv2.warpAffine(ir, np.float32([[1, 0, t[0]], [0, 1, t[1]]]), (W, H_IMG),
                                   borderMode=cv2.BORDER_REFLECT)
            errs += list(np.linalg.norm(base - offset_grid(rgb, moved) - np.array(t), axis=-1).ravel())
    errs = np.array(errs)
    print(f'self-test, {len(paths[::100])} pairs x 3 known shifts, per box: median error '
          f'{np.median(errs):.2f} px, 90th pct {np.percentile(errs, 90):.2f} px')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', type=Path, default=Path('data/msrs/raw'))
    ap.add_argument('--out', type=Path, default=Path('dump/msrs_data'))
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    paths = sorted(p for split in ('train', 'test') for p in (args.raw / split / 'vi').iterdir())
    if args.self_test:
        return self_test(paths)

    fields = np.array([offset_grid(*load(p)) for p in paths])  # (pairs, rows, cols, 2)
    night = np.array([p.stem[-1] == 'N' for p in paths])
    train = np.array([p.parts[-3] == 'train' for p in paths])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / 'alignment_field.npz', names=[p.name for p in paths], fields=fields,
             x_centre=XS + TILE / 2, y_centre=YS + TILE / 2)

    med = np.median(fields, 0)
    mag = np.linalg.norm(med, axis=-1)
    day_night = np.linalg.norm(np.median(fields[~night], 0) - np.median(fields[night], 0), axis=-1)
    print(f'{len(paths)} pairs. Median offset per box: mean {mag.mean():.1f} px, max {mag.max():.1f} px')
    print('median dx per box (rows top to bottom):\n', np.round(med[..., 0], 1))
    print('median dy per box:\n', np.round(med[..., 1], 1))
    print(f'day vs night median field: mean difference {day_night.mean():.2f} px, max {day_night.max():.2f} px')

    # Best single homography through the median offsets, and what it leaves at the corners.
    X, Y = np.meshgrid(XS + TILE / 2, YS + TILE / 2)
    src = np.stack([X.ravel(), Y.ravel()], 1)
    dst = src + med.reshape(-1, 2)
    H, _ = cv2.findHomography(src, dst, 0)
    corner = np.linalg.norm(cv2.perspectiveTransform(CORNERS[None], H)[0] - CORNERS, axis=1)
    resid = np.linalg.norm(cv2.perspectiveTransform(src[None], H)[0] - dst, axis=1)
    print(f'best single homography through the median offsets: moves the corners by '
          f'{corner.mean():.1f} px on average ({", ".join(f"{c:.1f}" for c in corner)}); '
          f'leaves {resid.mean():.1f} px (max {resid.max():.1f}) of offset it cannot explain')

    # Held-out: field from the official train pairs, applied to the official test pairs.
    field_px = dense(np.median(fields[train], 0))
    gains, lab = [], []
    for p, is_train, is_night in zip(paths, train, night):
        if is_train:
            continue
        rgb, ir = load(p)
        gains.append(edge_ncc(correct(rgb, field_px), ir) - edge_ncc(rgb, ir))
        lab.append(is_night)
    gains, lab = np.array(gains), np.array(lab)
    for name, m in [('day', ~lab), ('night', lab)]:
        print(f'held-out test {name} ({m.sum()} pairs): edges agree better after correction in '
              f'{100 * (gains[m] > 0).mean():.0f}% of pairs (median edge correlation gain {np.median(gains[m]):+.3f})')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Figure 1: the offset field, day and night.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m, name in [(axes[0], ~night, 'day'), (axes[1], night, 'night')]:
        f = np.median(fields[m], 0)
        ax.quiver(X, Y, f[..., 0], f[..., 1], np.linalg.norm(f, axis=-1), angles='xy',
                  scale_units='xy', scale=0.1, cmap='viridis', clim=(0, 5))
        ax.set_xlim(0, W), ax.set_ylim(H_IMG, 0), ax.set_aspect('equal')
        ax.set_title(f'{name} (n={m.sum()}): thermal to RGB offset, arrows x10')
    fig.tight_layout()
    fig.savefig(args.out / 'alignment_field.png', dpi=130)

    # Figure 2: before/after crops (lower left of centre, where the offset is large) for the
    # three test pairs with the biggest gain among those with enough thermal edges in the crop.
    y0, x0 = 220, 120
    test_paths = [p for p, t in zip(paths, train) if not t]
    thermal_edges = lambda ir: cv2.Canny(cv2.GaussianBlur(ir, (5, 5), 0), 40, 100) > 0
    busy = np.array([thermal_edges(load(p)[1])[y0:y0 + 120, x0:x0 + 160].mean() > 0.04 for p in test_paths])
    picks = [test_paths[i] for i in np.argsort(-np.where(busy, gains, -np.inf))[:3]]
    rows = []
    for p in picks:
        rgb_c = cv2.imread(str(p), cv2.IMREAD_COLOR)
        _, ir = load(p)
        edges = thermal_edges(ir)
        before = rgb_c.copy()
        before[edges] = (0, 0, 255)
        after = np.stack([correct(rgb_c[..., k], field_px) for k in range(3)], -1)
        after[edges] = (0, 0, 255)
        crop = lambda im: cv2.resize(im[y0:y0 + 120, x0:x0 + 160], None, fx=3, fy=3,
                                     interpolation=cv2.INTER_NEAREST)
        rows.append((p.name, crop(before), crop(after)))
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 3.8 * len(rows)))
    for (name, b, a), ax in zip(rows, axes):
        ax[0].imshow(b[..., ::-1]), ax[0].set_title(f'{name}: thermal edges (red) on RGB, as given')
        ax[1].imshow(a[..., ::-1]), ax[1].set_title('after the fixed correction (from train pairs)')
        for x in ax:
            x.axis('off')
    fig.tight_layout()
    fig.savefig(args.out / 'alignment_before_after.png', dpi=110)
    print(f'wrote figures and alignment_field.npz to {args.out}', file=sys.stderr)


if __name__ == '__main__':
    main()
