"""Registration demo: a drifting thermal camera registered to the RGB camera, frame by frame.

A stretch of consecutive block-test frames (never seen in training) is played as a sequence. The
thermal camera is made to drift slowly: its 384x256 window follows a smooth path of the four corner
moves, so the true homography changes a little from frame to frame (smaller than the test warps,
closer to real drift). Every frame goes through the whole pipeline: RGB -> grayscale, matching
(EfficientLoFTR), USAC_ACCURATE 2 px -> H_est, thermal warped back onto the RGB image. The left
view pastes the thermal window where an uncalibrated system would put it; the right view uses H_est.

  python scripts/demo_registration.py --ckpt weights/r5/step_02928.pt --frames 120 --out dump/demo/r5_night.mp4
  python scripts/demo_registration.py --ckpt weights/r5/step_02928.pt --start-id 1402 --show   # day block, live window

Timings are wall clock per frame with CUDA synchronised (matcher; estimation; drawing not counted).
"""
import argparse
import os
import sys
import time
from collections import deque
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_homography import COARSE_THR, RANSAC, corner_error, estimate, load_eloftr_weights  # noqa: E402
from src.datasets.msrs_homography import (CROP_WH, find_pair_dir, homography_from_points,  # noqa: E402
                                          window_corners)

W, H = 640, 480
GREEN, MAGENTA, WHITE, GRAY = (60, 200, 90), (220, 80, 220), (255, 255, 255), (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def build_matcher(ckpt, device):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    from src.loftr import LoFTR, full_default_cfg, reparameter
    cfg = deepcopy(full_default_cfg)
    cfg['match_coarse']['thr'] = COARSE_THR
    model = LoFTR(config=cfg)
    res = model.load_state_dict(load_eloftr_weights(ckpt), strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f'checkpoint keys do not match: {res.missing_keys} {res.unexpected_keys}')
    model = reparameter(model).eval().to(device)

    @torch.no_grad()
    def match(a, b):
        data = {'image0': torch.from_numpy(a)[None, None].float().to(device) / 255,
                'image1': torch.from_numpy(b)[None, None].float().to(device) / 255}
        model(data)
        return (data['mkpts0_f'].cpu().numpy().astype(np.float64),
                data['mkpts1_f'].cpu().numpy().astype(np.float64))
    return match


def drift_path(n, amp, seed):
    """Smooth corner moves (n, 4, 2): each coordinate is a sum of two slow sines, plus a shared
    slow translation, all within +-amp px."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None, None]
    p1, p2 = rng.uniform(60, 160, (1, 4, 2)), rng.uniform(25, 60, (1, 4, 2))
    f1, f2 = rng.uniform(0, 2 * np.pi, (2, 1, 4, 2))
    local = 0.35 * np.sin(2 * np.pi * t / p1 + f1) + 0.15 * np.sin(2 * np.pi * t / p2 + f2)
    shared = 0.5 * np.sin(2 * np.pi * t / rng.uniform(90, 200, (1, 1, 2)) + rng.uniform(0, 2 * np.pi, (1, 1, 2)))
    return amp * (local + shared)


def thermal_colour(ir):
    return cv2.applyColorMap(ir, cv2.COLORMAP_INFERNO)


def stretch(img, valid):
    """Contrast stretch for display only (1st-99th percentile of the valid pixels)."""
    v = img[valid > 0]
    lo, hi = (np.percentile(v, [1, 99]) if v.size else (0, 255))
    return np.clip((img.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def blend(rgb, ir_full, mask, tile=40):
    """Checkerboard of RGB and thermal tiles inside the window: where the two are aligned, edges
    continue across tile borders; where they are not, they break."""
    out = rgb.copy()
    col = thermal_colour(stretch(ir_full, mask))
    yy, xx = np.mgrid[:rgb.shape[0], :rgb.shape[1]]
    m = (mask > 0) & (((xx // tile) + (yy // tile)) % 2 == 0)
    out[m] = col[m]
    return out


def label(img, text, org, scale=0.55, colour=WHITE, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, colour, thick, cv2.LINE_AA)


def poly(img, pts, colour, thick=2):
    cv2.polylines(img, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], True, colour, thick, cv2.LINE_AA)


def render(rgb, ir_raw, B, H_true, H_est, origin, pts, inl, stats, history):
    """One 1280x760 frame: before | after on top, inputs with matches and numbers below."""
    canvas = np.zeros((760, 1280, 3), np.uint8)
    win = window_corners(CROP_WH)
    # before: the thermal window pasted at its nominal (calibrated) position, no correction
    before_full = np.zeros((H, W), np.uint8); before_mask = np.zeros((H, W), np.uint8)
    x0, y0 = int(origin[0]), int(origin[1])
    before_full[y0:y0 + CROP_WH[1], x0:x0 + CROP_WH[0]] = B
    before_mask[y0:y0 + CROP_WH[1], x0:x0 + CROP_WH[0]] = 1
    left = blend(rgb, before_full, before_mask)
    label(left, 'Before: thermal pasted at its calibrated position', (12, 26))
    # after: B warped back onto the RGB image with H_est
    if H_est is not None:
        Hinv = np.linalg.inv(H_est)
        after_full = cv2.warpPerspective(B, Hinv, (W, H))
        after_mask = cv2.warpPerspective(np.ones_like(B), Hinv, (W, H), flags=cv2.INTER_NEAREST)
        right = blend(rgb, after_full, after_mask)
        poly(right, cv2.perspectiveTransform(win[None], Hinv)[0], MAGENTA)
    else:
        right = rgb.copy()
        label(right, 'no homography found', (12, 60), colour=(80, 80, 255))
    poly(right, cv2.perspectiveTransform(win[None], np.linalg.inv(H_true))[0], GREEN, 1)
    label(right, 'After: registered with the estimated homography', (12, 26))
    label(right, 'green: true window   magenta: estimated', (12, H - 14), 0.48)
    canvas[:H, :W], canvas[:H, W:] = left, right
    cv2.line(canvas, (W, 0), (W, H), GRAY, 1)

    # bottom: image A and image B with inlier matches
    a_small = cv2.resize(cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), (320, 240))
    b_small = cv2.cvtColor(cv2.resize(B, (360, 240)), cv2.COLOR_GRAY2BGR)
    canvas[500:740, 10:330], canvas[500:740, 350:710] = a_small, b_small
    label(canvas, 'image A (RGB, grayscale)', (14, 494), 0.48)
    label(canvas, 'image B (thermal window)', (354, 494), 0.48)
    if len(pts[0]):
        sel = np.flatnonzero(inl) if inl is not None and inl.any() else np.arange(len(pts[0]))
        sel = sel[np.linspace(0, len(sel) - 1, min(60, len(sel))).astype(int)]
        for i in sel:
            p = (int(10 + pts[0][i, 0] * 0.5), int(500 + pts[0][i, 1] * 0.5))
            q = (int(350 + pts[1][i, 0] * 360 / CROP_WH[0]), int(500 + pts[1][i, 1] * 240 / CROP_WH[1]))
            cv2.line(canvas, p, q, GREEN, 1, cv2.LINE_AA)

    # numbers
    x = 735
    rows = [(f"frame {stats['name']}  ({'night' if stats['night'] else 'day'})", WHITE),
            (f"matches {stats['n']}   inliers {stats['inl']}", WHITE),
            (f"corner error {stats['err']:.1f} px" if np.isfinite(stats['err']) else 'corner error: failed',
             GREEN if stats['err'] <= 10 else (80, 160, 255)),
            (f"matcher {stats['ms_match']:.0f} ms   RANSAC {stats['ms_ransac']:.0f} ms", WHITE),
            (f"total {stats['ms_total']:.0f} ms  ({1000 / max(stats['ms_avg'], 1e-6):.1f} frames/s, running mean)", WHITE),
            (f"within 10 px so far: {stats['ok']}/{stats['k']}", WHITE)]
    for i, (t, c) in enumerate(rows):
        label(canvas, t, (x, 520 + 30 * i), 0.55, c)
    # corner-error sparkline (clipped at 30 px)
    gx, gy, gw, gh = x, 705, 520, 45
    cv2.rectangle(canvas, (gx, gy - gh), (gx + gw, gy), (60, 60, 60), 1)
    y10 = int(gy - gh * 10 / 30)
    cv2.line(canvas, (gx, y10), (gx + gw, y10), (90, 90, 90), 1)
    label(canvas, '10 px', (gx + gw + 6, y10 + 4), 0.4, GRAY)
    if len(history) > 1:
        h = np.clip(np.nan_to_num(np.array(history), posinf=30), 0, 30)
        xs = gx + np.linspace(0, gw, len(h))
        ys = gy - gh * h / 30
        cv2.polylines(canvas, [np.c_[xs, ys].astype(np.int32).reshape(-1, 1, 2)], False, GREEN, 1, cv2.LINE_AA)
    label(canvas, 'corner error over time', (gx, gy + 16), 0.42, GRAY)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='weights/r5/step_02928.pt')
    ap.add_argument('--data', type=Path, default=Path('data/msrs'))
    ap.add_argument('--start-id', type=int, default=1189, help='first frame number (block test: night 1189-1376, day 1402-1606)')
    ap.add_argument('--frames', type=int, default=120)
    ap.add_argument('--amp', type=float, default=24.0, help='max corner drift in px')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', type=Path, default=Path('dump/demo/demo.mp4'))
    ap.add_argument('--fps', type=float, default=8.0, help='frame rate of the written video')
    ap.add_argument('--show', action='store_true', help='also show a live window (q to stop)')
    args = ap.parse_args()

    test = set((args.data / 'splits' / 'test.txt').read_text().split())
    names = sorted(n for n in test if int(n[:5]) >= args.start_id)[:args.frames]
    if not names:
        sys.exit('no block-test frames from that id')
    raw = args.data / 'raw'
    match = build_matcher(args.ckpt, args.device)
    sync = (lambda: __import__('torch').cuda.synchronize()) if args.device.startswith('cuda') else (lambda: None)

    origin = np.array([(W - CROP_WH[0]) / 2, (H - CROP_WH[1]) / 2])
    path = drift_path(len(names), args.amp, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (1280, 760))
    ms_hist, err_hist, ok = deque(maxlen=20), [], 0
    a0 = cv2.cvtColor(cv2.imread(str(find_pair_dir(raw, names[0]) / 'vi' / names[0])), cv2.COLOR_BGR2GRAY)
    match(a0, np.zeros(CROP_WH[::-1], np.uint8))          # warm-up, not timed
    for k, name in enumerate(names):
        pair = find_pair_dir(raw, name)
        rgb = cv2.imread(str(pair / 'vi' / name))
        ir = cv2.imread(str(pair / 'ir' / name), cv2.IMREAD_GRAYSCALE)
        quad = window_corners(CROP_WH) + origin + path[k]
        H_true = homography_from_points(quad, window_corners(CROP_WH))
        B = cv2.warpPerspective(ir, H_true, CROP_WH, flags=cv2.INTER_LINEAR)
        A = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)

        sync(); t0 = time.perf_counter()
        pts = match(A, B)
        sync(); t1 = time.perf_counter()
        H_est, n_inl = estimate(*pts)
        t2 = time.perf_counter()
        inl = None
        if H_est is not None:
            proj = cv2.perspectiveTransform(pts[0][None], H_est)[0]
            inl = np.linalg.norm(proj - pts[1], axis=1) <= RANSAC['ransacReprojThreshold']
        err = corner_error(H_est, H_true) if H_est is not None else float('inf')
        ok += err <= 10
        err_hist.append(err)
        ms_hist.append((t2 - t0) * 1000)
        stats = {'name': name, 'night': name[5] == 'N', 'n': len(pts[0]), 'inl': n_inl, 'err': err,
                 'ms_match': (t1 - t0) * 1000, 'ms_ransac': (t2 - t1) * 1000, 'ms_total': (t2 - t0) * 1000,
                 'ms_avg': float(np.mean(ms_hist)), 'ok': ok, 'k': k + 1}
        frame = render(rgb, ir, B, H_true, H_est, origin, pts, inl, stats, err_hist)
        writer.write(frame)
        if args.show:
            cv2.imshow('RGB-thermal registration', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        print(f"{k + 1}/{len(names)} {name} err {err:.1f} px, {stats['n']} matches, {stats['ms_total']:.0f} ms", flush=True)
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    e = np.array(err_hist)
    print(f'wrote {args.out}: {len(e)} frames, within 10 px {np.mean(e <= 10) * 100:.1f}%, '
          f'median error {np.median(e):.2f} px, mean time {np.mean(ms_hist):.0f} ms (last 20)')


if __name__ == '__main__':
    main()
