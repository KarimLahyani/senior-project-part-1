"""Homography evaluation on MSRS: RGB vs warped thermal (docs/protocol.md, Evaluation).

For every (pair, warp) of a split: match, estimate H with RANSAC (local optimisation, 2 px by
default), and measure the corner error against the true H (at the 4 RGB image corners) and
the window error (at the 4 corners of the thermal window, where the images overlap).
Writes a per-warp CSV and a summary with AUC, success rates, median error, day/night
breakdown and bootstrap 95% CIs over pairs.

  python scripts/eval_homography.py --method sift --split val
  python scripts/eval_homography.py --method eloftr --ckpt weights/eloftr_outdoor.ckpt --split val
  python scripts/eval_homography.py --compare dump/eval/a/per_warp.csv dump/eval/b/per_warp.csv

Methods: identity (H = I, no matching), sift (CPU), eloftr (official .ckpt or a state_dict
.pt from scripts/convert_checkpoint.py or scripts/train_homography.py), xoftr (XoFTR's
released .ckpt; code from a clone of github.com/OnderT/XoFTR, --xoftr-code), roma (RoMa outdoor,
zero-shot; code from a clone of github.com/Parskatt/RoMa, --roma-code; --ckpt is the RoMa weights,
--dinov2 its DINOv2 backbone weights; runs in its own environment, see docs/setup.md). A new method only
needs a matcher: a callable (img0, img1) -> (pts0, pts1) on uint8 grayscale images,
registered in MATCHERS.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

# Deterministic cuBLAS for ELoFTR (see eloftr_matcher); must be set before CUDA starts.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.match_pairs import H_IMG, W, warp_points  # noqa: E402

AUC_THRESHOLDS = (3, 5, 10, 20)
SUCCESS_THRESHOLDS = (3, 5, 10)
CORNERS = np.array([[0, 0], [W - 1, 0], [0, H_IMG - 1], [W - 1, H_IMG - 1]], dtype=np.float64)
ESTIMATORS = {'ransac': cv2.RANSAC, 'usac_accurate': cv2.USAC_ACCURATE}


def ransac_settings(estimator='usac_accurate', reproj=2.0):
    return dict(method=ESTIMATORS[estimator], ransacReprojThreshold=reproj, maxIters=10000,
                confidence=0.99999)


RANSAC = ransac_settings()                   # protocol: RANSAC with local optimisation, 2 px
RANSAC_V1 = ransac_settings('ransac', 3.0)   # first protocol (black-border check)
COARSE_THR = 0.05                            # ELoFTR coarse match threshold (upstream: 0.2)
CSV_KEYS = ['name', 'warp_id', 'day_night', 'n_matches', 'n_inliers', 'inlier_ratio',
            'corner_error', 'window_error', 'window_offset', 'ms_match']
_trapezoid = getattr(np, 'trapezoid', None) or np.trapz  # numpy < 2.0 has only trapz


# ---------------------------------------------------------------- metrics

def corner_error(H_est, H_true):
    """Mean distance between the 4 image corners mapped by H_est and by H_true; inf if no H_est."""
    if H_est is None or not np.all(np.isfinite(H_est)):
        return math.inf
    with np.errstate(divide='ignore', invalid='ignore'):
        err = np.linalg.norm(warp_points(H_est, CORNERS) - warp_points(H_true, CORNERS), axis=1)
    return float(err.mean()) if np.all(np.isfinite(err)) else math.inf


def window_error(H_est, H_true, corners1):
    """Mean distance at the window's 4 corners (image1 pixels corners1): the RGB points that
    land on them under H_true, mapped by H_est. No extrapolation outside the overlap."""
    if H_est is None or not np.all(np.isfinite(H_est)):
        return math.inf
    pts0 = warp_points(np.linalg.inv(H_true), corners1)
    with np.errstate(divide='ignore', invalid='ignore'):
        err = np.linalg.norm(warp_points(H_est, pts0) - corners1, axis=1)
    return float(err.mean()) if np.all(np.isfinite(err)) else math.inf


def auc(errors, thresholds=AUC_THRESHOLDS):
    """AUC of the recall-vs-error curve up to each threshold, divided by the threshold.

    Same definition as DKM / glue-factory: piecewise-linear recall through the sorted errors,
    integrated with the trapezoid rule. Failures (inf) stay in the denominator.
    """
    errors = np.sort(np.asarray(errors, dtype=np.float64))
    if len(errors) == 0 or np.isnan(errors).any():
        raise ValueError('errors must be non-empty and contain no NaN (failures are inf)')
    recall = (np.arange(len(errors)) + 1) / len(errors)
    errors = np.r_[0.0, errors]
    recall = np.r_[0.0, recall]
    out = {}
    for t in thresholds:
        last = np.searchsorted(errors, t)
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[errors[:last], t]
        out[t] = float(_trapezoid(r, x=e) / t)
    return out


def metrics(errors, n_matches=None, inlier_ratio=None):
    errors = np.asarray(errors, dtype=np.float64)
    finite = np.isfinite(errors)
    m = {f'auc{t}': v for t, v in auc(errors).items()}
    m.update({f'success{t}': float(np.mean(errors <= t)) for t in SUCCESS_THRESHOLDS})
    m['median_error'] = float(np.median(errors))
    m['n_estimated'] = int(finite.sum())  # warps where RANSAC returned an H
    m['mean_error_estimated'] = float(errors[finite].mean()) if finite.any() else math.inf
    m['n'] = len(errors)
    if n_matches is not None:
        m['mean_matches'] = float(np.mean(n_matches))
    if inlier_ratio is not None:  # NaN = RANSAC not run (fewer than 4 matches)
        ir = np.asarray(inlier_ratio, dtype=np.float64)
        m['mean_inlier_ratio'] = float(np.nanmean(ir)) if np.isfinite(ir).any() else math.nan
    return m


def bootstrap_ci(errors_by_pair, n_boot=10000, seed=0, keys=None):
    """95% CIs for AUC and success rates, resampling pairs (all warps of a pair together).

    errors_by_pair: array (n_pairs, n_warps).
    """
    keys = keys or [f'auc{t}' for t in AUC_THRESHOLDS] + [f'success{t}' for t in SUCCESS_THRESHOLDS]
    thresholds = [int(k[3:]) for k in keys if k.startswith('auc')]
    rng = np.random.default_rng(seed)
    n = len(errors_by_pair)
    samples = {k: np.empty(n_boot) for k in keys}
    for b in range(n_boot):
        e = errors_by_pair[rng.integers(0, n, n)].ravel()
        a = auc(e, thresholds)
        for k in keys:
            samples[k][b] = a[int(k[3:])] if k.startswith('auc') else np.mean(e <= int(k[7:]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}


def group_by_pair(rows):
    """per-warp rows -> (names, errors array (n_pairs, n_warps)) in name order."""
    by = {}
    for r in rows:
        warps = by.setdefault(r['name'], {})
        if int(r['warp_id']) in warps:
            raise ValueError(f'duplicate case {r["name"]} warp {r["warp_id"]}')
        warps[int(r['warp_id'])] = float(r['corner_error'])
    names = sorted(by)
    n_warps = {len(v) for v in by.values()}
    if len(n_warps) != 1:
        raise ValueError(f'pairs have different numbers of warps: {sorted(n_warps)}')
    return names, np.array([[by[n][k] for k in sorted(by[n])] for n in names])


def summarise(rows, n_boot, seed):
    if not rows:
        raise ValueError('no cases to summarise')
    labels = {r['day_night'] for r in rows} - {'D', 'N', ''}  # '' = no label
    if labels:
        raise ValueError(f'unknown day_night labels: {sorted(labels)}')
    out = {}
    for group, label in (('all', None), ('day', 'D'), ('night', 'N')):
        sub = [r for r in rows if label is None or r['day_night'] == label]
        if not sub:
            continue
        names, errs = group_by_pair(sub)
        out[group] = metrics(errs.ravel(), [r['n_matches'] for r in sub],
                             [r['inlier_ratio'] for r in sub])
        out[group]['n_pairs'] = len(names)
        window = [r.get('window_error', math.nan) for r in sub]
        if all(math.isfinite(e) or e == math.inf for e in window):  # NaN = not measured
            wm = metrics(window)
            out[group]['window'] = {k: wm[k] for k in [f'auc{t}' for t in AUC_THRESHOLDS]
                                    + [f'success{t}' for t in SUCCESS_THRESHOLDS] + ['median_error']}
        if n_boot:
            out[group]['ci95'] = bootstrap_ci(errs, n_boot, seed)
    return out


def compare(csv_a, csv_b, n_boot=10000, seed=0):
    """Paired bootstrap of the AUC difference (b - a) on the (pair, warp) cases both files share."""
    rows = [read_csv(csv_a), read_csv(csv_b)]
    keys = [{(r['name'], r['warp_id']) for r in rs} for rs in rows]
    if keys[0] != keys[1]:
        raise SystemExit(f'the two files cover different cases ({len(keys[0])} vs {len(keys[1])})')
    (names_a, ea), (names_b, eb) = group_by_pair(rows[0]), group_by_pair(rows[1])
    assert names_a == names_b
    rng = np.random.default_rng(seed)
    diff = {t: np.empty(n_boot) for t in AUC_THRESHOLDS}
    for b in range(n_boot):
        idx = rng.integers(0, len(ea), len(ea))
        a, c = auc(ea[idx].ravel()), auc(eb[idx].ravel())
        for t in AUC_THRESHOLDS:
            diff[t][b] = c[t] - a[t]
    point_a, point_b = auc(ea.ravel()), auc(eb.ravel())
    print(f'b - a over {len(names_a)} pairs x {ea.shape[1]} warps (a = {csv_a}, b = {csv_b})')
    for t in AUC_THRESHOLDS:
        lo, hi = np.percentile(diff[t], [2.5, 97.5])
        print(f'  AUC@{t:<2} a {point_a[t]:.4f}  b {point_b[t]:.4f}  diff {point_b[t] - point_a[t]:+.4f}  '
              f'95% CI [{lo:+.4f}, {hi:+.4f}]')


# ---------------------------------------------------------------- matchers

def sift_matcher(ratio=0.8):
    sift = cv2.SIFT_create()
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def match(img0, img1):
        k0, d0 = sift.detectAndCompute(img0, None)
        k1, d1 = sift.detectAndCompute(img1, None)
        if d0 is None or d1 is None or len(k0) < 2 or len(k1) < 2:
            return np.zeros((0, 2)), np.zeros((0, 2))
        good = [m for m, n in (p for p in bf.knnMatch(d0, d1, k=2) if len(p) == 2)
                if m.distance < ratio * n.distance]
        pts0 = np.array([k0[m.queryIdx].pt for m in good], dtype=np.float64).reshape(-1, 2)
        pts1 = np.array([k1[m.trainIdx].pt for m in good], dtype=np.float64).reshape(-1, 2)
        return pts0, pts1
    return match


def load_eloftr_weights(ckpt):
    import torch
    if Path(ckpt).suffix == '.ckpt':  # official Lightning checkpoint
        from scripts.match_pairs import load_checkpoint
        return load_checkpoint(ckpt)['state_dict']
    return torch.load(ckpt, map_location='cpu', weights_only=True)['state_dict']


def eloftr_matcher(ckpt, coarse_thr=COARSE_THR):
    """EfficientLoFTR full model, default inference config except the coarse match threshold,
    RepVGG fused.

    FP32 weights and inputs; upstream's inference path still runs the fine-matching
    correlation under FP16 autocast (src/loftr/utils/fine_matching.py), kept as is.
    Deterministic CUDA kernels: without them, reruns on the same pair differ by several px.
    """
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    from src.loftr import LoFTR, full_default_cfg, reparameter
    cfg = deepcopy(full_default_cfg)
    cfg['match_coarse']['thr'] = coarse_thr
    matcher = LoFTR(config=cfg)
    result = matcher.load_state_dict(load_eloftr_weights(ckpt), strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f'checkpoint keys do not match the model: missing {result.missing_keys}, '
                           f'unexpected {result.unexpected_keys}')
    matcher = reparameter(matcher).eval().cuda()

    @torch.no_grad()
    def forward(image0, image1):  # (1, 1, H, W) float images in [0, 1], already on the GPU
        data = {'image0': image0, 'image1': image1}
        matcher(data)
        return data['mkpts0_f'], data['mkpts1_f']

    def match(img0, img1):
        pts0, pts1 = forward(torch.from_numpy(img0)[None, None].float().cuda() / 255,
                             torch.from_numpy(img1)[None, None].float().cuda() / 255)
        return pts0.cpu().numpy().astype(np.float64), pts1.cpu().numpy().astype(np.float64)
    match.forward = forward
    return match


def import_xoftr(code_dir):
    """XoFTR's model package and default config, loaded from its own clone.

    XoFTR's code lives in a top-level package called src, like ours, so a plain import would
    pick one or the other. Its model package (src/xoftr) only uses relative imports and its
    config (src/config/default.py) only needs yacs, so both are loaded from their files under
    new names and our src stays untouched.
    """
    import importlib.util
    code_dir = Path(code_dir)
    pkg_dir = code_dir / 'src' / 'xoftr'
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f'no XoFTR code at {code_dir} (clone github.com/OnderT/XoFTR there '
                                'or pass --xoftr-code)')
    modules = {}
    for name, path, search in [('xoftr_model', pkg_dir / '__init__.py', [str(pkg_dir)]),
                               ('xoftr_default_config', code_dir / 'src' / 'config' / 'default.py', None)]:
        spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=search)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    return modules['xoftr_model'].XoFTR, modules['xoftr_default_config'].get_cfg_defaults


def xoftr_matcher(ckpt, code_dir):
    """XoFTR with its own inference defaults (coarse threshold 0.3, fine threshold 0.1, not
    denser), FP32, deterministic CUDA kernels as for ELoFTR."""
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    XoFTR, get_cfg_defaults = import_xoftr(code_dir)

    def lower(cfg):  # as XoFTR's lower_config
        return {k.lower(): lower(v) for k, v in cfg.items()} if isinstance(cfg, dict) else cfg
    cfg = lower(get_cfg_defaults(inference=True))['xoftr']
    matcher = XoFTR(config=cfg)
    from scripts.match_pairs import load_checkpoint  # refuses anything but tensors and containers
    matcher.load_state_dict(load_checkpoint(ckpt)['state_dict'], strict=True)
    matcher = matcher.eval().cuda()

    @torch.no_grad()
    def forward(image0, image1):  # (1, 1, H, W) float images in [0, 1], already on the GPU
        for img in (image0, image1):
            if img.shape[-2] % 8 or img.shape[-1] % 8:
                raise ValueError(f'XoFTR needs image sides divisible by 8, got {tuple(img.shape)}')
        data = {'image0': image0, 'image1': image1}
        matcher(data)
        return data['mkpts0_f'], data['mkpts1_f']

    def match(img0, img1):
        pts0, pts1 = forward(torch.from_numpy(img0)[None, None].float().cuda() / 255,
                             torch.from_numpy(img1)[None, None].float().cuda() / 255)
        return pts0.cpu().numpy().astype(np.float64), pts1.cpu().numpy().astype(np.float64)
    match.forward = forward
    code_commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=code_dir,
                                 capture_output=True, text=True).stdout.strip() or None
    match.settings = {'coarse_thr': cfg['match_coarse']['thr'], 'fine_thr': cfg['fine']['thr'],
                      'denser': cfg['fine']['denser'], 'code_commit': code_commit}
    return match


def roma_matcher(ckpt, dinov2, code_dir, num=10000):
    """RoMa outdoor with its own defaults (coarse 560 px, upsampled 864 px, FP16 autocast,
    certainty threshold 0.05, balanced sampling of `num` matches). Both images go in as the same
    grayscale images every method sees, repeated to 3 channels. Sampling is random: the torch
    seed is reset before every pair so that reruns give the same matches."""
    import torch
    from PIL import Image
    sys.path.insert(0, str(Path(code_dir)))
    from romatch import roma_outdoor
    import romatch.models.matcher as roma_matcher_mod

    def kde_chunked(x, std=0.1, half=True, down=None, chunk=4096):
        # RoMa's kde (romatch/utils/kde.py) row block by row block: the same density per point,
        # without the full N x N matrix that does not fit in 8 GB for N = 40,000 samples.
        if half:
            x = x.half()
        y = x if down is None else x[::down]
        return torch.cat([(-torch.cdist(x[i:i + chunk], y) ** 2 / (2 * std ** 2)).exp().sum(dim=-1)
                          for i in range(0, len(x), chunk)])
    roma_matcher_mod.kde = kde_chunked
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    weights = torch.load(ckpt, map_location='cuda')
    dino = torch.load(dinov2, map_location='cuda')
    model = roma_outdoor(device='cuda', weights=weights, dinov2_weights=dino)
    model.eval()

    @torch.no_grad()
    def match(img0, img1):
        torch.manual_seed(0)
        a, b = (Image.fromarray(np.ascontiguousarray(im)).convert('RGB') for im in (img0, img1))
        warp, cert = model.match(a, b, device='cuda')
        m, _ = model.sample(warp, cert, num=num)
        k0, k1 = model.to_pixel_coordinates(m, img0.shape[0], img0.shape[1], img1.shape[0], img1.shape[1])
        return k0.cpu().numpy().astype(np.float64), k1.cpu().numpy().astype(np.float64)

    def forward(image0, image1):  # GPU tensors (1, 1, H, W) in [0, 1], as for the other GPU methods
        k0, k1 = match(*((t[0, 0] * 255).round().byte().cpu().numpy() for t in (image0, image1)))
        return torch.from_numpy(k0), torch.from_numpy(k1)
    match.forward = forward
    code_commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=code_dir,
                                 capture_output=True, text=True).stdout.strip() or None
    match.settings = {'coarse_res': 560, 'upsample_res': 864, 'sample_thresh': model.sample_thresh,
                      'sample_mode': model.sample_mode, 'num_samples': num, 'amp': 'float16',
                      'code_commit': code_commit, 'dinov2': Path(dinov2).name,
                      'kde': 'computed in row blocks of 4096 (same values, less memory)'}
    return match


MATCHERS = {
    'identity': None,
    'sift': lambda args: sift_matcher(),
    'eloftr': lambda args: eloftr_matcher(args.ckpt, args.coarse_thr),
    'xoftr': lambda args: xoftr_matcher(args.ckpt, args.xoftr_code),
    'roma': lambda args: roma_matcher(args.ckpt, args.dinov2, args.roma_code),
}
GPU_METHODS = ('eloftr', 'xoftr', 'roma')
ROMA_CODE = Path(__file__).resolve().parents[2] / 'RoMa'
DINOV2 = Path('weights/roma/dinov2_vitl14_pretrain.pth')


# ---------------------------------------------------------------- evaluation

def estimate(pts0, pts1, ransac=RANSAC):
    """(H_est or None, number of inliers) with the given RANSAC settings."""
    if len(pts0) < 4:
        return None, 0
    cv2.setRNGSeed(0)
    H, mask = cv2.findHomography(pts0, pts1, **ransac)
    if H is None:
        return None, 0
    return H, int(mask.sum())


def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def evaluate(dataset, match, limit=None, ransac=RANSAC):
    from src.datasets.msrs_homography import window_corners
    rows = []
    centre = np.array([(W - 1) / 2, (H_IMG - 1) / 2])
    n_items = len(dataset) if limit is None else min(len(dataset), limit * dataset.n_warps)
    for i in range(n_items):
        item = dataset[i]
        img0 = (item['image0'][0].numpy() * 255).round().astype(np.uint8)
        img1 = (item['image1'][0].numpy() * 255).round().astype(np.uint8)
        H_true = item['H_0to1'].numpy().astype(np.float64)
        name = Path(item['pair_names'][0]).name
        origin = item['origin'].numpy().astype(np.float64)
        if dataset.H is not None:  # the float64 H and origin, not the float32 tensors
            H_true = dataset.homography(name, item['warp_id'])
            origin = dataset.origin(name, item['warp_id'])
        corners1 = window_corners(dataset.window_wh) + (0 if dataset.crop else origin)
        if match is None:  # identity
            H_est, n_matches, n_inliers, ms = np.eye(3), 0, 0, 0.0
        else:
            sync()
            start = time.perf_counter()
            pts0, pts1 = match(img0, img1)
            sync()
            ms = (time.perf_counter() - start) * 1000
            H_est, n_inliers = estimate(pts0, pts1, ransac)
            n_matches = len(pts0)
        rows.append({
            'name': name, 'warp_id': item['warp_id'], 'day_night': item['day_night'],
            'n_matches': n_matches, 'n_inliers': n_inliers,
            'inlier_ratio': n_inliers / n_matches if n_matches >= 4 else math.nan,
            'corner_error': corner_error(H_est, H_true),
            'window_error': window_error(H_est, H_true, corners1),
            'window_offset': float(np.linalg.norm(origin + (np.array(dataset.window_wh) - 1) / 2 - centre)),
            'ms_match': ms,
        })
        if (i + 1) % 100 == 0 or i + 1 == n_items:
            print(f'{i + 1}/{n_items}', flush=True)
    return rows


def read_csv(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['warp_id'] = int(r['warp_id'])
        r['n_matches'], r['n_inliers'] = int(r['n_matches']), int(r['n_inliers'])
        r['inlier_ratio'], r['corner_error'] = float(r['inlier_ratio']), float(r['corner_error'])
        r['ms_match'] = float(r['ms_match'])
        for k in ('window_error', 'window_offset'):  # not in files from the first protocol
            r[k] = float(r[k]) if r.get(k) not in (None, '') else math.nan
    return rows


def provenance(method):
    """Git commit of the code (+dirty if tracked files are changed) and the device used."""
    repo = Path(__file__).resolve().parents[1]
    def git(*a):
        return subprocess.run(['git', *a], cwd=repo, capture_output=True, text=True).stdout.strip()
    commit = git('rev-parse', '--short', 'HEAD') or None
    if commit and git('status', '--porcelain', '--untracked-files=no'):
        commit += '+dirty'
    device = 'cpu'
    if method in GPU_METHODS:
        import torch
        device = torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'
    return {'git_commit': commit, 'device': device}


def json_safe(x):
    """Non-finite floats -> None, so the output is strict JSON (inf errors -> null)."""
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def print_summary(summary):
    cols = [f'auc{t}' for t in AUC_THRESHOLDS] + [f'success{t}' for t in SUCCESS_THRESHOLDS]
    print(f'{"group":<7}{"n":>6}' + ''.join(f'{c:>11}' for c in cols) + f'{"median":>9}{"matches":>9}')
    for group, m in summary.items():
        print(f'{group:<7}{m["n"]:>6}' + ''.join(f'{100 * m[c]:>11.2f}' for c in cols)
              + f'{m["median_error"]:>9.2f}{m.get("mean_matches", 0):>9.1f}')
        if 'ci95' in m:
            ci = ['{:.1f}-{:.1f}'.format(100 * m['ci95'][c][0], 100 * m['ci95'][c][1]) for c in cols]
            print(f'{"  95% CI":<13}' + ''.join(f'{s:>11}' for s in ci))
        if 'window' in m:
            w = m['window']
            print(f'{"  window":<13}' + ''.join(f'{100 * w[c]:>11.2f}' for c in cols) + f'{w["median_error"]:>9.2f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=sorted(MATCHERS))
    parser.add_argument('--ckpt', help='weights for learned methods')
    parser.add_argument('--split', default='val', choices=['val', 'test', 'official_test', 'roadscene', 'train'],
                        help="roadscene needs --data data/roadscene; train scores the training pairs with fixed warps")
    parser.add_argument('--data', type=Path, default=Path('data/msrs'))
    parser.add_argument('--out', type=Path, help='default: dump/eval/<method>_<split>[_<tag>]')
    parser.add_argument('--tag', help='added to the default output folder name')
    parser.add_argument('--limit', type=int, help='only the first N pairs (quick checks)')
    parser.add_argument('--n-boot', type=int, default=10000, help='0 skips the bootstrap')
    parser.add_argument('--seed', type=int, default=0, help='bootstrap seed')
    parser.add_argument('--note', default='', help='anything that differs from docs/protocol.md')
    parser.add_argument('--estimator', choices=sorted(ESTIMATORS), default='usac_accurate')
    parser.add_argument('--reproj', type=float, default=2.0, help='RANSAC threshold in px')
    parser.add_argument('--coarse-thr', type=float, default=COARSE_THR, help='ELoFTR coarse match threshold')
    parser.add_argument('--xoftr-code', type=Path, default=Path(__file__).resolve().parents[2] / 'XoFTR',
                        help='clone of github.com/OnderT/XoFTR (default: next to this repo)')
    parser.add_argument('--roma-code', type=Path, default=ROMA_CODE,
                        help='clone of github.com/Parskatt/RoMa (default: next to this repo)')
    parser.add_argument('--dinov2', type=Path, default=DINOV2, help="RoMa's DINOv2 ViT-L/14 weights")
    parser.add_argument('--full-canvas', action='store_true',
                        help='full 640x480 canvas with black borders, the window placed at its '
                             'position (only for comparing zero-shot methods with published numbers)')
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('A_CSV', 'B_CSV'),
                        help='paired bootstrap of the AUC difference between two per_warp.csv files')
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be at least 1')
    if args.n_boot < 0:
        parser.error('--n-boot must be >= 0')
    if args.compare:
        if args.n_boot == 0:
            parser.error('--compare needs --n-boot > 0')
        compare(*args.compare, n_boot=args.n_boot, seed=args.seed)
        return
    if args.method is None:
        parser.error('--method is required')
    if args.method in GPU_METHODS and not args.ckpt:
        parser.error(f'--ckpt is required for {args.method}')
    if args.method in ('xoftr', 'roma') and args.coarse_thr != COARSE_THR:
        parser.error(f'--coarse-thr is for eloftr; {args.method} always uses its own defaults')

    from src.datasets.msrs_homography import MSRSHomographyDataset
    dataset = MSRSHomographyDataset(args.data, split=args.split,
                                    warps=args.data / f'{args.split}_warps.json',
                                    **({'crop': None} if args.full_canvas else {}))
    canvas = 'full' if args.full_canvas else None
    warps_doc = json.loads((args.data / f'{args.split}_warps.json').read_text())
    out = args.out or Path('dump/eval') / '_'.join(filter(None, [args.method, args.split, canvas, args.tag]))
    out.mkdir(parents=True, exist_ok=True)

    factory = MATCHERS[args.method]
    match = factory(args) if factory else None
    start = time.perf_counter()
    ransac = ransac_settings(args.estimator, args.reproj)
    rows = evaluate(dataset, match, args.limit, ransac)
    elapsed = time.perf_counter() - start

    with open(out / 'per_warp.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_KEYS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows, args.n_boot, args.seed)
    ms = [r['ms_match'] for r in rows]
    doc = {
        'method': args.method, 'ckpt': args.ckpt, 'split': args.split, 'note': args.note,
        **provenance(args.method),
        'n_pairs': summary['all']['n_pairs'], 'n_warps': dataset.n_warps, 'limit': args.limit,
        'image1_wh': list(dataset.crop) if dataset.crop else [W, H_IMG],
        'image1': 'full canvas, black borders' if dataset.crop is None else 'border-free window at a random position',
        'warps': {k: warps_doc.get(k) for k in ('seed', 'n_warps', 'rho', 'margin', 'min_corner_w', 'crop_wh')},
        'ransac': {**ransac, 'method': args.estimator, 'rng_seed': 0},
        'coarse_thr': (args.coarse_thr if args.method == 'eloftr'
                       else match.settings['coarse_thr'] if args.method == 'xoftr' else None),
        **({args.method: match.settings} if args.method in ('xoftr', 'roma') else {}),
        'corners': CORNERS.tolist(), 'n_boot': args.n_boot, 'bootstrap_seed': args.seed,
        'ms_match_median': float(np.median(ms)),
        'note_ms': 'matcher only, one pass per case, not the timing protocol',
        'seconds_total': elapsed, 'deterministic_cuda': args.method in GPU_METHODS,
        'note_null': 'null = infinite or undefined (e.g. median error when most cases fail)',
        'metrics': summary,
    }
    (out / 'summary.json').write_text(json.dumps(json_safe(doc), indent=1, allow_nan=False) + '\n')
    print_summary(summary)
    print(f'matcher {np.median(ms):.1f} ms/pair (median, not the timing protocol); '
          f'{elapsed:.0f} s total; wrote {out}')


if __name__ == '__main__':
    main()
