"""Match RGB images with warped thermal images using EfficientLoFTR."""
import argparse
import json
import pickle
import sys
import time
from collections import Counter, OrderedDict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.loftr import LoFTR, full_default_cfg, reparameter  # noqa: E402

W, H_IMG = 640, 480


def sample_homography(rng, w, h):
    # XoFTR's ranges, no translation: the warp of the first two protocols. The current
    # protocol uses sample_corner_warp (src/datasets/msrs_homography.py).
    scale = rng.uniform(0.8, 1.2)
    angle = np.deg2rad(rng.uniform(-15, 15))
    px, py = rng.uniform(-0.15, 0.15, size=2)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    c, s = scale * np.cos(angle), scale * np.sin(angle)
    to_centre = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    persp = np.array([[1, 0, 0], [0, 1, 0], [px / cx, py / cy, 1]])
    similarity = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    H = np.linalg.inv(to_centre) @ similarity @ persp @ to_centre
    return H / H[2, 2]


def warp_points(H, pts):
    pts_h = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ H.T
    return pts_h[:, :2] / pts_h[:, 2:]


class _Ignored:
    pass


class _RestrictedUnpickler(pickle.Unpickler):
    # weights_only=True rejects the official checkpoint, so allow only what it needs.
    ALLOWED = {
        ('collections', 'OrderedDict'): OrderedDict,
        ('collections', 'Counter'): Counter,
        ('torch._utils', '_rebuild_tensor_v2'): torch._utils._rebuild_tensor_v2,
        ('pytorch_lightning.callbacks.model_checkpoint', 'ModelCheckpoint'): _Ignored,
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f'refused object in checkpoint: {module}.{name}')
        return self.ALLOWED[(module, name)]


def load_checkpoint(path):
    # No load(): torch's legacy checkpoint format must fail.
    restricted = SimpleNamespace(__name__='restricted_pickle',
                                 Unpickler=_RestrictedUnpickler)
    return torch.load(path, map_location='cpu', pickle_module=restricted)


def load_matcher(ckpt):
    matcher = LoFTR(config=deepcopy(full_default_cfg))
    state = load_checkpoint(ckpt)['state_dict']
    result = matcher.load_state_dict(state, strict=False)
    print(f'missing keys: {result.missing_keys}')
    print(f'unexpected keys: {result.unexpected_keys}')
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError('checkpoint keys do not match the model')
    return reparameter(matcher).eval().cuda()


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape != (H_IMG, W):
        raise ValueError(f'{path}: expected {W}x{H_IMG}, got {img.shape[::-1]}')
    return img


def to_tensor(img):
    return torch.from_numpy(img)[None, None].float().cuda() / 255.


@torch.no_grad()
def match(matcher, t0, t1):
    data = {'image0': t0, 'image1': t1}
    torch.cuda.synchronize()
    start = time.perf_counter()
    matcher(data)
    torch.cuda.synchronize()
    return data, (time.perf_counter() - start) * 1000


def draw(img0, img1, pts0, pts1, err, path, max_lines=200):
    canvas = cv2.cvtColor(np.hstack([img0, img1]), cv2.COLOR_GRAY2BGR)
    idx = np.linspace(0, len(pts0) - 1, min(len(pts0), max_lines)).astype(int)
    for i in idx:
        colour = (0, 255, 0) if err[i] < 3 else (0, 0, 255)
        a = tuple(int(round(float(v))) for v in pts0[i])
        b = (int(round(float(pts1[i][0]))) + img0.shape[1],
             int(round(float(pts1[i][1]))))
        cv2.line(canvas, a, b, colour, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f'could not write {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data/msrs/raw/train'))
    parser.add_argument('--ckpt', default='weights/eloftr_outdoor.ckpt')
    parser.add_argument('--out', type=Path, default=Path('dump/match_pairs'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=20)
    args = parser.parse_args()

    names = sorted(p.name for p in (args.data / 'vi').glob('*.png'))
    if len(names) != 5:
        raise SystemExit(f'expected 5 pairs in {args.data}, found {len(names)}')
    args.out.mkdir(parents=True, exist_ok=True)

    matcher = load_matcher(args.ckpt)
    rng = np.random.default_rng(args.seed)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for i, name in enumerate(names):
        rgb = read_gray(args.data / 'vi' / name)
        thermal = read_gray(args.data / 'ir' / name)
        H = sample_homography(rng, W, H_IMG)
        warped = cv2.warpPerspective(thermal, H, (W, H_IMG))
        t0, t1 = to_tensor(rgb), to_tensor(warped)

        if i == 0:
            for _ in range(args.warmup):
                match(matcher, t0, t1)
        times = []
        for _ in range(args.repeats):
            data, ms = match(matcher, t0, t1)
            times.append(ms)

        pts0 = data['mkpts0_f'].cpu().numpy()
        pts1 = data['mkpts1_f'].cpu().numpy()
        err = np.linalg.norm(warp_points(H, pts0) - pts1, axis=1)
        draw(rgb, warped, pts0, pts1, err, args.out / name)
        rows.append({
            'pair': name, 'matches': len(pts0),
            'matches_within_3px': int((err < 3).sum()),
            'ms_median': float(np.median(times)), 'H': H.tolist(),
        })
        print(f"{name}: {rows[-1]['matches']} matches, "
              f"{rows[-1]['matches_within_3px']} within 3 px, "
              f"{rows[-1]['ms_median']:.1f} ms")

    summary = {
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'input': f'{W}x{H_IMG}', 'precision': 'fp32', 'model': 'full',
        'seed': args.seed, 'warmup': args.warmup, 'repeats': args.repeats,
        'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
        'pairs': rows,
    }
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f"peak GPU memory: {summary['peak_allocated_mib']:.0f} MiB allocated, "
          f"{summary['peak_reserved_mib']:.0f} MiB reserved")


if __name__ == '__main__':
    main()
