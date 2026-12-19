"""Runtime of one method, following the timing protocol in docs/protocol.md (section Test).

Inputs as in evaluation (image A 640x480, image B 384x256), batch 1, preloaded (on the GPU for
learned methods). Warm-up passes, then one timed pass per case:
- matcher: images in, matched points out; CUDA events for GPU methods, wall clock for SIFT (CPU);
- end-to-end: matcher, points copied to the CPU, cv2.findHomography with the protocol's
  USAC_ACCURATE 2 px; wall clock, synchronized.
Reports the median ms per pair. Writes results/timing/<name>.json.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_homography import (COARSE_THR, GPU_METHODS, MATCHERS, RANSAC,  # noqa: E402
                                     estimate, provenance)

PRECISION = {
    'sift': 'CPU, OpenCV SIFT',
    'eloftr': 'FP32 weights and inputs, RepVGG fused; fine-matching correlation under FP16 autocast (upstream)',
    'xoftr': 'FP32',
    'roma': 'FP16 autocast (upstream default); includes its own resizing and normalisation on the CPU',
}


def power_state():
    """On AC or battery, and the Windows power plan (None where unavailable)."""
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ''
    status = run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Battery).BatteryStatus'])
    plan = run(['powercfg', '/getactivescheme'])
    return {'on_ac': (status == '2') if status else None,  # Win32_Battery: 2 = on AC power
            'power_plan': plan.rsplit('(', 1)[-1].rstrip(')') if '(' in plan else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True, choices=['sift', 'eloftr', 'xoftr', 'roma'])
    parser.add_argument('--ckpt', help='weights for learned methods')
    parser.add_argument('--name', required=True, help='output file results/timing/<name>.json')
    parser.add_argument('--split', default='test', choices=['val', 'test', 'official_test'])
    parser.add_argument('--data', type=Path, default=Path('data/msrs'))
    parser.add_argument('--cases', type=int, default=200, help='timed cases, the first N of the split')
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--xoftr-code', type=Path, default=Path(__file__).resolve().parents[2] / 'XoFTR')
    parser.add_argument('--roma-code', type=Path, default=Path(__file__).resolve().parents[2] / 'RoMa')
    parser.add_argument('--dinov2', type=Path, default=Path('weights/roma/dinov2_vitl14_pretrain.pth'))
    parser.add_argument('--out-dir', type=Path, default=Path('results/timing'))
    args = parser.parse_args()
    if args.method in GPU_METHODS and not args.ckpt:
        parser.error(f'--ckpt is required for {args.method}')
    power = power_state()
    if power['on_ac'] is False:
        sys.exit('on battery: timing is measured plugged in')
    args.coarse_thr = COARSE_THR

    from src.datasets.msrs_homography import MSRSHomographyDataset
    dataset = MSRSHomographyDataset(args.data, split=args.split)
    n = min(args.cases, len(dataset))
    cases = []
    for i in range(n):
        item = dataset[i]
        cases.append(tuple((item[k][0].numpy() * 255).round().astype(np.uint8) for k in ('image0', 'image1')))

    match = MATCHERS[args.method](args)
    gpu = args.method in GPU_METHODS
    if gpu:
        import torch
        inputs = [tuple(torch.from_numpy(img)[None, None].float().cuda() / 255 for img in c) for c in cases]
        start_evt, end_evt = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        def points(x):
            return tuple(p.cpu().numpy().astype(np.float64) for p in match.forward(*x))
    else:
        inputs = cases

        def points(x):
            return match(*x)

    for k in range(args.warmup):
        estimate(*points(inputs[k % n]))
    if gpu:
        torch.cuda.synchronize()

    matcher_ms, e2e_ms, n_matches = [], [], []
    for i, x in enumerate(inputs, 1):
        if gpu:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            start_evt.record()
            out = match.forward(*x)
            end_evt.record()
            pts = tuple(p.cpu().numpy().astype(np.float64) for p in out)
            estimate(*pts)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            matcher_ms.append(start_evt.elapsed_time(end_evt))
        else:
            t0 = time.perf_counter()
            pts = points(x)
            tm = time.perf_counter()
            estimate(*pts)
            t1 = time.perf_counter()
            matcher_ms.append((tm - t0) * 1000)
        e2e_ms.append((t1 - t0) * 1000)
        n_matches.append(len(pts[0]))
        if i % 50 == 0 or i == n:
            print(f'{i}/{n}', flush=True)

    def stats(v):
        return {'median': float(np.median(v)), 'p10': float(np.percentile(v, 10)),
                'p90': float(np.percentile(v, 90))}
    doc = {
        'name': args.name, 'method': args.method, 'ckpt': args.ckpt, 'split': args.split,
        'n_cases': n, 'warmup': args.warmup, 'batch': 1,
        'image0_hw': list(cases[0][0].shape), 'image1_hw': list(cases[0][1].shape),
        **provenance(args.method), 'cpu': platform.processor(), **power,
        'precision': PRECISION[args.method], 'deterministic_cuda': gpu,
        'versions': {'torch': torch.__version__ if gpu else None, 'opencv': cv2.__version__},
        'ransac': {**RANSAC, 'method': 'usac_accurate'},
        'coarse_thr': COARSE_THR if args.method == 'eloftr' else None,
        **({args.method: match.settings} if args.method in ('xoftr', 'roma') else {}),
        'matcher_ms': stats(matcher_ms), 'end_to_end_ms': stats(e2e_ms),
        'mean_matches': float(np.mean(n_matches)),
        'clock': 'CUDA events (matcher, GPU methods); wall clock after synchronize (end-to-end, SIFT)',
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f'{args.name}.json'
    out.write_text(json.dumps(doc, indent=1) + '\n')
    print(f"{args.name}: matcher {doc['matcher_ms']['median']:.1f} ms, end-to-end "
          f"{doc['end_to_end_ms']['median']:.1f} ms (median over {n}), {doc['mean_matches']:.0f} matches; wrote {out}")


if __name__ == '__main__':
    main()
