"""Fine-tune EfficientLoFTR on MSRS RGB-thermal pairs with homography supervision.

Plain PyTorch loop (the Lightning train.py needs pytorch-lightning 1.3). Reuses the
LoFTR model, the supervision functions and LoFTRLoss with configs/loftr/eloftr_full.py.

  python scripts/train_homography.py --ckpt weights/eloftr_outdoor_state.pt --steps 100 --out dump/train_smoke

--ckpt is a plain state_dict from scripts/convert_checkpoint.py. The model is trained and
saved unfused (no reparameter). Rerunning with the same --out resumes from last.pt.
--keep-every also keeps weights-only files (step_XXXXX.pt) for choosing a checkpoint on val.
"""
import argparse
import csv
import json
import math
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config.default import get_cfg_defaults  # noqa: E402
from src.datasets.msrs_homography import AUGMENT, AUGMENT_MODES, MARGIN, MIN_CORNER_W, MSRSHomographyDataset  # noqa: E402
from src.loftr import LoFTR  # noqa: E402
from src.loftr.utils.supervision import compute_supervision_coarse, compute_supervision_fine  # noqa: E402
from src.losses.loftr_loss import LoFTRLoss  # noqa: E402
from src.utils.misc import lower_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LOG_KEYS = ['step', 'loss', 'loss_c', 'loss_f', 'loss_l', 'lr', 'sec_per_it', 'peak_mem_mib']


def build_config():
    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(REPO / 'configs/loftr/eloftr_full.py'))
    cfg.LOFTR.COARSE.NPE = [832, 832, 832, 832]  # same as inference with the official weights
    cfg.LOFTR.MP = False  # FP32
    return cfg


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (0.1 + 0.9 * step / args.warmup)
    return args.lr * 0.5 ** sum(step >= m for m in args.milestones)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def loop_forever(loader):
    while True:
        yield from loader


def environment():
    packages = ['torch', 'torchvision', 'numpy', 'opencv-python', 'opencv-python-headless',
                'kornia', 'einops', 'loguru', 'yacs']
    versions = {}
    for p in packages:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return {'python': platform.python_version(), 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            'packages': versions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data/msrs'))
    parser.add_argument('--pairs', type=Path, help='use only the file names listed here (one per line)')
    parser.add_argument('--out', type=Path, default=Path('dump/train'))
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, help='default: 8e-3 * batch / 64, the paper rule')
    parser.add_argument('--warmup', type=int, default=100, help='linear warm-up from 0.1 * lr')
    parser.add_argument('--milestones', type=int, nargs='*', default=[], help='steps where lr halves')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--augment', choices=['none', *AUGMENT_MODES], default='none',
                        help='photometric: random contrast, brightness, gamma, blur, noise per image; '
                             'tone: the same without blur and noise')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--save-every', type=int, default=500, help='steps between last.pt updates')
    parser.add_argument('--keep-every', type=int, default=0,
                        help='steps between kept weight files step_XXXXX.pt, plus the last step (0: none)')
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 8e-3 * args.batch_size / 64

    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = build_config()
    matcher = LoFTR(config=lower_config(cfg)['loftr']).to(device)
    loss_fn = LoFTRLoss(lower_config(cfg))
    optimizer = torch.optim.AdamW(matcher.parameters(), lr=args.lr, weight_decay=cfg.TRAINER.ADAMW_DECAY)

    last = args.out / 'last.pt'
    step = 0
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        matcher.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step = state['step']
        torch.manual_seed(args.seed + step)
        print(f'resumed from {last} at step {step}')
    else:
        weights = torch.load(args.ckpt, map_location='cpu', weights_only=True)['state_dict']
        result = matcher.load_state_dict(weights, strict=False)
        print(f'missing keys: {result.missing_keys}\nunexpected keys: {result.unexpected_keys}')
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError('checkpoint keys do not match the model')

    dataset = MSRSHomographyDataset(args.data, split='train', augment=None if args.augment == 'none' else args.augment)
    if args.pairs:
        dataset.names = args.pairs.read_text().split()
    print(f'{len(dataset)} training pairs, batch {args.batch_size}, lr {args.lr:.2e}, '
          f'warm-up {args.warmup}, milestones {args.milestones}')
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        drop_last=len(dataset) >= args.batch_size, pin_memory=True,
                        persistent_workers=args.workers > 0)

    run_info = {'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'n_pairs': len(dataset), 'image1_wh': list(dataset.crop),
                'warps': {'sampler': 'sample_corner_warp', 'rho': dataset.rho, 'margin': MARGIN,
                          'min_corner_w': MIN_CORNER_W},
                'augment': {k: AUGMENT[k] for k in AUGMENT_MODES[dataset.augment]} if dataset.augment else None,
                'environment': environment()}
    (args.out / 'run.json').write_text(json.dumps(run_info, indent=1) + '\n')
    log_path = args.out / 'log.csv'
    new_log = not log_path.exists()
    log_file = open(log_path, 'a', newline='')
    log = csv.DictWriter(log_file, LOG_KEYS)
    if new_log:
        log.writeheader()

    def save(path):
        torch.save({'model': matcher.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step}, path)

    matcher.train()
    torch.cuda.reset_peak_memory_stats()
    batches = loop_forever(loader)
    window, t0 = [], time.perf_counter()
    while step < args.steps:
        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group['lr'] = lr
        batch = to_device(next(batches), device)

        compute_supervision_coarse(batch, cfg)
        matcher(batch)
        compute_supervision_fine(batch, cfg)
        loss_fn(batch)
        loss = batch['loss']
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f'loss is {loss.item()} at step {step}')

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        window.append({k: float(v) for k, v in batch['loss_scalars'].items()})

        if step % args.log_every == 0 or step == args.steps:
            torch.cuda.synchronize()
            row = {k: np.mean([w[k] for w in window]) for k in ['loss', 'loss_c', 'loss_f', 'loss_l']}
            row.update(step=step, lr=lr, sec_per_it=(time.perf_counter() - t0) / len(window),
                       peak_mem_mib=torch.cuda.max_memory_allocated() / 2**20)
            log.writerow({k: f'{row[k]:.6g}' if isinstance(row[k], float) else row[k] for k in LOG_KEYS})
            log_file.flush()
            print(' '.join(f'{k} {row[k]:.4g}' if isinstance(row[k], float) else f'{k} {row[k]}'
                           for k in LOG_KEYS), flush=True)
            window, t0 = [], time.perf_counter()
        if step % args.save_every == 0 or step == args.steps:
            save(last)
        if args.keep_every and (step % args.keep_every == 0 or step == args.steps):
            torch.save({'state_dict': matcher.state_dict()}, args.out / f'step_{step:05d}.pt')

    log_file.close()
    torch.save({'state_dict': matcher.state_dict()}, args.out / 'final_state.pt')
    print(f'saved {args.out / "final_state.pt"}')


if __name__ == '__main__':
    main()
