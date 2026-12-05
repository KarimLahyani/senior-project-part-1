"""Make the MSRS train/val/test split files and the day/night table (docs/protocol.md).

Writes data/msrs/splits/{train,val,test}.txt (one file name per line) and day_night.csv.
Val = 50 day + 50 night pairs from the official train set, numpy default_rng(seed).
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 480
N_VAL_PER_LABEL = 50


def day_night(name):
    """Day/night label = last letter of the MSRS file stem ('D' or 'N')."""
    label = Path(name).stem[-1]
    if label not in ('D', 'N'):
        raise ValueError(f'no D/N label in {name}')
    return label


def list_pairs(split_dir, check_size=True):
    vi = sorted(p.name for p in (split_dir / 'vi').glob('*.png'))
    ir = sorted(p.name for p in (split_dir / 'ir').glob('*.png'))
    if vi != ir:
        raise ValueError(f'vi and ir names differ in {split_dir}: '
                         f'{sorted(set(vi) ^ set(ir))[:10]}')
    if check_size:
        for name in vi:
            for mod in ('vi', 'ir'):
                img = cv2.imread(str(split_dir / mod / name), cv2.IMREAD_UNCHANGED)
                if img is None or img.shape[:2] != (H, W):
                    raise ValueError(f'{mod}/{name}: expected {W}x{H}, got '
                                     f'{None if img is None else img.shape}')
    return vi


def pick_val(train_names, seed):
    """50 day then 50 night names, drawn without replacement from the sorted names of each group."""
    rng = np.random.default_rng(seed)
    val = []
    for label in ('D', 'N'):
        group = sorted(n for n in train_names if day_night(n) == label)
        val += [group[i] for i in rng.choice(len(group), N_VAL_PER_LABEL, replace=False)]
    return sorted(val)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, default=Path('data/msrs/raw'))
    parser.add_argument('--out', type=Path, default=Path('data/msrs/splits'))
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    official = {s: list_pairs(args.raw / s) for s in ('train', 'test')}
    if (len(official['train']), len(official['test'])) != (1083, 361):
        raise SystemExit(f"expected 1083/361 pairs, found "
                         f"{len(official['train'])}/{len(official['test'])}")
    if set(official['train']) & set(official['test']):
        raise SystemExit('official train and test share file names')

    val = pick_val(official['train'], args.seed)
    val_set = set(val)
    splits = {'train': [n for n in official['train'] if n not in val_set],
              'val': val, 'test': official['test']}

    args.out.mkdir(parents=True, exist_ok=True)
    for split, names in splits.items():
        (args.out / f'{split}.txt').write_text(''.join(n + '\n' for n in names), newline='\n')
    with open(args.out / 'day_night.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['name', 'msrs_split', 'split', 'day_night'])
        for split in ('train', 'val', 'test'):
            msrs_split = 'test' if split == 'test' else 'train'
            for n in splits[split]:
                writer.writerow([n, msrs_split, split, day_night(n)])

    for split, names in splits.items():
        d = sum(day_night(n) == 'D' for n in names)
        print(f'{split}: {len(names)} pairs ({d} day, {len(names) - d} night)')


if __name__ == '__main__':
    main()
