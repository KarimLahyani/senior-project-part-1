"""Make the MSRS split files and the day/night table (docs/protocol.md).

Our train/val/test split is MFNet's block split by MSRS frame ID: each split is a set of
contiguous ID ranges, so test frames come from different stretches of driving than train
frames. MSRS's own test set (361 pairs) is every 4th frame of the same drives as its train
set, so it is kept as a separate list (official_test.txt) for zero-shot comparison with
published numbers only, never for a model fine-tuned on our train split.

Writes data/msrs/splits/{train,val,test,official_test}.txt (one file name per line) and
day_night.csv.
"""
import argparse
import csv
from pathlib import Path

import cv2

W, H = 640, 480

# MSRS frame ID (the number in the file name) -> split. Inclusive ranges.
BLOCKS = {
    'train': [(1, 497), (678, 1001)],
    'val': [(498, 677), (1002, 1188), (1377, 1401)],
    'test': [(1189, 1376), (1402, 1606)],
}
SPLITS = ('train', 'val', 'test')


def day_night(name):
    """Day/night label = last letter of the MSRS file stem ('D' or 'N')."""
    label = Path(name).stem[-1]
    if label not in ('D', 'N'):
        raise ValueError(f'no D/N label in {name}')
    return label


def frame_id(name):
    """MSRS frame ID: '00881N.png' -> 881."""
    return int(Path(name).stem[:-1])


def block_split(name):
    i = frame_id(name)
    found = [s for s in SPLITS if any(a <= i <= b for a, b in BLOCKS[s])]
    if len(found) != 1:
        raise ValueError(f'{name}: frame ID {i} is in {len(found)} blocks')
    return found[0]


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


def make_splits(official):
    """official: {'train': names, 'test': names} -> {'train', 'val', 'test', 'official_test': names}."""
    names = sorted(official['train'] + official['test'])
    splits = {s: [n for n in names if block_split(n) == s] for s in SPLITS}
    splits['official_test'] = sorted(official['test'])
    return splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, default=Path('data/msrs/raw'))
    parser.add_argument('--out', type=Path, default=Path('data/msrs/splits'))
    args = parser.parse_args()

    official = {s: list_pairs(args.raw / s) for s in ('train', 'test')}
    if (len(official['train']), len(official['test'])) != (1083, 361):
        raise SystemExit(f"expected 1083/361 pairs, found "
                         f"{len(official['train'])}/{len(official['test'])}")
    if set(official['train']) & set(official['test']):
        raise SystemExit('official train and test share file names')
    msrs_split = {n: s for s, names in official.items() for n in names}

    splits = make_splits(official)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, names in splits.items():
        (args.out / f'{split}.txt').write_text(''.join(n + '\n' for n in names), newline='\n')
    with open(args.out / 'day_night.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['name', 'msrs_split', 'split', 'day_night'])
        for n in sorted(msrs_split):
            writer.writerow([n, msrs_split[n], block_split(n), day_night(n)])

    for split, names in splits.items():
        d = sum(day_night(n) == 'D' for n in names)
        print(f'{split}: {len(names)} pairs ({d} day, {len(names) - d} night)')


if __name__ == '__main__':
    main()
