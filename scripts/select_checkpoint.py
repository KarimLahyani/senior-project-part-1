"""Choose the fine-tuning checkpoint on block val (docs/protocol.md, Fine-tuning).

Scores every step_XXXXX.pt in --ckpt-dir with scripts/eval_homography.py's pipeline on the
val split (344 pairs, 3 warps each, the protocol's matcher and RANSAC settings) and picks
the highest AUC@10 px; ties go to the earlier step. The test split is not touched.

  python scripts/select_checkpoint.py --ckpt-dir runs/r1

Writes <out>/checkpoints.csv (one row per checkpoint), <out>/chosen.json and each
checkpoint's per_warp.csv.
Rerunning skips checkpoints that already have a per_warp.csv in <out>.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_homography import (AUC_THRESHOLDS, CSV_KEYS, SUCCESS_THRESHOLDS,  # noqa: E402
                                     eloftr_matcher, evaluate, json_safe, metrics,
                                     read_csv)

KEYS = [f'auc{t}' for t in AUC_THRESHOLDS] + [f'success{t}' for t in SUCCESS_THRESHOLDS] + \
    ['median_error', 'mean_matches']


def pick(rows):
    """Highest auc10; ties go to the earlier step."""
    if any(not math.isfinite(r['auc10']) for r in rows):
        raise ValueError('a checkpoint has a non-finite auc10')
    return max(rows, key=lambda r: (r['auc10'], -r['step']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt-dir', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data/msrs'))
    parser.add_argument('--out', type=Path, help='default: dump/select_<ckpt-dir name>')
    args = parser.parse_args()

    ckpts = sorted(args.ckpt_dir.glob('step_*.pt'), key=lambda p: int(p.stem.split('_')[1]))
    if not ckpts:
        raise SystemExit(f'no step_*.pt in {args.ckpt_dir}')
    out = args.out or Path('dump') / f'select_{args.ckpt_dir.name}'
    out.mkdir(parents=True, exist_ok=True)

    from src.datasets.msrs_homography import MSRSHomographyDataset
    dataset = MSRSHomographyDataset(args.data, split='val')

    rows = []
    for ckpt in ckpts:
        step = int(ckpt.stem.split('_')[1])
        path = out / f'{ckpt.stem}_per_warp.csv'
        if path.exists():
            warps = read_csv(path)
        else:
            warps = evaluate(dataset, eloftr_matcher(str(ckpt)))
            with open(path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=CSV_KEYS, lineterminator='\n')
                writer.writeheader()
                writer.writerows(warps)
        m = metrics([w['corner_error'] for w in warps], [w['n_matches'] for w in warps])
        night = [w['corner_error'] for w in warps if w['day_night'] == 'N']
        night_auc10 = metrics(night)['auc10'] if night else math.nan
        rows.append({'step': step, 'ckpt': ckpt.name, **{k: m[k] for k in KEYS},
                     'night_auc10': night_auc10, 'n': m['n']})
        print(f'{ckpt.name}: AUC@5 {100 * m["auc5"]:.2f}  AUC@10 {100 * m["auc10"]:.2f}  '
              f'AUC@20 {100 * m["auc20"]:.2f}  night AUC@10 {100 * night_auc10:.2f}', flush=True)

    with open(out / 'checkpoints.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    best = pick(rows)
    (out / 'chosen.json').write_text(json.dumps(json_safe(
        {'chosen': best['ckpt'], 'rule': 'highest val AUC@10, ties to the earlier step',
         'val': {k: best[k] for k in KEYS + ['night_auc10', 'n']}}), indent=1, allow_nan=False) + '\n')
    print(f'chosen: {best["ckpt"]} (val AUC@10 {100 * best["auc10"]:.2f}); wrote {out}')


if __name__ == '__main__':
    main()
