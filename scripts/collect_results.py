"""Build results/runs.csv from the summary.json of every run in results/.

Each run is a folder results/<run>/ with the summary.json and per_warp.csv written by
scripts/eval_homography.py (pass --out results/<run>). runs.csv is one row per run with
the headline numbers; everything else (day/night, CIs, settings, commit, device) stays in
the run's summary.json.

  python scripts/collect_results.py
"""
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'results'
COLUMNS = ['run', 'method', 'checkpoint', 'split', 'protocol', 'image1', 'inference', 'n_cases',
           'auc5', 'auc10', 'auc20', 'median_error', 'window_auc10', 'mean_matches', 'git_commit', 'note']


def protocol(doc):
    """How image B was made: 'full-canvas', 'centred' window or '4corner' (random window, corners moved)."""
    if doc.get('warps'):
        return '4corner'
    return 'full-canvas' if doc.get('image1_wh') == [640, 480] else 'centred'


def inference(doc):
    """Estimator, threshold and (ELoFTR) coarse threshold, e.g. 'usac_accurate 2px, thr 0.05'."""
    if doc['method'] == 'identity':
        return ''
    r = doc['ransac']
    method = 'ransac' if r['method'] == 'cv2.RANSAC' else r['method']  # first protocol: 'cv2.RANSAC'
    text = f'{method} {r["ransacReprojThreshold"]:g}px'
    if doc['method'] == 'eloftr':
        text += f', thr {doc.get("coarse_thr", 0.2):g}'  # first protocol: upstream's 0.2
    elif doc['method'] == 'xoftr':
        text += f', thr {doc["coarse_thr"]:g}'
    return text


def pct(x):
    return '' if x is None else f'{100 * x:.2f}'


def px(x):
    return 'inf' if x is None else f'{x:.2f}'


def row(run, doc):
    m = doc['metrics']['all']
    return {
        'run': run, 'method': doc['method'],
        'checkpoint': Path(doc['ckpt']).name if doc.get('ckpt') else '',
        'split': doc['split'],
        'protocol': protocol(doc),
        'image1': 'full' if doc.get('image1_wh') == [640, 480] else 'x'.join(map(str, doc['image1_wh'])),
        'inference': inference(doc),
        'n_cases': m['n'], 'auc5': pct(m['auc5']), 'auc10': pct(m['auc10']), 'auc20': pct(m['auc20']),
        'median_error': px(m['median_error']),
        'window_auc10': pct(m['window']['auc10']) if 'window' in m else '',
        'mean_matches': f'{m["mean_matches"]:.1f}',
        'git_commit': doc.get('git_commit') or '', 'note': doc.get('note', ''),
    }


def main():
    rows = [row(p.parent.name, json.loads(p.read_text()))
            for p in sorted(RESULTS.glob('*/summary.json'))]
    with open(RESULTS / 'runs.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} runs -> {RESULTS / "runs.csv"}')


if __name__ == '__main__':
    main()
