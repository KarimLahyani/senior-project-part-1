"""Measure how similar test frames are to train frames, for the block split and for
MSRS's official split (docs/split_leakage.md).

Each image is converted to grayscale, downscaled to 80x60 and compared with normalised
cross-correlation (NCC), RGB against RGB and thermal against thermal only. For each test
frame we keep its maximum NCC to any train frame and which train frame that is.

Cases:
  block     data/msrs/splits/test.txt vs data/msrs/splits/train.txt
  official  MSRS test/ folder vs MSRS train/ folder
Reference levels (all 1,444 frames):
  neighbour       frame k vs frame k+1 (both present, same day/night label)
  random_session  each frame vs 10 random frames with the same day/night label

Writes to dump/split_leakage/: quantiles.csv, per_frame.csv, official_vs_block.png and
top10_{block,official}.png.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SIZE = (80, 60)  # (w, h) for cv2.resize
MODALITIES = {'rgb': 'vi', 'thermal': 'ir'}
QUANTILES = {'median': 0.5, 'p90': 0.9, 'p99': 0.99, 'max': 1.0}
N_RANDOM = 10
COLORS = {'official': '#257de0', 'block': '#f47230'}


def frame_id(name):
    return int(Path(name).stem[:-1])


def read_list(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def ncc_features(paths):
    """Grayscale 80x60 images as zero-mean, unit-norm rows: dot product = NCC."""
    feats = np.empty((len(paths), SIZE[0] * SIZE[1]), np.float64)
    for i, p in enumerate(paths):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(p)
        v = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
        v -= v.mean()
        norm = np.linalg.norm(v)
        feats[i] = v / norm if norm > 0 else 0.0
    return feats


def quantiles(x):
    return {k: float(np.quantile(x, q)) for k, q in QUANTILES.items()}


def load_image(raw, folder, mod, name):
    img = cv2.imread(str(raw / folder[name] / mod / name), cv2.IMREAD_COLOR)
    cv2.putText(img, name, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5)
    cv2.putText(img, name, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, default=Path('data/msrs/raw'))
    parser.add_argument('--splits', type=Path, default=Path('data/msrs/splits'))
    parser.add_argument('--out', type=Path, default=Path('dump/split_leakage'))
    parser.add_argument('--seed', type=int, default=0, help='for the random-session reference')
    args = parser.parse_args()
    t0 = time.perf_counter()

    official = {s: sorted(p.name for p in (args.raw / s / 'vi').glob('*.png'))
                for s in ('train', 'test')}
    if (len(official['train']), len(official['test'])) != (1083, 361):
        raise SystemExit(f"expected 1083/361 pairs, found "
                         f"{len(official['train'])}/{len(official['test'])}")
    folder = {n: s for s, names in official.items() for n in names}
    names = sorted(folder)
    index = {n: i for i, n in enumerate(names)}
    label = np.array([n[-5] for n in names])  # 'D' or 'N'
    ids = np.array([frame_id(n) for n in names])

    feats = {m: ncc_features([args.raw / folder[n] / d / n for n in names])
             for m, d in MODALITIES.items()}
    t_load = time.perf_counter() - t0

    cases = {
        'block': (read_list(args.splits / 'test.txt'), read_list(args.splits / 'train.txt')),
        'official': (official['test'], official['train']),
    }

    rows, per_frame, maxsim, top10 = [], [], {}, {}
    for case, (test, train) in cases.items():
        ti = np.array([index[n] for n in test])
        tr = np.array([index[n] for n in train])
        sims = {m: feats[m][ti] @ feats[m][tr].T for m in MODALITIES}
        for m, s in sims.items():
            best = s.argmax(1)
            maxsim[case, m] = s.max(1)
            for k, n in enumerate(test):
                b = train[best[k]]
                per_frame.append([case, m, n, b, f'{s[k, best[k]]:.4f}',
                                  abs(frame_id(n) - frame_id(b))])
            rows.append([case, m, len(test), *quantiles(maxsim[case, m]).values()])
        # Top 10 test frames by the mean of RGB and thermal NCC to their best train frame
        mean = (sims['rgb'] + sims['thermal']) / 2
        best = mean.argmax(1)
        order = np.argsort(-mean[np.arange(len(test)), best])[:10]
        top10[case] = [(test[k], train[best[k]], sims['rgb'][k, best[k]],
                        sims['thermal'][k, best[k]]) for k in order]

    # Reference levels
    pos = {i: k for k, i in enumerate(ids)}
    nb = [(k, pos[i + 1]) for k, i in enumerate(ids) if i + 1 in pos and label[pos[i + 1]] == label[k]]
    n_cross = sum(1 for k, i in enumerate(ids) if i + 1 in pos and label[pos[i + 1]] != label[k])
    rng = np.random.default_rng(args.seed)
    rnd = []
    for k in range(len(names)):
        pool = np.flatnonzero((label == label[k]) & (np.arange(len(names)) != k))
        rnd += [(k, j) for j in rng.choice(pool, N_RANDOM, replace=False)]
    ref = {}
    for ref_name, pairs in (('neighbour', nb), ('random_session', rnd)):
        a, b = np.array(pairs).T
        for m in MODALITIES:
            ref[ref_name, m] = np.einsum('ij,ij->i', feats[m][a], feats[m][b])
            rows.append([ref_name, m, len(pairs), *quantiles(ref[ref_name, m]).values()])

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / 'quantiles.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'modality', 'n', *QUANTILES])
        w.writerows([r[:3] + [f'{v:.4f}' for v in r[3:]] for r in rows])
    with open(args.out / 'per_frame.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'modality', 'test', 'best_train', 'max_ncc', 'id_distance'])
        w.writerows(per_frame)

    print(f'{"case":<16}{"modality":<9}{"n":>6}' + ''.join(f'{k:>9}' for k in QUANTILES))
    for r in rows:
        print(f'{r[0]:<16}{r[1]:<9}{r[2]:>6}' + ''.join(f'{v:>9.4f}' for v in r[3:]))
    print(f'neighbour pairs skipped (day/night label changes): {n_cross}')

    # Share of test frames at or above the neighbour 90th percentile (the most similar 10% of
    # k/k+1 pairs), and ID distance from each test frame to its best train frame
    dist = {}
    for case, m, n, b, s, d in per_frame:
        dist.setdefault((case, m), []).append(d)
    for case in cases:
        for m in MODALITIES:
            nb90 = np.quantile(ref['neighbour', m], 0.9)
            d = np.array(dist[case, m])
            print(f'{case:<9}{m:<8} max NCC >= neighbour p90 ({nb90:.3f}): '
                  f'{np.mean(maxsim[case, m] >= nb90):6.1%}   '
                  f'best train frame within 2 IDs: {np.mean(d <= 2):6.1%}   '
                  f'median ID distance: {np.median(d):.0f}')

    # Main figure: distribution of max NCC to any train frame, official vs block test
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    bins = np.linspace(min(x.min() for x in maxsim.values()) - 0.02, 1.0, 50)
    for ax, m in zip(axes, MODALITIES):
        for case, txt in (('official', 'Official test vs official train'),
                          ('block', 'Block test vs block train')):
            ax.hist(maxsim[case, m], bins=bins, histtype='step', linewidth=2,
                    color=COLORS[case], label=f'{txt} (n={len(maxsim[case, m])})')
        for ref_name, q, style, txt in (('neighbour', 0.5, '-', 'ID neighbour k vs k+1, median'),
                                        ('neighbour', 0.9, '--', 'ID neighbour k vs k+1, 90th pct.'),
                                        ('random_session', 0.5, ':', 'random same day/night, median')):
            v = np.quantile(ref[ref_name, m], q)
            ax.axvline(v, color='#444444', linestyle=style, linewidth=1.2, label=txt)
            ax.text(v, 1.0, f' {v:.2f}', transform=ax.get_xaxis_transform(),
                    fontsize=8, color='#444444', va='top')
        ax.set_title('RGB (grayscale)' if m == 'rgb' else 'Thermal', fontsize=11)
        ax.set_xlabel('max NCC to any train frame (80x60)')
        ax.grid(axis='y', color='#e5e5e5', linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel('test frames')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(args.out / 'official_vs_block.png', dpi=150)
    plt.close(fig)

    # Top-10 pairs: columns = test RGB, train RGB, test thermal, train thermal
    for case, pairs in top10.items():
        tiles = []
        for t, b, s_rgb, s_ir in pairs:
            row = np.hstack([load_image(args.raw, folder, 'vi', t), load_image(args.raw, folder, 'vi', b),
                             load_image(args.raw, folder, 'ir', t), load_image(args.raw, folder, 'ir', b)])
            bar = np.full((28, row.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, f'test {t}  vs  train {b}   NCC rgb {s_rgb:.3f}  thermal {s_ir:.3f}'
                        f'   ID distance {abs(frame_id(t) - frame_id(b))}',
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            tiles += [bar, row]
        cv2.imwrite(str(args.out / f'top10_{case}.png'), np.vstack(tiles))

    print(f'runtime: {time.perf_counter() - t0:.1f} s (loading {t_load:.1f} s), CPU only')


if __name__ == '__main__':
    main()
