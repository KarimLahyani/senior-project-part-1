"""Local web demo: one RGB-thermal pair goes through the whole registration pipeline.

Choose a stored case, drag the corners of the thermal window to make your own case, or upload an
aligned pair. The server runs the real model once per case; the page (demo_ui.html) draws every
step from its intermediate outputs.

  python scripts/demo_server.py                                    # then open http://127.0.0.1:8765
  python scripts/demo_server.py --ckpt weights/eloftr_outdoor.ckpt   # only the original ELoFTR

Only listens on 127.0.0.1.
"""
import argparse
import base64
import itertools
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.demo_pipeline import (brighten, build_model, compute, outline_layers, pca_colours,  # noqa: E402
                                   random_case, stretch)
from scripts.match_pairs import warp_points  # noqa: E402
from src.datasets.msrs_homography import (CROP_WH, MSRSHomographyDataset, find_pair_dir,  # noqa: E402
                                          homography_from_points, window_corners)

REPO = Path(__file__).resolve().parents[1]
HTML = Path(__file__).with_name('demo_ui.html')
SETS = {'test': ('msrs', 'Test images (MSRS)'), 'val': ('msrs', 'Validation images (MSRS)'),
        'roadscene': ('roadscene', 'Other cameras (RoadScene)')}
FEATURED = [('test', '01312N.png', 2, 'person in front of a bright door'), ('test', '01277N.png', 1, 'pedestrian at night'),
            ('test', '01259N.png', 3, 'person walking at night'), ('test', '01284N.png', 3, 'group on the pavement'),
            ('test', '01412D.png', 0, 'person in a dark suit, day'),
            ('test', '01411D.png', 3, 'three people, day'), ('test', '01196N.png', 1, 'difficult: headlight glare'),
            ('roadscene', 'FLIR_08919.png', 0, 'other cameras: usually fails')]
INLIER_LIMIT = {'step_02928.pt': 374}  # fewest inliers to trust a result, chosen on the validation split


def model_label(ckpt):
    return 'Original ELoFTR' if Path(ckpt).stem == 'eloftr_outdoor' else 'Fine-tuned model'


def decode_image(b64, flags):
    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64.split(',', 1)[-1]), np.uint8), flags)
    if img is None:
        raise ValueError('Could not read the image. Use a PNG or JPEG file.')
    return img


def focus_point(B, H_true, origin):
    """A warm object to zoom on: (its true position in the RGB image, its position without alignment)."""
    n, _, st, centre = cv2.connectedComponentsWithStats((B > 185).astype(np.uint8))
    best, out = 0, np.array([(CROP_WH[0] - 1) / 2, (CROP_WH[1] - 1) / 2])
    for i in range(1, n):
        x, y, w, h, area = st[i]
        inside = x > 3 and y > 3 and x + w < CROP_WH[0] - 3  # people may be cut off at the lower edge
        if 60 <= area <= 25000 and h > w * 0.8 and inside:
            shift = np.linalg.norm(warp_points(np.linalg.inv(H_true), centre[i:i + 1])[0] - centre[i] - origin)
            score = min(area, 1500) ** 0.5 * (4 + min(shift, 40)) * (1.5 if h > 1.4 * w else 1)
            if score > best:
                best, out = score, centre[i]
    return warp_points(np.linalg.inv(H_true), out[None])[0], out + origin


class App:
    def __init__(self, args):
        self.args, self.lock, self.cases, self.ids = args, threading.Lock(), {}, itertools.count(1)
        self.sets = {}
        for key, (folder, label) in SETS.items():
            root = args.data / folder
            if (root / 'raw').is_dir() and (root / f'{key}_warps.json').is_file():
                self.sets[key] = (MSRSHomographyDataset(root, key), root, label)
        self.models = {}
        for ckpt in args.ckpt:
            if Path(ckpt).is_file():
                print(f'loading {ckpt} ...', flush=True)
                self.models[f'm{len(self.models)}'] = (build_model(str(ckpt), args.device), Path(ckpt))
        if not self.models:
            sys.exit(f'no weights found: {", ".join(map(str, args.ckpt))} (see docs/setup.md)')

    def info(self):
        return {'models': [{'id': k, 'label': model_label(p)} for k, (_, p) in self.models.items()],
                'sets': {k: {'label': lab, 'names': ds.names, 'warps': ds.n_warps} for k, (ds, _, lab) in self.sets.items()},
                'featured': [{'set': s, 'name': n, 'warp': w, 'note': t} for s, n, w, t in FEATURED
                             if s in self.sets and n in self.sets[s][0].names]}

    def load(self, req):
        """(RGB image, thermal image, grey RGB image, H_true, window origin, label, night)"""
        if 'rgb' in req:
            rgb, ir = decode_image(req['rgb'], cv2.IMREAD_COLOR), decode_image(req['thermal'], cv2.IMREAD_GRAYSCALE)
            rgb, ir, H, origin = random_case(rgb, ir, int(req.get('seed', 0)))
            gray, label, night = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), 'your own pair', rgb.mean() < 60
        else:
            ds, root, _ = self.sets[req['set']]
            name, warp = req['name'], int(req.get('warp', 0))
            if name not in ds.names or not 0 <= warp < ds.n_warps:
                raise ValueError('This pair is not in the selected set.')
            pair = find_pair_dir(root / 'raw', name)
            rgb = cv2.imread(str(pair / 'vi' / name))
            gray, ir = (cv2.imread(str(pair / m / name), cv2.IMREAD_GRAYSCALE) for m in ('vi', 'ir'))  # as in the evaluation
            H, origin = ds.homography(name, warp), ds.origin(name, warp)
            label, night = f'{Path(name).stem}, warp {warp}', gray.mean() < 60
        if req.get('corners'):
            quad = np.array(req['corners'], np.float64)
            if quad.shape != (4, 2) or quad.min() < 0 or (quad > [639, 479]).any() or \
                    not cv2.isContourConvex(quad.astype(np.float32)[:, None]):
                raise ValueError('The four corners must form a convex shape inside the image.')
            H, label = homography_from_points(quad, window_corners(CROP_WH)), label.split(',')[0] + ', your window'
        return rgb, ir, gray, H, np.asarray(origin, np.float64), label, bool(night)

    def run(self, req):
        rgb, ir, gray, H, origin, label, night = self.load(req)
        model, ckpt = self.models[req.get('model') or next(iter(self.models))]
        with self.lock:  # one GPU job at a time
            c = compute(model, rgb, ir, H, origin, self.args.device, self.args.repeats, gray)
        p, B = c['probes'], stretch(c['B'])
        cnn, att = pca_colours(p['cnn0'], p['cnn1']), pca_colours(p['att0'], p['att1'])
        cid = str(next(self.ids))
        self.cases[cid] = {'conf': p['conf'], 'images': {'rgb': brighten(rgb), 'ir': stretch(ir), 'gray': brighten(gray), 'B': B, 'cnnA': cnn[0],
                                                         'cnnB': cnn[1], 'attA': att[0], 'attB': att[1],
                                                         'warm': outline_layers(c['B'])}}
        while len(self.cases) > 8:
            self.cases.pop(next(iter(self.cases)))
        r = lambda x, d=2: np.round(np.asarray(x, np.float64), d).tolist()
        found = c['H_est'] is not None
        P, Q = focus_point(B, H, origin)
        return {'id': cid, 'label': label, 'night': night, 'model': model_label(ckpt),
                'rect': r(window_corners(CROP_WH) + origin), 'quad': r(warp_points(np.linalg.inv(H), window_corners(CROP_WH))),
                'found': r(warp_points(np.linalg.inv(c['H_est']), window_corners(CROP_WH))) if found else None,
                'p0': r(c['pts0'], 1), 'p1': r(c['pts1'], 1), 'ok': c['inl'].astype(int).tolist(), 'inliers': int(c['n_inl']),
                'error': r(c['err']) if np.isfinite(c['err']) else None, 'limit': INLIER_LIMIT.get(ckpt.name),
                'grid': [p['hw0_c'][::-1], p['hw1_c'][::-1]], 'focus': [r(P), r(Q)],
                'ms': {**{k: round(v, 1) for k, v in c['ms'].items()}, 'estimator': round(c['ms_ransac'], 1)}}

    def image(self, cid, key):
        return cv2.imencode('.png', self.cases[cid]['images'][key])[1].tobytes()

    def confidence(self, cid, cell):
        """Match probability of one cell of A with every cell of B."""
        row = self.cases[cid]['conf'][cell]
        return {'max': round(float(row.max()), 3), 'best': int(row.argmax()),
                'row': (row / max(row.max(), 1e-9) * 255).astype(int).tolist()}

    def thumb(self, key, name, mod):
        ds, root, _ = self.sets[key]
        if name not in ds.names:
            raise ValueError('unknown pair')
        img = cv2.imread(str(find_pair_dir(root / 'raw', name) / ('ir' if mod == 'ir' else 'vi') / name))
        img = (stretch if mod == 'ir' else brighten)(cv2.resize(img, (240, 180), interpolation=cv2.INTER_AREA))
        return cv2.imencode('.jpg', img)[1].tobytes()


def handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj, code=200):
            self.send(code, json.dumps(obj).encode(), 'application/json')

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == '/':
                    self.send(200, HTML.read_bytes(), 'text/html; charset=utf-8')
                elif u.path == '/api/info':
                    self.json(app.info())
                elif u.path == '/api/image':
                    self.send(200, app.image(q['id'], q['k']), 'image/png')
                elif u.path == '/api/confidence':
                    self.json(app.confidence(q['id'], int(q['cell'])))
                elif u.path == '/api/thumb':
                    self.send(200, app.thumb(q['set'], q['name'], q.get('mod')), 'image/jpeg')
                else:
                    self.json({'error': 'not found'}, 404)
            except (KeyError, ValueError, IndexError) as e:
                self.json({'error': f'not available: {e}'}, 404)

        def do_POST(self):
            if urlparse(self.path).path != '/api/run':
                return self.json({'error': 'not found'}, 404)
            n = int(self.headers.get('Content-Length', 0))
            if n > 40_000_000:
                return self.json({'error': 'The images are too large (40 MB at most).'}, 413)
            try:
                t = time.perf_counter()
                out = app.run(json.loads(self.rfile.read(n)))
                print(f"{out['model']}, {out['label']}: error {out['error']} px, {out['inliers']} inliers, "
                      f'{time.perf_counter() - t:.1f} s', flush=True)
                self.json(out)
            except (KeyError, ValueError) as e:
                self.json({'error': str(e).strip("'")}, 400)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, nargs='+', help='weights to offer; the first is the default',
                    default=[REPO / 'weights/r5/step_02928.pt', REPO / 'weights/eloftr_outdoor.ckpt'])
    ap.add_argument('--data', type=Path, default=REPO / 'data')
    ap.add_argument('--device', help='cuda or cpu (default: cuda if there is one)')
    ap.add_argument('--repeats', type=int, default=3, help='forward passes for the stage times')
    ap.add_argument('--port', type=int, default=8765)
    args = ap.parse_args()
    if not args.device:
        import torch
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    app = App(args)
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), handler(app))
    print(f'demo on http://127.0.0.1:{args.port}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
