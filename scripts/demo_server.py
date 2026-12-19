"""Local web UI for the step-by-step pipeline demo.

Pick a stored case (split, pair, warp) or upload your own aligned RGB and thermal images; the
server runs the real pipeline (model loaded once) and the page plays the 11 steps.

  python scripts/demo_server.py                      # then open http://127.0.0.1:8765
  python scripts/demo_server.py --ckpt weights/eloftr_outdoor.ckpt --port 8766   # official ELoFTR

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
from scripts.demo_pipeline import Frames, build_model, compute, draw_steps, load_case, random_case  # noqa: E402
from src.datasets.msrs_homography import find_pair_dir  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HTML = Path(__file__).with_name('demo_ui.html')
SPLITS = ('val', 'test', 'official_test')


def decode_image(b64, flags):
    data = base64.b64decode(b64.split(',', 1)[-1])
    img = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    if img is None:
        raise ValueError('could not read the uploaded image')
    return img


class App:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.cases, self.ids = {}, itertools.count(1)
        self.pairs, self.n_warps = {}, {}
        for s in SPLITS:
            self.pairs[s] = (args.data / 'splits' / f'{s}.txt').read_text().split()
            doc = json.loads((args.data / f'{s}_warps.json').read_text())
            self.n_warps[s] = doc['n_warps']
        print(f'loading {args.ckpt} ...', flush=True)
        self.model = build_model(args.ckpt, args.device)
        self.ckpt_name = Path(args.ckpt).parent.name if Path(args.ckpt).stem.startswith('step_') else Path(args.ckpt).stem

    def run(self, req):
        if req.get('mode') == 'upload':
            rgb = decode_image(req['rgb'], cv2.IMREAD_COLOR)
            ir = decode_image(req['thermal'], cv2.IMREAD_GRAYSCALE)
            seed = int(req.get('seed', 0))
            case = random_case(rgb, ir, seed)
            name, night, label = 'uploaded pair', bool(req.get('night')), f'uploaded pair, random warp (seed {seed})'
        else:
            split, name, warp = req['split'], req['name'], int(req.get('warp', 0))
            if split not in SPLITS:
                raise ValueError('unknown split')
            case = load_case(self.args.data, split, name, warp)
            night, label = Path(name).stem[-1] == 'N', f'{split} {name}, warp {warp}'
        with self.lock:  # one GPU job at a time
            t0 = time.perf_counter()
            c = compute(self.model, *case, self.args.device, self.args.repeats)
            secs = time.perf_counter() - t0
        titles = Frames(self.args.fps, only=0)
        draw_steps(c, titles, name, night)        # titles only, nothing drawn
        cid = str(next(self.ids))
        self.cases[cid] = (c, name, night, {})
        while len(self.cases) > 6:
            self.cases.pop(next(iter(self.cases)))
        p = c['probes']
        return {
            'id': cid, 'label': label, 'model': self.ckpt_name, 'fps': self.args.fps, 'seconds': round(secs, 1),
            'summary': {
                'coarse_matches': int(len(p['mk0c'])), 'matches': int(len(c['pts0'])), 'inliers': int(c['n_inl']),
                'corner_error': None if not np.isfinite(c['err']) else round(float(c['err']), 2),
                'ms': {k: round(v, 1) for k, v in c['ms'].items()}, 'ms_estimator': round(c['ms_ransac'], 1),
            },
            'steps': titles.titles,
        }

    def step(self, cid, k):
        if cid not in self.cases:
            raise ValueError('case expired, run it again')
        c, name, night, cache = self.cases[cid]
        if k not in cache:
            sink = Frames(self.args.fps, only=k)
            draw_steps(c, sink, name, night)
            if not sink.steps:
                raise ValueError(f'no step {k}')
            cache[k] = [base64.b64encode(f).decode() for f in sink.steps[0]['frames']]
        return {'frames': cache[k]}

    def thumb(self, split, name, mod):
        pair = find_pair_dir(self.args.data / 'raw', name)
        img = cv2.imread(str(pair / ('vi' if mod == 'vi' else 'ir') / name))
        img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
        if mod != 'vi':
            img = cv2.applyColorMap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)
        return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            print('%s %s' % (self.command, self.path.split('?')[0]), flush=True)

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
                elif u.path == '/api/pairs':
                    self.json({'pairs': app.pairs, 'n_warps': app.n_warps, 'model': app.ckpt_name})
                elif u.path == '/api/step':
                    self.json(app.step(q.get('id', ''), int(q.get('k', 0))))
                elif u.path == '/api/thumb':
                    if q.get('name') not in app.pairs.get(q.get('split'), []):
                        return self.json({'error': 'unknown pair'}, 404)
                    self.send(200, app.thumb(q['split'], q['name'], q.get('mod', 'vi')), 'image/jpeg')
                else:
                    self.json({'error': 'not found'}, 404)
            except Exception as e:  # noqa: BLE001 - report to the page
                self.json({'error': str(e)}, 500)

        def do_POST(self):
            if urlparse(self.path).path != '/api/run':
                return self.json({'error': 'not found'}, 404)
            try:
                n = int(self.headers.get('Content-Length', 0))
                if n > 40_000_000:
                    return self.json({'error': 'upload too large'}, 413)
                self.json(app.run(json.loads(self.rfile.read(n))))
            except Exception as e:  # noqa: BLE001 - report to the page
                self.json({'error': f'{type(e).__name__}: {e}'}, 400)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(REPO / 'weights' / 'r5' / 'step_02928.pt'))
    ap.add_argument('--data', type=Path, default=REPO / 'data' / 'msrs')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--repeats', type=int, default=10, help='forward passes for the stage times')
    ap.add_argument('--fps', type=int, default=8, help='animation frames per second of each step')
    ap.add_argument('--port', type=int, default=8765)
    args = ap.parse_args()
    app = App(args)
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), handler(app))
    print(f'demo UI on http://127.0.0.1:{args.port}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
