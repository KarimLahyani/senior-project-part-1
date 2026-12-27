"""Step-by-step demo of the whole pipeline on one image pair, as a video and one picture per step.

One stored validation (or test) case goes through every stage, and each stage is drawn from the
model's real intermediate outputs, not from a sketch:

   1. the aligned RGB-thermal pair             7. coarse matches (mutual nearest, above threshold)
   2. the window placed on the thermal image   8. fine refinement of each match (1/2 resolution)
   3. the four corners moved (the warp)        9. USAC_ACCURATE 2 px: inliers and outliers
   4. thermal pixels warped into image B      10. the estimated H and the corner error
   5. what the matcher sees: A (gray) and B   11. the thermal window placed back onto the RGB image
   6. features: CNN at 1/8, then attention (colours = 3 main components, shared by A and B)

Stage times are measured on this pair (median of --repeats runs, CUDA synchronised around each
module); they are for illustration, not the timing protocol.

  python scripts/demo_pipeline.py --name 00498D.png --warp 0 --out dump/demo/pipeline_00498D.mp4
  python scripts/demo_pipeline.py --split test --name 01294N.png --warp 0 --out dump/demo/pipeline_01294N.mp4
"""
import argparse
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_homography import COARSE_THR, CORNERS, RANSAC, corner_error, estimate, load_eloftr_weights  # noqa: E402
from scripts.match_pairs import warp_points  # noqa: E402
from src.datasets.msrs_homography import (CROP_WH, MARGIN, RHO_EVAL, MSRSHomographyDataset,  # noqa: E402
                                          find_pair_dir, sample_corner_warp, window_corners)

FW, FH = 1280, 720                       # video frame
TOP, BOTTOM = 70, 110                    # title bar and caption bar heights
BG = (24, 24, 28)
WHITE, GRAY, DIM = (240, 240, 240), (150, 150, 155), (90, 90, 95)
GREEN, MAGENTA, RED, CYAN, YELLOW = (90, 210, 110), (230, 90, 230), (80, 80, 235), (230, 200, 60), (60, 210, 240)
FONT_DIR = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'


def font(size, bold=False):
    for name in (('arialbd.ttf',) if bold else ('arial.ttf',)) + ('DejaVuSans.ttf',):
        try:
            return ImageFont.truetype(str(FONT_DIR / name), size)
        except OSError:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
    return ImageFont.load_default()


F_TITLE, F_STEP, F_CAP, F_LAB, F_SMALL = font(30, True), font(18), font(21), font(18), font(15)


# --------------------------------------------------------------------------- model with probes

def build_model(ckpt, device):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    from src.loftr import LoFTR, full_default_cfg, reparameter
    cfg = deepcopy(full_default_cfg)
    cfg['match_coarse']['thr'] = COARSE_THR
    model = LoFTR(config=cfg)
    res = model.load_state_dict(load_eloftr_weights(ckpt), strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f'checkpoint keys do not match: {res.missing_keys} {res.unexpected_keys}')
    return reparameter(model).eval().to(device)


def run_with_probes(model, A, B, device, repeats):
    """Forward pass that keeps the intermediate tensors and times each module."""
    import torch
    sync = torch.cuda.synchronize if device.startswith('cuda') else (lambda: None)
    keep, times = {}, {}
    stages = [('backbone', 'CNN backbone (RepVGG)'), ('loftr_coarse', 'attention (self + cross)'),
              ('coarse_matching', 'coarse matching'), ('fine_preprocess', 'fine features'),
              ('fine_matching', 'fine refinement')]
    t0 = {}

    def pre(name):
        def f(_m, _inp):
            sync(); t0[name] = time.perf_counter()
        return f

    def post(name):
        def f(_m, _inp, out):
            sync(); times.setdefault(name, []).append((time.perf_counter() - t0[name]) * 1000)
            if name == 'backbone':
                keep.setdefault('cnn', []).append(out['feats_c'].detach())
            elif name == 'loftr_coarse':
                keep['att'] = [o.detach() for o in out]
            elif name == 'coarse_matching':   # data is the third input; fine matching overwrites these
                keep['c0'], keep['c1'] = _inp[2]['mkpts0_c'].clone(), _inp[2]['mkpts1_c'].clone()
            elif name == 'fine_matching':     # after the first fine stage (8x8 window, both images)
                keep['s10'], keep['s11'] = _inp[2]['mkpts0_c'].clone(), _inp[2]['mkpts1_c'].clone()
        return f

    hooks = []
    for name, _ in stages:
        m = getattr(model, name)
        hooks += [m.register_forward_pre_hook(pre(name)), m.register_forward_hook(post(name))]
    data = None
    with torch.no_grad():
        for _ in range(repeats):
            keep.clear()
            data = {'image0': torch.from_numpy(A)[None, None].float().to(device) / 255,
                    'image1': torch.from_numpy(B)[None, None].float().to(device) / 255}
            sync(); ts = time.perf_counter()
            model(data)
            sync(); times.setdefault('total', []).append((time.perf_counter() - ts) * 1000)
    for h in hooks:
        h.remove()
    n = repeats
    # the backbone runs once per image here (different sizes): sum the two calls of each run
    bb = np.array(times['backbone']).reshape(n, -1).sum(1)
    ms = {'backbone': float(np.median(bb))}
    for name, _ in stages[1:]:
        ms[name] = float(np.median(times[name]))
    ms['total'] = float(np.median(times['total']))
    out = {
        'cnn0': keep['cnn'][0][0].cpu().numpy(), 'cnn1': keep['cnn'][1][0].cpu().numpy(),
        'att0': keep['att'][0][0].cpu().numpy(), 'att1': keep['att'][1][0].cpu().numpy(),
        'conf': data['conf_matrix'][0].float().cpu().numpy(),
        'hw0_c': tuple(int(v) for v in data['hw0_c']), 'hw1_c': tuple(int(v) for v in data['hw1_c']),
        'mk0c': keep['c0'].cpu().numpy().astype(np.float64),
        'mk1c': keep['c1'].cpu().numpy().astype(np.float64),
        'mk0s': keep['s10'].cpu().numpy().astype(np.float64),
        'mk1s': keep['s11'].cpu().numpy().astype(np.float64),
        'mk0f': data['mkpts0_f'].cpu().numpy().astype(np.float64),
        'mk1f': data['mkpts1_f'].cpu().numpy().astype(np.float64),
        'mconf': data['mconf'].cpu().numpy(),
    }
    return out, ms, [lab for _, lab in stages]


def pca_colours(f0, f1):
    """(C,h,w) feature maps of A and B -> two RGB images from one shared 3-component PCA."""
    c = f0.shape[0]
    X = np.concatenate([f0.reshape(c, -1).T, f1.reshape(c, -1).T])
    X = X - X.mean(0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    Y = X @ vt[:3].T
    lo, hi = np.percentile(Y, 2, axis=0), np.percentile(Y, 98, axis=0)
    Y = np.clip((Y - lo) / (hi - lo + 1e-9), 0, 1)
    n0 = f0.shape[1] * f0.shape[2]
    to_img = lambda y, f: (y.reshape(f.shape[1], f.shape[2], 3) * 255).astype(np.uint8)[:, :, ::-1]
    return to_img(Y[:n0], f0), to_img(Y[n0:], f1)


# --------------------------------------------------------------------------- drawing helpers

class Panel:
    """An image shown at (x, y) with scale s: maps image pixels to frame pixels."""
    def __init__(self, x, y, w, h, img_w, img_h):
        self.s = min(w / img_w, h / img_h)
        self.w, self.h = int(round(img_w * self.s)), int(round(img_h * self.s))
        self.x, self.y = int(x + (w - self.w) / 2), int(y + (h - self.h) / 2)

    def put(self, frame, img, alpha=1.0):
        im = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA if self.s < 1 else cv2.INTER_NEAREST)
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        roi = frame[self.y:self.y + self.h, self.x:self.x + self.w]
        roi[:] = im if alpha >= 1 else cv2.addWeighted(im, alpha, roi, 1 - alpha, 0)
        cv2.rectangle(frame, (self.x - 1, self.y - 1), (self.x + self.w, self.y + self.h), DIM, 1)

    def p(self, pts):
        pts = np.asarray(pts, np.float64)
        return np.stack([self.x + (pts[..., 0] + 0.5) * self.s, self.y + (pts[..., 1] + 0.5) * self.s], -1)


def poly(frame, pts, colour, thick=2, closed=True):
    cv2.polylines(frame, [np.round(pts * 4).astype(np.int32).reshape(-1, 1, 2)], closed, colour, thick,
                  cv2.LINE_AA, shift=2)


def dashed(frame, pts, colour, thick=2, dash=9, gap=6):
    """Closed dashed polygon (pts in frame pixels)."""
    pts = np.asarray(pts, np.float64)
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        L = np.linalg.norm(b - a)
        for s0 in np.arange(0, L, dash + gap):
            s1 = min(s0 + dash, L)
            line(frame, a + (b - a) * s0 / L, a + (b - a) * s1 / L, colour, thick)


def line(frame, p, q, colour, thick=1):
    cv2.line(frame, tuple(np.round(np.asarray(p) * 4).astype(int)), tuple(np.round(np.asarray(q) * 4).astype(int)),
             colour, thick, cv2.LINE_AA, shift=2)


def dot(frame, p, colour, r=4):
    cv2.circle(frame, tuple(np.round(np.asarray(p) * 4).astype(int)), r * 4, colour, -1, cv2.LINE_AA, shift=2)


def arrow(frame, p, q, colour, thick=2):
    cv2.arrowedLine(frame, tuple(np.round(np.asarray(p)).astype(int)), tuple(np.round(np.asarray(q)).astype(int)),
                    colour, thick, cv2.LINE_AA, tipLength=0.25)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def stretch(img, valid=None):
    v = img[valid > 0] if valid is not None else img.ravel()
    lo, hi = np.percentile(v, [1, 99]) if v.size else (0, 255)
    return np.clip((img.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def brighten(img):
    """For display only: a gamma curve lifts dark (night) images to a mean of about a third of the range."""
    g = img.astype(np.float32) / 255
    gamma = np.clip(np.log(0.36) / np.log(np.clip(g.mean(), 0.01, 0.9)), 0.45, 1)
    return (np.clip(g ** gamma * 1.1, 0, 1) * 255).astype(np.uint8)


def inferno(img):
    return cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)


def outline_layers(thermal, k=4):
    """The warm parts of a thermal image at k times its size, as three 0-255 channels: area, dark halo, outline."""
    lo, hi = np.percentile(thermal, [2, 99.6])
    t = cv2.GaussianBlur(np.clip((thermal.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1), (0, 0), 1.1)
    limit = np.clip(np.percentile(t, 93), 0.42, 0.6)
    t = cv2.resize(t, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    n, lab, st, _ = cv2.connectedComponentsWithStats((t > limit).astype(np.uint8))
    area = np.isin(lab, [i for i in range(1, n) if st[i, 4] >= 70 * k * k]).astype(np.uint8)  # without small spots
    edges = [c for c in cv2.findContours(area, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]
             if cv2.contourArea(c) > 35 * k * k]
    halo, outline = np.zeros_like(area), np.zeros_like(area)
    cv2.drawContours(halo, edges, -1, 255, round(3.6 * k), cv2.LINE_AA)
    cv2.drawContours(outline, edges, -1, 255, round(2.1 * k), cv2.LINE_AA)
    return np.dstack([area * 255, halo, outline])


def overlay(gray, thermal, H, k=2):
    """The RGB image in grey (k times enlarged) with the warm parts of the thermal window, placed with H, in orange.
    If H is right, the outlines enclose the same objects in the RGB image."""
    up = lambda s: np.array([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1]])  # pixel centres after enlarging
    g = brighten(gray).astype(np.float32) / 255
    out = np.repeat(cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)[..., None], 3, axis=2)
    M = up(k) @ np.linalg.inv(H) @ np.linalg.inv(up(4))
    size = (gray.shape[1] * k, gray.shape[0] * k)
    area, halo, outline = np.dsplit(cv2.warpPerspective(outline_layers(thermal), M, size).astype(np.float32) / 255, 3)
    orange = np.array([0.0, 0.43, 1.0])
    out = out * (1 - 0.26 * area) + orange * 0.26 * area
    out = out * (1 - 0.6 * halo) * (1 - outline) + orange * outline
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


class Text:
    """Text queued during drawing and rendered with PIL at the end of the frame."""
    def __init__(self):
        self.items = []

    def add(self, xy, s, f=None, colour=WHITE, anchor='la'):
        self.items.append((xy, s, f or F_LAB, colour, anchor))

    def render(self, frame):
        img = Image.fromarray(frame[:, :, ::-1])
        d = ImageDraw.Draw(img)
        for (x, y), s, f, c, a in self.items:
            d.text((x, y), s, font=f, fill=c[::-1], anchor=a, stroke_width=2, stroke_fill=(0, 0, 0))
        return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])


def wrap(s, f, width):
    words, lines, cur = s.split(), [], ''
    for w in words:
        t = (cur + ' ' + w).strip()
        if f.getlength(t) > width and cur:
            lines.append(cur); cur = w
        else:
            cur = t
    return lines + ([cur] if cur else [])


# --------------------------------------------------------------------------- the video

class Sink:
    """Turns scenes into frames; subclasses decide what to do with each frame."""
    n_steps = 11

    def __init__(self, fps, only=None):
        self.fps, self.n, self.only, self.titles = fps, 0, only, []   # only: draw just this step (0 = none)
        self.say = {}                                                    # step -> narration text

    def frame(self, step, title, caption, draw, t):
        frame = np.full((FH, FW, 3), BG, np.uint8)
        txt = Text()
        draw(frame, txt, t)
        cv2.rectangle(frame, (0, 0), (FW, TOP), (36, 36, 42), -1)
        txt.add((28, 20), title, F_TITLE)
        txt.add((FW - 28, 28), f'step {step} / {self.n_steps}', F_STEP, GRAY, 'ra')
        for k in range(self.n_steps):  # progress dots
            c = WHITE if k < step else DIM
            cv2.circle(frame, (FW - 28 - (self.n_steps - 1 - k) * 16, 58), 4, c, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (0, FH - BOTTOM), (FW, FH), (36, 36, 42), -1)
        for j, ln in enumerate(wrap(caption, F_CAP, FW - 60)[:3]):
            txt.add((30, FH - BOTTOM + 16 + 30 * j), ln, F_CAP, (225, 225, 225))
        return txt.render(frame)

    def scene(self, step, title, caption, seconds, draw, hold=1.2):
        """draw(frame, text, t) for t in [0, 1], then the last frame is held."""
        self.titles.append({'step': step, 'title': title, 'caption': caption, 'say': self.say.get(step, caption)})
        if self.only is not None and step != self.only:
            return
        n = max(1, int(seconds * self.fps))
        for i in range(n):
            self.emit(step, title, caption, self.frame(step, title, caption, draw, i / max(n - 1, 1)), i == n - 1, hold)
            self.n += 1

    def emit(self, step, title, caption, frame, last, hold):
        raise NotImplementedError


class Movie(Sink):
    """MP4 video plus one PNG per step (its last frame). With durations (step -> seconds of
    narration), each step is held until its narration has finished."""
    def __init__(self, path, fps, png_dir, durations=None):
        super().__init__(fps)
        self.png_dir, self.durations, self.starts = png_dir, durations or {}, {}
        path.parent.mkdir(parents=True, exist_ok=True)
        png_dir.mkdir(parents=True, exist_ok=True)
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (FW, FH))

    def scene(self, step, title, caption, seconds, draw, hold=1.2):
        self.starts[step] = self.n
        if step in self.durations:
            hold = max(hold, self.durations[step] + 0.9 - seconds)
        super().scene(step, title, caption, seconds, draw, hold)

    def emit(self, step, title, caption, frame, last, hold):
        self.w.write(frame)
        if last:
            for _ in range(int(hold * self.fps)):
                self.w.write(frame); self.n += 1
            cv2.imwrite(str(self.png_dir / f'step_{step:02d}.png'), frame)

    def close(self):
        self.w.release()


def narration(c, night):
    """Spoken text of each step, with this case's numbers."""
    p, ms = c['probes'], c['ms']
    w0, h0 = p['hw0_c'][1], p['hw0_c'][0]
    n, inl, err = len(c['pts0']), c['n_inl'], c['err']
    verdict = ('That counts as a success at the 10 pixel threshold.' if err <= 10 else
               'That is above the 10 pixel threshold, so this case counts as a failure.') if np.isfinite(err) else ''
    return {
        1: 'This demo follows one image pair through our registration pipeline. We start from the MSRS dataset, '
           'which gives an RGB image and a thermal image that are already aligned to within a few pixels. '
           + ('This one was taken at night. ' if night else '') +
           'Because the pixels correspond, we can create test cases where we know the exact answer.',
        2: 'First, we place a window of 384 by 256 pixels on the thermal image, at a random position inside the '
           'allowed area. The random position means the model cannot learn that the answer is always near the centre.',
        3: 'Next, each corner of the window moves randomly, by up to 48 pixels. The four moved corners define a '
           'homography, H. This is the true answer. We keep it for scoring, and the matcher never sees it.',
        4: 'The thermal pixels inside the moved corners are resampled into a straight 384 by 256 image, called image B. '
           'Every pixel of B comes from the thermal image, so there are no black borders that could give the answer away.',
        5: 'This is all the matcher receives. Image A is the RGB image converted to grayscale, because EfficientLoFTR '
           'works on a single channel. Image B is the thermal window. The two differ in size, content and modality, '
           'and the matcher has to find the homography that links them.',
        6: f'Inside EfficientLoFTR, a convolutional network turns every 8 by 8 patch into a feature vector, giving a grid '
           f'of {w0} by {h0} cells for image A. Attention layers then let each cell look at its own image, and at the other '
           'image. The colours show the main components of the features. After attention, matching regions of the two '
           'modalities start to look alike.',
        7: f'Now every cell of A is compared with every cell of B, which gives a confidence matrix. The bright spots show '
           f'where the model thinks the yellow cell of A appears in B. A pair becomes a match when each cell is the '
           f"other's best choice, and the confidence is high enough. Here, the model finds {len(p['mk0c'])} coarse matches.",
        8: 'A coarse match is only accurate to one cell, which is 8 pixels. The refinement uses finer features, at half '
           'resolution. The first stage picks the best pixel in an 8 by 8 window, and the second stage refines the '
           'position to sub-pixel accuracy.',
        9: f'Some matches are still wrong. The robust estimator repeatedly fits a homography to four random matches, '
           f'keeps the one with the most matches within 2 pixels, and refines it on those inliers. Here, {inl} '
           f'of the {n} matches are inliers. The red outliers are rejected.',
        10: 'Finally, we compare the estimated homography with the true one. The error is measured at the four corners '
            'of the RGB image, far from the window, so even a small error in H counts fully. '
            + (f'For this pair, the mean corner error is {err:.1f} pixels. {verdict}' if np.isfinite(err)
               else 'For this pair, no homography was found.'),
        11: 'With the estimated homography, the thermal window is warped back onto the RGB image. The RGB image is shown '
            'in grey, and the warm parts of the thermal image are outlined in orange. On the left, without correction, the '
            'outlines lie beside the objects they belong to. On the right, they enclose them. The whole '
            f"registration took about {ms['total'] + c['ms_ransac']:.0f} milliseconds on this laptop GPU.",
    }


def speak_to_wav(texts, out_dir, voice='Microsoft Zira Desktop', rate=0):
    """Windows speech (System.Speech) of each text to out_dir/step_XX.wav; returns step -> seconds."""
    import json as _json
    import subprocess
    import tempfile
    import wave
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [{'text': t, 'path': str((out_dir / f'step_{k:02d}.wav').resolve())} for k, t in texts.items()]
    with tempfile.TemporaryDirectory() as tmp:
        jf = Path(tmp) / 'jobs.json'
        jf.write_text(_json.dumps(jobs), encoding='utf-8')
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"try {{ $s.SelectVoice('{voice}') }} catch {{}}; $s.Rate = {int(rate)}; "
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, 'Sixteen', 'Mono'); "
            f"foreach ($j in (Get-Content -Raw -Encoding UTF8 '{jf}' | ConvertFrom-Json)) {{ "
            "$s.SetOutputToWaveFile($j.path, $fmt); $s.Speak($j.text) }; $s.SetOutputToNull()")
        subprocess.run(['powershell', '-NoProfile', '-Command', ps], check=True)
    out = {}
    for k in texts:
        with wave.open(str(out_dir / f'step_{k:02d}.wav')) as w:
            out[k] = w.getnframes() / w.getframerate()
    return out


def mux_voice(video, wav_dir, starts, fps, total_frames, out):
    """One audio track with each step's narration at the start of its scene, muxed as H.264 + AAC."""
    import subprocess
    import wave
    import imageio_ffmpeg
    rate, track = 22050, np.zeros(int(total_frames / fps * 22050) + 22050, np.int16)
    for step, f0 in starts.items():
        wf = wav_dir / f'step_{step:02d}.wav'
        if not wf.exists():
            continue
        with wave.open(str(wf)) as w:
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        i = int((f0 / fps + 0.4) * rate)
        track[i:i + len(a)] = a[:len(track) - i]
    wav = wav_dir / 'track.wav'
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(track.tobytes())
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', str(video), '-i', str(wav),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-c:a', 'aac', '-b:a', '128k',
                    '-shortest', str(out)], check=True)


def load_case(data, split, name, warp):
    """A stored case: (rgb BGR, thermal gray, H_true, window origin)."""
    ds = MSRSHomographyDataset(data, split)
    if name not in ds.names:
        raise ValueError(f'{name} is not in the {split} split')
    pair = find_pair_dir(Path(data) / 'raw', name)
    rgb = cv2.imread(str(pair / 'vi' / name))
    ir = cv2.imread(str(pair / 'ir' / name), cv2.IMREAD_GRAYSCALE)
    return rgb, ir, ds.homography(name, warp), ds.origin(name, warp)


def random_case(rgb, ir, seed):
    """An own aligned pair (any size, resized to 640x480) with a new random warp of the test ranges."""
    rgb = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
    ir = cv2.resize(ir, (640, 480), interpolation=cv2.INTER_AREA)
    H, origin, _ = sample_corner_warp(np.random.default_rng(seed), RHO_EVAL)
    return rgb, ir, H, origin


def compute(model, rgb, ir, H_true, origin, device='cuda', repeats=20, gray=None):
    """Run the pipeline on one case and keep everything the drawing needs. gray: the RGB image as
    read by the evaluation (cv2.IMREAD_GRAYSCALE rounds slightly differently from cvtColor)."""
    A = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if gray is None else gray
    B = cv2.warpPerspective(ir, H_true, CROP_WH, flags=cv2.INTER_LINEAR)
    probes, ms, _ = run_with_probes(model, A, B, device, repeats)
    pts0, pts1 = probes['mk0f'], probes['mk1f']
    t = time.perf_counter()
    H_est, n_inl = estimate(pts0, pts1)
    ms_ransac = (time.perf_counter() - t) * 1000
    inl = np.zeros(len(pts0), bool)
    if H_est is not None:
        inl = np.linalg.norm(warp_points(H_est, pts0) - pts1, axis=1) <= RANSAC['ransacReprojThreshold']
    return {'rgb': rgb, 'ir': ir, 'A': A, 'B': B, 'H_true': H_true, 'origin': np.asarray(origin, np.float64),
            'probes': probes, 'ms': ms, 'pts0': pts0, 'pts1': pts1, 'H_est': H_est, 'n_inl': n_inl,
            'ms_ransac': ms_ransac, 'inl': inl, 'err': corner_error(H_est, H_true), 'repeats': repeats}


def draw_steps(c, mv, name, night):
    """The 11 scenes of one computed case, sent to a Sink."""
    rgb, ir, A, B, H_true, origin = c['rgb'], c['ir'], c['A'], c['B'], c['H_true'], c['origin']
    probes, ms, pts0, pts1, H_est = c['probes'], c['ms'], c['pts0'], c['pts1'], c['H_est']
    n_inl, ms_ransac, inl, err, repeats = c['n_inl'], c['ms_ransac'], c['inl'], c['err'], c['repeats']
    mv.say = narration(c, night)
    cw, ch = CROP_WH
    rect = window_corners(CROP_WH) + origin                                   # window before the corner moves
    quad = warp_points(np.linalg.inv(H_true), window_corners(CROP_WH))       # moved corners in the thermal image
    ir_bgr = inferno(stretch(ir))
    B_bgr = inferno(stretch(B))
    A_bgr = cv2.cvtColor(A, cv2.COLOR_GRAY2BGR)
    rgb_disp = rgb if not night else cv2.cvtColor(cv2.equalizeHist(A), cv2.COLOR_GRAY2BGR) // 2 + rgb // 2
    mid_y = TOP + 10
    area_h = FH - TOP - BOTTOM - 20
    L = Panel(20, mid_y + 30, 610, area_h - 40, 640, 480)
    R = Panel(650, mid_y + 30, 610, area_h - 40, 640, 480)

    # 1. the aligned pair -------------------------------------------------------------------
    def s1(f, tx, t):
        L.put(f, rgb_disp); R.put(f, ir_bgr, ease(t * 2))
        tx.add((L.x, L.y - 26), f'RGB camera  ({name}, {"night" if night else "day"}, 640x480)')
        tx.add((R.x, R.y - 26), 'thermal camera  (640x480, already aligned)')
        if t > 0.6:  # a few shared points, to show the pixels correspond
            for p in [(420, 170), (180, 300), (520, 360)]:
                dot(f, L.p(p), YELLOW, 4); dot(f, R.p(p), YELLOW, 4)
    mv.scene(1, 'The data: an aligned RGB-thermal pair',
             'MSRS gives pairs that are already aligned to within a few pixels: the same pixel shows the same point in '
             'both images. This is what lets us create training and test cases with an exact answer.', 3, s1)

    # 2. the window ---------------------------------------------------------------------------
    def s2(f, tx, t):
        L.put(f, rgb_disp); R.put(f, ir_bgr)
        g = R.p(np.array([[MARGIN, MARGIN], [640 - MARGIN, MARGIN], [640 - MARGIN, 480 - MARGIN], [MARGIN, 480 - MARGIN]]))
        poly(f, g, DIM, 1)
        tx.add((g[0][0] + 4, g[0][1] + 4), f'allowed area ({MARGIN} px margin)', F_SMALL, GRAY)
        k = ease(t)
        r = window_corners(CROP_WH) * k + origin + (np.array([cw, ch]) / 2) * (1 - k)
        poly(f, R.p(r), CYAN, 2)
        poly(f, L.p(r), CYAN, 1)
        if t > 0.8:
            tx.add((R.p(rect[0])[0] + 4, R.p(rect[0])[1] + 4), f'window {cw}x{ch} at ({origin[0]:.0f}, {origin[1]:.0f})', F_SMALL, CYAN)
    mv.scene(2, 'Place a window on the thermal image',
             f'A {cw}x{ch} window (a third of the image) is placed at a random position inside the allowed area. '
             'A random position stops the model from learning that the answer is always near the centre.', 3, s2)

    # 3. move the corners ---------------------------------------------------------------------
    def s3(f, tx, t):
        L.put(f, rgb_disp); R.put(f, ir_bgr)
        poly(f, R.p(rect), CYAN, 1)
        for c in rect:  # the box each corner can move in
            b = R.p(np.array([c + [-RHO_EVAL, -RHO_EVAL], c + [RHO_EVAL, -RHO_EVAL], c + [RHO_EVAL, RHO_EVAL], c + [-RHO_EVAL, RHO_EVAL]]))
            poly(f, b, DIM, 1)
        k = ease(t)
        q = rect * (1 - k) + quad * k
        poly(f, R.p(q), GREEN, 2); poly(f, L.p(q), GREEN, 1)
        for c0, c1 in zip(rect, q):
            arrow(f, R.p(c0), R.p(c1), YELLOW, 2)
        tx.add((R.x, R.y + R.h + 6), f'each corner moves up to +/-{RHO_EVAL} px in x and y', F_SMALL, GRAY)
    mv.scene(3, 'Move the four corners (the warp)',
             'Each corner of the window moves randomly. The four moved corners define a homography H: '
             'the true answer, which we keep and never show to the matcher.', 3, s3)

    # 4. warp into image B --------------------------------------------------------------------
    Bpanel = Panel(700, mid_y + 60, 540, area_h - 100, cw, ch)
    Lt = Panel(20, mid_y + 30, 610, area_h - 40, 640, 480)
    def s4(f, tx, t):
        Lt.put(f, ir_bgr)
        poly(f, Lt.p(quad), GREEN, 2)
        k = ease(t)
        # the quad's pixels travel from the thermal image to image B
        dst_final = np.array([[Bpanel.x, Bpanel.y], [Bpanel.x + Bpanel.w, Bpanel.y],
                              [Bpanel.x + Bpanel.w, Bpanel.y + Bpanel.h], [Bpanel.x, Bpanel.y + Bpanel.h]], np.float64)
        dst = Lt.p(quad) * (1 - k) + dst_final * k
        Hk = cv2.getPerspectiveTransform(Lt.p(quad).astype(np.float32), dst.astype(np.float32))
        src_frame = np.zeros_like(f); Lt_img = cv2.resize(ir_bgr, (Lt.w, Lt.h))
        src_frame[Lt.y:Lt.y + Lt.h, Lt.x:Lt.x + Lt.w] = Lt_img
        mask = np.zeros(f.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.round(Lt.p(quad)).astype(np.int32), 1)
        moved = cv2.warpPerspective(src_frame * mask[..., None], Hk, (FW, FH))
        mm = cv2.warpPerspective(mask, Hk, (FW, FH)) > 0
        f[mm] = moved[mm]
        poly(f, dst, GREEN, 2)
        if t > 0.95:
            tx.add((Bpanel.x, Bpanel.y - 28), f'image B: the warped thermal window ({cw}x{ch})', F_LAB, GREEN)
        tx.add((Lt.x, Lt.y - 26), 'thermal image, moved corners', F_LAB)
    mv.scene(4, 'Warp the thermal pixels into image B',
             'The pixels inside the moved corners are resampled into a straight 384x256 image. '
             'Every pixel of B comes from the thermal image, so B has no black borders that could give the answer away.', 3.5, s4)

    # 5. what the matcher sees -------------------------------------------------------------------
    PA = Panel(20, mid_y + 40, 700, area_h - 60, 640, 480)
    PB = Panel(760, mid_y + 120, 500, area_h - 200, cw, ch)
    def s5(f, tx, t):
        k = ease(t)
        PA.put(f, cv2.addWeighted(rgb, 1 - k, A_bgr, k, 0))
        PB.put(f, cv2.cvtColor(B, cv2.COLOR_GRAY2BGR))
        tx.add((PA.x, PA.y - 28), 'image A: RGB converted to grayscale (640x480)')
        tx.add((PB.x, PB.y - 28), 'image B: thermal window (384x256)')
        tx.add((PB.x, PB.y + PB.h + 10), 'H is hidden: the matcher must find it', F_LAB, YELLOW)
    mv.scene(5, 'What the matcher sees',
             'EfficientLoFTR takes one-channel images, so the RGB image becomes grayscale. The two inputs differ in '
             'size, content and modality; the matcher gets only these two images.', 3, s5)

    # 6. features ---------------------------------------------------------------------------------
    c0, c1 = pca_colours(probes['cnn0'], probes['cnn1'])
    a0, a1 = pca_colours(probes['att0'], probes['att1'])
    h0, w0 = probes['hw0_c']; h1, w1 = probes['hw1_c']
    QA = Panel(60, mid_y + 34, 400, 225, 640, 480)
    QB = Panel(560, mid_y + 34, 400, 225, cw, ch)
    QA2 = Panel(60, mid_y + 300, 400, 225, 640, 480)
    QB2 = Panel(560, mid_y + 300, 400, 225, cw, ch)
    def s6(f, tx, t):
        QA.put(f, c0); QB.put(f, c1)
        poly(f, QA.p(quad), WHITE, 1)
        tx.add((QA.x, QA.y - 24), f'after the CNN: A at 1/8 ({w0}x{h0} cells)', F_SMALL)
        tx.add((QB.x, QB.y - 24), f'B at 1/8 ({w1}x{h1})', F_SMALL)
        if t > 0.35:
            k = ease((t - 0.35) / 0.4)
            QA2.put(f, a0, k); QB2.put(f, a1, k)
            poly(f, QA2.p(quad), WHITE, 1)
            tx.add((QA2.x, QA2.y - 24), 'after attention: A', F_SMALL)
            tx.add((QB2.x, QB2.y - 24), 'B (each cell has looked at both images)', F_SMALL)
        x = 1050
        rows = [('CNN backbone', ms['backbone']), ('attention', ms['loftr_coarse'])]
        for i, (lab, v) in enumerate(rows):
            tx.add((x, mid_y + 60 + 30 * i), f'{lab}: {v:.1f} ms', F_SMALL, GRAY)
        tx.add((x, mid_y + 150), 'colour = 3 main', F_SMALL, GRAY)
        tx.add((x, mid_y + 170), 'components of the', F_SMALL, GRAY)
        tx.add((x, mid_y + 190), 'features, shared by', F_SMALL, GRAY)
        tx.add((x, mid_y + 210), 'A and B', F_SMALL, GRAY)
        tx.add((x, mid_y + 250), 'white outline: where', F_SMALL, GRAY)
        tx.add((x, mid_y + 270), 'B really is in A', F_SMALL, GRAY)
        tx.add((x, mid_y + 290), '(not known to the model)', F_SMALL, GRAY)
    mv.scene(6, 'Features at 1/8 resolution, then attention',
             'A CNN turns each 8x8 patch into a feature vector. Attention then lets every cell look at its own image '
             '(self) and at the other image (cross). Similar colours in A and B mean similar features: after attention, '
             'matching regions of the two modalities look alike.', 4, s6, hold=1.8)

    # 7. coarse matching --------------------------------------------------------------------------
    conf = probes['conf']
    mk0c, mk1c = probes['mk0c'], probes['mk1c']
    order = np.argsort(-probes['mconf'])
    queries = [order[int(len(order) * q)] for q in (0.05, 0.3, 0.6)] if len(order) >= 3 else list(order)
    MA = Panel(20, mid_y + 40, 640, area_h - 60, 640, 480)
    MB = Panel(690, mid_y + 90, 570, area_h - 160, cw, ch)
    def s7(f, tx, t):
        MA.put(f, A_bgr); MB.put(f, cv2.cvtColor(B, cv2.COLOR_GRAY2BGR))
        phase = t * (len(queries) + 1)
        qi = int(min(phase, len(queries)))
        if qi < len(queries):
            m = queries[qi]
            i = int(round(mk0c[m][1] / 8)) * w0 + int(round(mk0c[m][0] / 8))
            heat = conf[i].reshape(h1, w1)
            heat = (heat / max(heat.max(), 1e-9) * 255).astype(np.uint8)
            hv = cv2.resize(inferno(heat), (MB.w, MB.h), interpolation=cv2.INTER_NEAREST)
            roi = f[MB.y:MB.y + MB.h, MB.x:MB.x + MB.w]
            roi[:] = cv2.addWeighted(hv, 0.6, roi, 0.4, 0)
            cell = np.array([[0, 0], [8, 0], [8, 8], [0, 8]]) + mk0c[m]
            poly(f, MA.p(cell), YELLOW, 2)
            dot(f, MB.p(mk1c[m]), YELLOW, 5)
            line(f, MA.p(mk0c[m]), MB.p(mk1c[m]), YELLOW, 1)
            tx.add((MB.x, MB.y + MB.h + 8), f'confidence of every cell of B for the yellow cell of A (best {conf[i].max():.2f})',
                   F_SMALL, GRAY)
        else:
            k = ease(phase - len(queries))
            show = order[np.linspace(0, len(order) - 1, min(150, len(order))).astype(int)] if len(order) else order
            n = int(len(show) * k)
            for m in show[:n]:
                line(f, MA.p(mk0c[m]), MB.p(mk1c[m]), GREEN, 1)
            tx.add((MB.x, MB.y + MB.h + 8), f'{len(mk0c)} coarse matches (150 drawn; confidence > {COARSE_THR}, mutual best)  '
                   f'{ms["coarse_matching"]:.1f} ms', F_SMALL, GRAY)
    mv.scene(7, 'Coarse matching',
             'Every cell of A is compared with every cell of B, which gives a confidence matrix. A pair of cells becomes '
             'a match when each is the other\'s best choice and the confidence is above the threshold.', 6, s7)

    # 8. fine refinement --------------------------------------------------------------------------
    mk0f, mk1f, mk0s, mk1s = probes['mk0f'], probes['mk1f'], probes['mk0s'], probes['mk1s']
    m = queries[0]
    Z = 10   # zoom
    ZA = Panel(40, mid_y + 70, 420, 380, 32, 32)
    ZB = Panel(520, mid_y + 70, 420, 380, 32, 32)
    def crop(img, c):
        x, y = int(round(c[0])) - 16, int(round(c[1])) - 16
        pad = cv2.copyMakeBorder(img, 32, 32, 32, 32, cv2.BORDER_CONSTANT)
        return pad[y + 32:y + 64, x + 32:x + 64], np.array([x, y], np.float64)
    ca, oa = crop(A, mk0c[m]); cb, ob = crop(B, mk1c[m])
    def s8(f, tx, t):
        ZA.put(f, ca); ZB.put(f, cb)
        tx.add((ZA.x, ZA.y - 26), 'A, around the match (zoomed)', F_LAB)
        tx.add((ZB.x, ZB.y - 26), 'B, around the match (zoomed)', F_LAB)
        k1, k2 = ease((t - 0.2) / 0.3), ease((t - 0.6) / 0.3)
        for P, o, cc, s1, ff in ((ZA, oa, mk0c[m], mk0s[m], mk0f[m]), (ZB, ob, mk1c[m], mk1s[m], mk1f[m])):
            g = np.array([[-4, -4], [4, -4], [4, 4], [-4, 4]]) + cc - o
            poly(f, P.p(g), YELLOW, 1)
            dot(f, P.p(cc - o), YELLOW, 6)
            if k1 > 0:
                dot(f, P.p(cc + (s1 - cc) * k1 - o), CYAN, 6)
            if k2 > 0:
                dot(f, P.p(s1 + (ff - s1) * k2 - o), GREEN, 5)
        x = 980
        tx.add((x, mid_y + 80), 'yellow: coarse cell (8x8 px)', F_SMALL, YELLOW)
        tx.add((x, mid_y + 102), 'cyan: stage 1, best pixel', F_SMALL, CYAN)
        tx.add((x, mid_y + 124), 'green: stage 2, sub-pixel (B)', F_SMALL, GREEN)
        d1 = np.linalg.norm(mk1s - mk1c, axis=1); d2 = np.linalg.norm(mk1f - mk1s, axis=1)
        tx.add((x, mid_y + 170), 'all matches, median move in B:', F_SMALL, GRAY)
        tx.add((x, mid_y + 192), f'stage 1: {np.median(d1):.1f} px', F_SMALL, GRAY)
        tx.add((x, mid_y + 214), f'stage 2: {np.median(d2):.2f} px', F_SMALL, GRAY)
        tx.add((x, mid_y + 295), f'fine stages: {ms["fine_preprocess"] + ms["fine_matching"]:.1f} ms', F_SMALL, GRAY)
    mv.scene(8, 'Refine each match to sub-pixel accuracy',
             'A coarse match is only accurate to an 8x8 cell. Using features at 1/2 resolution, the first stage picks the '
             'best pixel in an 8x8 window and the second refines it within a 3x3 neighbourhood.', 3.5, s8)

    # 9. RANSAC -------------------------------------------------------------------------------------
    def s9(f, tx, t):
        MA.put(f, A_bgr); MB.put(f, cv2.cvtColor(B, cv2.COLOR_GRAY2BGR))
        k = ease((t - 0.25) / 0.5)
        for i in np.random.default_rng(0).permutation(len(pts0))[:250]:
            if inl[i]:
                c = GREEN
            else:
                c = tuple(int(a * (1 - k) + b * k) for a, b in zip(GREEN, RED))
            if (not inl[i]) and t > 0.9:
                continue
            line(f, MA.p(pts0[i]), MB.p(pts1[i]), c, 1)
        tx.add((MB.x, MB.y + MB.h + 8), f'{len(pts0)} matches -> {n_inl} inliers ({100 * n_inl / max(len(pts0), 1):.0f}%), 250 drawn   '
               f'{ms_ransac:.1f} ms', F_LAB, GRAY)
        if t > 0.3:
            tx.add((MB.x, MB.y + MB.h + 34), 'red: outliers (more than 2 px from the best H)', F_SMALL, RED)
    mv.scene(9, 'Estimate H robustly (USAC_ACCURATE, 2 px)',
             'Some matches are wrong. The estimator repeatedly fits H to 4 random matches, keeps the H with the most '
             'matches within 2 px, and refines it on these inliers. The other matches are not used.', 4, s9)

    # 10. corner error -------------------------------------------------------------------------------
    EA = Panel(20, mid_y + 40, 760, area_h - 60, 640, 480)
    def s10(f, tx, t):
        EA.put(f, rgb_disp)
        if H_est is not None:
            qe = warp_points(np.linalg.inv(H_est), window_corners(CROP_WH))
            k = ease(t * 1.5)
            poly(f, EA.p(quad * (1 - k) + qe * k), MAGENTA, 3)
        dashed(f, EA.p(quad), GREEN, 2)          # true window on top, dashed so both stay visible
        if H_est is not None and t > 0.6:
            # zoom on the window corner where the two outlines differ most
            j = int(np.argmax(np.linalg.norm(quad - qe, axis=1)))
            cx, cy = np.round(EA.p(quad[j])).astype(int)
            r, Z, ix, iy = 22, 8, 1060, mid_y + 300
            crop = f[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r].copy()
            if crop.size:
                big = cv2.resize(crop, (crop.shape[1] * Z // 2, crop.shape[0] * Z // 2), interpolation=cv2.INTER_NEAREST)
                h_, w_ = big.shape[:2]
                f[iy:iy + h_, ix:ix + w_] = big
                cv2.rectangle(f, (ix - 1, iy - 1), (ix + w_, iy + h_), WHITE, 1)
                cv2.rectangle(f, (cx - r, cy - r), (cx + r, cy + r), WHITE, 1)
                tx.add((ix, iy - 22), f'zoom x{Z // 2}, one window corner', F_SMALL, GRAY)
                tx.add((ix, iy + h_ + 6), f'gap here: {np.linalg.norm(quad[j] - qe[j]):.1f} px', F_SMALL, GRAY)
            if t > 0.6:
                # where the RGB image corners go under each H, drawn as the error vectors
                ct, ce = warp_points(H_true, CORNERS), warp_points(H_est, CORNERS)
                for i, cc in enumerate(CORNERS):
                    dot(f, EA.p(cc), YELLOW, 5)
                errs = np.linalg.norm(ct - ce, axis=1)
                for i, (cc, e) in enumerate(zip(CORNERS, errs)):
                    p = EA.p(cc)
                    tx.add((p[0] + (8 if cc[0] < 1 else -8), p[1] + (6 if cc[1] < 1 else -26)), f'{e:.1f} px', F_SMALL,
                           YELLOW, 'la' if cc[0] < 1 else 'ra')
        x = 810
        tx.add((x, mid_y + 60), 'green (dashed): true window', F_LAB, GREEN)
        tx.add((x, mid_y + 88), 'magenta: estimated window', F_LAB, MAGENTA)
        tx.add((x, mid_y + 116), 'yellow: error at each RGB corner', F_LAB, YELLOW)
        tx.add((x, mid_y + 150), 'corner error =', F_LAB)
        tx.add((x, mid_y + 176), 'mean distance at the 4 RGB', F_SMALL, GRAY)
        tx.add((x, mid_y + 196), 'image corners between the', F_SMALL, GRAY)
        tx.add((x, mid_y + 216), 'true and the estimated H', F_SMALL, GRAY)
        if t > 0.6:
            tx.add((x, mid_y + 260), f'{err:.2f} px' if np.isfinite(err) else 'failed', F_TITLE,
                   GREEN if err <= 10 else RED)
            tx.add((x, mid_y + 305), 'success at 10 px' if err <= 10 else 'above 10 px', F_SMALL, GRAY)
    mv.scene(10, 'Compare with the true H',
             'The error is measured at the four corners of the RGB image, far from the window, so a small error in H '
             'counts fully. AUC@10 is the area under the curve of this error from 0 to 10 px over all test cases.', 4, s10)

    # 11. registered ----------------------------------------------------------------------------------
    unmoved = np.array([[1, 0, -origin[0]], [0, 1, -origin[1]], [0, 0, 1.0]])   # window at its original place
    ov_naive, ov_reg = overlay(A, B, unmoved), overlay(A, B, H_est) if H_est is not None else rgb_disp
    naive_quad = window_corners(CROP_WH) + origin
    def s11(f, tx, t):
        L.put(f, ov_naive); R.put(f, ov_reg, ease(t * 2))
        poly(f, L.p(naive_quad), WHITE, 1)
        if H_est is not None:
            poly(f, R.p(warp_points(np.linalg.inv(H_est), window_corners(CROP_WH))), WHITE, 1)
        tx.add((L.x, L.y - 26), 'without registration (B pasted as it is)', F_LAB)
        tx.add((R.x, R.y - 26), f'registered with the estimated H ({err:.1f} px)', F_LAB, GREEN)
        tx.add((L.x, L.y + L.h + 6), 'grey = RGB, orange = outlines of the warm parts of the thermal image', F_SMALL, GRAY)
        tot = ms['total'] + ms_ransac
        tx.add((R.x, R.y + R.h + 6), f'matcher {ms["total"]:.0f} ms + estimator {ms_ransac:.0f} ms = {tot:.0f} ms '
               f'(median of {repeats} runs)', F_SMALL, GRAY)
    mv.scene(11, 'Result: thermal aligned onto the RGB image',
             'The warm parts of the thermal image are outlined in orange on the RGB image. On the left, B is placed without '
             'correction and the outlines lie beside the objects. On the right, B is placed with the estimated H and they '
             'enclose them.',
             4, s11, hold=2.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='weights/r5/step_02928.pt')
    ap.add_argument('--data', type=Path, default=Path('data/msrs'))
    ap.add_argument('--split', default='val', choices=['val', 'test', 'official_test'])
    ap.add_argument('--name', default='00498D.png')
    ap.add_argument('--warp', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--repeats', type=int, default=20, help='forward passes for the stage times')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--out', type=Path, default=Path('dump/demo/pipeline.mp4'))
    ap.add_argument('--no-voice', action='store_true', help='no narration (silent mp4v video)')
    ap.add_argument('--voice', default='Microsoft Zira Desktop', help='Windows speech voice')
    args = ap.parse_args()

    model = build_model(args.ckpt, args.device)
    c = compute(model, *load_case(args.data, args.split, args.name, args.warp), args.device, args.repeats)
    print(f"{args.name} warp {args.warp}: {len(c['pts0'])} matches, {c['n_inl']} inliers, corner error {c['err']:.2f} px")
    png_dir = args.out.with_suffix('')
    night = Path(args.name).stem[-1] == 'N'
    durations = None
    if not args.no_voice:
        durations = speak_to_wav(narration(c, night), png_dir / 'voice', args.voice)
        print(f'narration: {sum(durations.values()):.0f} s')
    silent = args.out if args.no_voice else png_dir / 'silent.mp4'
    mv = Movie(silent, args.fps, png_dir, durations)
    draw_steps(c, mv, args.name, night)
    mv.close()
    if not args.no_voice:
        mux_voice(silent, png_dir / 'voice', mv.starts, args.fps, mv.n, args.out)
    print(f'wrote {args.out} ({mv.n} frames, {mv.n / args.fps:.0f} s) and {png_dir}/step_*.png')
    print('stage ms: ' + ', '.join(f'{k} {v:.1f}' for k, v in c['ms'].items()) + f", estimator {c['ms_ransac']:.1f}")


if __name__ == '__main__':
    main()
