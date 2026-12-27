# Inference setup

Windows 11, RTX 3060 Laptop GPU (6 GB), 30 Nov 2026. Code based on EfficientLoFTR `ffd4a46`.

## Environment
Python 3.10.11 (python.org, per-user install, not on PATH). From the repo root:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe" -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install --no-cache-dir --no-deps torch==2.0.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

```powershell
.venv\Scripts\python.exe -m pip install --no-cache-dir --only-binary=:all: numpy==1.26.4 opencv-python==4.8.1.78 einops==0.3.0 kornia==0.4.1 loguru==0.5.3 yacs==0.1.8 joblib==1.6.0 pytorch-lightning==1.9.5 torchmetrics==0.11.4 lightning-utilities==0.9.0 filelock==4.1.0 typing-extensions==4.16.0 sympy==1.14.0 mpmath==1.3.0 networkx==3.4.2 jinja2==3.1.6 MarkupSafe==3.0.4 colorama==0.4.6 win32-setctime==1.2.1 PyYAML==6.0.4 cloudpickle==3.1.3 tqdm==4.70.1 packaging==26.4 fsspec==2026.9.0 aiohttp==3.14.5 aiohappyeyeballs==2.7.1 aiosignal==1.4.0 async-timeout==5.0.1 attrs==26.1.0 frozenlist==1.8.0 multidict==7.1.0 propcache==0.5.4 yarl==1.25.1 idna==3.20
```

The tests and `src/loftr/utils/supervision.py` also need `matplotlib` (3.10.9 here).

Inference only (no training packages). Different from upstream: Python 3.10 (3.8), opencv-python 4.8.1.78 (4.4.0.46), pytorch-lightning 1.9.5 (1.3.5), torchmetrics 0.11.4 (0.6.0). `pip check` finds no problems.

## Files (not in git)
- `weights/eloftr_outdoor.ckpt`: from the Drive folder linked in `README.md`, 192,797,577 bytes, SHA-256 `0af6291141c736e75e94b7f8aae4399b77c7731b3f08758212b2cfe370188878`.
- `data/msrs/raw/train/{vi,ir}/`: 00480D, 00683N, 01171N, 01219N, 01586D (`.png`) from MSRS commit `5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5`.

## Run
```powershell
.venv\Scripts\python.exe scripts\match_pairs.py
```

Writes 5 match images and `summary.json` to `dump/match_pairs/`. This is a setup check, not an evaluation (see `docs/protocol.md`).

## Checkpoint safety
`weights_only=True` rejects the official checkpoint because it contains a reference to Lightning's `ModelCheckpoint` class. `match_pairs.py` uses a short allowlist instead and refuses any other object. PyTorch 2.0.0 is also affected by CVE-2025-32434, so `weights_only=True` does not make untrusted checkpoints safe. Use this environment only for the official checkpoint. Use a separate one with PyTorch 2.6 or newer for any other checkpoint.

## XoFTR (zero-shot baseline)
- Code: clone github.com/OnderT/XoFTR next to this repo (`../XoFTR`, or pass `--xoftr-code`); used at commit `e0fbea4`. Nothing to install beyond this environment (einops 0.3.0, kornia 0.4.1, yacs, loguru are already in it).
- Weights: `weights/xoftr/weights_xoftr_640.ckpt` from the "Pretrained models weights" Drive folder in XoFTR's README, 44,486,099 bytes, SHA-256 `6e7f24e553f76746ef49061bf44c7d11252e56057470d1421bcd4e6506af3a67`. It loads through the same allowlist as the official ELoFTR checkpoint (tensors and containers only), with no missing or unexpected keys.
- XoFTR's code also lives in a top-level package called `src`. `eval_homography.py` loads only its model package and its default config, from their files and under other names, so our `src` is not shadowed.

```powershell
.venv\Scripts\python.exe scripts\eval_homography.py --method xoftr --ckpt weights\xoftr\weights_xoftr_640.ckpt --split val --limit 20 --n-boot 0
```

## RoMa (zero-shot baseline)
- Code: clone github.com/Parskatt/RoMa next to this repo (`../RoMa`, or pass `--roma-code`); used at commit `77f8d68`.
- Environment: RoMa needs torchvision, requests and loguru, which this environment does not have; installing them here could change the versions the other results were produced with. So RoMa runs in a separate venv that reads this one's packages through a `.pth` file and adds only those three:
  ```
  python -m venv ../.venv-roma
  echo <absolute path of .venv/Lib/site-packages> > ../.venv-roma/Lib/site-packages/eloftr_env.pth
  ../.venv-roma/Scripts/python -m pip install --no-deps torchvision==0.15.1+cu118 --index-url https://download.pytorch.org/whl/cu118
  ../.venv-roma/Scripts/python -m pip install requests loguru
  ```
- Weights: `weights/roma/roma_outdoor.pth` (github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth, 445,647,516 bytes, SHA-256 `c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba`) and `weights/roma/dinov2_vitl14_pretrain.pth` (dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth, 1,217,586,395 bytes, SHA-256 `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428`). MINIMA-RoMa is the same model with other weights: pass `weights/roma/minima_roma.pth` as `--ckpt` (github.com/LSXI7/storage/releases/download/MINIMA/minima_roma.pth, 445,638,463 bytes, SHA-256 `17f3923bd780e8f1450792706e0643f70c8864ad11bf5fd4f2b54714bac23538`).
- Settings: RoMa's own defaults (coarse 560 px, upsampled 864 px, FP16 autocast, certainty threshold 0.05, 10,000 balanced samples), grayscale inputs repeated to 3 channels, the torch seed reset before every pair, deterministic algorithms. RoMa's density estimate for balanced sampling (`romatch/utils/kde.py`) builds a 40,000 x 40,000 matrix that does not fit in 8 GB; `eval_homography.py` replaces it with the same computation in row blocks.
  ```
  ../.venv-roma/Scripts/python scripts/eval_homography.py --method roma --ckpt weights/roma/roma_outdoor.pth --split test
  ```

## Training
`scripts/train_homography.py` is a plain PyTorch loop (no Lightning) that fine-tunes on MSRS with homography supervision, in FP32, saving the unfused model. Convert the official checkpoint once:

```powershell
.venv\Scripts\python.exe scripts\convert_checkpoint.py weights\eloftr_outdoor.ckpt weights\eloftr_outdoor_state.pt
```

The converted file loads with `torch.load(..., weights_only=True)`. Short local check (5 pairs, batch 1):

```powershell
.venv\Scripts\python.exe scripts\train_homography.py --ckpt weights\eloftr_outdoor_state.pt --pairs pairs.txt --batch-size 1 --steps 20 --workers 0 --out dump\train_check
```

On this laptop: 0.34 s/iteration, 3.3 GB peak GPU memory, loss 1.60 to 1.17 over 20 steps. Full runs are on Colab. Each run writes `log.csv`, `run.json` (arguments and package versions), `last.pt` (resume point), `final_state.pt` and, with `--keep-every`, weights-only `step_XXXXX.pt` files to `--out`. Settings for full runs: `docs/protocol.md`.

## Pipeline demo
Two ways to show one case going through the whole pipeline, from the thermal window to the aligned result. Both draw from the model's real intermediate outputs.

Interactive page (local only, on 127.0.0.1): pick a scene, a stored case, your own window (drag its corners) or upload an aligned RGB-thermal pair (a random warp is drawn from a seed). The last step shows the outlines of the warm thermal parts on the RGB image before and after alignment, the estimated window next to the true one with the error at its corners, and a map of the error over the window. The browser can read each step aloud. Without a GPU it runs on the CPU, in about 2 s per case.

```powershell
.venv\Scripts\python.exe scripts\demo_server.py            # then open http://127.0.0.1:8765
```

Narrated video (Windows speech voice; needs `pip install imageio-ffmpeg` for the audio track, `--no-voice` for a silent video):

```powershell
.venv\Scripts\python.exe scripts\demo_pipeline.py --split val --name 00498D.png --warp 0 --out dump\demo\pipeline_00498D.mp4
```

Stage times shown in the demo are a median over a few runs with the GPU synchronised around each part, for illustration; the reported times come from `scripts/time_methods.py`.
