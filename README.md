# RGB–thermal image registration with EfficientLoFTR

Fine-tuning [EfficientLoFTR](https://github.com/zju3dv/EfficientLoFTR/tree/ffd4a46) (ELoFTR) to align thermal images with RGB images of road scenes, by day and by night.

Given an RGB image and a displaced, distorted thermal view of the same scene, the model finds matching points between the two, and a robust estimator turns them into the homography that aligns them. The matcher is fine-tuned on 730 aligned image pairs from [MSRS](https://github.com/Linfeng-Tang/MSRS), with random homographies as ground truth, so no manual labels are needed.

![Overview: a thermal window is warped by a known homography H, EfficientLoFTR matches it with the RGB image, and a robust estimator computes the homography that aligns them](assets/pipeline.png)

*Overview on one test case, with the matches and the result of the fine-tuned model. Images from MSRS.*

**Contents:** [Results](#results) · [Setup](#setup) · [Usage](#usage) · [Evaluation protocol](#evaluation-protocol) · [Repository layout](#repository-layout) · [Limitations](#limitations) · [Licence and credits](#licence-and-credits)

## Results

Test set: 370 image pairs, each with 5 random homographies (1,850 cases), from stretches of driving that were not used for training. Every method gets the same cases and the same estimator settings, which were fixed before the test was run (see [Evaluation protocol](#evaluation-protocol)).

| Method | AUC@10 ↑ | AUC@10 day | AUC@10 night | Success@10 ↑ | Median error ↓ | Time per pair ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SIFT (CPU) | 0.00 | 0.00 | 0.00 | 0.0% | 434.2 px | 51 ms |
| EfficientLoFTR, official weights | 0.08 | 0.16 | 0.06 | 0.4% | 116.1 px | 67 ms |
| MINIMA-EfficientLoFTR | 0.16 | 0.21 | 0.16 | 0.8% | 38.7 px | 79 ms |
| XoFTR | 0.26 | 0.45 | 0.14 | 2.2% | 33.3 px | 98 ms |
| RoMa\* | 0.15 | 0.22 | 0.13 | 1.6% | 26.9 px | 3,988 ms |
| MINIMA-RoMa\* | 0.50 | 0.69 | 0.36 | 4.2% | 18.4 px | 4,094 ms |
| **Fine-tuned** (`r3`) | 45.46 ± 2.22 | 52.06 | 38.99 | 79.2% | 4.65 px | 96–100 ms |
| **Fine-tuned + tone augmentation** (`r5`) | **52.24 ± 1.37** | **56.90** | **47.68** | **85.0%** | **3.85 px** | 84–102 ms |

- **Error** is the mean distance between the four RGB image corners mapped by the estimated and by the true homography. **AUC@10** is the area under the recall curve of this error up to 10 px, scaled to 0–100. **Success@10** is the share of cases with an error of at most 10 px. A failed estimate counts as an infinite error.
- The first six rows are zero-shot: released weights (or none), no fine-tuning. Fine-tuned rows are means over 3 training seeds (± standard deviation). \*RoMa and MINIMA-RoMa were added after the test plan had been fixed, with the same settings.
- **Time** is the median end-to-end time (matching and homography estimation) on an RTX 3060 Laptop GPU; for the fine-tuned models, the range over the seeds. RoMa and MINIMA-RoMa are the same network; they do not fit fully in this GPU's 6 GB, and their times vary by up to about 1 s between runs.
- `r5` adds random contrast, brightness and gamma to the training images. Adding blur and noise as well (`r4`) made the model much worse: 12.66 AUC@10 on validation, against 41.95 for `r3` (seed 1).

![Three typical test cases: inliers of the official weights and of the fine-tuned model, and outlines of the warm thermal areas before and after alignment](assets/examples.png)

*Three typical test cases (error close to the median). (a), (b) Inliers of the official weights and of `r5`. (c), (d) Outlines of the warm thermal areas on the RGB image before and after alignment with `r5`. Images from MSRS.*

<p align="center"><img src="assets/speed_accuracy.png" width="640" alt="AUC@10 against time per pair: only the two fine-tuned models are both accurate and fast"></p>

**The size of the gap depends on a camera offset.** The two MSRS cameras have a fixed offset of about 3 px, which the fine-tuned models learn and the other methods cannot know. With a reference corrected for it (first homography of each pair, 370 cases), `r5` registers 43.4% of the cases within 10 px and MINIMA-RoMa 28.4%, and their AUC@10 is similar (8.2 and 9.3; [details](docs/msrs_alignment.md#3-what-it-means-for-our-evaluation)).

**On another dataset the fine-tuning does not carry over.** On [RoadScene](https://github.com/hanna-xu/RoadScene) (221 pairs, 1,105 cases, never used for training), `r5` scores an AUC@10 of 0.31 ± 0.03, below the official weights it started from (2.80). MINIMA-RoMa is the best method there (10.69), ahead of XoFTR (8.16) and RoMa (5.76), although it takes about 4 s per pair. The RoadScene pairs are themselves misaligned by about 3 px, which lowers every score there but does not explain the failure of `r5`. The gains above hold for unseen MSRS recordings, not for RGB-thermal images in general ([details](docs/results.md#roadscene-second-dataset)).

More: [per-seed results, confidence intervals and the day/night breakdown](docs/results.md), [all runs in one table](results/runs.csv), [timing files](results/timing).

## Setup

Tested on Windows 11 with Python 3.10, PyTorch 2.0.0 (CUDA 11.8) and an RTX 3060 Laptop GPU (6 GB).

1. **Code**

   ```shell
   git clone https://github.com/KarimLahyani/senior-project-part-1.git
   cd senior-project-part-1
   ```

2. **Environment.** Follow [docs/setup.md](docs/setup.md), which lists the exact package versions and the extra steps for the XoFTR and RoMa baselines. Then activate it (`.venv\Scripts\Activate.ps1`) and add the packages for training and tests; the commands below assume this.

   ```shell
   python -m pip install matplotlib==3.10.9 pytest
   ```

3. **Data.** Get [MSRS](https://github.com/Linfeng-Tang/MSRS) (commit `5fa66e3`) and copy its `train/` and `test/` folders into `data/msrs/raw/`; `vi` is RGB and `ir` is thermal. The splits and the test homographies are already in the repository.

   ```
   data/msrs/raw/
   ├── train/{vi,ir}/*.png
   └── test/{vi,ir}/*.png
   ```

4. **Weights.** Download `eloftr_outdoor.ckpt` from the [EfficientLoFTR authors' Drive folder](https://drive.google.com/drive/folders/1GOw6iVqsB-f1vmG6rNmdCcgwfB4VZ7_Q?usp=sharing) into `weights/`. Our fine-tuned weights (`r5`, one file per seed) are in the [release `r5-weights`](https://github.com/KarimLahyani/senior-project-part-1/releases/tag/r5-weights); the demo uses `step_02928.pt` in `weights/r5/`. You can also [train your own](#fine-tune), with results that vary slightly between seeds and GPUs.

To check the installation, run the tests, then a short evaluation that needs the data but no weights and no GPU:

```shell
python -m pytest tests
python scripts/eval_homography.py --method sift --split val --limit 20 --n-boot 0
```

## Usage

### Evaluate

```shell
# official EfficientLoFTR on the validation split
python scripts/eval_homography.py --method eloftr --ckpt weights/eloftr_outdoor.ckpt --split val

# paired comparison of two stored runs (r5 against r3, seed 1); needs no data, weights or GPU
python scripts/eval_homography.py --compare results/eloftr_r3_test_4corner/per_warp.csv results/eloftr_r5_test_4corner/per_warp.csv
```

Each evaluation writes `per_warp.csv` (one row per case) and `summary.json` (metrics, settings, commit and device) to `dump/eval/`, or to the folder given with `--out`. The other methods are `identity`, `xoftr` and `roma`. MINIMA uses `--method eloftr` with its `minima_eloftr.ckpt`, converted as below.

### Fine-tune

Convert the official checkpoint once, then train. This is the `r5` setup; leave out `--augment tone` for `r3`, and use `--seed 2` or `3` for the other seeds.

```shell
python scripts/convert_checkpoint.py weights/eloftr_outdoor.ckpt weights/eloftr_outdoor_state.pt

python scripts/train_homography.py --ckpt weights/eloftr_outdoor_state.pt --out dump/r5 --augment tone --seed 1 --batch-size 4 --steps 5490 --warmup 200 --milestones 1464 2196 2928 3660 4392 --log-every 50 --save-every 183 --keep-every 366

# pick the best checkpoint on the validation split (written to dump/select_r5/chosen.json), then test it
python scripts/select_checkpoint.py --ckpt-dir dump/r5
python scripts/eval_homography.py --method eloftr --ckpt dump/r5/step_02928.pt --split test   # use the chosen step
```

Batch size 4 needs about 8 GB of GPU memory; we trained on Google Colab with the notebooks in [colab/](colab). Running the training command again resumes from the last saved state.

### Demo

```shell
python scripts/demo_server.py   # then open http://127.0.0.1:8765
```

A local web page that shows one case going through every step, from the thermal window to the aligned result, drawn from the model's real intermediate outputs. Pick a stored case, drag the corners of the thermal window to make your own, or upload an aligned RGB–thermal pair. The page offers every weight file given with `--ckpt`; the default is our `r5` weights and the official ones, and files that are missing are skipped. With the official weights, expect most cases to fail. [docs/setup.md](docs/setup.md#pipeline-demo) also covers the narrated video version.

## Evaluation protocol

Two problems can make results look better than they are, so the protocol was built to rule them out:

- **Overlapping splits.** MSRS's official test set is every fourth frame of the same recordings as its training set. We use [MFNet](https://www.mi.t.u-tokyo.ac.jp/static/projects/mil_multispectral/)'s split into separate blocks of driving instead, and run only zero-shot methods on the official test set.
- **Shortcuts in synthetic homographies.** In a first version, the black border of the warped image gave the homography away: a model scored an AUC@10 of 99.3 on validation, and still 12.6 when the thermal content was removed. In a second version, the thermal window was always centred, and the model learned where matches usually are.

In the final protocol, the matcher sees a 384×256 thermal window taken from a random position, with each corner moved at random, against the full 640×480 RGB image. When the window is replaced by plain gray, noise or another scene, the fine-tuned models score 0.00.

| Split | Pairs | Day / night | Warps per pair | Used for |
|---|---:|---:|---:|---|
| `train` | 730 | 368 / 362 | new ones at every step | fine-tuning |
| `val` | 344 | 163 / 181 | 3 | choosing checkpoints and settings |
| `test` | 370 | 184 / 186 | 5 | final results |
| `official_test` | 361 | 179 / 182 | 5 | zero-shot methods only |
| `roadscene` | 221 | no labels | 5 | check on a second dataset |

Details: [protocol](docs/protocol.md) · [split leakage](docs/split_leakage.md) · [alignment of the MSRS cameras](docs/msrs_alignment.md)

## Repository layout

| Path | Content |
|---|---|
| [`scripts/`](scripts) | evaluation, training, timing, checks, data preparation and demos |
| [`src/`](src) | EfficientLoFTR's model and training code, with homography supervision and the MSRS dataset added |
| [`data/msrs/`](data/msrs), [`data/roadscene/`](data/roadscene) | split files, stored homographies and, for MSRS, day/night labels |
| [`results/`](results) | one folder per evaluation run, `runs.csv`, the timing files and the checks of the image offsets and of modified inputs |
| [`docs/`](docs) | setup, protocol, results and data analysis |
| [`colab/`](colab) | training notebooks |
| [`tests/`](tests) | unit tests for the warps, the supervision, the dataset and the metrics |

The other files come from upstream. For the original project, including its training on MegaDepth and its tests on ScanNet and MegaDepth, see the [upstream README](https://github.com/zju3dv/EfficientLoFTR/blob/ffd4a46/README.md).

## Limitations

- The homographies are synthetic. They measure how well a known distortion of an aligned pair is recovered, not the correction of real camera drift, and a homography cannot model the parallax of nearby objects.
- The model was trained on one dataset and one camera rig, and it fails on RoadScene, the only other dataset tested.
- The two MSRS cameras have a fixed offset of about 3 px. The fine-tuned models learn it and the other methods cannot know it, so part of the gap in the results table comes from the dataset ([details](docs/msrs_alignment.md#3-what-it-means-for-our-evaluation)).
- Times were measured on a laptop GPU, not on embedded hardware.

## Licence and credits

The code is based on EfficientLoFTR at commit [`ffd4a46`](https://github.com/zju3dv/EfficientLoFTR/tree/ffd4a46) and is released under the same [Apache 2.0 licence](LICENSE). Upstream files that were changed say so in a comment. The datasets (apart from the MSRS example images in the figures) and the pretrained weights of other authors are not included; their terms apply. Our `r5` weights were fine-tuned from the official EfficientLoFTR weights on MSRS.

We thank the authors of [EfficientLoFTR](https://github.com/zju3dv/EfficientLoFTR), [MSRS](https://github.com/Linfeng-Tang/MSRS) and MFNet, on which it is built, [MINIMA](https://github.com/LSXI7/MINIMA), [XoFTR](https://github.com/OnderT/XoFTR) and [RoMa](https://github.com/Parskatt/RoMa) for their code, weights and data, and the authors of [RoadScene](https://github.com/hanna-xu/RoadScene) (Xu et al., *U2Fusion*, IEEE TPAMI, 2020) for the second test set. If you use this repository, please cite EfficientLoFTR and MSRS:

```bibtex
@inproceedings{wang2024eloftr,
  title={{Efficient LoFTR}: Semi-Dense Local Feature Matching with Sparse-Like Speed},
  author={Wang, Yifan and He, Xingyi and Peng, Sida and Tan, Dongli and Zhou, Xiaowei},
  booktitle={CVPR},
  year={2024}
}

@article{tang2022piafusion,
  title={{PIAFusion}: A progressive infrared and visible image fusion network based on illumination aware},
  author={Tang, Linfeng and Yuan, Jiteng and Zhang, Hao and Jiang, Xingyu and Ma, Jiayi},
  journal={Information Fusion},
  volume={83--84},
  pages={79--92},
  year={2022}
}
```
