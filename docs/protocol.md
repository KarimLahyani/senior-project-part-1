# Evaluation protocol

Fixed protocol for every method. Any deviation goes in the run's note (`--note` of `scripts/eval_homography.py`), which ends up in `results/runs.csv`.

## Splits

We use MFNet's block split by MSRS frame ID (the number in the file name, e.g. `00881N.png` = frame 881). Each split is a set of contiguous ID ranges, so test frames come from different stretches of driving than training frames.

| Split | Frame IDs | Pairs | Day | Night |
|---|---|---|---|---|
| train | 1–497, 678–1001 | 730 | 368 | 362 |
| val | 498–677, 1002–1188, 1377–1401 | 344 | 163 | 181 |
| test | 1189–1376 (night), 1402–1606 (day) | 370 | 184 | 186 |
| official_test | MSRS's own `test/` folder | 361 | 179 | 182 |

Files: `data/msrs/splits/{train,val,test,official_test}.txt` and `day_night.csv` (columns `name`, `msrs_split` = MSRS folder the pair is in, `split` = our block split, `day_night`), made by `scripts/make_msrs_splits.py`. The blocks cover IDs 1–1606; MSRS has 1,444 pairs in that range (some MFNet frames were removed by the MSRS authors). Our splits mix pairs from MSRS's `train/` and `test/` folders.

**official_test is for zero-shot comparison only** (e.g. with numbers published on MSRS's own test set). Its 361 pairs are every 4th frame of the same drives as MSRS's train set, so a model fine-tuned on similar frames would look better than it is. 93 of its pairs are also in our block test; the other 268 are in our train or val. Never evaluate a model fine-tuned on our train split on official_test.

## Synthetic homographies

Image A = RGB, 640×480. Image B = the centred 320×224 window of the thermal image warped by a known homography H. RGB and thermal are aligned, so the ground-truth match of pixel p in A is H_0to1·p in B, with H_0to1 = C·H and C = [[1, 0, −160], [0, 1, −128], [0, 0, 1]] the shift that moves the window to the origin. The warps files store H; `MSRSHomographyDataset.homography()` gives H_0to1.

**Why the crop.** Warping into the full 640×480 canvas (`cv2.warpPerspective(thermal, H, (640, 480))`) leaves black areas where no thermal pixel lands, and their outline is the image of the frame under H. Our first fine-tuning run, trained and evaluated that way, learned to read H from the outline instead of matching RGB to thermal (see Black-border check under Evaluation: AUC@10 99.3 with the borders, 12.6 from the outline alone, 37.7–50.5 with the outline hidden). The 320×224 window lies inside the warped image for every warp in our ranges, so image B has no empty pixels at all. Its sides are multiples of 32, which ELoFTR needs (320×240 does not run). Measured over 20,000 sampled warps, the largest centred 4:3 window that fits covers at least 51% of the width, 78% in the median; 320×224 is 50% × 47%. The dataset checks every fixed warp against the window, and train resamples a warp that does not fit (none in 20,000 samples).

`--full-canvas` in `scripts/eval_homography.py` keeps the old full-canvas images, only to compare zero-shot methods with published numbers that use them.

Ranges follow XoFTR's homography benchmark (Tuzcuoğlu et al., CVPR 2024, §5.3): scale [0.8, 1.2], perspective [−0.15, +0.15], rotation [−15°, +15°]. XoFTR gives no definition of "perspective" and no translation range, and its repository has no homography-generation code (checked at commit `e0fbea4`). We therefore define the warp as follows.

All parameters are drawn independently and uniformly:

- s ~ U(0.8, 1.2), θ ~ U(−15°, 15°), p_x, p_y ~ U(−0.15, 0.15)
- c_x = (W − 1)/2, c_y = (H − 1)/2 (image centre; W = 640, H = 480)

```
T = [[1, 0, -c_x], [0, 1, -c_y], [0, 0, 1]]          # move origin to the image centre
P = [[1, 0, 0], [0, 1, 0], [p_x / c_x, p_y / c_y, 1]] # perspective
S = [[s cosθ, -s sinθ, 0], [s sinθ, s cosθ, 0], [0, 0, 1]]
H = T⁻¹ · S · P · T,   normalised so that H[2,2] = 1
```

So "perspective ±0.15" means: in centred coordinates normalised by the half-size (x/c_x, y/c_y ∈ [−1, 1]), the projective coefficients of the warp (the bottom row [p_x/c_x, p_y/c_y, 1]) are p_x and p_y, each in [−0.15, 0.15]. There is no translation.

**This is a stronger warp than "corner moves by at most 0.15".** At a corner (±1, ±1 in normalised coordinates) the projective denominator is 1 ± p_x ± p_y, which ranges from 0.7 to 1.3. Perspective alone can therefore move a corner by up to about 0.43 × the half-size (corner (−1, −1) with p_x = p_y = 0.15 goes to (−1.43, −1.43)), whereas a corner-displacement definition with the same ±0.15 caps it at 0.15 × the half-size. Compare against other papers' "±0.15" with this in mind.

Implementation: the homography sampler `sample_homography(rng, w, h)` in `scripts/match_pairs.py` (lines 22–32), with `rng = numpy.random.default_rng(seed)`; each call draws s, then θ, then (p_x, p_y). Training and the fixed val/test warps all use this same function.

## Seeds and reproducibility

| What | Seed | How |
|---|---|---|
| Splits | none | fixed frame-ID blocks (see Splits) |
| Test warps, `data/msrs/test_warps.json` | 0 | 5 per pair (1,850 test cases); `default_rng(0)`; pairs in sorted file-name order, 5 `sample_homography` calls per pair in a row |
| Official-test warps, `data/msrs/official_test_warps.json` | 0 | 5 per pair (1,805 cases); same rule, its own `default_rng(0)` |
| Val warps, `data/msrs/val_warps.json` | 0 | 1 per pair (344 cases); `default_rng(0)`, one call per pair in sorted file-name order |
| Train warps | run seed | a new H per sample; the generator is seeded from the run seed, recorded in the training run's `run.json` |

The warps files are made by `scripts/make_warps.py --split {test,official_test,val}`. In each file `H[name]` is a list of `n_warps` homographies. The two test files are seeded separately, so a pair that is in both gets different warps in each. `MSRSHomographyDataset` returns one item per (pair, warp), with `warp_id` = the index in that list.

Five warps per test pair make the test less dependent on one lucky or unlucky warp per image. The 5 warps of one pair share the same images, so they are not independent: bootstrap confidence intervals resample pairs (with all 5 of their warps), not single cases.

Day/night label = last letter of the MSRS file name (`D` or `N`). MSRS version: commit `5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5` of github.com/Linfeng-Tang/MSRS.

Size of the warp (5,000 samples, all three ranges together, 640×480): on average 89% of the RGB pixels land inside the warped thermal image, 69% in the worst sample. The perspective part alone moves a corner by 10% of the half-size on average, at most 43%.

Other definitions we considered and did not use: corner displacement of up to 0.15 × half the image size per corner (Kornia `RandomPerspective(distortion_scale)`, `kornia/augmentation/random_generator/_2d/perspective.py` lines 135–146, commit `ca13a9e`; SuperPoint `superpoint/models/homographies.py` lines 159–171, commit `1411bbd`).

## Evaluation

`scripts/eval_homography.py`, the same for every method.

- **Estimate:** matches → `cv2.findHomography(pts0, pts1, cv2.RANSAC, 3.0, maxIters=10000, confidence=0.99999)`, with `cv2.setRNGSeed(0)` before each call (OpenCV 4.8's RANSAC gives the same Ĥ for the same matches either way). Ĥ maps RGB pixels to image B, like H_0to1.
- **Corner error:** mean distance between the 4 corners (0, 0), (639, 0), (0, 479), (639, 479) of the RGB image mapped by Ĥ and by the true H_0to1. A failure (fewer than 4 matches, or no Ĥ from RANSAC) counts as ∞ and stays in every denominator.
- **AUC@t:** area under the recall-vs-corner-error curve from 0 to t px, divided by t, over all (pair, warp) cases. Same definition as DKM / glue-factory: recall is linear between the sorted errors, integrated with the trapezoid rule. Reported at 3, 5, 10 and 20 px. Check: errors {0, 0, ∞, ∞} give 0.5 at every t.
- **Also reported:** success@3/5/10 px (share of cases with corner error ≤ t), median corner error (∞ counts), the number of cases with an Ĥ and their mean error, mean number of matches, mean RANSAC inlier ratio (over the cases with at least 4 matches, where RANSAC runs). Overall, day and night.
- **95% CIs:** bootstrap over pairs, B = 10,000, seed 0. The warps of a sampled pair stay together. `--compare a.csv b.csv` gives a paired bootstrap of the AUC difference between two methods on the same cases.
- **Methods:** `identity` (Ĥ = I), `sift` (OpenCV SIFT, brute force, ratio test 0.8, CPU), `eloftr` (full model, default inference config, RepVGG fused; `--ckpt` takes the official `.ckpt` or a state_dict `.pt`). Weights and inputs are FP32, but upstream's inference path runs the fine-matching correlation under FP16 autocast (`src/loftr/utils/fine_matching.py`); we keep that as upstream has it. ELoFTR runs with deterministic CUDA kernels (`torch.use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`): without them, reruns on the same pair differed by several px of corner error. With them, two val runs give identical rows on the same GPU, at no measurable cost in speed; other GPUs can still give slightly different numbers. Another method is added as a matcher in `MATCHERS`: a function from two uint8 grayscale images to two arrays of matched points.
- **Time:** `ms_match` is the matcher time of one pass per case, for reference only. Reported runtimes follow the timing protocol, not this number.

Outputs go to `dump/eval/<method>_<split>[_full][_<tag>]/` (or `--out`) (`_full` with `--full-canvas`): `per_warp.csv` (one row per case) and `summary.json` (settings and metrics; strict JSON, with `null` for infinite or undefined values).

```
python scripts/eval_homography.py --method sift --split val
python scripts/eval_homography.py --method eloftr --ckpt weights/eloftr_outdoor.ckpt --split val --tag official
```

Pipeline check: with the thermal image replaced by the warped RGB image (first 40 val pairs), SIFT gets AUC@10 96.1 and official ELoFTR 92.0 with the 320×224 window (98.6 and 97.0 on the full canvas), so near-zero cross-modal scores come from the matchers, not from the evaluation.

**Black-border check** (full canvas, before the window was introduced). Warping into the full 640×480 canvas leaves black areas where no thermal pixel lands, and their outline is the image frame mapped by H. `scripts/check_border_shortcut.py` tests whether a matcher reads H from that outline instead of matching RGB to thermal: same val warps and metric, with the warped image replaced by a gray image warped the same way (outline only, no thermal content), by the thermal image warped with reflected borders (content, no outline), or with the empty areas filled with noise. Val AUC@10 / median corner error, 344 pairs:

| Warped image | First fine-tuning run (val-best step 4758) | Official ELoFTR |
|---|---|---|
| black borders (the old full-canvas evaluation) | 99.26 / 0.06 px | 1.72 / 26.20 px |
| gray, outline only | 12.57 / 32.27 px | 0.00 / ∞ |
| reflected borders | 37.72 / 21.86 px | 2.38 / 26.46 px |
| noise in the empty areas | 50.47 / 3.15 px | 2.00 / 27.06 px |

Official ELoFTR does not use the outline: it finds no matches on the gray image and scores the same on all three thermal versions. The fine-tuned model does: it gets 12.6 from the outline alone and loses about half its score when the outline is hidden, so its 99.3 is mostly the outline, not cross-modal matching. Training and evaluating on full-canvas warps rewards this shortcut.

```
python scripts/check_border_shortcut.py --ckpt weights/eloftr_outdoor.ckpt weights/r1/step_04758.pt
```

## Results

Every reported number comes from a run folder `results/<run>/`: the evaluation's `summary.json` (all metrics, day/night, CIs, settings, git commit, device) and `per_warp.csv`, written with `--out results/<run>`; for a fine-tuned checkpoint also the training run's `run.json`. `scripts/collect_results.py` builds `results/runs.csv` from them, one row per run with the headline numbers (AUC in %, median corner error in px). It is not edited by hand.

```
python scripts/eval_homography.py --method sift --split val --out results/sift_val
python scripts/collect_results.py
```

## Fine-tuning

Settings for every fine-tuning run (`scripts/train_homography.py`). Anything changed for a run goes in the note of its evaluation (see Results).

| Setting | Value | Why |
|---|---|---|
| Start | official `eloftr_outdoor.ckpt`, converted with `scripts/convert_checkpoint.py` | load checked: no missing or unexpected keys |
| Model | `configs/loftr/eloftr_full.py`, NPE `[832, 832, 832, 832]`, unfused (no `reparameter`) | same as inference with the official weights |
| Data | block train split (730 pairs), a new random H per sample; RGB 640×480, thermal the 320×224 window | no black borders (see Synthetic homographies) |
| Batch | 4 | 11.9 GB peak on a 15 GB T4 (smoke test, full canvas; less with the window) |
| Precision | FP32 | fits in memory; avoids fp16 attention problems on T4 |
| Optimiser | AdamW, weight decay 0.1 (`TRAINER.ADAMW_DECAY`) | upstream config |
| Learning rate | 5e-4 = 8e-3 × 4 / 64 | upstream rule for scaling by batch size |
| Warm-up | 200 steps, linear from 0.1 × LR | upstream's rule gives 30,000 steps at batch 4, longer than the run |
| Length | 5,490 steps = 30 epochs of 183 steps | same number of epochs as the paper |
| LR schedule | halve at epochs 8, 12, 16, 20, 24 (steps 1464, 2196, 2928, 3660, 4392) | upstream milestones, counted in our epochs |
| Checkpoints | weights every 366 steps (2 epochs) plus the final step (`step_XXXXX.pt`) | the checkpoint is chosen on val |
| Checkpoint choice | highest AUC@10 px on block val (344 pairs, 1 warp each), same matcher settings as the test; ties go to the earlier step | the test split is used once, for the chosen checkpoint |

Command (Colab, writes to the Drive folder `runs/r1`):

```
python scripts/train_homography.py --ckpt eloftr_outdoor_state.pt --seed 1 --batch-size 4 --steps 5490 --warmup 200 --milestones 1464 2196 2928 3660 4392 --log-every 50 --save-every 183 --keep-every 366 --out runs/r1
```
