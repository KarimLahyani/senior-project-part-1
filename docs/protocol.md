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

Image A = RGB, 640×480. Image B = a 384×256 window of the thermal image, warped by a known homography H_0to1 that maps pixel p of A to H_0to1·p in B (RGB and thermal are aligned, so this is the ground-truth match).

**Warp (4-corner perturbation, DeTone et al., "Deep Image Homography Estimation", 2016).** For each case:

1. The window's top-left corner (x₀, y₀) is drawn uniformly in [m, 640 − 384 − m] × [m, 480 − 256 − m], with margin m = 66 px.
2. Each of the window's 4 corners (x₀, y₀), (x₀+383, y₀), (x₀+383, y₀+255), (x₀, y₀+255) moves by δx, δy ~ U(−ρ, ρ), independently.
3. H_0to1 maps the 4 moved corners onto the window's corners (0, 0), (383, 0), (383, 255), (0, 255); image B = `cv2.warpPerspective(thermal, H_0to1, (384, 256))`.
4. If H_0to1 brings an RGB image corner close to the line it sends to infinity, steps 1–3 are drawn again. Rule: each of the 4 RGB image corners has w ≥ 0.2 under H_0to1 (w = the homogeneous coordinate before division, scaled to 1 at the mean of the 4 moved corners, in RGB pixels). w is proportional to the signed distance from that line, so every RGB corner stays on the window's side of it and at least 1/5 as far from it as the mean of the moved corners.

Training uses ρ = 64 (a new warp per sample), the stored val/test warps ρ = 48. Both use the same window positions: the margin is set by ρ = 64 (+2 px for interpolation), so evaluation never sees a translation that training did not cover. The moved corners stay at least 2 px inside the image, so image B never has empty pixels.

| | Window | Window position (translation) | Corner move | Scale | Rotation (p90) |
|---|---|---|---|---|---|
| train | 384×256 (32% of the RGB image) | ±62 × ±46 px | ρ = 64: median 49 px, max 79 px | 0.72–1.28 | 7.7° |
| val / test | 384×256 | ±62 × ±46 px | ρ = 48: median 37 px, max 59 px | 0.79–1.21 | 5.7° |

20,000 samples per ρ, with step 4. Corner move = mean distance the 4 window corners move. Scale and rotation of the similarity transform closest (least squares) to the map from the window's corners to the moved corners. ρ = 48 matches the typical size of XoFTR's warps used before (median 37 px at the corners of a 320×224 centred window; see How we got here). In 100,000 samples per ρ, no moved quadrilateral left the image or stopped being convex (5,000 per ρ are checked in `tests/test_msrs_data.py`).

**Why step 4.** The corner error is measured at the RGB image corners, which lie well outside the window. A strong perspective warp of the window can put an RGB corner near the line H_0to1 sends to infinity, or beyond it: that corner then maps thousands of pixels away, or to the wrong side, and its error says nothing about the match. Without step 4, 1.7% of ρ = 64 warps have an RGB corner beyond the line. The rule redraws 5.4% of ρ = 64 warps and 0.38% of ρ = 48 warps; the farthest mapped RGB corner is then about 2,500 px (p99 1,600 px at ρ = 64, 1,200 px at ρ = 48).

Implementation: `sample_corner_warp(rng, rho)` in `src/datasets/msrs_homography.py`, with `rng = numpy.random.default_rng(seed)`; each draw takes x₀, then y₀, then the 8 corner moves (corner by corner, x before y), repeated until step 4 passes. H_0to1 is solved exactly from the 4 point pairs in float64 (`homography_from_points`), with the moved corners centred on their mean, and scaled so that their mean maps with w = 1: the window is then on the w > 0 side, which the training supervision keeps.

### How we got here

**First protocol: full canvas.** Image B was the whole thermal image warped into the 640×480 canvas, with H from XoFTR's ranges (scale [0.8, 1.2], rotation [−15°, 15°], perspective [−0.15, 0.15], no translation; `sample_homography` in `scripts/match_pairs.py`). That leaves black areas where no thermal pixel lands, and their outline is the image frame mapped by H. Our first fine-tuning run learned to read H from the outline instead of matching RGB to thermal (Black-border check under Evaluation: AUC@10 99.3 with the borders, 12.6 from the outline alone, 37.7–50.5 with the outline hidden).

**Second protocol: centred window.** To remove the outline, image B became the centred 320×224 window of the warped image, which lies inside it for every warp in those ranges. The second fine-tuning run (r2) reached AUC@10 42.95 on val (plain RANSAC 3 px, ELoFTR's coarse threshold 0.2), against 0.15 for official ELoFTR.

**Position check.** XoFTR's warps have no translation and rotate and scale about the image centre, and the window was always centred, so the RGB centre always landed on the window centre, in training and evaluation alike. Moving the window d px in a random direction (same val pairs, same warps, all 344 pairs; coarse threshold 0.05, 2 px), r2 scored:

| Window shift d (px) | 0 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| AUC@10, RANSAC with local optimisation | 55.3 | 51.9 | 47.4 | 36.1 | 14.0 | 1.3 |
| AUC@10, plain RANSAC | 46.3 | 46.8 | 41.3 | 28.9 | 13.2 | 0.8 |

A 16 px shift changes about 5% of the window's content but costs about 20 points, so the drop comes from the position, not from harder content: r2 learned where matches usually are under that warp distribution. A real RGB–thermal camera pair always has some offset, so the centred window overstates what the model can do.

**Why this warp.** Adding translation to the global warp and keeping a fixed centred window forces one window to fit the worst warp of all: with XoFTR's ranges and ±32 px translation, the largest such window is 256×160 (13% of the image), ±64 px gives 192×96 (6%). Taking the largest window that fits each warp instead makes the window size depend on the warp (a mild warp gives a large window), which hands the model a hint about H and gives mild warps more matches and a smaller corner-error lever arm. The 4-corner warp avoids both: the window has one fixed size, its position is independent of its deformation, and it covers rotation, scale, perspective and translation together.

The first two protocols' code is in the git history (commits before the 4-corner warp); `scripts/check_border_shortcut.py` regenerates the first protocol's val warps to reproduce its table.

## Seeds and reproducibility

| What | Seed | How |
|---|---|---|
| Splits | none | fixed frame-ID blocks (see Splits) |
| Test warps, `data/msrs/test_warps.json` | 0 | 5 per pair (1,850 cases), ρ = 48; `default_rng(0)`; pairs in sorted file-name order, 5 `sample_corner_warp` calls per pair in a row |
| Official-test warps, `data/msrs/official_test_warps.json` | 1 | 5 per pair (1,805 cases); same rule, `default_rng(1)` |
| Val warps, `data/msrs/val_warps.json` | 2 | 3 per pair (1,032 cases); same rule, `default_rng(2)` |
| Train warps | run seed | a new warp per sample, ρ = 64; the generator is seeded from the run seed, recorded in the training run's `run.json` |

The warps files are made by `scripts/make_warps.py --split {test,official_test,val}`. In each file, for every pair, `H[name]`, `origin[name]` (window top-left corner) and `corners[name]` (the 4 moved corners) are lists of `n_warps` entries; `crop_wh`, `rho`, `margin` and `min_corner_w` record the settings. `MSRSHomographyDataset` returns one item per (pair, warp), with `warp_id` = the index in those lists, and refuses a warps file made for another window size.

Several warps per pair make the result less dependent on one lucky or unlucky warp per image. Val has 3 per pair: with the second protocol, 5 warps per val pair changed r2's AUC@10 by 0.2 points (42.77 vs 42.95), so 3 is enough to steady the checkpoint choice. The warps of one pair share the same images, so they are not independent: bootstrap confidence intervals resample pairs (with all their warps), not single cases.

Day/night label = last letter of the MSRS file name (`D` or `N`). MSRS version: commit `5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5` of github.com/Linfeng-Tang/MSRS.

## Evaluation

`scripts/eval_homography.py`, the same for every method.

- **Estimate:** matches → `cv2.findHomography(pts0, pts1, cv2.USAC_ACCURATE, 2.0, maxIters=10000, confidence=0.99999)`, with `cv2.setRNGSeed(0)` before each call. `USAC_ACCURATE` is OpenCV's RANSAC with local optimisation: each new best Ĥ is refitted on the matches that agree with it (LO-RANSAC, Chum et al. 2003). ELoFTR keeps coarse matches with confidence above 0.05 (upstream default 0.2). Ĥ maps RGB pixels to image B, like H_0to1. Plain RANSAC is also reported for the main results (`--estimator ransac --reproj 3 --coarse-thr 0.2`, the earlier settings).
- **How these settings were chosen:** on the second protocol's val split, with r2's matches cached once at threshold 0.01 and filtered afterwards (60 combinations: threshold 0.01–0.5 × plain RANSAC or USAC_MAGSAC × 1–8 px, then `USAC_ACCURATE` at 1.5/2/3 px). Against the earlier 0.2 / RANSAC 3 px (AUC@10 42.95): threshold 0.05 + RANSAC 2 px gave 46.34 (paired gain +3.4, 95% CI [+0.4, +6.4]); `USAC_ACCURATE` 2 px gave 55.28 (+12.3 [+9.6, +15.2]); USAC_MAGSAC was worse in every setting. On 5 fresh warps per val pair the gains held (+3.8 and +13.2). Thresholds of 5 px and more collapsed (about 20 AUC@10): the matches cover only the window, and a loose threshold accepts an Ĥ that fits them but extrapolates badly to the RGB corners. On the current protocol's val, they still beat plain RANSAC 3 px with threshold 0.2 (AUC@10: r2 1.67 vs 1.20, official ELoFTR 0.07 vs 0.06).
- **Fixed from here on:** threshold 0.05 and `USAC_ACCURATE` 2 px are used for every later run and every method, fine-tuned checkpoints and baselines alike. They are not re-tuned or cross-validated per model, so all results stay comparable.
- **Corner error:** mean distance between the 4 corners (0, 0), (639, 0), (0, 479), (639, 479) of the RGB image mapped by Ĥ and by the true H_0to1. A failure (fewer than 4 matches, or no Ĥ from RANSAC) counts as ∞ and stays in every denominator. This is the headline metric.
- **Window error:** the same at the 4 corners of image B, where the two images overlap: the RGB points that land on them under H_0to1, mapped by Ĥ. The corner error extrapolates to RGB corners far outside the window (more so when the window sits near an edge); the window error does not. Reported as AUC and median next to the corner error (`window` in `summary.json`, `window_auc10` in `runs.csv`).
- **AUC@t:** area under the recall-vs-corner-error curve from 0 to t px, divided by t, over all (pair, warp) cases. Same definition as DKM / glue-factory: recall is linear between the sorted errors, integrated with the trapezoid rule. Reported at 3, 5, 10 and 20 px. Check: errors {0, 0, ∞, ∞} give 0.5 at every t.
- **Also reported:** success@3/5/10 px (share of cases with corner error ≤ t), median corner error (∞ counts), the number of cases with an Ĥ and their mean error, mean number of matches, mean RANSAC inlier ratio (over the cases with at least 4 matches, where RANSAC runs). Overall, day and night. `per_warp.csv` also has `window_offset`, the distance of the window centre from the image centre.
- **95% CIs:** bootstrap over pairs, B = 10,000, seed 0. The warps of a sampled pair stay together. `--compare a.csv b.csv` gives a paired bootstrap of the AUC difference between two methods on the same cases.
- **Methods:** `identity` (Ĥ = I), `sift` (OpenCV SIFT, brute force, ratio test 0.8, CPU), `eloftr` (full model, default inference config except the coarse threshold, RepVGG fused; `--ckpt` takes the official `.ckpt` or a state_dict `.pt`). Weights and inputs are FP32, but upstream's inference path runs the fine-matching correlation under FP16 autocast (`src/loftr/utils/fine_matching.py`); we keep that as upstream has it. ELoFTR runs with deterministic CUDA kernels (`torch.use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`): without them, reruns on the same pair differed by several px of corner error. With them, two val runs give identical rows on the same GPU, at no measurable cost in speed; other GPUs can still give slightly different numbers. Another method is added as a matcher in `MATCHERS`: a function from two uint8 grayscale images to two arrays of matched points.
- **Time:** `ms_match` is the matcher time of one pass per case, for reference only. Reported runtimes follow the timing protocol, not this number.

Outputs go to `dump/eval/<method>_<split>[_full][_<tag>]/` (or `--out`) (`_full` with `--full-canvas`, which warps into the full 640×480 canvas with black borders, the window placed at its position; only for comparing zero-shot methods with published full-canvas numbers): `per_warp.csv` (one row per case) and `summary.json` (settings, warps file settings and metrics; strict JSON, with `null` for infinite or undefined values).

```
python scripts/eval_homography.py --method sift --split val
python scripts/eval_homography.py --method eloftr --ckpt weights/eloftr_outdoor.ckpt --split val --tag official
```

Pipeline check (second protocol): with the thermal image replaced by the warped RGB image (first 40 val pairs), SIFT gets AUC@10 96.1 and official ELoFTR 92.0 with the 320×224 window (98.6 and 97.0 on the full canvas), so near-zero cross-modal scores come from the matchers, not from the evaluation.

**Shortcut checks** (current protocol). `scripts/check_shortcuts.py` tests whether a model scores without matching RGB to thermal: same val warps, windows, matcher and RANSAC, with image B replaced by a constant gray window, a window of noise, or the window cut from another scene's thermal image; plus Ĥ = the undeformed window at the centre of its position range, without matching. A model that matches scores about 0 on all four. It also gives AUC@10 by the distance of the window centre from the image centre, from `per_warp.csv` files: a model that learned where matches usually are does better near the centre.

Results on val (AUC@10; r3 = the third fine-tuning run, val-best step 3294; r4 = r3 + photometric augmentation, val-best step 5490; r5 = r4 without blur and noise, val-best step 2928):

| Image B / window position | Official ELoFTR | r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|
| real thermal window | 0.07 | 1.67 | 41.95 | 12.66 | 48.55 |
| gray | 0.00 | | 0.00 | 0.00 | 0.00 |
| noise | 0.00 | | 0.00 | 0.00 | 0.00 |
| another scene's window | 0.00 | | 0.00 | 0.00 | 0.00 |
| window centre 0–25 px from the image centre (158 cases) | 0.33 | 4.45 | 43.63 | 14.01 | 51.98 |
| 25–50 px (501) | 0.00 | 1.65 | 44.07 | 14.18 | 50.89 |
| 50 px and more (373) | 0.16 | 0.77 | 38.65 | 10.30 | 44.20 |

Ĥ = the undeformed window without matching scores 0.00. r3 scores 0 without real thermal content, and unlike r2 its score does not peak when the window is near the centre; the lower score at 50 px and more matches the longer extrapolation from the window to the RGB corners there (window error, see Metrics). r2 does better near the centre. Day / night AUC@10 for r3: 46.87 / 37.60; median corner error 5.12 px; with plain RANSAC 3 px and threshold 0.2, 23.89.

r4 passes the same checks but scores far lower than r3, at every one of its 15 checkpoints (best 12.66, at the last step; 95% CI 11.1–14.2; day / night 15.94 / 9.79; median corner error 14.59 px; window AUC@10 41.52 against 70.56; with plain RANSAC 3 px and threshold 0.2, 5.83). It finds about as many matches (830 against 880 for r3) but places them less precisely: AUC@3 0.54 against 8.06. In training its fine-level loss stayed about 4 times r3's from the first few hundred steps, its coarse loss about 1.8 times. The likely cause is blur and noise, which remove the detail the fine stage relies on; r5 tests this by dropping them and keeping r4's other changes (see Fine-tuning).

r5 passes the same checks and scores above r3, at 14 of its 15 checkpoints (best 48.55, at step 2928; 95% CI 46.2–51.0; AUC@3 11.62 against 8.06; day / night 53.16 / 44.48; median corner error 4.10 px; window AUC@10 74.23; with plain RANSAC 3 px and threshold 0.2, 29.45). Its fine-level training loss ends where r3's does (0.060 against 0.058; r4 0.231), so blur and noise caused r4's drop. On the same 1,032 val cases, r5 minus r3 is +6.60 AUC@10 (95% CI +4.8 to +8.4, bootstrap over pairs); r5 is better on 55% of cases and worse on 32%. The largest gain is at night (+6.9). This interval covers the val cases, not training randomness; the seed runs below cover that.

**Seeds.** r3 and r5 were trained again with seeds 2 and 3 (`colab/train_seeds.ipynb`; the seed sets the pair order, the training warps and the augmentation draws), each with its own val-best checkpoint. All four pass the shortcut checks (gray, noise and another scene's window: 0.00). Val, mean ± std over seeds 1–3:

| | AUC@3 | AUC@10 | AUC@20 | median | window AUC@10 | day / night AUC@10 | RANSAC 3 px, thr 0.2 |
|---|---|---|---|---|---|---|---|
| r3 (41.95, 43.70, 41.76) | 8.39 ± 0.37 | 42.47 ± 1.07 | 62.74 ± 1.12 | 5.01 px | 70.62 ± 0.65 | 48.16 / 37.44 | 23.69 ± 1.70 |
| r5 (48.55, 44.50, 48.57) | 10.63 ± 1.15 | 47.21 ± 2.35 | 66.80 ± 2.09 | 4.32 px | 73.78 ± 1.34 | 52.28 / 42.72 | 27.16 ± 4.92 |

r5 minus r3 with the same seed, on the same 1,032 cases (paired bootstrap over pairs): seed 1 +6.60 (95% CI +4.8 to +8.4), seed 2 +0.79 (−1.2 to +2.8), seed 3 +6.81 (+5.3 to +8.4); mean +4.73, std 3.42. r5 is above r3 at 14, 10 and 13 of the 15 checkpoints; averaged over seeds, at 12 of 15, and at the last step, where nothing is chosen, 42.5 against 37.4. Tone augmentation helps on average, with a gain that depends on the seed: with seed 2 there is none. r5's results also vary more between seeds (std 2.35 against 1.07).

**MINIMA-ELoFTR** (zero-shot; the same architecture as official ELoFTR, with the weights `minima_eloftr.ckpt` released by MINIMA, trained on RGB images paired with generated images of other modalities; converted with `scripts/convert_checkpoint.py`, no missing or unexpected keys). Val, fixed settings: AUC@10 0.11 against 0.07 for official ELoFTR (AUC@20 4.53 against 1.62; median corner error 41.3 against 133.4 px; window AUC@10 6.27 against 2.55); with plain RANSAC 3 px and threshold 0.2, 0.10. On the full canvas (`--full-canvas`, val, not saved as a run) it gets AUC@10 3.47 against 0.97 and a median corner error of 16.4 against 31.0 px, so the weights work as expected; the window task is much harder for zero-shot models.

**XoFTR** (zero-shot; a LoFTR-style matcher trained for visible–thermal matching, with the 640-px weights `weights_xoftr_640.ckpt` from the XoFTR release; code from github.com/OnderT/XoFTR at commit `e0fbea4`, see `docs/setup.md`; no missing or unexpected keys). It runs with its own inference defaults (coarse threshold 0.3, fine threshold 0.1), not ELoFTR's, in both rows; only the estimator changes. Image order as in XoFTR: visible first, thermal second. Val, fixed settings: AUC@10 0.27 against 0.11 for MINIMA-ELoFTR and 0.07 for official ELoFTR (AUC@20 5.61 against 4.53 and 1.62; median corner error 47.8 against 41.3 and 133.4 px; window AUC@10 6.97 against 6.27 and 2.55; day / night AUC@20 8.31 / 3.27); with plain RANSAC 3 px, 0.18. On the full canvas (`--full-canvas`, val, not saved as a run) it gets AUC@10 2.46 and a median corner error of 20.9 px, between official ELoFTR and MINIMA-ELoFTR, so the weights work as expected.

```
python scripts/check_shortcuts.py --ckpt weights/eloftr_outdoor.ckpt weights/r3/step_03294.pt --per-warp results/eloftr_official_val_4corner/per_warp.csv results/eloftr_r2_val_4corner/per_warp.csv results/eloftr_r3_val_4corner/per_warp.csv
```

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

## Test

Fixed before any model is run on a test split. Nothing here changes after test numbers are seen; anything run on test beyond this list is reported too, and marked as added afterwards.

**Block test** (370 pairs × 5 warps = 1,850 cases, `data/msrs/test_warps.json`). This is the main table. Every row uses the fixed settings (coarse threshold 0.05, `USAC_ACCURATE` 2 px) and gets a second row with plain RANSAC 3 px and threshold 0.2.

| Row | Weights | Checkpoint |
|---|---|---|
| Identity | Ĥ = I | — |
| SIFT | — | — |
| ELoFTR, official | `eloftr_outdoor.ckpt` | — |
| MINIMA-ELoFTR | `minima_eloftr` (MINIMA release) | — |
| XoFTR | official 640-px weights | — |
| r3, seeds 1–3 | fine-tuned, no augmentation | val-best: steps 3294, 1830, 2196 |
| r5, seeds 1–3 | fine-tuned, tone augmentation | val-best: steps 2928, 3294, 2196 |

- **Headline:** r5's AUC@10 on the block test, mean ± std over the 3 seeds, with each seed's own value and 95% CI. r5 is the final setup, chosen on val (see Seeds); the three checkpoints are the ones above and are not re-chosen.
- **Columns:** AUC@3/5/10/20, success@3/5/10, median corner error, window AUC@10, day / night AUC@10, mean matches.
- **Comparisons:** paired bootstrap over pairs on the same 1,850 cases. r5 vs r3 seed by seed, and each r5 seed vs each zero-shot baseline.
- **Zero-shot rows** use the methods' released weights and the same estimator settings as every other row; nothing is tuned for them.

**official_test** (361 pairs × 5 warps = 1,805 cases, `data/msrs/official_test_warps.json`). Zero-shot rows only (identity, SIFT, official ELoFTR, MINIMA-ELoFTR, XoFTR), for comparison with work that reports on MSRS's own test set. No fine-tuned model is run on it (see Splits). These are window warps; numbers published on full-canvas warps are not directly comparable.

**Timing.** Measured separately from the accuracy runs, on the RTX 3060 laptop GPU, plugged in, with the power mode recorded:
- Inputs are as in evaluation (image A 640×480, image B 384×256), batch 1, preloaded on the GPU.
- 50 warm-up passes, then timed passes with CUDA events and `torch.cuda.synchronize()`.
- ELoFTR variants run with RepVGG fused; the precision is stated.
- Reported: matcher time and end-to-end time (with `USAC_ACCURATE`), median ms per pair.
- SIFT runs on the CPU and is labelled so.
- Every model is measured, fine-tuned ones included: both the matcher time and the end-to-end time depend on the number of matches, since the fine stage refines each coarse match and RANSAC runs on all of them. (Corrected after the timing run. The plan first said the fine-tuned models share official ELoFTR's matcher time because they have the same architecture; measured, they took 58–72 ms. Nothing else in the timing changed.)

`scripts/time_methods.py` does this for one method: the first 200 block-test cases, preloaded, 50 warm-up passes, then one timed pass per case. The matcher is timed with CUDA events (wall clock for SIFT), end-to-end with the wall clock after synchronizing. It refuses to run on battery and writes `results/timing/<name>.json` with the medians, the device, the power plan and the precision.

```
python scripts/time_methods.py --method eloftr --ckpt weights/r5/step_02928.pt --name eloftr_r5
```

**Added afterwards,** with the same weights and settings: RoMa and MINIMA-RoMa, RoadScene and its checks with modified inputs (`scripts/check_inputs.py`), and the scores with references corrected for the offsets between the two images (`scripts/check_camera_offset.py` for MSRS, `scripts/check_roadscene_alignment.py` for RoadScene).

The results are in `docs/results.md`.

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
| Data | block train split (730 pairs), a new 4-corner warp per sample (ρ = 64); RGB 640×480, thermal the 384×256 window | no black borders, no fixed position (see Synthetic homographies) |
| Augmentation | none up to r3; r4: photometric (`--augment photometric`); r5: the same without blur and noise (`--augment tone`, same draws as r4, so each sample gets r4's contrast, brightness and gamma), train split only, on each image independently and after the warp, intensities in [0, 1]: contrast ×U(0.7, 1.3) about the image mean, brightness gain 0.75–1.33 and gamma 0.7–1.5 (both log-uniform), each with p = 0.5; Gaussian blur σ ~ U(0.5, 1.5) px and Gaussian noise σ ~ U(0, 0.03), each with p = 0.3; applied in that order, clipped to [0, 1] after brightness and at the end | exposure, gain and night conditions vary in both modalities; a gain and contrast about the mean keep dark night images from clipping to black; the geometry is untouched, so H_0to1 stays exact, and the augmentation draws use their own random stream, so the warps match the run without augmentation |
| Batch | 4 | 11.9 GB peak on a 15 GB T4 (smoke test, full canvas; less with the window) |
| Precision | FP32 | fits in memory; avoids fp16 attention problems on T4 |
| Optimiser | AdamW, weight decay 0.1 (`TRAINER.ADAMW_DECAY`) | upstream config |
| Learning rate | 5e-4 = 8e-3 × 4 / 64 | upstream rule for scaling by batch size |
| Warm-up | 200 steps, linear from 0.1 × LR | upstream's rule gives 30,000 steps at batch 4, longer than the run |
| Length | 5,490 steps = 30 epochs of 183 steps | same number of epochs as the paper |
| LR schedule | halve at epochs 8, 12, 16, 20, 24 (steps 1464, 2196, 2928, 3660, 4392) | upstream milestones, counted in our epochs |
| Checkpoints | weights every 366 steps (2 epochs) plus the final step (`step_XXXXX.pt`) | the checkpoint is chosen on val |
| Checkpoint choice | highest AUC@10 px on block val (344 pairs, 3 warps each), same matcher and RANSAC settings as the test (`scripts/select_checkpoint.py`); ties go to the earlier step | the test split is used once, for the chosen checkpoint |

Runs: r1 (first protocol, full canvas), r2 (second protocol, centred window), r3 (this protocol), r4 (r3 + photometric augmentation, `colab/train_r4.ipynb`, adds `--augment photometric`), r5 (r4 without blur and noise, `colab/train_r5.ipynb`, `--augment tone`), and r3 and r5 again with seeds 2 and 3 (`colab/train_seeds.ipynb`, `--seed 2` / `--seed 3`; runs `r3_seed2`, `r3_seed3`, `r5_seed2`, `r5_seed3`). Same settings otherwise. Command for r3 (Colab, `colab/train_r3.ipynb`, writes to the Drive folder `runs/r3`):

```
python scripts/train_homography.py --ckpt eloftr_outdoor_state.pt --seed 1 --batch-size 4 --steps 5490 --warmup 200 --milestones 1464 2196 2928 3660 4392 --log-every 50 --save-every 183 --keep-every 366 --out runs/r3
```
