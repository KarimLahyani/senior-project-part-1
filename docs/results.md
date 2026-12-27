# Test results

Run once, following the test plan in `docs/protocol.md` (section Test). Nothing was re-chosen afterwards. Every row uses the fixed settings (coarse threshold 0.05, `USAC_ACCURATE` 2 px), which were set before any test run and not tuned per model. r3 is fine-tuned without augmentation, r5 with tone augmentation (the final setup). Each was trained with 3 seeds and evaluated at its val-best checkpoint. r3/r5 cells are mean ± std over the 3 seeds (sample std, n = 3). Each seed's number is computed over all cases, then averaged. Run folders: `results/<row>_test_4corner[_ransac3]`.

## Block test

370 pairs × 5 warps = 1,850 cases.

**Table 1. Main results.** AUC and success in %, median corner error in px (a failure counts as ∞).

| | AUC@3 | AUC@5 | AUC@10 | AUC@20 | success@10 | median (px) |
|---|---:|---:|---:|---:|---:|---:|
| Identity | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 194.0 |
| SIFT | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 434.2 |
| Official ELoFTR | 0.00 | 0.00 | 0.08 | 0.96 | 0.4 | 116.1 |
| MINIMA-ELoFTR | 0.00 | 0.03 | 0.16 | 3.78 | 0.8 | 38.7 |
| XoFTR | 0.00 | 0.00 | 0.26 | 7.79 | 2.2 | 33.3 |
| RoMa\* | 0.00 | 0.00 | 0.15 | 7.61 | 1.6 | 26.9 |
| MINIMA-RoMa\* | 0.00 | 0.00 | 0.50 | 15.96 | 4.2 | 18.4 |
| r3 | 7.98 ± 0.83 | 21.41 ± 1.74 | 45.46 ± 2.22 | 66.09 ± 2.16 | 79.2 ± 2.5 | 4.65 ± 0.28 |
| r5 | **10.91 ± 0.59** | **27.07 ± 0.92** | **52.24 ± 1.37** | **71.58 ± 1.04** | **85.0 ± 0.8** | **3.85 ± 0.14** |

\*Added after the test plan, with the same estimator settings. RoMa and MINIMA-RoMa are the same network with different weights; they use RoMa's own defaults and sample 10,000 matches per case.

The XoFTR, RoMa and MINIMA-RoMa rows were run on an RTX 4060 laptop GPU, every other row on the RTX 3060 (`device` in `summary.json`). These are accuracy numbers only; timing is measured separately.

**Table 2. AUC@10 per seed.** 95% CIs are a bootstrap over pairs: they cover the test cases for one trained model, not training randomness. The gap between seeds covers training randomness. r5 − r3 is a paired bootstrap on the same 1,850 cases.

| Seed | r3 [95% CI] | r5 [95% CI] | r5 − r3 [95% CI] |
|---|---:|---:|---:|
| 1 | 44.88 [43.0, 46.8] | 52.60 [50.8, 54.4] | +7.72 [+6.48, +9.00] |
| 2 | 47.91 [46.0, 49.8] | 50.72 [49.0, 52.5] | +2.81 [+1.28, +4.34] |
| 3 | 43.59 [41.5, 45.7] | 53.39 [51.7, 55.2] | +9.80 [+8.54, +11.10] |
| mean ± std | 45.46 ± 2.22 | 52.24 ± 1.37 | +6.78 ± 3.59 |

**Table 3. Breakdown and second estimator.** AUC@10 in %. Night − day is in AUC points. "RANSAC 3 px" is plain RANSAC 3 px with coarse threshold 0.2, the earlier settings, reported as planned. Matches are the mean number of matches per case before RANSAC.

| | day | night | night − day | window AUC@10 | success@3 | success@5 | RANSAC 3 px | matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity | 0.00 | 0.00 | 0.0 | 0.00 | 0.0 | 0.0 | — | 0 |
| SIFT | 0.00 | 0.00 | 0.0 | 0.00 | 0.0 | 0.0 | 0.00 | 63 |
| Official ELoFTR | 0.16 | 0.06 | −0.1 | 1.31 | 0.0 | 0.0 | 0.03 | 393 |
| MINIMA-ELoFTR | 0.21 | 0.16 | −0.1 | 5.36 | 0.0 | 0.1 | 0.11 | 498 |
| XoFTR | 0.45 | 0.14 | −0.3 | 9.65 | 0.0 | 0.0 | 0.23 | 452 |
| RoMa | 0.22 | 0.13 | −0.1 | 8.67 | 0.0 | 0.0 | — | 10,000 |
| MINIMA-RoMa | 0.69 | 0.36 | −0.3 | 17.42 | 0.0 | 0.0 | — | 10,000 |
| r3 | 52.06 ± 1.68 | 38.99 ± 2.92 | −13.1 ± 1.8 | 75.63 ± 1.40 | 27.2 ± 2.2 | 53.9 ± 3.3 | 25.28 ± 0.85 | 870 ± 41 |
| r5 | 56.90 ± 0.96 | 47.68 ± 1.79 | −9.2 ± 0.9 | 80.03 ± 0.53 | 35.3 ± 1.4 | 64.0 ± 2.2 | 30.13 ± 3.75 | 886 ± 36 |

- **r5 vs r3:** r5 is higher on every seed, and all three paired intervals are above 0. That includes seed 2, whose gap on val was not significant (+0.79). The size of the gain depends on the seed (+2.81 to +9.80).
- **r5 vs the zero-shot baselines:** every r5 seed is +50.2 to +53.4 AUC@10 above all of them. The best of them, MINIMA-RoMa, gets 0.50 (+0.35 over RoMa, 95% CI [+0.21, +0.50], paired bootstrap).
- **Day / night:** every model scores lower at night. Tone augmentation narrows the gap from 13.1 to 9.2 points.
- **Test vs val:** test AUC@10 is higher than val for both runs (r5 52.24 vs 47.21, r3 45.46 vs 42.47). Test is a different set of drives and warps (5 per pair, seed 0).

```
python scripts/eval_homography.py --compare results/eloftr_r3_test_4corner/per_warp.csv results/eloftr_r5_test_4corner/per_warp.csv
```

**Camera offset.** The two MSRS cameras have a fixed offset of about 3 px, which r3 and r5 learned during training and the other methods cannot know. With a reference corrected for it, r5 registers 43.4% of the cases within 10 px and MINIMA-RoMa 28.4%, with an AUC@10 of 8.2 and 9.3 (first homography of each pair, 370 cases). Table and explanation: [msrs_alignment.md](msrs_alignment.md#3-what-it-means-for-our-evaluation).

## official_test

361 pairs × 5 warps = 1,805 cases. Zero-shot rows only, fixed settings.

| | AUC@10 | AUC@20 | median (px) |
|---|---:|---:|---:|
| Identity | 0.00 | 0.00 | 193.3 |
| SIFT | 0.00 | 0.00 | 433.2 |
| Official ELoFTR | 0.09 | 1.56 | 113.3 |
| MINIMA-ELoFTR | 0.13 | 4.09 | 39.9 |
| XoFTR | 0.20 | 6.29 | 38.4 |
| RoMa | 0.22 | 7.30 | 28.8 |
| MINIMA-RoMa | 0.54 | 13.67 | 20.3 |

These are window warps. They are not comparable with numbers published on full-canvas warps of the same 361 pairs (e.g. XoFTR++).

## RoadScene (second dataset)

A check for overfitting, added after the test plan above and run once with the same fixed settings. [RoadScene](https://github.com/hanna-xu/RoadScene) has 221 RGB-thermal road pairs that were never used for training or for choosing checkpoints or settings; 5 warps each (seed 3) give 1,105 cases. Each pair is cut to a centred 4:3 region and resized to 640×480 (`scripts/prepare_roadscene.py`), which enlarges the thermal images (median 1.6×). There are no day/night labels.

| | AUC@5 | AUC@10 | AUC@20 | success@10 | median (px) |
|---|---:|---:|---:|---:|---:|
| Identity | 0.00 | 0.00 | 0.00 | 0.0 | 194.2 |
| SIFT | 0.05 | 0.12 | 0.35 | 0.3 | 461.0 |
| Official ELoFTR | 0.24 | 2.80 | 10.58 | 9.8 | 49.7 |
| MINIMA-ELoFTR | 0.27 | 3.36 | 16.13 | 13.2 | 25.8 |
| XoFTR | 0.53 | 8.16 | 24.56 | 27.3 | 19.7 |
| RoMa | 0.40 | 5.76 | 23.23 | 22.4 | 18.1 |
| MINIMA-RoMa | **0.73** | **10.69** | **33.52** | **37.8** | **12.6** |
| r3 | 0.04 ± 0.03 | 0.25 ± 0.12 | 2.59 ± 0.16 | 1.0 ± 0.4 | 57.9 ± 2.3 |
| r5 | 0.05 ± 0.00 | 0.31 ± 0.03 | 2.74 ± 0.70 | 1.2 ± 0.4 | 61.3 ± 9.1 |

- **The fine-tuned models do not transfer.** Both score below the official weights they started from. For r5 seed 2, the best r5 seed here, the AUC@10 difference from official ELoFTR is −2.46 points (95% CI [−3.50, −1.52], paired bootstrap over pairs).
- **Weights trained for cross-modal matching help here.** MINIMA-RoMa is the best method: +4.93 AUC@10 over RoMa, the same network without MINIMA's training (95% CI [+3.84, +6.05]), and +2.53 over XoFTR ([+1.36, +3.72]). Even so, it finds the homography within 10 px in only 37.8% of cases.
- **It is not caused by the enlarged images alone:** without the 25 pairs enlarged more than 2×, AUC@10 is 3.11 (official ELoFTR), 3.69 (MINIMA-ELoFTR), 8.92 (XoFTR), 6.25 (RoMa), 11.64 (MINIMA-RoMa) and 0.31 to 0.37 (r5 seeds).
- **Training pairs:** on the 730 MSRS training pairs (3 warps each, 2,190 cases), r5 gets AUC@10 64.11 ± 2.04, against 47.21 on val and 52.24 on the block test. Part of the fit is specific to the training images, but the large loss appears only when the dataset changes.

**The pairs are not exactly aligned.** The reference assumes that the RGB and the thermal image of a pair are aligned, but in RoadScene the offset differs from pair to pair. `scripts/check_roadscene_alignment.py` fits one homography per pair that aligns the edges of the two images; no matching network is involved, and known homographies are recovered to 0.1 px (median). It could measure 215 of the 221 pairs. The offset at the edges is 2.9 px in the median and more than 5 px in 13% of these pairs. It is largest near the left edge (median 3.5 px in the left third), where most thermal images show slightly more of the scene. This lowers the scores of every method. The table compares them with a reference corrected by the homography of each pair (first homography of each pair, 221 cases; r3 and r5 are mean ± std over 3 seeds; RoMa was not run for this check):

| | AUC@10 | success@10 | AUC@10, corrected | success@10, corrected |
|---|---:|---:|---:|---:|
| Official ELoFTR | 2.1 | 8.1 | 5.7 | 14.9 |
| MINIMA-ELoFTR | 3.0 | 13.1 | 5.9 | 19.0 |
| XoFTR | 8.7 | 26.2 | 15.2 | 35.7 |
| MINIMA-RoMa | 9.4 | 33.9 | 19.2 | 45.7 |
| r3 | 0.5 ± 0.3 | 1.4 ± 0.9 | 0.5 ± 0.2 | 1.7 ± 1.1 |
| r5 | 0.6 ± 0.2 | 2.0 ± 0.9 | 0.8 ± 0.1 | 2.7 ± 0.8 |

- Every zero-shot method in the table gains, although the correction does not use its matches. On all 1,105 cases, XoFTR registers 38.5% instead of 27.3%, and the official ELoFTR 14.6% instead of 9.8%.
- r5 still fails: 1.7 ± 0.5% instead of 1.2 ± 0.4% on all 1,105 cases. The misalignment does not explain why the fine-tuned models do not transfer.
- The corrected reference is an estimate. A matcher that aligned all edges as measured would get an AUC@10 of 34.0 and a success@10 of 77.5% against the original reference.

**What the model depends on.** The same cases with modified inputs (110 pairs per set, one homography each, `scripts/check_inputs.py`, all values in `results/input_checks.csv`). AUC@10, for r5 the mean of the 3 seeds:

| Input | r5 | official ELoFTR |
|---|---:|---:|
| MSRS, as it is | 51.6 | 0.6 |
| MSRS, both images softened | 13.9 | 0.0 |
| MSRS, thermal inverted | 5.1 | 0.0 |
| MSRS, grey levels of RoadScene | 48.2 | 0.0 |
| MSRS, RGB to RGB | 16.9 | 88.5 |
| RoadScene, as it is | 0.5 | 2.5 |
| RoadScene, thermal inverted | 0.5 | 3.9 |
| RoadScene, grey levels of MSRS | 0.6 | 2.0 |
| RoadScene, RGB to RGB | 7.3 | 92.2 |

- r5 depends on the sharpness of the MSRS images and on warm objects being bright. Brightness and contrast matter little.
- With two RGB images, r5 is far less accurate than the weights it started from. Its matches are still roughly right (median distance about 3 px on MSRS), but they contain about half of the camera offset that it learned, in the opposite direction ([msrs_alignment.md](msrs_alignment.md#3-what-it-means-for-our-evaluation)).

Run folders: `results/<row>_roadscene_4corner` and `results/eloftr_r5*_train_4corner`.

```
git clone https://github.com/hanna-xu/RoadScene data/roadscene/original
python scripts/prepare_roadscene.py
python scripts/eval_homography.py --method eloftr --ckpt weights/eloftr_outdoor.ckpt --split roadscene --data data/roadscene
```
