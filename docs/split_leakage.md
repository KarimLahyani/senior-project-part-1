# Train/test similarity: block split vs MSRS official split

How close is each test frame to the closest train frame? Measured for MFNet's block split [Ha et al., 2017], applied to MSRS by frame ID
(`data/msrs/splits/test.txt` vs `train.txt`, see `docs/protocol.md`; because MSRS omits
some MFNet frames, the splits contain 730 / 344 / 370 pairs) and for MSRS's
official split (its `test/` folder vs its `train/` folder). MSRS version: commit
`5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5`.

## Method

- Every image is read as grayscale (RGB converted, thermal as is), downscaled to 80×60
  (`cv2.INTER_AREA`) and compared with normalised cross-correlation (NCC: zero mean, unit
  norm, dot product). Range −1 to 1; 1 = identical up to brightness and contrast.
- Same modality only: RGB vs RGB, thermal vs thermal.
- For each test frame: the maximum NCC to any train frame and which train frame it is.
  - block: 370 test frames vs 730 train frames
  - official: 361 test frames vs 1,083 train frames
- Reference levels, over all 1,444 frames:
  - ID neighbour: frame k vs frame k+1, where both exist and have the same day/night
    label (1,359 pairs; 3 pairs skipped because the label changes).
  - Random, same session: each frame vs 10 random frames with the same day/night label
    (14,440 pairs, `default_rng(0)`).

Nothing was tuned. The 80×60 size and NCC were fixed before running.

## Results

Max NCC to any train frame, and the reference levels (`dump/split_leakage/quantiles.csv`):

| Case | Modality | n | median | 90th | 99th | max |
|---|---|---|---|---|---|---|
| block test vs block train | RGB | 370 | 0.468 | 0.651 | 0.728 | 0.891 |
| block test vs block train | thermal | 370 | 0.440 | 0.531 | 0.592 | 0.631 |
| official test vs official train | RGB | 361 | 0.585 | 0.804 | 0.952 | 0.986 |
| official test vs official train | thermal | 361 | 0.464 | 0.607 | 0.766 | 0.943 |
| ID neighbour (k vs k+1) | RGB | 1,359 | 0.369 | 0.715 | 0.931 | 0.993 |
| ID neighbour (k vs k+1) | thermal | 1,359 | 0.249 | 0.521 | 0.743 | 0.943 |
| random, same day/night | RGB | 14,440 | 0.089 | 0.329 | 0.559 | 0.884 |
| random, same day/night | thermal | 14,440 | 0.086 | 0.259 | 0.410 | 0.750 |

Where the best train frame is, and how many test frames reach the 90th percentile of
the ID-neighbour level (0.715 RGB, 0.521 thermal):

| Case | Modality | ≥ neighbour 90th pct. | best train frame within 2 IDs | median ID distance to best train frame |
|---|---|---|---|---|
| block | RGB | 2.2% | 0.0% | 986 |
| block | thermal | 13.2% | 0.0% | 1,022 |
| official | RGB | 23.0% | 40.2% | 10 |
| official | thermal | 28.3% | 33.0% | 122 |

Figure: `dump/split_leakage/official_vs_block.png` (distributions of max NCC to any
train frame, official vs block test, RGB and thermal panels, with the reference levels as
vertical lines). The 10 test frames with the highest mean of RGB and thermal NCC to
their best train frame are in `dump/split_leakage/top10_official.png` and
`top10_block.png` (columns: test RGB, train RGB, test thermal, train thermal). Per-frame
values are in `dump/split_leakage/per_frame.csv`.

## What it shows

- **Official split: test frames have near-duplicates in train.** All 10 top official
  pairs are frame k against frame k±1 or k±2 of the same drive (RGB NCC 0.81–0.99),
  visibly the same scene a moment later. 40% of official test frames have their best RGB
  match within 2 frame IDs. This follows from the official test set being every 4th frame
  of the same drives.
- **Block split: no test frame's best match is a temporal neighbour.** The closest train
  frame is never within 2 IDs (median distance ~1,000 IDs), and the top RGB NCC is
  0.73 at the 99th percentile vs 0.95 for official.
- **Thermal shows a smaller gap than RGB.** The bulk of the two thermal distributions
  overlaps (medians 0.44 vs 0.46); the difference is in the tail (official max 0.94 vs
  block 0.63). Low-resolution thermal images of one campus are generally alike (dark
  road, trees, buildings), so a max over hundreds of train frames is around 0.4–0.5 for
  either split.

### Caveats

- **Same campus.** The dataset is filmed on one campus, so block-test frames can show
  places that train frames also show, from a different drive. In the block top 10, most
  pairs are different places with a similar layout (road in the lower half, trees or
  buildings above). Two pairs (test `01507D`/`01514D` vs train `00150D`/`00151D`: a
  cobbled road with a stone wall and trees) may be the same street from a different
  drive; we cannot confirm it from the images. These are similar scenes, not
  near-duplicate frames, but the block split does not guarantee unseen locations.
- **Glare.** The highest block RGB value (0.891, test `01196N` vs train `00037N`) is two
  night frames dominated by oncoming headlights; their thermal NCC is 0.19. The random
  reference also reaches 0.88 in RGB, so a single high RGB value is not by itself a
  near-duplicate.
- **The ID neighbour is a weak near-duplicate level.** MSRS frame IDs are not
  consecutive video frames, and the median k vs k+1 NCC is only 0.37 (RGB). Its 90th
  percentile is a better stand-in for "same scene a moment later"; both are on the figure.
- **Max over a pool.** The max over 1,083 official train frames is compared with the max
  over 730 block train frames; a larger pool gives a slightly higher max by chance. The
  max values are also not directly comparable with the single-pair reference levels.
- 80×60 NCC measures global layout and brightness, not content; it is a coarse check.

## Rerun

Needs MSRS `train/` and `test/` (with `vi/` and `ir/`) under `data/msrs/raw/`
(1,083 + 361 pairs). CPU only, about 15 s.

```
python scripts/check_split_leakage.py
```
