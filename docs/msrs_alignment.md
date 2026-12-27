# How well are RGB and thermal aligned in MSRS?

Our ground truth assumes that each MSRS RGB image and its thermal image are pixel-aligned: if thermal is warped by H, the true match of RGB pixel p is H·p. This note checks that assumption.

**Short answer:** there is no gross misalignment, but there is a small, fixed offset between the two cameras. It is about 3 px on average and up to about 5 px, it is the same for day and night pairs, and it looks like a calibration (lens) difference, not a per-image error. A matcher that aligned the real edges perfectly would get an AUC@10 of only 9.8 on our test set, and models trained on MSRS learn the offset, which favours them over the other methods (section 3).

Checked on 6 Dec 2026, MSRS commit `5fa66e33`, all 1,444 pairs (official train + test).

## 1. Visual check

`python scripts/plot_msrs_data.py alignment` draws 20 train pairs (10 day, 10 night, seed 0) in two ways: a false-colour overlay (thermal in magenta, RGB in green) and thermal edges drawn in red on the RGB image. The figures go to `dump/msrs_data/alignment/` (not committed).

What we see:

- In every pair the thermal edges fall on the matching RGB objects (people, cars, windows, railings, kerbs). No pair is shifted by more than a few pixels, and none is rotated or flipped.
- A few-pixel offset cannot be judged by eye at full size. Section 2 measures it.
- Many night thermal images have very few edges (for example `01318N`: only the lamps and a few small objects). This is not an alignment problem, but it makes night pairs harder to match and makes the measurement below noisier at night.

## 2. Measurement

`python scripts/check_msrs_alignment.py` (about 1 minute on a laptop CPU).

**Method.** RGB and thermal intensities are not related in a simple way, but edges show up in both, so we compare gradient magnitudes. Each image is cut into a 6 × 9 grid of overlapping 96 × 96 px boxes. For each thermal box we search the shift (up to ±10 px) that best matches the RGB image, using normalised cross-correlation with sub-pixel refinement. One box in one pair is noisy, so we take the median over all pairs for each box.

**Check of the method.** `--self-test` moves the thermal image by three known shifts of 2 to 3 px on 15 pairs. The median recovery error per box is 0.3 px. Single boxes can be off by several pixels (90th percentile 5.5 px), which is why we only trust the medians over many pairs.

**Result.** Median offset from thermal to RGB, per box (dx positive = the RGB match is further right; dy positive = further down):

```
dx (px)                                          dy (px)
-0.7  1.1  2.0  1.9  0.7 -1.2 -1.6 -1.0  0.3     -0.3  0.7  1.7  2.2  2.3  2.1  1.8  1.3  0.5
 0.7  2.2  2.7  2.3  0.9 -1.6 -2.3 -2.2 -0.9     -0.6 -0.1  0.4  0.9  0.9  0.8  0.6  0.2 -0.3
 1.6  2.9  3.1  2.6  0.9 -1.8 -2.9 -3.0 -2.0     -1.1 -1.4 -1.3 -1.5 -1.7 -1.7 -1.5 -1.4 -1.4
 1.9  3.2  3.4  2.6  0.8 -1.9 -2.9 -3.3 -2.3     -2.0 -2.4 -3.0 -3.4 -3.6 -3.7 -3.2 -3.0 -2.7
 2.1  3.4  3.6  2.7  1.2 -1.8 -2.9 -3.2 -2.4     -1.7 -2.6 -3.2 -3.6 -3.8 -3.6 -3.7 -3.0 -2.2
 2.0  3.1  3.3  2.7  1.1 -1.6 -2.4 -2.4 -1.8     -0.0 -0.8 -1.6 -2.0 -2.0 -2.0 -1.4 -1.0 -0.0
```

- The offset is 2.9 px on average over the image and at most 4.8 px. It points towards a spot a little above the image centre, so the thermal image is slightly "zoomed in" compared with RGB. The effect is strongest in the lower middle of the image and weaker at the left and right edges, so it is not a plain scale change. It looks like the two lenses distort the image differently.
- **It is the same for day and night.** The day and night median fields differ by only 0.7 px on average (max 1.9 px), even though the scenes and the thermal contrast are very different. So it is a property of the camera pair, not of the content. See `dump/msrs_data/alignment_field.png`.
- **It holds on unseen pairs.** We measured the field on the 1,083 official train pairs only, then used it to correct the 361 official test pairs (resample the RGB image by the field). After the correction the edges agree better in **91 % of day test pairs and 97 % of night test pairs** (median gain in edge correlation +0.044 day and +0.026 night, from a typical value of about 0.24). `dump/msrs_data/alignment_before_after.png` shows zoomed crops before and after the correction. The kerb and the pedestrian outlines move onto the RGB edges.

## 3. What it means for our evaluation

`python scripts/check_camera_offset.py` (no images or GPU needed; it uses the homographies stored in `results/camera_offset/`).

**A perfect alignment of the edges does not get a perfect score.** Our ground truth refers to pixel coordinates, not to edges. A matcher that aligned the real edges of the 1,850 test cases perfectly would get a median corner error of 9.6 px, an AUC@10 of 9.8 and a success@10 of 55.7 %. The offset inside the window is only about 3 px, but it varies across the image and grows with the extrapolation to the image corners.

**Methods that were not trained on MSRS follow the edges, the fine-tuned models do not.** We compared the median offset of the matches in each box with the measured field. The matches of the official ELoFTR, XoFTR and MINIMA-ELoFTR contain the full offset (112 %, 114 % and 116 %). Those of `r5` contain 12 % to 14 %: fine-tuning taught the model the pixel relation between these two cameras, including their offset. A check with RGB images on both sides (`--input rgb`), where there is no offset, supports this: the matches of the official ELoFTR are 0.3 px off (median), those of `r5` about 3 px, and they contain 45 % to 52 % of the camera offset in the opposite direction.

**The comparison is therefore not neutral.** We scored every method again with a corrected reference, which aligns the edges instead of the pixels. First stored homography of each pair, 370 cases, so that every method has the same cases; r3 and r5 are mean ± std over 3 seeds:

| | AUC@10 | success@10 | window median (px) | AUC@10, corrected | success@10, corrected | window median, corrected (px) |
|---|---:|---:|---:|---:|---:|---:|
| Official ELoFTR | 0.2 | 0.5 | 31.8 | 0.4 | 0.8 | 29.3 |
| MINIMA-ELoFTR | 0.4 | 0.8 | 14.2 | 0.8 | 3.8 | 12.1 |
| XoFTR | 0.4 | 2.2 | 11.7 | 4.4 | 14.1 | 9.1 |
| RoMa | 0.2 | 1.6 | 10.8 | 2.9 | 9.7 | 8.8 |
| MINIMA-RoMa | 0.8 | 6.2 | 8.5 | 9.3 | 28.4 | 5.2 |
| r3 | 45.8 ± 1.7 | 78.6 ± 2.0 | 1.5 ± 0.0 | 7.8 ± 0.4 | 40.7 ± 2.0 | 4.8 ± 0.1 |
| r5 | 51.0 ± 1.5 | 82.5 ± 1.0 | 1.3 ± 0.1 | 8.2 ± 0.4 | 43.4 ± 1.3 | 4.8 ± 0.0 |

- Neither reference is neutral. The reference of the dataset favours `r3` and `r5`, and the corrected one penalises them for an offset that they were trained to reproduce. The large gap in [results.md](results.md) must not be read as better matching alone.
- With the corrected reference, MINIMA-RoMa gets a slightly higher AUC@10 than `r5`, and `r5` registers more cases within 10 px.
- The gain over the same architecture remains: MINIMA-ELoFTR registers 3.8 % of the cases with the corrected reference, `r5` 43.4 %.
- Greyscale input is not the reason for the low scores of MINIMA-RoMa. With the RGB images in colour (`--input colour`), it registers 5.1 % of these 370 cases instead of 6.2 %, and 28.1 % instead of 28.4 % with the corrected reference.
- The corrected reference is an estimate from image edges, extrapolated at the image corners, so its scores are less certain than the others.

An earlier version of this note said that the offset is the same for every method and hardly matters at 10 px. The table shows that this was wrong.

## 4. Decision: keep the data as it is

The test plan was fixed with the MSRS images unchanged, so all reported results use the reference of the dataset, and the corrected scores are given next to them.

For further training, the thermal images can be resampled with the offset before warping. The model would then learn to align the edges, which are the same for every camera pair, instead of the pixels of this one. That would be a new protocol version and must be written down in `docs/protocol.md`.

## Files

- `scripts/check_camera_offset.py` scores the stored homographies with both references; `results/camera_offset/` has the homographies, the offset field and `scores.csv`.
- `scripts/plot_msrs_data.py alignment` draws the 20 visual overlays.
- `scripts/check_msrs_alignment.py` measures the offset and runs the held-out check. Its output (`alignment_field.npz` with every per-pair field, and the two figures) goes to `dump/msrs_data/`, which is not committed.
