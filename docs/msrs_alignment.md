# How well are RGB and thermal aligned in MSRS?

Our ground truth assumes that each MSRS RGB image and its thermal image are pixel-aligned: if thermal is warped by H, the true match of RGB pixel p is H·p. This note checks that assumption.

**Short answer:** there is no gross misalignment, but there is a small, fixed offset between the two cameras. It is about 3 px on average and up to about 5 px, it is the same for day and night pairs, and it looks like a calibration (lens) difference, not a per-image error. A perfect matcher would therefore not score 0 px corner error on our benchmark. This matters for the 3 px threshold.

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

- **There is an error floor.** The best single homography through the median field moves the image corners by about 4.5 px on average (2.9, 4.6, 6.1 and 4.4 px for the four corners), and it leaves about 1.7 px of offset that no homography can explain. The corner values are extrapolated, because the box centres stop 58 to 100 px inside the image edges, so treat them as rough. Still, a matcher that recovers the true RGB-to-thermal geometry exactly could get a corner error of a few pixels against our ground truth. Success at 3 px and AUC@3 will be capped below 100 % by the data, not by the method.
- **It is the same for every method,** so comparisons between methods stay fair. The absolute numbers are affected mostly at 3 px and less affected at 5 px (one extrapolated corner is about 6 px, so some pairs may still miss the 5 px threshold), and very little at 10 px.
- **It also affects training.** Fine-tuning with ground truth from H teaches the model to ignore an offset of about 3 px. This is small next to the 8 px coarse cells but similar to the fine-level precision.

## 4. Decision: keep the data as it is

We use the MSRS images unchanged. Nothing changes in the code, the warps or the protocol. In the report we state the floor from section 3 and say that results at 3 px are limited by the dataset's own alignment.

The alternative was to correct the data once: measure the field on the train pairs only (as above) and resample every thermal image with it before warping. That would bring the ground truth closer to the real geometry, but it means a new protocol version. We keep it in mind in case fine-tuned results bunch up around 3 to 5 px. If we ever switch, the change must be written down in `docs/protocol.md`.

## Files

- `scripts/plot_msrs_data.py alignment` draws the 20 visual overlays.
- `scripts/check_msrs_alignment.py` measures the offset and runs the held-out check. Its output (`alignment_field.npz` with every per-pair field, and the two figures) goes to `dump/msrs_data/`, which is not committed.
