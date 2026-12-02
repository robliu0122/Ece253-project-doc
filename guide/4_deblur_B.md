# 4 · Deblurring (B) — Ian

[← back to README](../README.md)

## The two methods

| | Method | Role |
|---|---|---|
| **B1** | Wiener filter | the method we improve; **the only one used in the pipeline** |
| **B2** | Richardson–Lucy (50 iterations) | the second method, for the comparison table only |

The pipeline runs **one** deblurring method, never both. Wiener won, so it's the B in the pipeline.

## What we changed (our adaptation)

| Change | What it does | Effect on test (16 pt CER) |
|---|---|---|
| **Gaussian blur model** | real phone defocus looks like a soft Gaussian, not the textbook disk | disk 51.9% → Gaussian 37.6% |
| **Mirror padding (22 px) + edge taper (8 px)** | stops ripples ("ringing") starting at the photo border | 40.3% → 37.6% |
| **Sharpness gate** | skips B on photos that are already sharp | protects sharp photos (one check: 3.7% → 29% if forced) |

Frozen settings (`configs/deblur_frozen.yaml`): Wiener, Gaussian σ = 3.5 px, K = 0.015,
pad 22 px, taper 8 px, gate threshold 0.00303. Approved by Ian on Dec 2.

**Real use needs nothing extra**: B just applies these fixed settings. It never needs a sharp
photo or the true blur size. Those are only used once, on dev pages, to pick the settings.

## The sharpness gate

```text
photo (gray, 2000 px)
  → keep the middle 60% × 60%       (ignore the page border)
  → Laplacian: each pixel × 4 − its 4 neighbours
       sharp letters → big jumps → big values
       blurry letters → smooth    → small values
  → variance of those values = sharpness score
  → score < 0.00303 → blurry → run B,  otherwise skip
```

![gate plot](figures/dev_gate_plot.png)

Dev: all 36 sharp photos skipped and all 36 blurry ones deblurred. The margin is thin (closest pair:
0.00313 vs 0.00293). Test: 36/36 blurry deblurred, 34/36 sharp skipped. The 2 misses are sharp
photos in **shadow**, whose scores fell just under the line.

## Step 5 · Synthetic test — what it is and why

- **What:** take the sharp 0° photos, blur them on purpose with a known blur size, add a little
  noise, then deblur.
- **Why:** with real blur we never have the perfect image. Here we do, so we can measure image
  quality (PSNR / SSIM) and see what happens if the blur size is guessed wrong.
- It's a lab check, reported separately from the real photos.

| Blur size | Sharp photo | Blurred | Wiener + pad + taper | Richardson–Lucy |
|---|---|---|---|---|
| r = 3 | 28% | 78% | **40%** | 57% |
| r = 6 | 28% | 98% | **69%** | 93% |
| r = 10 | 28% | 100% | **89%** | 99.5% |

Wrong guess at r = 3: too small 70%, right 40%, too large 54%, so getting the size right matters.
(Page CER; this test used the disk model. Files: `results/synthetic/`.)

## Step 7 · Tuning on dev pages (0° uniform, blurry: 6 photos)

| Try | 16 pt CER |
|---|---|
| Blurry photo, no fix | 74.7% |
| First sweep (disk, scored on full page) | looked like 76% on the page but was **garbage**, see [chapter 3](3_how_we_score.md) |
| Best disk model (radius 4, K 0.1) | 36.9% |
| **Gaussian model (σ 3.5, K 0.015)** | **17.3%** |
| Richardson–Lucy, Gaussian, 50 iterations | 25.2% |

- Every Gaussian setting near the winner scores 19–28%, so the result is stable, not one lucky cell.
- A last round of extra tweaks (smoothing, denoising) changed results by about 2 points, which is
  within noise for 6 photos, so we kept the simpler setting.
- Grids: `results/tuning/`. Script: `experiments/tune_deblur.py`.

![dev before and after](figures/deblur_v2_samples.png)

## Step 8 · Test results (6 unseen pages)

**0° uniform, blurry:**

| Method | 16 pt | 12 pt | 10 pt | Full page |
|---|---|---|---|---|
| No fix | 65.3% | 80.6% | 84.7% | 79.1% |
| Wiener, disk model | 51.9% | 65.2% | 74.1% | 68.5% |
| Richardson–Lucy | 44.4% | 57.1% | 65.4% | 61.5% |
| Wiener, Gaussian, no padding | 40.3% | 52.7% | 62.6% | 57.9% |
| Wiener, Gaussian, padding only | 37.3% | 52.6% | 63.7% | 58.5% |
| **Wiener, Gaussian, padding + taper (frozen)** | **37.6%** | 52.8% | 63.8% | 58.7% |

| Page | D03 | D04 | D07 | D08 | D11 | D12 |
|---|---|---|---|---|---|---|
| No fix | 91% | 91% | 12% | 11% | 86% | 100% |
| After B | 30% | 64% | 7% | 6% | 40% | 79% |

Test is worse than dev (37.6% vs 17.3%) because blur strength varies from photo to photo: D07
and D08 were only lightly blurred, and D12 was blurred too heavily for one fixed setting.
Padding and padding + taper score about the same here (37.3% vs 37.6%).

**Blurry photos in the other conditions** (16 pt, no fix → B):

| | Uniform | Shadow |
|---|---|---|
| 0° | 65% → 38% | 86% → 52% |
| 20° | 98% → 77% | 92% → 77% |
| 40° | 94% → 79% | 82% → 75% |

B helps everywhere; tilt and shadow remain for G and L.

## Best and worst examples (for slides)

| Best gain: D03, 0° shadow, blurry | Worst loss: gate miss on a sharp shadow photo |
|---|---|
| ![best](figures/best_gain.png) | ![worst](figures/worst_loss.png) |
