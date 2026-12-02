# 1 · Requirements

[← back to README](../README.md)

## Deadlines

| Date | What |
|---|---|
| **Dec 3** | all modules frozen, test pages evaluated |
| **Dec 5–7** | 8-minute group talk on Zoom (19:00–22:00); **every member uploads the slides by midnight Dec 7** |
| **Dec 11** | final report, ICASSP format |

## What the course requires (Handout #3)

| Rule | How B meets it |
|---|---|
| Use image processing on a real-life problem | phone photos of pages → OCR ✅ |
| Each member takes a different problem | B = blur, G = tilt, L = shadow ✅ |
| Collect your own data **and** use an existing dataset | 144 own photos ✅ · SmartDoc public frames ✅ ([chapter 6](6_public_smartdoc.md)) |
| At least 2 methods per problem, one conventional | Wiener + Richardson–Lucy, both conventional ✅ |
| Modify a method for your own data | padding + taper, Gaussian blur model, sharpness gate ✅ |
| Compare with and without your change | every change switched off in turn ✅ ([chapter 4](4_deblur_B.md)) |
| Say whether it helps | yes on blurry pages, and we show where it fails ✅ |

## What our proposal promised (and where we changed it)

| Promise | Status |
|---|---|
| 12 pages, each shot in 12 conditions = 144 photos | ✅ |
| 3 angles (**about** 0°, 20°, 40°) × 2 lights × 2 focus | ✅ angles are approximate, as the proposal says |
| Real optical defocus, not software blur | ✅ |
| Log every photo, mark page corners in a fixed order | ✅ log · ⏳ corners ([chapter 2](2_pages_and_photos.md)) |
| B1 = Wiener, B2 = Richardson–Lucy | ✅ |
| Adapt B1 with mirror padding + edge taper | ✅ |
| "Both use the same disk-PSF family" | ⚠️ **changed to a Gaussian blur model**: the disk did worse on real photos (51.9% vs 37.6% on test). Say this in the report as part of the adaptation. |
| Tune on dev pages only, freeze, test once | ✅ |
| Synthetic blur pairs, reported separately | ✅ |
| Raw + all 7 module combinations | ⏳ waiting for G and L |
| Adapted pipeline vs baseline-only pipeline | ⏳ waiting for G and L |
| 60 frames from 6 SmartDoc documents | ✅ |

> Proposal quote (4.2): "We will print 12 single-column English documents … three angle categories,
> two lighting conditions, and two focus settings. This gives 48 photographs per member and 144 in total."

> Proposal quote (5.4): "Ian will adapt B1 by adding reflective padding and edge tapering before
> inverse filtering … B2 provides the second restoration method."
