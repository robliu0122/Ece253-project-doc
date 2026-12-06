# ECE 253 · Smartphone Document OCR · Group 17

Phone photos of printed pages often come out **blurry (B)**, **tilted (G)** or **shadowed (L)**.
We fix each problem with classical image processing (no machine learning) and measure how much
better OCR reads the page.

![pipeline](guide/figures/pipeline.png)

| | Problem | Owner | Status |
|---|---|---|---|
| **B** | defocus blur | Ian | ✅ done, frozen, tested |
| **G** | tilted page | Tianyu (+ Ian) | ✅ new text-line G, frozen on dev, tested (see below) |
| **L** | shadows / uneven light | Rob | ⏳ waiting |

## Headline result (B)

Flat page, even light, out of focus. Error on the 16 pt text (lower is better):

| | Dev pages (used for tuning) | Test pages (never seen) |
|---|---|---|
| Blurry photo, no fix | 74.7% | 65.3% |
| B2 · Richardson–Lucy (comparison method) | 25.2% | 44.4% |
| **B1 · Wiener + our changes (used in the pipeline)** | **17.3%** | **37.6%** |

Both methods use the same Gaussian blur model, padding and taper; Wiener won, so it's the B that
runs in the pipeline. Details: [chapter 4](guide/4_deblur_B.md).

![before and after](guide/figures/deblur_v2_samples.png)

## G: straighten from text lines (Dec 4)

Our tilted photos never show the page's bottom corners, so the proposal's corner-based G found
0 of 96. The new G (`modules/geometry_lines.py`) uses the text lines instead (they fan out toward
one point), plus a width fix so letters get their flat shape back. Frozen on dev pages
(`configs/geometry_lines_frozen.yaml`).

Test pages, 16 pt error, all 72 photos (frozen B, then G, then Tianyu's Sauvola L):

| | B | + G corners (proposal) | + G text lines (adaptive) | + L |
|---|---|---|---|---|
| All 72 photos | 68.6% | 69.4% | 41.9% | **20.0%** |
| 40° even light, sharp | 71.6% | 71.6% | **0.3%** | 3.4% |

**Adaptive G** (Dec 5, exploratory: changed after the first test runs):
- measures letter height (re-checking on smaller copies when many blobs are "too tall"), then keeps the
  1000 px copy and **enlarges the window** to fit the letters (31×31 at our size, ~209×209 at 6×);
- warps only the area around the text; self-check (lines within 1°) with retries, else the photo is unchanged;
- **close-up fallback** (`modules/geometry_closeup.py`): when only a small patch of page is visible,
  rotation and slant are found by profile search (no line meeting point needed).

Range on 12 tilted dev photos (photos straightened): 0.2×–4× 12/12, 6× 12/12, 8× 10/12.
OCR error on visible text, no G → G: 3× 14.5 → 4.8%, 4× 13.8 → 5.1%, 6× 24.3 → 20.9%, 8× 64.5 → 52.2%.
Test pages, B+G+L, 16 pt: **20.3%**. The order stays B → G → L (G → B was worse on dev, 46.4% vs 41.7%).
Tried and not adopted: variance-triggered window (no sweet spot, `results/geometry_lines/tune_variance_trigger.json`),
distribution-driven window search, ratio-free G from upright strokes, B v2.
Figures: `guide/figures/g_*.png`. Narrated explainer videos: `guide/videos/`.

- Corners first with text lines as fallback was worse on dev, so corners are kept only as the proposal baseline.
- SmartDoc: corner G improves page angle 6.1° → 4.5°; text-line G finds too little text there (48/60 frames).
- B v2 (blur strength per strip) was tried on dev, no real gain, **not adopted** (`results/deblur_v2/`).
- Scripts: `experiments/eval_geometry.py`, `experiments/public_smartdoc_geometry.py`, `experiments/eval_deblur_v2.py`.

**Dark photos** (Dec 6, exploratory, frozen in `configs/brightness_frozen.yaml`): photos darkened to ×0.3 broke
the pipeline. G fills the warped border with white, so OCR read the dark page as ink, and B's sharpness gate scales
with brightness². Two relative fixes:
- `modules/brightness.py`, the new first step (brightness → B → G → L): clip to [0, 1], then brighten only if the
  brightest paper (99.5th percentile) is below 0.80. None of our 144 photos is that dark, so none is changed.
- Noise-aware B gate (`gate.noise_aware` in `configs/deblur_frozen.yaml`): subtracts only the camera noise above our
  photos' normal level, so a brightened noisy photo isn't mistaken for a sharp one. Changes 0 of 144 decisions.

Test B+G+L 16 pt stays **20.3%**. Dev at ×0.3: G alone 100% → 14.9%, B+G+L 16 pt 50.3% → 24.1%
(`results/geometry_lines/sizes_pipeline_dev.json`, `experiments/eval_sizes_pipeline.py`).
Limits: ×0.07 is not recoverable; B runs on every enlarged (2–4×) crop and hurts there; L's 85 px window is fixed.

## Public data check (SmartDoc)

The course also requires an existing dataset, so we test on **SmartDoc 2015** (ICDAR, phone video
of printed pages with the 4 page corners labelled).

- **60 frames**, picked by a fixed rule before any method ran (so no hand-picking): 6 documents
  (datasheet, letter, magazine, paper, patent, tax) × 5 backgrounds × 2 frames.
  Nothing for you to select. They're in `data/public_smartdoc/`.
- **Result for B:** 87.0% → 86.3% full-page error. In video frames the page is only about 580 px tall, so the
  text is too small to read with or without B: **deblurring can't recover detail the camera never captured.**
- **Main use:** a public test for G (Tianyu), using the labelled corners. Details: [chapter 6](guide/6_public_smartdoc.md).

## Read the guide

| # | Chapter | What's inside |
|---|---|---|
| 1 | [Requirements](guide/1_requirements.md) | course rules, what we promised, checklist, deadlines |
| 2 | [Pages and photos](guide/2_pages_and_photos.md) | who has which page, how photos were taken and processed, page corners |
| 3 | [How we score](guide/3_how_we_score.md) | OCR settings, error rate (CER), why the 16 pt text |
| 4 | [Deblurring (B)](guide/4_deblur_B.md) | Wiener vs Richardson–Lucy, sharpness gate, tuning, results |
| 5 | [Pipeline and test run](guide/5_pipeline_and_test.md) | the 8 combinations, test pages, what's still missing |
| 6 | [Public data (SmartDoc)](guide/6_public_smartdoc.md) | the outside dataset check |
| 7 | [Next steps](guide/7_next_steps.md) | to-do list, message for the team, how to run things |

## What's where

![repo map](guide/figures/repo_map.png)

## Progress

![progress](guide/figures/progress.png)

## Quick start

```bash
git clone https://github.com/robliu0122/Ece253-project-doc.git && cd Ece253-project-doc
git checkout Ian/dev                      # everything, including the 144 photos
# Python 3.12 + Tesseract 5.3.x — full setup in guide/7_next_steps.md
.venv/bin/python experiments/run_test.py  # the final test run
```
