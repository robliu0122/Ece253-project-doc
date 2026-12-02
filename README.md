# ECE 253 · Smartphone Document OCR · Group 17

Phone photos of printed pages often come out **blurry (B)**, **tilted (G)** or **shadowed (L)**.
We fix each problem with classical image processing (no machine learning) and measure how much
better OCR reads the page.

![pipeline](guide/figures/pipeline.png)

| | Problem | Owner | Status |
|---|---|---|---|
| **B** | defocus blur | Ian | ✅ done, frozen, tested |
| **G** | tilted page | Tianyu | ⏳ waiting |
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
