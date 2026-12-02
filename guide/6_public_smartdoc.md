# 6 · Public data: SmartDoc

[← back to README](../README.md)

The course requires an existing dataset as well as our own photos. The proposal (4.3) promised:

> "For an external check, we will preselect 60 nonadjacent frames from six SmartDoc document
> identities … Public-data results will be reported separately."

## What we used

- **SmartDoc 2015, Challenge 1** (ICDAR 2015, CC BY 4.0): phone-video frames of printed pages,
  with the page's 4 corners labelled in every frame.
  Source: <https://github.com/jchazalon/smartdoc15-ch1-dataset> (v2.0.0).
- **60 frames**: 6 documents (datasheet, letter, magazine, paper, patent, tax, each `001`) × 5
  backgrounds × 2 frames (at 1/3 and 2/3 of each video). Picked by rule before any method ran.
- In the repo: `data/public_smartdoc/` has the frames, `selection.csv` (with corners) and the 6
  clean scans. Script: `experiments/public_smartdoc.py`.

![60 frames](figures/smartdoc_60_frames.png)

## Result for B

| 60 frames | Full-page CER |
|---|---|
| No fix | 87.0% |
| B (gated) | 86.3% |

- In these 1080p video frames the page is only about **581 px tall**, so the text is too small for
  OCR, with or without B. **B can't bring back detail the camera never captured.**

![close-up](figures/smartdoc_closeup.png)

- The gate deblurred every frame: an enlarged low-resolution page looks blurry to it.
- The OCR answer key here is Tesseract on the clean scan, **not checked by hand**, so these
  numbers are indicative only.

## Main use: G

The labelled corners make SmartDoc a proper public test for Tianyu's page detection
(corner error, overlap/IoU, failure rate) on the same 60 frames.
