# 3 · How we score

[← back to README](../README.md)

## OCR settings (`configs/ocr.yaml`)

| Setting | Value |
|---|---|
| Engine | Tesseract **5.3.4** (leptonica 1.83.1), standard `eng` model (tessdata_fast, ~4 MB) |
| Flags | `-l eng --oem 1 --psm 6 --dpi 300 -c preserve_interword_spaces=1` |
| Input | grayscale, resized so the long edge is **2000 px** |
| Status | ⏳ **draft**: Tianyu and Rob must OK `psm 6` (the old README said `psm 3`) before it is frozen |

The message proposing these settings: [ocr_settings_proposal.md](ocr_settings_proposal.md).
Teammates need nothing else: the same Tesseract version, the same 2000 px resize, and the
scripts in `harness/`.

## The error rate: CER

**CER = (wrong + missing + extra characters) ÷ characters in the correct text.**
0% = perfect, 100% ≈ nothing right. Spaces and line breaks are collapsed; capitals and
punctuation count. Empty OCR output = 100%.

## Error per text size (the headline number)

Each page has a title and blocks at 10, 12 and 16 pt. `harness/compute_cer.py` lines the OCR
output up with the whole page text once, then charges each error to the block it falls in.
Junk from the page edges counts only in the full-page CER.

**We report the 16 pt CER as the headline**, and always show 10 pt, 12 pt and full page beside it.

Why 16 pt:
- Defocus wipes out small text completely; 16 pt is the size where blur is bad but recoverable.
- It makes one fair, fixed rule for every photo and every method (G and L should use it too).

## Averaging

Median per page first, then the mean across pages, so a page with many photos doesn't count extra.

## Lesson learned: the "garbage floor"

The first B tuning scored the full page and picked a big blur radius that looked like a gain
(91% → 76%). In fact OCR was outputting **garbage of about the right length**, which scores
~75% even though nothing is right, while a short raw output scores ~90%.

![ringing garbage](figures/deblur_dev_samples.png)

Scoring the 16 pt block and reading the OCR text exposed this. The retune
([chapter 4](4_deblur_B.md)) produced real, readable text instead.
