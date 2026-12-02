# ECE 253 — Smartphone Document OCR (Group 17)

Classical image processing that fixes three problems in phone photos of printed pages, then
measures how much OCR improves. No machine learning: OpenCV, scikit-image and Tesseract only.

| Module | Fixes | Owner | Code |
|---|---|---|---|
| **B** — deblur | defocus blur | Ian | `modules/deblur.py` (done, frozen) |
| **G** — geometry | tilted / perspective page | Tianyu | `modules/geometry.py` (stub) |
| **L** — illumination | shadows, uneven light | Rob | `modules/illumination.py` (stub) |

Pipeline order is fixed: `photo → B → G → L → OCR`. Every module takes a grayscale `float32`
image in `[0, 1]` and returns `(image, params, failure)`; on failure it returns the input unchanged.

---

## Status (Dec 2)

- 12 pages printed, **144 photos** taken (12 per page: 3 angles × 2 lights × 2 focus),
  cropped to the page and turned upright.
- **B is frozen** and tested on the held-out test pages:

  | 0° uniform light, blurred (test) | 16 pt CER | Full-page CER |
  |---|---|---|
  | Raw photo | 65.3% | 79.1% |
  | B (frozen) | **37.6%** | **58.7%** |

  On the dev pages the same setting gives 74.7% → 17.3% (16 pt).
- **Waiting on:** Tianyu's G and Rob's L (code + frozen settings), and team OK to freeze the OCR
  settings in `configs/ocr.yaml` (currently draft, `psm 6`). After that, re-run step 8 below.

---

## What's where

```text
configs/
  ocr.yaml                 Tesseract settings (DRAFT until the team agrees)
  OCR_CONFIG_PROPOSAL.md   the message proposing those settings
  deblur_frozen.yaml       B's frozen settings (Gaussian Wiener, sigma 3.5, K 0.015) + gate threshold

data/
  printed_pages/           D01.pdf … D12.pdf — the pages we printed; SOURCES.md (Wikipedia, CC BY-SA 4.0)
  page_text/               D01.txt … D12.txt — the correct text of each page (the answer key OCR is scored against)
  capture_log.xlsx / .csv  one row per photo: page, angle, light, focus, phone, time, corners
  photos/<owner>/          the 144 photos, cropped to the page and upright    (NOT in git)
  photos/crop_boxes.csv    page box + rotation used to make each cropped photo
  photos/rename_plan.csv   which original IMG_xxxx.JPG became which photo name
  photos_original/<owner>/ the original full-frame phone photos               (NOT in git)

modules/                   deblur.py (B), geometry.py (G), illumination.py (L)
harness/
  run_ocr.py               runs Tesseract with configs/ocr.yaml
  compute_cer.py           CER for the whole page and for each text size (title, 10, 12, 16 pt)

tools/                     one-off helpers
  build_docs.py            makes the 12 PDFs and their page text
  build_capture_log.py     makes the empty 144-row capture log
  fill_log_from_exif.py    fills phone model / time into the log from the photos
  crop_to_page.py          makes data/photos/ from data/photos_original/ using crop_boxes.csv
  mark_corners.py          click the 4 page corners per photo (needed to score G)

experiments/               the numbered steps below
results/
  synthetic/               step 5 — synthetic blur test (PSNR, SSIM, CER)
  gate/                    step 6 — sharpness gate plot and threshold
  tuning/                  step 7 — dev tuning grids
  test/                    step 8 — per_image.csv, summary.csv, crops/ (example figures)

split.csv                  which pages are dev (tuning) and which are test
manifest.csv               every photo with its conditions, phone and time
```

### Pages and split

| Member | Dev (tuning only) | Test (held out until the frozen run) |
|---|---|---|
| Ian | D01, D02 | D03, D04 |
| Tianyu | D05, D06 | D07, D08 |
| Rob | D09, D10 | D11, D12 |

Photo names: `D05_a20_shadow_blur.jpg` = page D05, ~20° tilt, shadow, defocused.

---

## Setup

Photos are not in git (too big). Get **`ECE253_photos_cropped.zip`** (343 MB) from the shared
Drive and unzip it inside `data/` — it creates `data/photos/ian|tianyu|rob/` with all 144 cropped,
upright photos. That is all the experiments need. (The original full-frame photos are `144.zip`;
only `tools/crop_to_page.py` uses them.)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy scipy opencv-python scikit-image pillow \
    pytesseract jiwer rapidfuzz openpyxl pyyaml reportlab pypdfium2 matplotlib pandas
# Tesseract 5.3.x with the standard (tessdata_fast) eng model, e.g.
#   conda install -c conda-forge tesseract=5.3.4     or     sudo apt install tesseract-ocr
```

## Running the steps

```bash
.venv/bin/python experiments/synthetic_blur.py   # 5. blur sharp photos on purpose, test B
.venv/bin/python experiments/tune_gate.py        # 6. pick the sharpness-gate threshold (dev only)
.venv/bin/python experiments/tune_deblur.py      # 7. tune B on dev, writes configs/deblur_frozen.yaml
.venv/bin/python experiments/run_test.py         # 8. the one test run: B methods + all 8 B/G/L combos
```

Step 8 picks up `configs/geometry_frozen.yaml` and `configs/illumination_frozen.yaml` if they
exist. Until G and L are implemented it runs them as pass-through and flags them in the output.

---

## Agreed rules

- **OCR:** Tesseract 5.3.4, `eng`, `--oem 1 --psm 6 --dpi 300 -c preserve_interword_spaces=1`,
  photo resized so its long edge is 2000 px (draft — see `configs/ocr.yaml`).
- **CER** = (substitutions + deletions + insertions) / characters in the answer key. Whitespace is
  collapsed; case and punctuation count.
- **Per-size CER:** each page has a title and three blocks at 10, 12 and 16 pt. The OCR output is
  aligned to the whole answer key once and each error is charged to the block it falls in; junk
  outside the text (page edges) counts only in full-page CER. **16 pt CER is the headline number**
  (the size defocus leaves recoverable); 10 pt, 12 pt and full-page CER are always reported too.
- **Averaging:** median per page first, then the mean across pages.
- **Dev / test:** tune only on dev pages. Freeze settings, then run the test pages once.

## How B works (Ian)

Wiener deconvolution with a **Gaussian** blur model (σ = 3.5 px, K = 0.015). Real phone defocus
fits a Gaussian better than the textbook disk; the disk-model Wiener gets 51.9% on the same test
photos. Before filtering, the image is mirror-padded by 22 px and the padding is tapered over 8 px,
which stops ringing from the image border. A sharpness gate (Laplacian variance, threshold 0.00303)
skips B on photos that are already sharp; on test it skipped 34 of 36 sharp photos.
