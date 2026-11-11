# ECE 253 — Smartphone Document OCR Enhancement

Classical image-processing pipeline that corrects **perspective (G)**, **illumination (L)**,
and **defocus blur (B)** on smartphone photos of printed pages, then measures OCR accuracy.
No ML models are trained — OpenCV / scikit-image / Tesseract only.

## Pipeline order

`Input -> B (deblur) -> G (rectify) -> L (illumination) -> OCR`

Deblur runs first, before any resizing/binarization.

## Ownership

| Member  | Module                | Baselines -> Adaptation                                   | Shared infra              |
|---------|-----------------------|-----------------------------------------------------------|---------------------------|
| Tianyu  | Perspective (G)       | G1 Canny edges, G2 Otsu mask -> closing + filtering       | Pipeline integration + geometry metrics |
| Rob     | Illumination (L)      | L1 Otsu, L2 Sauvola -> bg-normalization + window scaling  | OCR harness (this repo's `harness/`) |
| Ian     | Defocus blur (B)      | B1 Wiener, B2 Richardson-Lucy -> padding + edge tapering  | Capture pilot + synthetic diagnostics |

## Agreed settings (frozen)

- **Module I/O contract:** input = grayscale `float32` in `[0,1]`; every module returns
  `(image, params: dict, failure: bool)`; on failure, pass the input through unchanged and set `failure=True`.
- **Image size:** resize so the page's long edge = **2000 px** (confirm in pilot).
- **Tesseract:** `lang=eng`, `--oem 1`, `--psm 3`, `--dpi 300` (pinned v5.3.x).
- **CER:** `jiwer.cer` after whitespace-collapse + strip; case and punctuation preserved.
- **Aggregation:** average CER within a document, then across documents.

## Data split (freeze before any tuning)

Each member assigns 2 of their 4 documents to **dev**, 2 to **test** (6 dev / 6 test total).
All views of a document stay on the same side. See `split.csv`.

## Repo layout

```
modules/      geometry.py, illumination.py, deblur.py   (the three correction modules)
harness/      run_ocr.py, compute_cer.py                (shared OCR + metric)
results/      comparison tables, figures
split.csv     dev/test assignment per document
manifest.csv  photo filename -> capture metadata
```

Photos (the 144 images) live on the shared **Google Drive** folder, not in this repo.

## Workflow (GitHub Desktop)

Pull before you start, commit your changes, push when done. Each person mostly edits their
own module file, so collisions are rare.
