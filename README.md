# ECE 253 — Classical Preprocessing for Smartphone Document OCR (Group 17)

**Team (equal 1/3 contributions):** Tianyu Li, Rob Liu, Ian Pan — University of California San Diego, Fall 2026

Smartphone photos of printed pages are often degraded by **defocus blur (B)**, **perspective tilt (G)**, and **cast shadows / uneven illumination (L)**. This repository contains the complete classical image-processing pipeline, self-collected 144-photo dataset, 60-frame SmartDoc 2015 check, evaluation harness (fixed pretrained Tesseract 5.3.4 English LSTM — no model is trained), saved experiment tables, and reproduction scripts for our ECE 253 Final Project Report.

![pipeline](guide/figures/pipeline.png)

## Team Ownership & Pipeline Stages

| Stage | Artifact | Owners | Implemented Methods | Key Code / Config |
|---|---|---|---|---|
| **Brightness** | Dark-photo safeguard | Ian | Brighten-only 99.5th-percentile gain (`g ∈ [1, 8]`) + noise-aware B gate | `modules/brightness.py`, `configs/brightness_frozen.yaml` |
| **B** | Defocus blur | Ian | Gated Gaussian Wiener (`σ = 3.5, K = 0.015`, 22 px reflection pad, 8 px cosine taper) vs. disk Wiener & Richardson–Lucy | `modules/deblur.py`, `configs/deblur_frozen.yaml` |
| **G** | Perspective tilt | Tianyu & Ian | Corner-free text-line vanishing-point rectification (`RANSAC` + width fix + `≤ 1°` self-check & retries + close-up fallback) vs. 4-corner quadrilateral baseline | `modules/geometry.py`, `modules/geometry_lines.py`, `modules/geometry_closeup.py`, `configs/geometry_lines_frozen.yaml` |
| **L** | Uneven illumination / shadow | Rob & Tianyu | Global Otsu, fixed-window plain Sauvola (`L_85`, 85 px window), and text-height-adaptive background-normalized Sauvola (`L_norm`) | `modules/illumination.py`, `ece253-final-reproduction/final-repo-slide-build/illumination_local.py` |

---

## Pinned Report Commits (Final Report Section 9)

This `main` branch merges all three team branches so every module, dataset file, and saved result is available in one place. To inspect the exact immutable snapshots cited in **Section 9 / References [14–16]** of the Final Project Report (left untouched on their branches):

| Reference | Branch & Commit | Contents |
|---|---|---|
| **Merged `main`** | `main` (this branch) | Unified codebase combining `Ian/dev`, `rob/illumination`, `Tianyu-Li`, and the Dec 8 matched `L_rob` check (`033ce21`) |
| **Ref [14]** | [`Ian/dev` @ `d461c1b`](https://github.com/robliu0122/Ece253-project-doc/tree/d461c1b0e3eb62e8f181332f605452f0f0e89b39) | Main B, G, brightness safeguard, OCR harness, 144-photo & SmartDoc datasets, and main test results |
| **Ref [15]** | [`rob/illumination` @ `69ffc01`](https://github.com/robliu0122/Ece253-project-doc/tree/69ffc01b8da32f447202dbde77d2d67a432cdf40) | Rob's illumination module (`modules/illumination.py`, `L_norm`), Windows OCR harness fix, and separate Tesseract 5.4.0 illumination study |
| **Ref [16]** | [`Tianyu-Li` @ `d4981b2`](https://github.com/robliu0122/Ece253-project-doc/tree/d4981b21392b31baf597b0fbe253f7cc617394d4/ece253-final-reproduction) | Fixed-window Sauvola (`L_85`) helper (`illumination_local.py`, `illumination_params.json`) and geometry / public-data reproduction tools |

---

## Headline Results (Final Report Tables 4 & 5)

All metrics are **Character Error Rate (CER %, lower is better)** on the 6-document unseen test split (`D03, D04, D07, D08, D11, D12`; 72 photos total), aggregated by **per-document median, then mean across the 6 documents**, using Tesseract 5.3.4 (`-l eng --oem 1 --psm 6 --dpi 300 -c preserve_interword_spaces=1`, 2000 px long edge). Because adaptive G and the brightness safeguard were revised after inspecting earlier test results, these final numbers are labeled **exploratory**.

### All 72 Test Photos (Main Exploratory Revision, `L_85`)

| Configuration | Whole Page | 16 pt Body | 12 pt Body | 10 pt Body |
|---|---:|---:|---:|---:|
| Raw | 70.0% | 76.0% | 65.3% | 74.2% |
| B (gated Gaussian Wiener) | 62.5% | 68.6% | 53.9% | 66.1% |
| B + L_85 | 63.4% | 64.0% | 56.1% | 69.4% |
| B + G (adaptive text-line) | 49.3% | 42.2% | 46.5% | 48.2% |
| **B + G + L_85** | **43.3%** | **20.3%** | **37.9%** | **47.8%** |

### Explicit Three-Artifact Subgroup (12 Test Photos: 20°/40° Tilt + Shadow + Defocus)

| Configuration | Whole Page | 16 pt Body | 12 pt Body | 10 pt Body |
|---|---:|---:|---:|---:|
| Raw | 91.3% | 86.8% | 92.3% | 93.7% |
| B | 81.8% | 75.7% | 82.4% | 85.4% |
| B + L_85 | 73.4% | 71.7% | 72.8% | **74.7%** |
| B + G | 73.4% | 65.2% | 73.9% | 78.7% |
| **B + G + L_85** | **68.4%** | **52.1%** | **72.4%** | 75.3% |

- **Isolated defocus (6 flat, uniform, defocused test photos, 16 pt CER):** Raw `65.3%` → Disk Wiener `51.9%` → Gaussian Richardson–Lucy `44.4%` → **Gaussian Wiener + pad/taper `37.6%`**.
- **Isolated perspective (6 sharp, uniform, 40° test photos, 16 pt CER):** Raw `71.6%` → B+G **`0.2%`** (whole page `55.8% → 4.9%`).
- **Separate illumination run (Rob's `69ffc01` snapshot, earlier G, Tesseract 5.4.0):** No L `45.6%` → Plain Sauvola `30.9%` → Background-normalized Sauvola `L_norm` **`26.5%`** (16 pt CER); matched Dec 8 exploratory rerun on `d461c1b` + Tesseract 5.3.4 is also saved in `results/geometry_lines/test_adaptive_G_Lrob*.json` (`L_norm` `32.1%` 16 pt / `57.8%` page; Rob's `sauvola` with `window=85` reproduces `20.3%` identically).
- **Public dataset check (60 SmartDoc 2015 frames):** Corner G improves mean corner-angle error `6.1° → 4.5°` (while text-line G yields `7.7°` because whole pages are only ~581 px tall); B moves OCR error `87.0% → 86.3%`.

![deblur before and after](guide/figures/deblur_v2_samples.png)
![text-line geometry](guide/figures/g_how_it_works.png)

---

## Repository Layout & Dataset

```
modules/                     Classical stages: brightness.py, deblur.py, geometry.py,
                             geometry_lines.py, geometry_closeup.py, illumination.py
configs/                     Frozen YAML configs (brightness, deblur, geometry_lines, ocr)
harness/                     Shared OCR runner (run_ocr.py) and CER alignment (compute_cer.py)
experiments/                 Evaluation scripts (run_test.py, eval_geometry.py,
                             eval_illumination*.py, public_smartdoc_geometry.py, ...)
data/
  photos/                    144 curated upright photos (12 docs x 3 tilts x 2 lightings x 2 focus)
                             + crop_boxes.csv (recorded crop coordinates & rotations)
  page_text/                 12 ground-truth text files (title + 10/12/16 pt body blocks)
  printed_pages/             12 printed US-Letter PDFs + SOURCES.md (Wikipedia CC BY-SA attributions)
  public_smartdoc/           60 fixed SmartDoc 2015 frames + corner annotations
manifest.csv, split.csv      Document-disjoint dev/test split (6 dev / 6 test) and photo manifest
results/                     All saved CSV/JSON experiment tables and figures (Report Table 8)
ece253-final-reproduction/   Tianyu's L_85 helper (illumination_local.py, illumination_params.json)
                             and geometry / public-data evaluation package
guide/                       Detailed project chapters (1-7), figures, and explainer videos
```

### Principal Saved Result Files (Final Report Table 8)

- **Raw, B, and deblur comparisons:** `results/test/per_image.csv`
- **Main G and `L_85` (with brightness safeguard):** `results/geometry_lines/test_adaptive_G_L_bright.json`
- **Pre-brightness check:** `results/geometry_lines/test_adaptive_G_L.json`
- **Stage order check (`B→G` vs `G→B` on dev):** `results/geometry_lines/order_dev.json`
- **Dark-photo and scale stress tests:** `results/geometry_lines/sizes_pipeline_dev.json`
- **Rob's separate illumination study:** `results/illumination_inpipeline/per_image.csv` (and `results/illumination/per_image.csv`)
- **Dec 8 matched Rob `L_norm` / `sauvola85` check (exploratory):** `results/geometry_lines/test_adaptive_G_Lrob_bright.json`, `results/geometry_lines/test_adaptive_G_Lrob_sauvola85_bright.json`

---

## Reproducing the Experiments

### 1. Environment Setup

Requires **Python 3.12+** and **Tesseract 5.3.4** (`eng` `tessdata_fast` model; see `configs/ocr.yaml` and `guide/7_next_steps.md`).

```bash
git clone https://github.com/robliu0122/Ece253-project-doc.git
cd Ece253-project-doc
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy opencv-python-headless scikit-image pillow pyyaml jiwer rapidfuzz openpyxl matplotlib
```

### 2. Run Evaluations

```bash
# Raw and deblurring (B) test evaluation + Wiener / Richardson-Lucy / disk comparisons
python experiments/run_test.py

# Main adaptive text-line G + fixed-window Sauvola (L_85) test evaluation
ECE253_L_DIR=ece253-final-reproduction/final-repo-slide-build \
  python experiments/eval_geometry.py test '{"adaptive_G": {"method": "lines"}}' --with-L --brightness

# Matched test evaluation using Rob's modules/illumination.py (L_norm)
python experiments/eval_geometry.py test '{"adaptive_G": {"method": "lines"}}' --with-L --L-rob --brightness

# Rob's isolated and in-pipeline illumination benchmarks (Otsu, Sauvola, L_norm)
python experiments/eval_illumination.py
python experiments/eval_illumination_inpipeline.py

# Public SmartDoc 2015 geometry evaluation (60 frames)
python experiments/public_smartdoc_geometry.py
```

---

## Project Guide Chapters

| # | Chapter | Contents |
|---|---|---|
| 1 | [Requirements](guide/1_requirements.md) | Course rules, proposal mapping, checklist |
| 2 | [Pages and photos](guide/2_pages_and_photos.md) | Document ownership, capture protocol, cropping, corners |
| 3 | [How we score](guide/3_how_we_score.md) | OCR settings, CER alignment, 16 pt body metric rationale |
| 4 | [Deblurring (B)](guide/4_deblur_B.md) | Wiener vs. Richardson–Lucy, sharpness gate, ablations |
| 5 | [Pipeline and test run](guide/5_pipeline_and_test.md) | Stage combinations and test-set results |
| 6 | [Public data (SmartDoc)](guide/6_public_smartdoc.md) | Outside dataset setup and results |
| 7 | [Next steps & setup](guide/7_next_steps.md) | Detailed environment setup and run commands |
