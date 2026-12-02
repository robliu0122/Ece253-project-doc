# 7 · Next steps and how to run things

[← back to README](../README.md)

## To-do

```text
1. 📨 Team (today)        Ian        message Tianyu + Rob (below)
2. 🔁 Final runs          Claude     when G + L land: re-run the test, add the baseline-only pipeline
3. 📐 Page corners        Tianyu?    mark corners so G can be scored
4. 🎤 Slides              everyone   8 min, 3 speakers; upload by midnight Dec 7
5. 📝 Report              everyone   ICASSP format, Dec 11
```

**Slides for B:** the headline table · sharp / blurry / deblurred picture · disk vs Gaussian ·
gate plot · best gain + worst loss · SmartDoc limitation.

**Report section B:** methods (Wiener, Richardson–Lucy), the three changes, dev-only tuning,
test results by condition, failure cases, the synthetic test, the 16 pt metric and why, and the
disk → Gaussian change from the proposal.

## Message for Tianyu and Rob

> Hey both, everything is on GitHub (`Ian/dev`); start with the README.
> • All 144 photos are in `data/photos/`, cropped to the page and upright.
> • **OCR settings:** please reply OK to freeze `configs/ocr.yaml`: Tesseract 5.3.4, `eng`,
>   `--oem 1 --psm 6 --dpi 300 -c preserve_interword_spaces=1`, long edge 2000 px.
> • **Scoring:** `harness/compute_cer.py` gives the error per text size; the headline is 16 pt,
>   plus 10/12 pt and full page. Tune on your dev pages only (D05/D06, D09/D10).
> • **B is frozen:** 0° uniform blurry, 16 pt error 65.3% → 37.6% on test.
> • **Need from you:** your module + `configs/geometry_frozen.yaml` / `configs/illumination_frozen.yaml`.
>   Then `experiments/run_test.py` gives all 8 combinations.
> • Tianyu: G's scores need the 4 page corners per photo (`tools/mark_corners.py`). SmartDoc
>   frames with corners are in `data/public_smartdoc/`. Will you mark ours, or should I make a draft?

## Setup

```bash
git clone https://github.com/robliu0122/Ece253-project-doc.git && cd Ece253-project-doc && git checkout Ian/dev
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy scipy opencv-python scikit-image pillow \
    pytesseract jiwer rapidfuzz openpyxl pyyaml reportlab pypdfium2 matplotlib pandas
# Tesseract 5.3.x with the standard eng model:
#   conda install -c conda-forge tesseract=5.3.4     or     sudo apt install tesseract-ocr
```

## Commands

| Step | Command | Output |
|---|---|---|
| 5 synthetic test | `.venv/bin/python experiments/synthetic_blur.py` | `results/synthetic/` |
| 6 sharpness gate | `.venv/bin/python experiments/tune_gate.py` | `results/gate/` |
| 7 tune B (dev) | `.venv/bin/python experiments/tune_deblur.py` | `results/tuning/`, `configs/deblur_frozen.yaml` |
| 8 test run | `.venv/bin/python experiments/run_test.py` | `results/test/` |
| public check | `.venv/bin/python experiments/public_smartdoc.py` | `results/public/` |
| redo crops | `.venv/bin/python tools/crop_to_page.py` | `data/photos/` (needs the originals) |
| mark corners | `.venv/bin/python tools/mark_corners.py --owner ian` | `data/capture_log.xlsx` |
| redraw figures | `.venv/bin/python tools/make_guide_figures.py` | `guide/figures/` |

⚠️ Step 7 rewrites the frozen B settings. Don't re-run it now that B is frozen.

## Repo notes

- Branch: `Ian/dev` on github.com/robliu0122/Ece253-project-doc.
- Not in git: `data/photos_original/` (520 MB of full-frame originals) and `results/logs/`.
