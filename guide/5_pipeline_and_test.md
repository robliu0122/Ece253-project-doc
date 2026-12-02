# 5 · Pipeline and test run

[← back to README](../README.md)

![pipeline](figures/pipeline.png)

- Each photo is turned to grayscale and resized to a 2000 px long edge, then the order is fixed:
  **B → G → L → OCR**. B goes first, before any rectifying or binarisation.
- Every module takes a grayscale image in [0, 1] and returns `(image, settings, failed?)`.
  If a module fails, it passes the image through unchanged.

## The test run (`experiments/run_test.py`)

- Runs **once**, on the 6 test pages D03, D04, D07, D08, D11, D12 (72 photos), with all settings frozen.
- Two parts:
  1. **B methods**: every B variant with and without the gate ([chapter 4](4_deblur_B.md)).
  2. **Team pipeline**: raw + all 7 combinations: B, G, L, B+G, B+L, G+L, B+G+L.
- Output in `results/test/`:
  - `per_image.csv`: every photo × method, with CER for 16/12/10 pt and full page, runtime, gate decision
  - `summary.csv`: averaged per page first, then across pages, by angle, light and focus
  - `crops/`: example images for slides

## Status

| Part | Status |
|---|---|
| B methods | ✅ done (Dec 2) |
| Team combinations | ⏳ G and L are still placeholders that pass the image through unchanged; rows show B's effect only |
| Baseline-only pipeline | ⏳ to add once G and L land |

## What still has to run (proposal 5.5)

> "The adapted pipeline will be compared with a development-selected unmodified-baseline
> combination, then each modification will be disabled in turn."

1. When Tianyu and Rob push `modules/geometry.py`, `modules/illumination.py` and
   `configs/geometry_frozen.yaml` / `configs/illumination_frozen.yaml`: re-run `run_test.py`.
   B stays frozen.
2. Add a second set of combinations that uses only the unmodified baselines (plain disk Wiener or
   Richardson–Lucy for B, plus G's and L's best plain baselines), so the adapted pipeline can be
   compared against it.
3. G and L are scored the same way: per-size CER, dev pages for tuning, test pages once.
