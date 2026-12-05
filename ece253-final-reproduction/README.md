# ECE 253 final presentation: experiment reproduction

The final slide numbers came from classical image preprocessing followed by an existing Tesseract OCR model. No new model or checkpoint was trained. This folder preserves the actual evaluation runners, frozen parameters, input fingerprints and numeric evidence. It does not modify the team's original implementations.

## Verify the saved results without installing OCR

```sh
python verify_saved_results.py
```

This recomputes the slide-table aggregates from numeric rows, not OCR from pixels. The tables use the median per document followed by the unweighted mean of document medians. The evaluation includes all cases, including detector fallbacks.

## Re-run the experiment from the original captures

1. In a separate checkout named `final-repo` alongside `final-repo-slide-build` (or at the path specified by `ECE253_REPO`), check out `7730d5280db0046fe9294310a0a707872cec5d94` of the team repo. Use the recorded upstream capture log, page text, deblur code and data, not an arbitrary current branch. `input_manifest.json` in the build directory records the source input SHA-256 values. Use an exact checkout without line-ending conversion when checking input hashes.
2. Set up Python 3.12 with the recorded versions in `requirements-evaluation.txt`. Install Tesseract 5.3.4 separately, plus the English `tessdata_fast` model with SHA-256 `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`. The supplied runner checks version, hash, OCR flags and metric conventions before processing. Use a fresh disposable copy of this folder for reruns: outputs are written beneath the runner and can replace the saved tables there.
3. Set `ECE253_TESSERACT` to the executable and `ECE253_TESSDATA` to the directory containing `eng.traineddata`. Then run:

```sh
export ECE253_REPO=/absolute/path/to/final-repo
export ECE253_TESSERACT=/absolute/path/to/tesseract
export ECE253_TESSDATA=/absolute/path/to/tessdata
for phase in version sample dev_L dev_G test comparisons; do
  python final-repo-slide-build/run_evaluation_534.py "$phase" || exit
done
python final-repo-slide-build/evaluate_public_geometry.py --repo "$ECE253_REPO" --out ./smartdoc-rerun --metrics-only
```

The public geometry runner has one packaging-only change: `--metrics-only` skips optional Windows-font-dependent overlays without changing detector inputs, loops, or scores. The OCR runner, local G/L modules and selected parameters are unchanged from the delivered archive. The older OCR entry point `run_evaluation.py` is a dependency of the frozen wrapper; do not use it directly to match the slides.

## What the evidence means

- **B** = deblur (original repo implementation and parameters), **G** = perspective correction (local Canny + 3×3 closing), **L** = illumination correction (local Sauvola). Selection for L used the development set. The OCR engine runs on 2,000-pixel long-edge grayscale input, OEM 1, PSM 6, DPI 300. CER is case- and punctuation-sensitive after collapsing whitespace; a full-page alignment is used for the 16 pt block metric.
- Phone data: 144 distinct captures from 12 documents; six development documents and six test documents, 72 held-out photos. Some test documents had been evaluated previously. No new blind test or synthetic data is claimed.
- On the 12 photos with tilt, shadow, and blur, 16 pt CER moved from **85.8% to 72.8%**, full-page CER from **91.3% to 73.4%**. Geometry fell back on all 12 combined photos, so B+G+L equals B+L on this subset; it does not demonstrate successful perspective correction.
- The separate SmartDoc geometry test uses 60 frames, not the phone photos. Canny without closing scored mean IoU 0.296 with failures counted as zero; Canny with closing scored 0.294. Both methods returned candidates in 18 out of 60 cases.
- Slide 4's diagnostic is an edge mask for `D07_a40_uniform_sharp`, not a rectified result. Slide 7's pictured example is `D07_a40_shadow_blur`; the headline numbers aggregate all 12 combined-artifact photos, not just the pictured one.
- This shareable subset intentionally omits duplicate photos, OCR transcriptions, reference text copies, cached images, and personal workspace metadata. Use the original repository snapshot for inputs. See `ECE253_Results_and_Changes.md` for the original detailed results.
