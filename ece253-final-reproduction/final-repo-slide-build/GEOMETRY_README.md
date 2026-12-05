# Local geometry module for final-slide experiments

`geometry_local.py` is a local implementation of the G1/G2 contract described in
the repository snapshot. It does not change `final-repo`, whose geometry module
remains a stub. All examples and diagnostics use captured photographs.

```python
import json
import geometry_local
params = json.loads(open('geometry_params.json').read())
rectified, used, failed = geometry_local.apply(gray_float32, params)
```

Input is an upright, 2-D grayscale float32 image in [0,1]. The shared pipeline
should load it at long edge 2000 as specified by its OCR settings. Detection uses
a copy downscaled to long edge 1000. No filename, angle/focus/lighting label,
OCR answer, page text, manual corner or test statistic enters `apply`.

The methods use Canny (13/33, Gaussian sigma1.4) or a global Otsu mask, then the
largest admissible convex four-vertex contour. Polygon tolerance is 2% of the
contour perimeter; minimum area is 10% of the detector image. Short sides and
quadrilaterals touching the image frame are rejected. These checks are common to
all variants. The closing variant adds a 3x3 morphological closing before contour
extraction. It can connect edge gaps but also join unrelated boundaries.

Accepted corners are mapped to the input coordinate system. The image is warped
to **1545x2000** using the known portrait US Letter paper ratio 8.5/11, linear
interpolation, and white border fill. The ratio is an explicit page-format prior,
not measured ground truth. A failure returns an exact float32 copy of the input;
the caller must retain that photo in OCR evaluation. `used` records input/output
sizes, candidate corners, the homography, parameters and the failure reason.

## Development-only check and selection

Only D05 and D06 were opened for development (24 photos). Three predefined
variants were evaluated; no test photo or OCR score was used for selection and
no threshold grid search was performed. `geometry_params.json` freezes the
selected Canny+closing configuration. `geometry_variants.json` contains all three.
The module default intentionally remains the Canny baseline; load the selected
JSON explicitly for the combined pipeline.

| Variant | Returned candidate | Unchanged-input fallback |
|---|---:|---:|
| Canny | 0/24 | 24/24 |
| Otsu | 1/24 | 23/24 |
| Canny + 3x3 closing | 4/24 | 20/24 |

The closing candidates visually follow page boundaries. These are **candidate
counts, not verified detection accuracy**. There are no local corner annotations,
so no local page IoU or corner-error result is claimed. Many 20/40-degree dev
crops visibly omit bottom paper corners; all tilted dev examples fell back. The
module cannot infer a missing physical corner from an image boundary. Several
photos contain stacked papers, curled edges or shadows that can confuse contours.

The experiment starts after the repository's manual crop and orientation step.
The crop's extra 2% margin is a fraction of the original frame, not of the page.
Do not apply `crop_boxes.csv` again. These are two development documents with
repeated views, not 24 independent documents. Test results and public-data
transfer should use the frozen parameters without further adjustment.

`geometry_dev/` contains the contact sheets, selected overlay/warp previews,
per-photo diagnostics, and the exact returned metadata. Green outlines are
algorithm candidates. `geometry_freeze_record.json` records the source hash and
contract-check results. Neither this module nor its diagnostics sends email,
changes a remote repository, or uses synthetic image degradation.
