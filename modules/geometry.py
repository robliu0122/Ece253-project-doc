"""Perspective / geometry module (G) -- owner: Tianyu.

Contract (agreed in kickoff):
    input : grayscale image, float32, values in [0, 1]
    return: (image, params, failure)
        image   - rectified grayscale float32 in [0, 1] (input passed through on failure)
        params  - dict of parameters actually used
        failure - True if page detection failed

Baselines:  G1 = Canny edges + contour/polygon, G2 = Otsu mask + same extraction.
Adaptation: morphological closing + reject non-convex / tiny quadrilaterals.
"""
import numpy as np


def apply(image: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, dict, bool]:
    raise NotImplementedError("G1/G2 baselines and closing+filtering adaptation")
