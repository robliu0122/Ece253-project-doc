"""Illumination module (L) -- owner: Rob.

Contract (agreed in kickoff):
    input : grayscale image, float32, values in [0, 1]
    return: (image, params, failure)
        image   - corrected grayscale float32 in [0, 1] (input passed through on failure)
        params  - dict of parameters actually used
        failure - True if the module could not process the image

Baselines:  L1 = Otsu binarization, L2 = Sauvola binarization.
Adaptation: background normalization (closing + smoothing + divide by floor) + Sauvola
            with window scaled to estimated text height.
"""
import numpy as np


def apply(image: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, dict, bool]:
    raise NotImplementedError("L1/L2 baselines and background-normalization adaptation")
