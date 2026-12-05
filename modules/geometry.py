"""Perspective / geometry module (G).

Contract: apply(gray float32 [0,1], params) -> (image, params_used, failed)

Methods (params["method"]):
  "corners" : proposal G1/G2 + closing adaptation (Tianyu, modules/geometry_corners.py):
              find the page's 4 corners, warp to a US-Letter rectangle.
  "lines"   : corner-free G (modules/geometry_lines.py): straighten from the text lines.
  "hybrid"  : try "corners" first; if no page is found, fall back to "lines".   <- pipeline
On failure the input is passed through unchanged.
"""
from __future__ import annotations

import numpy as np

from modules import geometry_corners, geometry_lines

CORNER_DEFAULTS = {"method": "canny", "closing_kernel": 3}   # Tianyu's dev-selected variant


def apply(image: np.ndarray, params: dict | None = None):
    p = dict(params or {})
    method = p.pop("method", "hybrid")
    corner_p = {**CORNER_DEFAULTS, **p.pop("corners", {})}
    lines_p = p.pop("lines", {})
    if method in ("corners", "hybrid"):
        out, used, failed = geometry_corners.apply(image, corner_p)
        if not failed or method == "corners":
            return out, {**used, "g_path": "corners"}, failed
    out, used, failed = geometry_lines.apply(image, lines_p)
    return out, {**used, "g_path": "lines", "corners_failed": method == "hybrid"}, failed
