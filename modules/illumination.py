"""Illumination module (L) -- owner: Rob.

Contract (agreed in kickoff):
    input : grayscale image, float32, values in [0, 1]
    return: (image, params, failure)
        image   - corrected grayscale float32 in [0, 1] (input passed through on failure)
        params  - dict of parameters actually used
        failure - True if the module could not process the image

Methods (params["method"]):
    "otsu"               - L1 baseline: one global Otsu threshold.
    "sauvola"            - L2 baseline: local Sauvola threshold.
    "normalized_sauvola" - adaptation (default): estimate the smooth background
                           (closing + Gaussian), divide it out, then Sauvola.

Output of every method is a grayscale float32 page in [0, 1] (binarized methods
return 1.0 = paper, 0.0 = ink) so it drops straight into the shared OCR harness.

Window adaptation: unless window_size is given, the Sauvola window and the
background-estimation kernels are scaled to the median glyph height measured on
the page, so the module behaves the same whether the page arrives at the
900x1200 pilot size or the 2000 px long-edge size used for the real photos.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_sauvola


DEFAULTS = {
    "method": "normalized_sauvola",
    "window_size": None,     # None -> window_scale * estimated text height
    "k": 0.2,
    "r": 0.5,
    "window_scale": 1.8,
    "closing_size": None,    # None -> 3.0 * estimated text height
    "gaussian_sigma": None,  # None -> 1.0 * estimated text height
    "division_floor": 0.01,
}


def _make_odd(value: float, lo: int, hi: int) -> int:
    v = int(round(value))
    if v % 2 == 0:
        v += 1
    return int(min(max(v, lo), hi))


def _estimate_text_height(gray01: np.ndarray) -> float | None:
    """Median glyph height (px) from connected components of a coarse ink mask."""
    u8 = np.clip(gray01 * 255.0, 0, 255).astype(np.uint8)
    _, ink = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h_img = gray01.shape[0]
    heights = []
    for i in range(1, count):
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        area = int(stats[i, cv2.CC_STAT_AREA])
        # keep letter-sized blobs; drop specks and page-spanning shadow/border blobs
        if 4 <= h <= h_img // 15 and w >= 2 and area >= 8:
            heights.append(h)
    if len(heights) < 20:
        return None
    return float(np.median(heights))


def _resolve_sizes(gray01: np.ndarray, p: dict) -> dict:
    h_text = _estimate_text_height(gray01)
    if h_text is None:
        # fallback: ~body text height at the given resolution
        h_text = max(max(gray01.shape) / 90.0, 10.0)
    max_win = (min(gray01.shape) // 2) * 2 - 1  # odd, fits the image

    if p["window_size"] is not None:
        window = _make_odd(p["window_size"], 15, max_win)
    else:
        window = _make_odd(p["window_scale"] * h_text, 21, min(151, max_win))

    if p["closing_size"] is not None:
        closing = _make_odd(p["closing_size"], 3, max_win)
    else:
        closing = _make_odd(3.0 * h_text, 31, min(201, max_win))

    sigma = p["gaussian_sigma"] if p["gaussian_sigma"] is not None else 1.0 * h_text
    sigma = float(min(max(sigma, 8.0), 60.0))
    return {"text_height_px": round(h_text, 2), "window_size": window,
            "closing_size": closing, "gaussian_sigma": round(sigma, 2)}


def _sauvola_binary(gray01: np.ndarray, window: int, k: float, r: float) -> np.ndarray:
    thresh = threshold_sauvola(gray01, window_size=window, k=k, r=r)
    return (gray01 > thresh).astype(np.float32)


def apply(image: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, dict, bool]:
    p = {**DEFAULTS, **(params or {})}
    method = str(p.get("method", "normalized_sauvola")).lower()
    gray = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    try:
        if method in ("none", "raw", "passthrough"):
            return gray, {"method": "none"}, False

        if method == "otsu":
            u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
            t, binary = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            out = binary.astype(np.float32) / 255.0
            return out, {"method": "otsu", "otsu_threshold_uint8": float(t)}, False

        sizes = _resolve_sizes(gray, p)
        window, k, r = sizes["window_size"], float(p["k"]), float(p["r"])

        if method == "sauvola":
            out = _sauvola_binary(gray, window, k, r)
            return out, {"method": "sauvola", "k": k, "r": r, **sizes}, False

        if method == "normalized_sauvola":
            kernel = np.ones((sizes["closing_size"], sizes["closing_size"]), np.uint8)
            closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            background = cv2.GaussianBlur(closed, (0, 0), sizes["gaussian_sigma"])
            norm = np.clip(gray / np.maximum(background, float(p["division_floor"])), 0.0, 1.0)
            out = _sauvola_binary(norm, window, k, r)
            return out, {"method": "normalized_sauvola", "k": k, "r": r,
                         "division_floor": float(p["division_floor"]), **sizes}, False

        raise ValueError(f"unknown illumination method: {method!r}")
    except Exception as exc:  # noqa: BLE001 - contract: pass input through on failure
        return gray, {"method": method, "error": f"{type(exc).__name__}: {exc}"}, True
