"""B v2 (EXPERIMENT, not in the pipeline): blur strength measured per vertical strip.

Idea (from Ian's observation that blur changes across a tilted page): the frozen B uses one
Gaussian sigma for the whole photo. Here we
  1. split the photo into n vertical strips,
  2. estimate a blur width per strip: r = sqrt(E[grad^2] / E[laplacian^2]) on the strongest
     edges (scale-free: grows with blur, ~independent of contrast and text density),
  3. set sigma_strip = sigma0 * (r_strip / r_ref) ** gamma, clipped to [sigma_min, sigma_max]
     r_ref = "photo": median r of this photo's strips (only the left/right differences matter)
     r_ref = number : a fixed reference blur width measured on dev photos (photo-level too),
  4. deblur with each strip's sigma (frozen Wiener + pad + taper) and blend the results with
     smooth column weights.
gamma = 0 gives exactly the frozen B.
"""
from __future__ import annotations

import cv2
import numpy as np

from modules import deblur

DEFAULTS = {"n_strips": 3, "gamma": 0.0, "r_ref": "photo", "sigma0": 3.5, "sigma_min": 1.5,
            "sigma_max": 6.0, "edge_quantile": 0.9, "regularization": 0.015,
            "pad_width": 22, "taper_width": 8}


def blur_width(img: np.ndarray, q: float = 0.9) -> float:
    a = img.astype(np.float32)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    g2 = gx * gx + gy * gy
    lap = cv2.Laplacian(cv2.GaussianBlur(a, (0, 0), 0.8), cv2.CV_32F, ksize=3)
    m = g2 >= np.quantile(g2, q)
    return float(np.sqrt(g2[m].mean() / max(float((lap[m] ** 2).mean()), 1e-12)))


def strip_widths(img, p):
    h, w = img.shape
    n = int(p["n_strips"])
    rows = slice(int(0.2 * h), int(0.8 * h))
    return [blur_width(img[rows, int(i * w / n):int((i + 1) * w / n)], p["edge_quantile"]) for i in range(n)]


def apply(image: np.ndarray, params: dict | None = None):
    p = {**DEFAULTS, **(params or {})}
    a = np.asarray(image, np.float32)
    r = strip_widths(a, p)
    ref = float(np.median(r)) if p["r_ref"] == "photo" else float(p["r_ref"])
    sig = [float(np.clip(p["sigma0"] * (ri / ref) ** p["gamma"], p["sigma_min"], p["sigma_max"])) for ri in r]
    base = {"method": "wiener", "psf": "gaussian", "regularization": p["regularization"],
            "boundary": "reflect_taper", "pad_width": p["pad_width"], "taper_width": p["taper_width"]}
    used = {**p, "strip_blur_width": r, "strip_sigma": sig}
    uniq = sorted(set(round(s, 2) for s in sig))
    outs = {s: deblur.apply(a, {**base, "sigma": s})[0] for s in uniq}
    if len(uniq) == 1:
        return outs[uniq[0]], used, False
    h, w = a.shape
    n = len(sig)
    centers = (np.arange(n) + 0.5) * w / n
    x = np.arange(w)
    # piecewise-linear weights between strip centres (sum to 1)
    W = np.zeros((n, w), np.float32)
    for i in range(n):
        e = np.zeros(n); e[i] = 1
        W[i] = np.interp(x, centers, e)
    out = sum(W[i][None, :] * outs[round(sig[i], 2)] for i in range(n))
    return np.clip(out, 0, 1).astype(np.float32), used, False
