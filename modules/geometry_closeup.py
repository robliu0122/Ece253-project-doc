"""Close-up G (Dec 5): for photos where only a small patch of the page is visible (big text, few short lines).

Over a small patch, perspective is almost an affine map: a rotation (lines tilted) plus a slant
(upright strokes leaning) plus a width change. We find each with a profile search, which needs no
line meeting point and works with only 3 short lines:
  1. letter height h (geometry_lines._letter_height, robust to big letters)
  2. working copy where letters are ~LET px tall; Sauvola ink mask with a window ~3 letters wide
  3. rotation: rotate the ink mask by trial angles; keep the angle whose row profile (ink per row)
     is most peaked (sum of squared row totals): lines lying flat pile ink into few rows
  4. slant: keep only upright strokes (vertical opening), shear by trial angles; keep the slant whose
     column profile is most peaked: strokes standing straight pile ink into few columns
  5. width fix: stretch so letters get the flat-page width/height (0.83)
  6. warp the full photo once (affine), white border; self-check: rotation re-measured on the output
     must be within check_deg, else return the input unchanged
Contract: apply(gray float32 [0,1], params) -> (image, params_used, failed)
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from modules import geometry_lines as GL

DEFAULTS = {"letter_px": 24, "max_copy_edge": 1000, "window_letters": 3.0, "angle_range": 45.0,
            "shear_range": 35.0, "target_letter_aspect": 0.83, "max_width_stretch": 1.6,
            "check_deg": 1.0, "min_letter_h": 25.0}


def _profile_angle(mask: np.ndarray, rng: float, axis: int, shear: bool) -> float:
    """Angle (deg) that makes the ink profile along `axis` most peaked. Coarse 1 deg, then 0.1 deg."""
    h, w = mask.shape
    m = mask.astype(np.float32)
    pad = int(0.5 * max(h, w))
    m = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    H, W = m.shape
    c = (W / 2, H / 2)

    def score(a):
        if shear:   # x' = x + tan(a) * (y - cy): makes strokes leaning by a stand upright
            M = np.float32([[1, np.tan(np.radians(a)), -np.tan(np.radians(a)) * c[1]], [0, 1, 0]])
        else:
            M = cv2.getRotationMatrix2D(c, a, 1.0)
        r = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_NEAREST)
        prof = r.sum(axis=axis)
        return float((prof ** 2).sum())

    coarse = np.arange(-rng, rng + 0.01, 1.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 1.0, best + 1.01, 0.1)
    return float(max(fine, key=score))


def _work(a: np.ndarray, h1000: float, p: dict):
    """Copy where letters are ~letter_px tall (never above max_copy_edge), and its ink mask."""
    H, W = a.shape
    s1000 = 1000 / max(H, W)
    h_full = h1000 / s1000
    s = min(p["max_copy_edge"] / max(H, W), p["letter_px"] / h_full)
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA)
    lh = h_full * s
    win = int(round(p["window_letters"] * lh)) | 1
    ink = (g8 < threshold_sauvola(g8, window_size=max(15, win), k=0.2)).astype(np.uint8)
    # drop huge blobs (page edge, background) and specks
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros(n, bool)
    hh, ww = st[:, 3], st[:, 2]
    keep[(hh >= 0.3 * lh) & (hh <= 3 * lh) & (ww <= 12 * lh)] = True
    keep[0] = False
    return s, lh, keep[lab].astype(np.uint8)


def _closeup_letter_height(g1000: np.ndarray) -> float:
    """Letter height on the 1000 px copy for a close-up: a large window (125) so big letters come out
    solid, and only page-size blobs (> 25% of the copy) and specks (< 1.5%) are excluded."""
    H, W = g1000.shape
    ink = (g1000 < threshold_sauvola(g1000, window_size=125, k=0.2)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    hh, ww = st[1:, 3], st[1:, 2]
    ok = (hh >= 0.015 * H) & (hh <= 0.25 * H) & (ww <= 0.5 * W)
    return float(np.median(hh[ok])) if ok.sum() >= 5 else 0.0


def measure(a: np.ndarray, p: dict | None = None):
    """Return (rotation deg, slant deg, letter height in copy px, copy scale) or None."""
    p = {**DEFAULTS, **(p or {})}
    s1000 = 1000 / max(a.shape)
    g1000 = cv2.resize(np.uint8(np.rint(a * 255)), (round(a.shape[1] * s1000), round(a.shape[0] * s1000)), interpolation=cv2.INTER_AREA)
    h = _closeup_letter_height(g1000)
    if h <= 0:
        return None
    s, lh, ink = _work(a, h, p)
    if ink.sum() < 50:
        return None
    rot = _profile_angle(ink, p["angle_range"], axis=1, shear=False)
    # upright strokes, measured after levelling the lines
    Hc, Wc = ink.shape
    R = cv2.getRotationMatrix2D((Wc / 2, Hc / 2), rot, 1.0)
    lev = cv2.warpAffine(ink, R, (Wc, Hc), flags=cv2.INTER_NEAREST)
    k = max(3, int(round(0.7 * lh)))
    stems = cv2.morphologyEx(lev, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
    slant = _profile_angle(stems, p["shear_range"], axis=0, shear=True) if stems.sum() > 30 else 0.0
    return dict(rotation=rot, slant=slant, letter_h=lh, scale=s, letter_h1000=h)


def apply(image: np.ndarray, params: dict | None = None):
    p = {**DEFAULTS, **(params or {})}
    a = np.asarray(image, np.float32)
    m = measure(a, p)
    used = {**p, "measured": m}
    if m is None:
        used["failure_reason"] = "no_text"
        return a.copy(), used, True
    H, W = a.shape
    c = np.array([W / 2, H / 2])
    # rotation about the centre, then slant (shear in x), as 3x3 matrices on full-res pixels
    Rm = np.vstack([cv2.getRotationMatrix2D(tuple(c), m["rotation"], 1.0), [0, 0, 1]])
    t = np.tan(np.radians(m["slant"]))
    Sh = np.array([[1, t, -t * c[1]], [0, 1, 0], [0, 0, 1]])
    A = Sh @ Rm

    def place(M):
        cs = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float).T
        q = (M @ cs)[:2]
        x0, y0 = q.min(1); x1, y1 = q.max(1)
        return np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ M, int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))

    A, ow, oh = place(A)
    out = cv2.warpAffine(a, A[:2], (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    # width fix from the letters' shape
    asp = GL.letter_aspect(out, {"work_long_edge": 2000})
    stretch = float(np.clip(p["target_letter_aspect"] / asp, 1.0, p["max_width_stretch"])) if asp else 1.0
    if stretch > 1.0:
        A, ow, oh = place(np.diag([stretch, 1, 1]) @ A)
        out = cv2.warpAffine(a, A[:2], (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    lim = 2000
    if max(ow, oh) > lim:
        r = lim / max(ow, oh); out = cv2.resize(out, (round(ow * r), round(oh * r)), interpolation=cv2.INTER_AREA)
    m2 = measure(out, p)
    used.update(width_stretch=stretch, affine=A.tolist(), check=m2)
    if m2 is None or abs(m2["rotation"]) > p["check_deg"]:
        used["failure_reason"] = "self_check_failed"
        return a.copy(), used, True
    used["failure_reason"] = None
    return np.clip(out, 0, 1).astype(np.float32), used, False
