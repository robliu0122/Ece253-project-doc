"""G v3 (EXPERIMENT): ratio-free perspective correction from text, no font or page-shape prior.

Two families of parallel lines on a page give two vanishing points:
  horizontal : text lines (as in geometry_lines), may be short pieces
  vertical   : upright letter strokes (stems of l, d, h, b, k, t, I, ...)
With both, the warp removes the perspective in both directions (handles forward/back tip too).
Shape (width : height) of the flattened page:
  "focal"  : if both vanishing points are finite, the camera focal length follows from the fact
             that the two page directions are at 90 degrees (principal point = image centre);
             then the page is rotated to face the camera -> true shape, no ratio prior.
  "letters": fallback, stretch so letters get the flat-page width/height (geometry_lines).
"""
from __future__ import annotations

import cv2
import numpy as np

from modules import geometry_lines as GL

DEFAULTS = {**GL.DEFAULTS,
            "letter_height_px": 8, "warp_region": "text", "target_letter_aspect": 0.83,
            "stem_min_frac": 0.9,      # stem must be >= this x letter height (vertical run)
            "stem_max_tilt_deg": 35.0,
            "stem_inlier_deg": 3.0,
            "min_stems": 30,
            "aspect": "focal",         # "focal" | "letters"
            "focal_range": [0.5, 2.5], # accepted focal length, x image diagonal (phones ~0.8-1.2)
            "min_line_len_frac": 0.08}


def _work(a, p):
    """Working copy rescaled so letters are ~letter_height_px tall (as in geometry_lines)."""
    H, W = a.shape
    s = min(1.0, p["work_long_edge"] / max(H, W))
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    m = GL._text_mask(g8, p)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    h = float(np.median(st[1:, 3])) if n > 1 else 0.0
    if h > 0:
        f = float(np.clip(p["letter_height_px"] / h, 1 / p["max_rescale"], p["max_rescale"]))
        if abs(np.log(f)) > np.log(1.25):
            s *= f
            g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W * s), round(H * s)),
                            interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            m = GL._text_mask(g8, p)
    return s, g8, m


def stems(mask, p):
    """Upright strokes: keep only vertical runs of ink >= stem_min_frac x letter height, fit a line to each."""
    k = max(3, int(round(p["stem_min_frac"] * p["letter_height_px"])))
    v = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(v, 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if bh < k or bw > bh:
            continue
        ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == i)
        pts = np.c_[xs + x, ys + y].astype(float)
        m = pts.mean(0); u = np.linalg.svd(pts - m)[2][0]
        if u[1] < 0: u = -u
        if np.degrees(np.arccos(min(1.0, abs(u[1])))) > p["stem_max_tilt_deg"]:
            continue
        L = bh
        out.append((m[0] - u[0] * L / 2, m[1] - u[1] * L / 2, m[0] + u[0] * L / 2, m[1] + u[1] * L / 2, float(L)))
    return out


def _vp(pieces, inlier_deg, rng, iters=500):
    return GL._vp_ransac(pieces, {"inlier_deg": inlier_deg, "ransac_iters": iters}, rng)


def detect(image, params=None):
    p = {**DEFAULTS, **(params or {})}
    a = np.asarray(image, np.float32)
    s, g8, m = _work(a, p)
    rng = np.random.default_rng(0)
    lines = GL._line_pieces(m, p)
    st = stems(m, p)
    info = {"scale": s, "n_pieces": len(lines), "n_stems": len(st)}
    if len(lines) < p["min_lines"]:
        info["failure_reason"] = "too_few_text_lines"; return None, info, lines, st
    vh, inl = _vp(lines, p["inlier_deg"], rng)
    if vh is None or inl.sum() < p["min_lines"]:
        info["failure_reason"] = "no_text_vanishing_point"; return None, info, lines, st
    vv = None
    if len(st) >= p["min_stems"]:
        vv, sin = _vp(st, p["stem_inlier_deg"], rng)
        info["n_stem_inliers"] = int(sin.sum())
        if sin.sum() < p["min_stems"]:
            vv = None
    if vv is None:  # fall back to the left margin (geometry_lines)
        margin, nm = GL._fit_margin(lines, inl, rng, tol_px=0.012 * g8.shape[1])
        if margin is None:
            info["failure_reason"] = "no_vertical_direction"; return None, info, lines, st
        vv = np.array([margin[1], -margin[0], 0.0]); info["vertical_from"] = "margin"
    else:
        info["vertical_from"] = "stems"
    info["vp_h"] = (vh / np.linalg.norm(vh)).tolist(); info["vp_v"] = (vv / np.linalg.norm(vv)).tolist()
    return (vh, vv), info, lines, st


def _focal(vh, vv, c):
    """Focal length (px) from two orthogonal vanishing points; None if either is at infinity."""
    if abs(vh[2]) < 1e-9 or abs(vv[2]) < 1e-9:
        return None
    a, b = vh[:2] / vh[2] - c, vv[:2] / vv[2] - c
    f2 = -float(a @ b)
    return np.sqrt(f2) if f2 > 0 else None


def apply(image, params=None):
    p = {**DEFAULTS, **(params or {})}
    a = np.asarray(image, np.float32)
    H, W = a.shape
    res, info, lines, st = detect(a, p)
    used = {**p, **info}
    if res is None:
        return a.copy(), used, True
    vh, vv = res
    s = info["scale"]
    ang = [abs(np.degrees(np.arctan2(q[3] - q[1], q[2] - q[0]))) for q in lines]
    S = np.diag([s, s, 1.0]); Si = np.linalg.inv(S)
    vhF, vvF = Si @ vh, Si @ vv                 # vanishing points in full-image pixels
    c = np.array([W / 2, H / 2])
    f = _focal(vhF, vvF, c) if p["aspect"] == "focal" else None
    used["focal_px"] = f
    lo, hi = p["focal_range"]
    if f is not None and lo * np.hypot(W, H) < f < hi * np.hypot(W, H):
        K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]]); Ki = np.linalg.inv(K)
        r1 = Ki @ vhF; r1 /= np.linalg.norm(r1)
        r2 = Ki @ vvF; r2 -= (r2 @ r1) * r1; r2 /= np.linalg.norm(r2)
        r3 = np.cross(r1, r2)
        R = np.c_[r1, r2, r3]
        Hm = R.T @ Ki                            # image -> page coordinates (up to scale)
        used["shape_from"] = "focal"
    else:
        # no trustworthy focal length: fall back to the pipeline G (text lines + margin + letter shape)
        o, u, fl = GL.apply(a, {k: v for k, v in p.items() if k in GL.DEFAULTS})
        u.update({"shape_from": "fallback_lines_G", "focal_px": f, "n_stems": info["n_stems"]})
        return o, u, fl
    # normalise: text side in front (w > 0) and the text area keeps its size, so the shared
    # checks in _finish see a sensible warp whatever units Hm came out in
    pts = np.array([[q[0], q[1]] for q in lines] + [[q[2], q[3]] for q in lines]) / s
    cen = pts.mean(0)
    if (Hm @ np.r_[cen, 1.0])[2] < 0:
        Hm = -Hm
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    box = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float).T
    wb = Hm @ box
    if np.all(wb[2] > 0):
        wb = (wb[:2] / wb[2]).T.astype(np.float32)
        k = np.sqrt((x1 - x0) * (y1 - y0) / max(cv2.contourArea(wb), 1e-12))
        Hm = np.diag([k, k, 1.0]) @ Hm
    # reuse geometry_lines' placement, orientation, scale checks and (if needed) letter stretch
    return GL._finish(a, Hm, lines, s, used, letter_fix=(used["shape_from"] == "letters"))
