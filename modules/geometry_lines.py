"""G3 · corner-free perspective correction from text lines (Ian, Dec 4).

Why: in our tilted photos the page runs off the bottom of the frame, so corner-based G
(Canny/Otsu -> 4-corner contour) never finds a page. This method needs no corners.

How (all from the image's own pixels):
  1. Find dark text with a local (Sauvola) threshold and keep letter-sized blobs.
  2. Smear letters sideways into word/line blobs; fit a straight line to each long blob.
     In a tilted photo these text lines converge to a horizontal vanishing point.
  3. The left ends of the text lines sit on the page's left margin; fit a line to them.
     Together with the text direction this gives the vertical direction.
  4. A homography sends the horizontal vanishing point to infinity (text lines become
     parallel), then rotates/shears so text runs horizontally and the margin vertically.
  5. The warp is rescaled to keep the page area; if the text is already straight
     (all lines within skip_if_straight_deg of horizontal) G is skipped.
Failure (too few text lines, absurd warp) returns the input unchanged.

Contract: apply(gray float32 [0,1]) -> (image, params_used, failed)
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

DEFAULTS = {
    "work_long_edge": 1000,      # detection runs on a smaller copy
    "sauvola_window": 31,
    "sauvola_k": 0.2,
    "smear_px": 9,               # horizontal dilation joining letters into line pieces
    "min_line_len_frac": 0.08,   # line pieces shorter than this x image width are ignored
    "min_lines": 8,
    "ransac_iters": 400,
    "inlier_deg": 1.0,
    "max_scale_change": 2.5,     # reject warps that blow up / shrink the page too much
    "target_letter_aspect": None,  # if set, stretch width so letters get this shape (from flat dev photos)
    "max_width_stretch": 1.6,
    "skip_if_straight_deg": 3.0, # skip G when 90% of text lines are within this of horizontal
    "output_long_edge": 2000,
    "letter_height_px": None,    # font-size adaptation: rescale detection copy so letters are this tall
    "max_rescale": 3.0,
    "warp_region": "frame",      # "frame": warp the whole photo; "text": only the box around the text
    "text_margin": 0.15,         # extra box margin, as a fraction of the text box size
}


def _text_mask(g8: np.ndarray, p: dict) -> np.ndarray:
    t = threshold_sauvola(g8, window_size=int(p["sauvola_window"]) | 1, k=float(p["sauvola_k"]))
    ink = (g8 < t).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    h, w = ink.shape
    keep = np.zeros(n, bool)
    hh, ww, area = st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_AREA]
    keep[(hh >= 3) & (hh <= 0.04 * h) & (ww <= 0.06 * w) & (area >= 4)] = True
    keep[0] = False
    return keep[lab].astype(np.uint8)


def _line_pieces(mask: np.ndarray, p: dict):
    """Return list of (x0,y0,x1,y1,weight) straight line pieces along text rows."""
    k = int(p["smear_px"])
    sm = cv2.dilate(mask, np.ones((1, 2 * k + 1), np.uint8))
    sm = cv2.erode(sm, np.ones((1, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sm, 8)
    h, w = mask.shape
    out = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bw < p["min_line_len_frac"] * w or bh > 0.25 * bw + 25:
            continue
        ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == i)
        xs = xs + x; ys = ys + y
        A = np.c_[xs, np.ones_like(xs)]
        (m, c), res, *_ = np.linalg.lstsq(A.astype(float), ys.astype(float), rcond=None)
        resid = np.sqrt(np.mean((ys - (m * xs + c)) ** 2))
        if resid > 0.35 * bh + 2:
            continue
        x0, x1 = xs.min(), xs.max()
        out.append((float(x0), float(m * x0 + c), float(x1), float(m * x1 + c), float(x1 - x0)))
    return out


def _homog_line(x0, y0, x1, y1):
    l = np.cross([x0, y0, 1.0], [x1, y1, 1.0])
    return l / np.linalg.norm(l[:2])


def _vp_ransac(pieces, p, rng):
    """Robust common point of the text lines (may be near infinity)."""
    L = np.array([_homog_line(*q[:4]) for q in pieces])
    wts = np.array([q[4] for q in pieces])
    mids = np.array([[(q[0] + q[2]) / 2, (q[1] + q[3]) / 2] for q in pieces])
    dirs = np.array([[q[2] - q[0], q[3] - q[1]] for q in pieces])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    tol = np.deg2rad(p["inlier_deg"])

    def inliers(v):
        # angle between each piece and the ray from its midpoint to v
        if abs(v[2]) < 1e-9:
            r = np.tile(v[:2], (len(mids), 1))
        else:
            r = v[:2] / v[2] - mids
        r = r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-12)
        ang = np.arccos(np.clip(np.abs((r * dirs).sum(1)), 0, 1))
        return ang < tol

    best, best_score = None, -1
    n = len(L)
    for _ in range(int(p["ransac_iters"])):
        i, j = rng.choice(n, 2, replace=False)
        v = np.cross(L[i], L[j])
        if np.linalg.norm(v) < 1e-12:
            continue
        v = v / np.linalg.norm(v)
        s = wts[inliers(v)].sum()
        if s > best_score:
            best, best_score = v, s
    if best is None:
        return None, np.zeros(n, bool)
    inl = inliers(best)
    # refine: smallest singular vector of weighted inlier lines
    M = L[inl] * np.sqrt(wts[inl])[:, None]
    v = np.linalg.svd(M)[2][-1]
    return v / np.linalg.norm(v), inliers(v)


def _fit_margin(pieces, inl, rng, tol_px):
    """RANSAC line through the left ends of the text lines (the left margin)."""
    pts = np.array([[q[0], q[1]] for q, k in zip(pieces, inl) if k])
    if len(pts) < 4:
        return None, 0
    best, bc = None, 0
    for _ in range(300):
        a, b = pts[rng.choice(len(pts), 2, replace=False)]
        if abs(a[1] - b[1]) < 20:
            continue
        l = _homog_line(*a, *b)
        d = np.abs(pts @ l[:2] + l[2])
        c = (d < tol_px).sum()
        if c > bc:
            best, bc = l, c
    if best is None:
        return None, 0
    d = np.abs(pts @ best[:2] + best[2])
    q = pts[d < tol_px]
    # total least squares refit
    m = q.mean(0); u = np.linalg.svd(q - m)[2][0]
    l = _homog_line(*m, *(m + u))
    return l, len(q)


def detect(image: np.ndarray, params: dict | None = None):
    p = {**DEFAULTS, **(params or {})}
    a = np.asarray(image, np.float32)
    H, W = a.shape
    s = min(1.0, p["work_long_edge"] / max(H, W))
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    mask = _text_mask(g8, p)
    info = {}
    if p.get("letter_height_px"):
        # Font-size adaptation: measure the median letter height on this copy, then rescale the
        # copy so letters are letter_height_px tall. All pixel settings (31x31 window, 19 px smear)
        # were chosen for that letter height, so they now fit any font size / resolution.
        # (Very large letters, > 4% of this copy's height, are rejected as "not letters"; then the
        #  page also shows too few, too short text lines for G anyway, so G falls back unchanged.)
        n, _, st, _ = cv2.connectedComponentsWithStats(mask, 8)
        h = float(np.median(st[1:, cv2.CC_STAT_HEIGHT])) if n > 1 else 0.0
        info["letter_height_measured"] = h
        if h > 0:
            f = float(np.clip(p["letter_height_px"] / h, 1 / p["max_rescale"], p["max_rescale"]))
            if abs(np.log(f)) > np.log(1.25):
                s = s * f
                interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
                g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W * s), round(H * s)), interpolation=interp)
                mask = _text_mask(g8, p)
    pieces = _line_pieces(mask, p)
    info.update({"n_pieces": len(pieces), "scale": s})
    if len(pieces) < p["min_lines"]:
        info["failure_reason"] = "too_few_text_lines"
        return None, info, pieces
    rng = np.random.default_rng(0)
    vh, inl = _vp_ransac(pieces, p, rng)
    info["n_inliers"] = int(inl.sum())
    if vh is None or inl.sum() < p["min_lines"]:
        info["failure_reason"] = "no_text_vanishing_point"
        return None, info, pieces
    margin, nm = _fit_margin(pieces, inl, rng, tol_px=0.012 * g8.shape[1])
    info["n_margin"] = int(nm)
    if margin is None or nm < 4:
        info["failure_reason"] = "no_left_margin"
        return None, info, pieces
    return (vh, margin), info, pieces


def _rectifier(vh, margin, ref_pt=None):
    """Homography (in work coords) making text horizontal and margin vertical."""
    # vertical direction: margin line; vertical VP = point at infinity of margin unless we
    # have more evidence. Vanishing line passes through vh with the margin's direction VP.
    vv = np.array([margin[1], -margin[0], 0.0])  # direction of the margin line (at infinity)
    vline = np.cross(vh, vv)
    if np.linalg.norm(vline[:2]) < 1e-12 or abs(vline[2]) < 1e-12:
        P = np.eye(3)
    else:
        # scale so the text side of the vanishing line maps to w = +1 at ref_pt (the text centre).
        # (Dividing by vline[2] assumed the image origin is on the text side, which fails when the
        #  page is small in the frame and the vanishing point lands inside the photo.)
        ref = np.array([0.0, 0.0, 1.0]) if ref_pt is None else np.array([ref_pt[0], ref_pt[1], 1.0])
        vline = vline / (vline @ ref)
        P = np.array([[1, 0, 0], [0, 1, 0], vline])
    # after P both vh and vv map to directions; align them with x and y axes
    dh = P @ vh; dv = P @ vv
    dh = dh[:2] / np.linalg.norm(dh[:2]); dv = dv[:2] / np.linalg.norm(dv[:2])
    if dh[0] < 0: dh = -dh
    if dv[1] < 0: dv = -dv
    A = np.linalg.inv(np.c_[dh, dv])  # maps dh->x, dv->y
    Hm = np.eye(3); Hm[:2, :2] = A
    return Hm @ P


def letter_aspect(gray: np.ndarray, p: dict | None = None) -> float | None:
    """Median width/height of letter-sized ink blobs (scale-free shape measure of the text)."""
    p = {**DEFAULTS, **(p or {})}
    a = np.asarray(gray, np.float32)
    s = min(1.0, p["work_long_edge"] / max(a.shape))
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(a.shape[1] * s), round(a.shape[0] * s)),
                    interpolation=cv2.INTER_AREA)
    m = _text_mask(g8, p)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    hh, ww = st[1:, cv2.CC_STAT_HEIGHT].astype(float), st[1:, cv2.CC_STAT_WIDTH].astype(float)
    if len(hh) < 50:
        return None
    hm = np.median(hh)
    sel = (hh > 0.7 * hm) & (hh < 1.4 * hm) & (ww < 3 * hh)   # single letters, x-height-ish
    if sel.sum() < 30:
        return None
    return float(np.median(ww[sel] / hh[sel]))


def apply(image: np.ndarray, params: dict | None = None):
    p = {**DEFAULTS, **(params or {})}
    a = np.asarray(image, np.float32)
    used = dict(p)
    res, info, pieces = detect(a, p)
    used.update(info)
    if res is None:
        return a.copy(), used, True
    vh, margin = res
    s = info["scale"]
    ang = [abs(np.degrees(np.arctan2(q[3] - q[1], q[2] - q[0]))) for q in pieces]
    used["max_line_angle_deg"] = float(np.percentile(ang, 90))
    if used["max_line_angle_deg"] < p["skip_if_straight_deg"]:
        used["skipped"] = "already_straight"
        return a.copy(), used, False
    S = np.diag([s, s, 1.0])
    cen = np.mean([[(q[0] + q[2]) / 2, (q[1] + q[3]) / 2] for q in pieces], axis=0)
    Hw = _rectifier(vh, margin, cen)
    Hf = np.linalg.inv(S) @ Hw @ S  # full-resolution homography
    # Keep the page the right way round: text must still run left-to-right and lines must keep
    # their top-to-bottom order after the warp (no mirror image).
    def _map(x, y):
        v = Hf @ np.array([x, y, 1.0]); return v[:2] / v[2]
    q0 = max(pieces, key=lambda q: q[4]); cx, cy = (q0[0] + q0[2]) / 2 / s, (q0[1] + q0[3]) / 2 / s
    L = (q0[2] - q0[0]) / s / 4
    dx = _map(cx + L, cy) - _map(cx - L, cy)
    dy = _map(cx, cy + L) - _map(cx, cy - L)
    Hf = np.diag([1.0 if dx[0] > 0 else -1.0, 1.0 if dy[1] > 0 else -1.0, 1.0]) @ Hf
    H, W = a.shape
    if p["warp_region"] == "text":
        # Warp only the area around the detected text (+ a margin), wherever it sits in the frame.
        # The far corners of a big background can't then be thrown to infinity by the warp.
        pts = np.array([[q[0], q[1]] for q in pieces] + [[q[2], q[3]] for q in pieces]) / s
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        mx, my = p["text_margin"] * (x1 - x0), p["text_margin"] * (y1 - y0)
        x0, y0 = max(0.0, x0 - mx), max(0.0, y0 - my); x1, y1 = min(W - 1.0, x1 + mx), min(H - 1.0, y1 + my)
    else:
        x0, y0, x1, y1 = 0.0, 0.0, W - 1.0, H - 1.0
    used["warp_box_xyxy"] = [float(x0), float(y0), float(x1), float(y1)]
    corners = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float).T
    wc = Hf @ corners
    if np.any(wc[2] <= 0):
        used["failure_reason"] = "warp_flips_image"
        return a.copy(), used, True
    wc = wc[:2] / wc[2]
    # keep area roughly constant, then optional letter-aspect stretch
    area0 = (x1 - x0) * (y1 - y0)
    area1 = cv2.contourArea(wc.T.astype(np.float32))
    k = np.sqrt(area0 / max(area1, 1.0))
    if not (1 / p["max_scale_change"] < k < p["max_scale_change"]):
        used["failure_reason"] = "warp_scale_out_of_range"
        return a.copy(), used, True
    Ksc = np.diag([k, k, 1.0])
    Hf = Ksc @ Hf

    def _place(Hm):
        wc = Hm @ corners; wc = wc[:2] / wc[2]
        x0, y0 = wc.min(1); x1, y1 = wc.max(1)
        return np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ Hm, int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))

    Hf, ow, oh = _place(Hf)
    used["width_stretch"] = 1.0
    if p["target_letter_aspect"]:
        r = min(1.0, 2000 / max(ow, oh))
        Hs, sw, sh = _place(np.diag([r, r, 1]) @ Hf)
        tmp = cv2.warpPerspective(a, Hs, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
        asp = letter_aspect(tmp, {**p, "work_long_edge": 2000})
        if asp:
            st = float(np.clip(p["target_letter_aspect"] / asp, 1.0, p["max_width_stretch"]))
            used.update(letter_aspect_before=asp, width_stretch=st)
            Hf, ow, oh = _place(np.diag([st, 1, 1]) @ Hf)
    lim = int(p["output_long_edge"])
    if max(ow, oh) > lim:
        r = lim / max(ow, oh); Hf = np.diag([r, r, 1]) @ Hf; ow, oh = round(ow * r), round(oh * r)
    out = cv2.warpPerspective(a, Hf, (ow, oh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    used.update({"homography": Hf.tolist(), "vp_text": vh.tolist(), "margin_line": margin.tolist(),
                 "output_size_wh": [ow, oh], "failure_reason": None})
    return np.clip(out, 0, 1).astype(np.float32), used, False
