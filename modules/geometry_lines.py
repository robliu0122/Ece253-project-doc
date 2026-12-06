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
    "letter_max_h_frac": 0.04,   # blobs taller than this fraction of the copy are "not letters"
    "letter_max_w_frac": 0.06,   # ... wider than this fraction are "not letters"
    "closeup_fallback": False,   # last resort for close-ups: rotation + slant by profile search (geometry_closeup)
    "closeup_min_letter_h": 20.0,  # only re-check "already straight" photos when letters look big (1000 px copy)
    "fixed_window": None,        # test mode: force one Sauvola window (31, 63, 127 ...) with matching smear/limits
    "variance_trigger": None,    # e.g. 0.6: double the window while blob-height std/mean is above this
    "window_search": False,      # unknown text size: pick the Sauvola window by the blob-height distribution
    "search_windows": [31, 63, 125, 249],
    "parallel_fallback": False,  # close-ups: if lines agree on a direction but not a meeting point, level them
    "parallel_min_lines": 3,
    "min_work_long_edge": None,  # big letters: keep the copy >= this many px and enlarge the window instead
    "size_limits": "copy",       # "letters": "not a letter" limits = 5x / 7.5x letter height (scale-free)
    "min_margin_lines": 4,       # text lines whose left ends must line up to give the margin
    "big_letter_check": False,   # re-measure letter height on smaller copies when many blobs are "too tall"
    "too_tall_ratio": 0.15,      # ... i.e. when too-tall blobs > 15% of the letter-sized ones
    "too_tall_min": 10,          # ... and there are at least this many (a few page edges don't count)
    "self_check": False,         # re-detect lines on the output; reject if they are not flat
    "check_max_tilt_deg": 1.0,   # median |line angle| allowed after G (median ignores stray background lines)
    "retry": [],                 # extra attempts if the first fails, e.g. [{"work_scale_mult": 0.5}, {"min_lines": 5}]
}


def _text_mask(g8: np.ndarray, p: dict) -> np.ndarray:
    t = threshold_sauvola(g8, window_size=int(p["sauvola_window"]) | 1, k=float(p["sauvola_k"]))
    ink = (g8 < t).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    h, w = ink.shape
    keep = np.zeros(n, bool)
    hh, ww, area = st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_AREA]
    if p.get("size_limits") == "letters" and p.get("letter_height_px"):   # limits in letter units: the copy is already scaled to letter_height_px
        hmax, wmax = 5.0 * p["letter_height_px"], 7.5 * p["letter_height_px"]
    else:                                   # limits as a fraction of the copy (original behaviour)
        hmax, wmax = p.get("letter_max_h_frac", 0.04) * h, p.get("letter_max_w_frac", 0.06) * w
    keep[(hh >= 3) & (hh <= hmax) & (ww <= wmax) & (area >= 4)] = True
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
        if bw < p["min_line_len_frac"] * w or bh > 0.25 * bw + p.get("line_tall_px", 25):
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
    if len(pts) < 3:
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


def _window_search(g8: np.ndarray, p: dict):
    """Unknown text size: try Sauvola windows 31, 63, 125, 249 on the same copy (no shrinking); the
    'not a letter' limits grow with the window. Pick the smallest window whose blob-height
    distribution looks like one population of letters:
      too-tall blobs <= 10% of kept, >= 10 blobs kept, spread (IQR / median) <= 0.9.
    A too-small window splits the distribution (noise peak + real letters marked too tall); a
    too-large one keeps almost nothing. Returns (median letter height in g8 px, window, table)."""
    table, choice = [], None
    for W in p["search_windows"]:
        k = W / 31.0
        t = threshold_sauvola(g8, window_size=W, k=float(p["sauvola_k"]))
        n, _, st, _ = cv2.connectedComponentsWithStats((g8 < t).astype(np.uint8), 8)
        H, Wd, A = st[1:, 3], st[1:, 2], st[1:, 4]
        keep = (H >= 3 * k) & (H <= 40 * k) & (Wd <= 60 * k) & (A >= 4 * k * k)
        hk = H[keep].astype(float)
        med = float(np.median(hk)) if len(hk) else 0.0
        spread = float(np.subtract(*np.percentile(hk, [75, 25])) / med) if med else 9.9
        tall = int((H > 40 * k).sum()) / max(1, int(keep.sum()))
        row = dict(window=W, kept=int(keep.sum()), tall_frac=round(tall, 3), median=med, spread=round(spread, 3))
        table.append(row)
        if choice is None and tall <= 0.10 and keep.sum() >= 10 and spread <= 0.9:
            choice = row
    if choice is None:   # nothing clean: least "too tall" among windows that kept something
        cands = [r for r in table if r["kept"] >= 5] or table
        choice = min(cands, key=lambda r: r["tall_frac"])
    return choice["median"], choice["window"], table


def _letter_height(g8: np.ndarray, p: dict) -> float:
    """Median letter height in g8's pixels; re-measures on smaller copies when letters are too big."""
    if p.get("window_search"):
        return _window_search(g8, p)[0]
    d, img = 1, g8
    while True:
        t = threshold_sauvola(img, window_size=int(p["sauvola_window"]) | 1, k=float(p["sauvola_k"]))
        n, _, st, _ = cv2.connectedComponentsWithStats((img < t).astype(np.uint8), 8)
        H, W, A = st[1:, 3], st[1:, 2], st[1:, 4]
        # limits stay those of the original copy (40 px / 50 px on a 1000 px copy): shrinking the copy
        # shrinks the letters, not the limits, so big letters fit under them after 1-3 halvings
        hmax, wmax = 0.04 * g8.shape[0], 0.06 * g8.shape[1]
        keep = (H >= 3) & (H <= hmax) & (W <= wmax) & (A >= 4)
        too_tall = int((H > hmax).sum())
        if (not p.get("big_letter_check") or too_tall < p["too_tall_min"]
                or too_tall <= p["too_tall_ratio"] * max(1, keep.sum()) or d >= 8):
            return float(np.median(H[keep])) * d if keep.any() else 0.0
        d *= 2
        img = cv2.resize(g8, (max(8, round(g8.shape[1] / d)), max(8, round(g8.shape[0] / d))), interpolation=cv2.INTER_AREA)


def detect(image: np.ndarray, params: dict | None = None):
    p = {**DEFAULTS, **(params or {})}
    a = np.asarray(image, np.float32)
    H, W = a.shape
    s = min(1.0, p["work_long_edge"] / max(H, W))
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    mask = _text_mask(g8, p)
    info = {}
    if p.get("fixed_window"):
        # Test mode: one fixed Sauvola window on the 1000 px copy; smear and size limits scale with it.
        W = int(p["fixed_window"]) | 1; k = W / 31.0
        p = {**p, "sauvola_window": W, "smear_px": max(1, int(round(9 * k))), "letter_height_px": 8 * k,
             "size_limits": "letters", "line_tall_px": 25 * k}
        info["window_px"] = W
        mask = _text_mask(g8, p)
    elif p.get("variance_trigger"):
        # Ian's rule: start with the 31x31 window; if the blob heights are too spread out
        # (std / mean > variance_trigger), double the window and measure again, up to 249.
        # The copy is never shrunk; smear and size limits grow with the window.
        W = 31
        while True:
            t = threshold_sauvola(g8, window_size=W, k=float(p["sauvola_k"]))
            n, _, st, _ = cv2.connectedComponentsWithStats((g8 < t).astype(np.uint8), 8)
            Hh, Ww, Aa = st[1:, 3].astype(float), st[1:, 2], st[1:, 4]
            m = (Hh >= 3) & (Aa >= 4) & (Hh <= 0.25 * g8.shape[0]) & (Ww <= 0.25 * g8.shape[1])
            cv = float(Hh[m].std() / Hh[m].mean()) if m.sum() > 5 else 9.9
            info.setdefault("window_trace", []).append((W, round(cv, 2)))
            if cv <= p["variance_trigger"] or W >= 249:
                break
            W = 2 * W + 1
        k = W / 31.0
        p = {**p, "sauvola_window": W, "smear_px": max(1, int(round(9 * k))), "letter_height_px": 8 * k,
             "size_limits": "letters", "line_tall_px": 25 * k}
        info["window_px"] = W
        mask = _text_mask(g8, p)
    elif p.get("letter_height_px"):
        # Font-size adaptation: measure the median letter height on this copy, then rescale the
        # copy so letters are letter_height_px tall. All pixel settings (31x31 window, 19 px smear)
        # were chosen for that letter height, so they now fit any font size / resolution.
        # Very large letters are taller than 4% of this copy and get rejected as "not letters", so the
        # median would come from dots and noise. If many blobs are rejected as too tall, measure again
        # on a half-size copy (= doubling the 31x31 window and the height limit), up to 8x smaller.
        h = _letter_height(g8, p)
        info["letter_height_measured"] = h
        if h > 0:
            f = float(np.clip(p["letter_height_px"] / h, 1 / p["max_rescale"], p["max_rescale"]))
            if abs(np.log(f)) > np.log(1.25):
                s_old, s = s, s * f
                floor = p.get("min_work_long_edge")
                if floor and max(H, W) * s < floor:
                    # Big letters: shrinking the photo until letters are 8 px would leave a tiny copy
                    # (e.g. 148 x 124 px at 6x) where line angles can't be measured finely. Keep the copy
                    # at floor px and enlarge the window, smear and size limits instead (31 -> 31k ...).
                    s = floor / max(H, W)
                    k = (h * s / s_old) / p["letter_height_px"]
                    p = {**p, "sauvola_window": int(round(31 * k)) | 1, "smear_px": max(1, int(round(9 * k))),
                         "letter_height_px": p["letter_height_px"] * k, "line_tall_px": 25 * k}
                    info["window_px"] = p["sauvola_window"]
                interp = cv2.INTER_AREA if s < s_old else cv2.INTER_CUBIC
                g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W * s), round(H * s)), interpolation=interp)
                mask = _text_mask(g8, p)
    if p.get("work_scale_mult", 1.0) != 1.0:      # retry ladder: look at a coarser / finer copy
        s = s * float(p["work_scale_mult"])
        g8 = cv2.resize(np.uint8(np.rint(a * 255)), (max(8, round(W * s)), max(8, round(H * s))),
                        interpolation=cv2.INTER_AREA if p["work_scale_mult"] < 1 else cv2.INTER_CUBIC)
        mask = _text_mask(g8, p)
    pieces = _line_pieces(mask, p)
    info.update({"n_pieces": len(pieces), "scale": s})
    rng = np.random.default_rng(0)
    vh, inl, min_margin = None, np.zeros(len(pieces), bool), p["min_margin_lines"]
    if len(pieces) >= p["min_lines"]:
        vh, inl = _vp_ransac(pieces, p, rng)
        info["n_inliers"] = int(inl.sum())
        if vh is not None and inl.sum() < p["min_lines"]:
            vh = None
    if vh is None and p.get("parallel_fallback") and len(pieces) >= p["parallel_min_lines"]:
        # Close-ups: over a small patch of page the lines look parallel, so where they meet can't be
        # pinned down. If they agree on one direction, use that direction (meeting point at infinity):
        # G then levels the lines and straightens the margin (rotation + shear), which is what a
        # small patch needs.
        ang = np.array([np.arctan2(q[3] - q[1], q[2] - q[0]) for q in pieces])
        med = float(np.median(ang))
        inl = np.abs(ang - med) < np.deg2rad(2 * p["inlier_deg"])
        if inl.sum() >= p["parallel_min_lines"]:
            vh = np.array([np.cos(med), np.sin(med), 0.0])
            min_margin = min(min_margin, p["parallel_min_lines"])
            info.update(n_inliers=int(inl.sum()), model="parallel")
    if vh is None:
        info["failure_reason"] = "too_few_text_lines" if len(pieces) < p["min_lines"] else "no_text_vanishing_point"
        return None, info, pieces
    margin, nm = _fit_margin(pieces, inl, rng, tol_px=0.012 * g8.shape[1])
    info["n_margin"] = int(nm)
    if margin is None or nm < min_margin:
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
    p = {**DEFAULTS, **(p or {}), "size_limits": "copy"}   # this copy is not letter-normalised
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


def _apply_once(image: np.ndarray, params: dict | None = None):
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
    used.update({"vp_text": vh.tolist(), "margin_line": margin.tolist()})
    return _finish(a, Hf, pieces, s, used, letter_fix=True)


def _finish(a, Hf, pieces, s, used, letter_fix=True):
    """Shared last part: keep orientation, choose the warp area, check the warp, rescale, optional
    letter-shape width fix, and warp the full-resolution image. Hf maps input pixels -> output."""
    p = used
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
    # fill outside the photo: white (default) or, with border_fill: paper, the photo's own paper grey (exploratory, Dec 6)
    fill = float(np.percentile(a, 90)) if p.get("border_fill") == "paper" else 1.0
    if letter_fix and p["target_letter_aspect"]:
        r = min(1.0, 2000 / max(ow, oh))
        Hs, sw, sh = _place(np.diag([r, r, 1]) @ Hf)
        tmp = cv2.warpPerspective(a, Hs, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        asp = letter_aspect(tmp, {**p, "work_long_edge": 2000})
        if asp:
            st = float(np.clip(p["target_letter_aspect"] / asp, 1.0, p["max_width_stretch"]))
            used.update(letter_aspect_before=asp, width_stretch=st)
            Hf, ow, oh = _place(np.diag([st, 1, 1]) @ Hf)
    lim = int(p["output_long_edge"])
    if max(ow, oh) > lim:
        r = lim / max(ow, oh); Hf = np.diag([r, r, 1]) @ Hf; ow, oh = round(ow * r), round(oh * r)
    out = cv2.warpPerspective(a, Hf, (ow, oh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    used.update({"homography": Hf.tolist(), "output_size_wh": [ow, oh], "failure_reason": None})
    return np.clip(out, 0, 1).astype(np.float32), used, False


def _output_tilt(out: np.ndarray, p: dict) -> float | None:
    """Self-check: how tilted are the text lines in G's own output (median |angle|, degrees)."""
    q = {**p, "work_scale_mult": 1.0, "min_lines": 3}
    _, _, pieces = detect(out, q)
    if len(pieces) < 3:
        return None
    return float(np.median([abs(np.degrees(np.arctan2(c[3] - c[1], c[2] - c[0]))) for c in pieces]))


def apply(image: np.ndarray, params: dict | None = None):
    """G with an optional self-check and retry ladder.

    Without self_check/retry this is exactly _apply_once. With them, each attempt's output is
    re-measured; an attempt only counts if its text lines come out flat (<= check_max_tilt_deg).
    If no attempt passes, the input is returned unchanged and failed=True.
    """
    p = {**DEFAULTS, **(params or {})}
    if not p["self_check"] and not p["retry"]:
        return _apply_once(image, p)
    attempts = [{}] + list(p["retry"])
    log = []
    first = None

    def closeup(reason):
        # close-ups (big text, few short lines): rotation + slant found by profile search
        if not p.get("closeup_fallback"):
            return None
        from modules import geometry_closeup
        o, u, f = geometry_closeup.apply(image, p.get("closeup", {}))
        if f:
            log.append({"attempt": "closeup", "result": u.get("failure_reason")}); return None
        if reason == "already_straight" and abs(u["measured"]["rotation"]) < p["skip_if_straight_deg"]:
            return None
        u["attempts"] = log + [{"attempt": "closeup", "result": "ok", "after": reason}]
        u["g_path"] = "closeup"
        return o, u, False

    for k, extra in enumerate(attempts):
        q = {**p, **extra}
        out, used, failed = _apply_once(image, q)
        if first is None:
            first = (out, used, failed)
        if used.get("skipped"):
            r = closeup("already_straight") if used.get("letter_height_measured", 0) > p["closeup_min_letter_h"] else None
            if r: return r
            used["attempts"] = log + [{"attempt": k, "result": "already_straight"}]
            return out, used, failed
        if failed:
            log.append({"attempt": k, "result": used.get("failure_reason")}); continue
        tilt = _output_tilt(out, p) if p["self_check"] else 0.0
        if tilt is not None and tilt <= p["check_max_tilt_deg"]:
            used["attempts"] = log + [{"attempt": k, "result": "ok", "tilt_after": tilt}]
            return out, used, False
        log.append({"attempt": k, "result": "self_check_failed", "tilt_after": tilt})
    r = closeup("no_attempt_passed")
    if r: return r
    out, used, _ = first
    used.update({"attempts": log, "failure_reason": "no_attempt_passed"})
    return np.asarray(image, np.float32).copy(), used, True
