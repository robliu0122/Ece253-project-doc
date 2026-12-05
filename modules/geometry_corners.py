# Vendored from Tianyu Li's local G (geometry_local.py, Dec 4 zip), unchanged apart from this header.
# Proposal G1 (Canny) / G2 (Otsu) / adaptation (3x3 closing + convex/area filters).
"""Local G module for the frozen ECE253 repository snapshot.

Automatic Canny/Otsu -> largest admissible convex four-corner contour -> warp.
Only image pixels are used: no filenames, condition labels, text or manual corners.
Input is already cropped and upright. No further manual crop/rotation is applied.
``apply(grayfloat, params)`` returns ``(output, used_parameters, failed)``.
Failures preserve the input. A returned quad is a candidate, not verified truth.
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULTS = {
    'method': 'canny',
    'detection_long_edge': 1000,
    'gaussian_sigma': 1.4,
    'canny_low': 13,
    'canny_high': 33,
    'closing_kernel': 0,
    'polygon_epsilon': 0.02,
    'minimum_area_fraction': 0.10,
    'minimum_side_fraction': 0.05,
    'reject_frame_contact': True,
    'frame_margin_pixels': 1,
    'output_long_edge': 2000,
    'paper_width_height_ratio': 8.5 / 11,
}


def _image(image):
    a = np.asarray(image)
    if a.ndim != 2 or min(a.shape) < 4:
        raise ValueError('Expected a 2-D grayscale image with both dimensions >= 4.')
    if not np.isfinite(a).all():
        raise ValueError('Image contains NaN or infinity.')
    if float(a.min()) < 0 or float(a.max()) > 1:
        raise ValueError('Expected grayscale values in [0, 1].')
    return a.astype(np.float32, copy=False)


def _parameters(params):
    p = {**DEFAULTS, **(params or {})}
    p['method'] = str(p['method']).lower()
    if p['method'] not in ('canny', 'otsu'):
        raise ValueError('method must be canny or otsu')
    k = int(p['closing_kernel'])
    if k < 0 or (k > 0 and k % 2 == 0):
        raise ValueError('closing_kernel must be 0 or a positive odd integer')
    if int(p['detection_long_edge']) < 100 or int(p['output_long_edge']) < 100:
        raise ValueError('Image long edges must be >= 100')
    return p


def _order(quad):
    """Upright page: return TL, TR, BR, BL in clockwise image coordinates."""
    q = np.asarray(quad, np.float32)
    center = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1]-center[1], q[:, 0]-center[0]))]
    return np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)


def detect(image, params=None):
    """Return (candidate in INPUT coordinates or None, used dict, detector mask).

    Border-touching candidates are rejected because a crop boundary cannot be
    treated as an observed paper corner. Convexity and area checks do not prove
    the candidate is the correct paper (e.g. stacked sheets remain ambiguous).
    """
    a = _image(image)
    p = _parameters(params)
    height, width = a.shape
    scale = min(1.0, int(p['detection_long_edge']) / max(a.shape))
    dw, dh = max(4, round(width*scale)), max(4, round(height*scale))
    gray = np.uint8(np.rint(a*255))
    if (dw, dh) != (width, height):
        gray = cv2.resize(gray, (dw, dh), interpolation=cv2.INTER_AREA)
    if p['method'] == 'canny':
        smooth = cv2.GaussianBlur(gray, (0, 0), float(p['gaussian_sigma']))
        mask = cv2.Canny(smooth, float(p['canny_low']), float(p['canny_high']), L2gradient=True)
        otsu = None
    else:
        otsu, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = int(p['closing_kernel'])
    if k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    rejected = {'not_convex_quad': 0, 'small_area': 0, 'short_side': 0, 'frame_contact': 0}
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        quad = cv2.approxPolyDP(contour, float(p['polygon_epsilon'])*perimeter, True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            rejected['not_convex_quad'] += 1
            continue
        quad = _order(quad.reshape(4, 2))
        area = abs(cv2.contourArea(quad))
        if area < float(p['minimum_area_fraction'])*dw*dh:
            rejected['small_area'] += 1
            continue
        if np.min(np.linalg.norm(quad-np.roll(quad, 1, axis=0), axis=1)) < float(p['minimum_side_fraction'])*min(dw, dh):
            rejected['short_side'] += 1
            continue
        margin = int(p['frame_margin_pixels'])
        if p['reject_frame_contact'] and (
            np.any(quad[:, 0] <= margin) or np.any(quad[:, 1] <= margin)
            or np.any(quad[:, 0] >= dw-1-margin) or np.any(quad[:, 1] >= dh-1-margin)
        ):
            rejected['frame_contact'] += 1
            continue
        candidates.append((area, quad))
    used = dict(p)
    used.update({
        'input_size_wh': [width, height], 'detection_size_wh': [dw, dh],
        'candidate_count': len(candidates), 'rejected_counts': rejected,
        'otsu_threshold_uint8': otsu, 'candidate_corners_input': None,
        'detected': bool(candidates), 'failure_reason': None,
        'page_size_prior': 'US Letter portrait (8.5 by 11); not estimated from ground truth',
        'no_ground_truth_used': True,
    })
    if not candidates:
        used['failure_reason'] = 'no_admissible_four_corner_contour'
        return None, used, mask
    area, quad = max(candidates, key=lambda pair: pair[0])
    quad = quad * np.float32([width/dw, height/dh])
    used['candidate_corners_input'] = quad.tolist()
    used['candidate_area_fraction'] = float(area/(dw*dh))
    return quad, used, mask


def apply(image: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, dict, bool]:
    """Rectify an automatically detected page; preserve input when detection fails."""
    a = _image(image)
    quad, used, _ = detect(a, params)
    if quad is None:
        used.update({'output_size_wh': [a.shape[1], a.shape[0]], 'homography': None, 'fallback': 'unchanged_input'})
        return a.copy(), used, True
    long_edge = int(used['output_long_edge'])
    ratio = float(used['paper_width_height_ratio'])
    if not 0 < ratio <= 1:
        raise ValueError('paper_width_height_ratio must be in (0, 1] for upright portrait pages')
    ow, oh = int(round(long_edge*ratio)), long_edge
    destination = np.float32([[0, 0], [ow-1, 0], [ow-1, oh-1], [0, oh-1]])
    matrix = cv2.getPerspectiveTransform(quad, destination)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
        used.update({'failure_reason': 'degenerate_homography', 'output_size_wh': [a.shape[1], a.shape[0]],
                     'homography': None, 'fallback': 'unchanged_input'})
        return a.copy(), used, True
    out = cv2.warpPerspective(a, matrix, (ow, oh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    used.update({'homography': matrix.tolist(), 'output_size_wh': [ow, oh], 'fallback': None})
    return np.clip(out, 0, 1).astype(np.float32), used, False
