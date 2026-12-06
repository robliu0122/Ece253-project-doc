"""Brightness normalisation (Dec 6, exploratory): first step of the pipeline, before B.

Every later step was tuned on our photos, whose paper is bright (90th-percentile grey 0.82-0.92, median 0.88
over all 144 photos). A dark photo breaks the steps that use absolute numbers (B's sharpness gate scales with
brightness^2; G and close-up G fill the warped border with white 1.0). Instead of making each step relative,
we scale a dark photo once so its own brightest paper (99.5th percentile, a relative measure) reaches 0.80.
Photos already that bright (all 144 of ours) are not changed.
Also clips the input to [0, 1] (B refuses anything outside and would silently return its input).
Contract: apply(gray float32 [0,1], params) -> (image, params_used, failed)
"""
from __future__ import annotations
import numpy as np

# v2 (Dec 6): brighten only, from the BRIGHTEST paper (99.5th pct) to 0.80. v1 (90th pct -> 0.88, also darkening)
# pushed shadowed photos' lit paper and B's ringing past white (4-8% pixels clipped) and broke G and L at 2-4x.
# Our 144 real photos have 99.5th pct >= 0.875, so they are left exactly as they are.
DEFAULTS = {"target_paper": 0.80, "percentile": 99.5, "min_gain": 1.0, "max_gain": 8.0}


def apply(image: np.ndarray, params: dict | None = None):
    p = {**DEFAULTS, **(params or {})}
    a = np.asarray(image, np.float32)
    paper = float(np.percentile(a, p["percentile"]))
    gain = float(np.clip(p["target_paper"] / max(paper, 1e-3), p["min_gain"], p["max_gain"]))
    out = np.clip(a * gain, 0.0, 1.0).astype(np.float32)
    return out, {**p, "paper_level": paper, "gain": gain}, False


# The noise-aware B gate lives in modules/deblur.py (evaluate_gate(noise_aware=True)); kept here as a shortcut.
def gate(a: np.ndarray, threshold: float) -> bool:
    """True = run B (deblur), using the noise-aware gate."""
    from modules import deblur
    return deblur.gate(a, threshold=threshold, noise_aware=True)
