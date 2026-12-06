"""Ian's defocus deblurring module (B). Pass a grayscale float32 image in [0, 1].

Baselines (periodic FFT boundaries by default):
    apply(image, {"method": "wiener", "radius": 3, "regularization": 0.001})
    apply(image, {"method": "richardson_lucy", "radius": 3, "iterations": 15})

Boundary adaptations (tie pad_width to 3*radius and taper_width to 2*radius by default):
    apply(image, {"method": "wiener", "radius": 10, "regularization": 0.01,
                  "boundary": "reflect"})
    apply(image, {"method": "wiener", "radius": 10, "regularization": 0.01,
                  "boundary": "reflect_taper", "pad_width": 30, "taper_width": 20})

Sharpness gate (skip B on sharp inputs to prevent over-sharpening):
    gate(image, threshold=0.002, crop_fraction=0.6) -> bool
    apply(image, {"method": "wiener", "radius": 8, "regularization": 0.01,
                  "boundary": "reflect_taper", "gate_threshold": 0.002})

PSF model: a normalized uniform disk by default (the B1/B2 baselines). Real phone
defocus fits a Gaussian better; select it with "psf": "gaussian" and "sigma" (pixels):
    apply(image, {"method": "wiener", "psf": "gaussian", "sigma": 3.5,
                  "regularization": 0.02, "boundary": "reflect_taper", "taper_width": 8})
For the Gaussian, pad/taper defaults use the PSF support ceil(3*sigma) as the radius.

Radius, sigma, pad_width, and taper_width are measured in input pixels. On failure, the
input is returned unchanged with an error message in params and failure=True.
"""

from __future__ import annotations

import logging

import numpy as np


logger = logging.getLogger(__name__)

# Pilot placeholder threshold on [0, 1] float32 Laplacian variance;
# tune on dev photos with experiments/tune_gate.py before freezing.
DEFAULT_GATE_THRESHOLD = 0.002
DEFAULT_GATE_CROP_FRACTION = 0.6


def _disk_spectrum(shape, radius):
    """Center the disk at the FFT origin so filtering preserves alignment."""
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    disk = (x * x + y * y <= radius * radius).astype(np.float32)
    disk /= disk.sum()
    kernel = np.zeros(shape, dtype=np.float32)
    size = 2 * radius + 1
    kernel[:size, :size] = disk
    return np.fft.rfft2(np.roll(kernel, (-radius, -radius), axis=(0, 1)))


def _gaussian_spectrum(shape, sigma):
    """Normalized Gaussian PSF (support 3*sigma) centered at the FFT origin."""
    support = int(np.ceil(3 * sigma))
    y, x = np.mgrid[-support:support + 1, -support:support + 1].astype(np.float32)
    psf = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    psf /= psf.sum()
    kernel = np.zeros(shape, dtype=np.float32)
    size = 2 * support + 1
    kernel[:size, :size] = psf
    return np.fft.rfft2(np.roll(kernel, (-support, -support), axis=(0, 1)))


def disk_blur(image: np.ndarray, radius: int) -> np.ndarray:
    """Convolve a 2-D float32 image with a normalized uniform disk PSF using reflect padding."""
    r = _positive_integer(radius, "radius")
    if not isinstance(image, np.ndarray) or image.dtype != np.float32 or image.ndim != 2 or not image.size:
        raise ValueError("expected a nonempty 2-D float32 image")
    pad = 2 * r
    padded = np.pad(image, pad, mode="reflect")
    spectrum = _disk_spectrum(padded.shape, r)
    blurred = np.fft.irfft2(np.fft.rfft2(padded) * spectrum, s=padded.shape, axes=(0, 1))
    h, w = image.shape
    return np.clip(blurred[pad:pad + h, pad:pad + w], 0.0, 1.0).astype(np.float32)


def _half_cosine_ramp(length, width):
    """Smooth 0 -> 1 half-cosine ramp across the outer `width` pixels of an axis."""
    distance = np.minimum(np.arange(length), np.arange(length)[::-1]).astype(np.float32)
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(distance / width, 0, 1))


def _taper_padded(padded, spectrum, taper_width):
    """Blend outer padded border into its periodic disk-blurred counterpart."""
    blurred = np.fft.irfft2(np.fft.rfft2(padded) * spectrum, s=padded.shape, axes=(0, 1))
    wy = _half_cosine_ramp(padded.shape[0], taper_width)[:, None]
    wx = _half_cosine_ramp(padded.shape[1], taper_width)[None, :]
    weight = wy * wx
    return (weight * padded + (1 - weight) * blurred).astype(np.float32)


def _wiener(image, spectrum, regularization):
    gain = spectrum.conj() / (np.abs(spectrum) ** 2 + regularization)
    return np.fft.irfft2(gain * np.fft.rfft2(image), s=image.shape, axes=(0, 1))


def _richardson_lucy(image, spectrum, iterations):
    shape = image.shape
    estimate = np.full(shape, 0.5, dtype=np.float32)
    adjoint = spectrum.conj()
    for _ in range(iterations):
        prediction = np.fft.irfft2(spectrum * np.fft.rfft2(estimate), s=shape, axes=(0, 1))
        ratio = image / np.maximum(prediction, 1e-7)
        correction = np.fft.irfft2(adjoint * np.fft.rfft2(ratio), s=shape, axes=(0, 1))
        estimate *= np.maximum(correction, 0)
    return estimate


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _positive_float(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def sharpness_score(image: np.ndarray, crop_fraction: float = DEFAULT_GATE_CROP_FRACTION) -> float:
    """Compute the variance of the 3x3 Laplacian on the central crop of a float32 grayscale image.

    Using a central crop (default 60% x 60%) prevents dark page-border edges from
    dominating the sharpness estimate on smartphone photos.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2 or min(image.shape) < 3:
        raise ValueError("expected a 2-D image with height and width >= 3")
    if (
        isinstance(crop_fraction, bool)
        or not isinstance(crop_fraction, (int, float, np.integer, np.floating))
        or not np.isfinite(crop_fraction)
        or not (0.0 < float(crop_fraction) <= 1.0)
    ):
        raise ValueError("crop_fraction must be in (0, 1]")

    img = image.astype(np.float64, copy=False)
    h, w = img.shape
    if crop_fraction < 1.0:
        ch = max(3, int(round(h * float(crop_fraction))))
        cw = max(3, int(round(w * float(crop_fraction))))
        y0 = (h - ch) // 2
        x0 = (w - cw) // 2
        img = img[y0:y0 + ch, x0:x0 + cw]

    # Exact discrete 4-neighbor Laplacian kernel [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
    lap = (
        img[:-2, 1:-1]
        + img[2:, 1:-1]
        + img[1:-1, :-2]
        + img[1:-1, 2:]
        - 4.0 * img[1:-1, 1:-1]
    )
    return float(np.var(lap, dtype=np.float64))


# Noise-aware gate (frozen Dec 6, exploratory: added after the first test run). A brightened dark photo carries
# amplified camera noise, which the Laplacian variance reads as sharpness. We estimate the noise (Immerkaer 1996)
# on the same crop and remove only the part ABOVE our photos' normal noise (median of all 144 photos, 0.8135
# grey levels); a 4-neighbour Laplacian of white noise of std s has variance 20 s^2. Changes 0 of 144 real-photo
# decisions. See configs/brightness_frozen.yaml.
GATE_REF_NOISE = 0.8135 / 255
_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)


def noise_sigma(image: np.ndarray, crop_fraction: float = DEFAULT_GATE_CROP_FRACTION) -> float:
    """Immerkaer fast noise std estimate on the central crop (same crop as the gate)."""
    from scipy.signal import convolve2d
    h, w = image.shape
    ch, cw = max(3, round(h * crop_fraction)), max(3, round(w * crop_fraction))
    c = image[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw].astype(np.float64)
    return float(np.sqrt(np.pi / 2) / (6 * (ch - 2) * (cw - 2)) * np.abs(convolve2d(c, _NOISE_KERNEL, mode="valid")).sum())


def evaluate_gate(
    image: np.ndarray,
    threshold: float = DEFAULT_GATE_THRESHOLD,
    crop_fraction: float = DEFAULT_GATE_CROP_FRACTION,
    noise_aware: bool = False,
) -> tuple[bool, float]:
    """Evaluate sharpness gate and return (should_deblur, score).

    If score > threshold, the image is considered sharp and B should be skipped
    (should_deblur = False). Logs both the score and decision.
    noise_aware: subtract the excess-noise part of the score (see above).
    """
    thresh = _positive_float(threshold, "gate_threshold")
    score = sharpness_score(image, crop_fraction=crop_fraction)
    if noise_aware:
        n = noise_sigma(image, crop_fraction)
        score -= 20.0 * max(0.0, n * n - GATE_REF_NOISE ** 2)
    should_deblur = score <= thresh
    decision = "deblur" if should_deblur else "skip"
    logger.info(
        "deblur gate: score=%.6g threshold=%.6g crop=%.2f decision=%s",
        score,
        thresh,
        float(crop_fraction),
        decision,
    )
    return should_deblur, score


def gate(
    img: np.ndarray,
    threshold: float = DEFAULT_GATE_THRESHOLD,
    crop_fraction: float = DEFAULT_GATE_CROP_FRACTION,
    noise_aware: bool = False,
) -> bool:
    """Return True if deblurring should run (defocused: score <= threshold),
    or False if the image is sharp (score > threshold) and B should be skipped.
    """
    should_deblur, _ = evaluate_gate(img, threshold=threshold, crop_fraction=crop_fraction, noise_aware=noise_aware)
    return should_deblur


def apply(image: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, dict, bool]:
    """Return (restored image, effective settings, failure flag)."""
    settings = {}
    try:
        if params is not None and not isinstance(params, dict):
            raise ValueError("params must be a dictionary")
        options = dict(params or {})
        if not isinstance(image, np.ndarray) or image.dtype != np.float32 or image.ndim != 2 or not image.size:
            raise ValueError("expected a nonempty 2-D float32 image")
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("image must contain finite intensities in [0, 1]")

        method = options.pop("method", "wiener")
        psf = options.pop("psf", "disk")
        if psf == "disk":
            radius = _positive_integer(options.pop("radius", 3), "radius")
            settings.update(method=method, radius=radius)
        elif psf == "gaussian":
            sigma = _positive_float(options.pop("sigma", 1.5), "sigma")
            radius = int(np.ceil(3 * sigma))  # PSF support; sets pad/taper defaults
            settings.update(method=method, psf="gaussian", sigma=sigma)
        else:
            raise ValueError("psf must be disk or gaussian")
        if 2 * radius + 1 > min(image.shape):
            raise ValueError("PSF support exceeds the image dimensions")

        if method == "wiener":
            settings["regularization"] = _positive_float(
                options.pop("regularization", 0.001), "regularization"
            )
        elif method == "richardson_lucy":
            settings["iterations"] = _positive_integer(options.pop("iterations", 15), "iterations")
        else:
            raise ValueError("method must be wiener or richardson_lucy")

        has_boundary = "boundary" in options
        boundary = options.pop("boundary", "periodic")
        if boundary not in ("periodic", "reflect", "reflect_taper"):
            raise ValueError("boundary must be periodic, reflect, or reflect_taper")
        if has_boundary or boundary != "periodic":
            settings["boundary"] = boundary

        if boundary in ("reflect", "reflect_taper"):
            pad_width = _positive_integer(options.pop("pad_width", 3 * radius), "pad_width")
            settings["pad_width"] = pad_width
            if boundary == "reflect_taper":
                taper_width = _positive_integer(options.pop("taper_width", 2 * radius), "taper_width")
                if taper_width > pad_width:
                    raise ValueError("taper_width cannot exceed pad_width")
                settings["taper_width"] = taper_width

        # Optional sharpness gate
        gate_threshold = options.pop("gate_threshold", None)
        has_crop = "gate_crop_fraction" in options
        gate_crop_fraction = options.pop("gate_crop_fraction", DEFAULT_GATE_CROP_FRACTION)
        gate_noise_aware = bool(options.pop("gate_noise_aware", False))
        if gate_threshold is not None:
            thresh = _positive_float(gate_threshold, "gate_threshold")
            crop = float(gate_crop_fraction)
            should_deblur, score = evaluate_gate(image, threshold=thresh, crop_fraction=crop, noise_aware=gate_noise_aware)
            settings["gate_noise_aware"] = gate_noise_aware
            settings["gate_threshold"] = thresh
            settings["gate_crop_fraction"] = crop
            settings["gate_score"] = score
            settings["gate_decision"] = "deblur" if should_deblur else "skip"
            settings["gate_skipped"] = not should_deblur
        elif has_crop:
            raise ValueError("gate_crop_fraction requires gate_threshold")

        if options:
            raise ValueError(f"unused parameters: {list(options)}")

        if settings.get("gate_skipped"):
            return image.copy(), settings, False

        def make_spectrum(shape):
            return _gaussian_spectrum(shape, sigma) if psf == "gaussian" else _disk_spectrum(shape, radius)

        if boundary == "periodic":
            work = image
            spectrum = make_spectrum(work.shape)
        else:
            work = np.pad(image, pad_width, mode="reflect")
            spectrum = make_spectrum(work.shape)
            if boundary == "reflect_taper":
                work = _taper_padded(work, spectrum, taper_width)

        if method == "wiener":
            restored = _wiener(work, spectrum, settings["regularization"])
        else:
            restored = _richardson_lucy(work, spectrum, settings["iterations"])

        if boundary != "periodic":
            h, w = image.shape
            restored = restored[pad_width:pad_width + h, pad_width:pad_width + w]

        if not np.isfinite(restored).all():
            raise ValueError("restoration produced non-finite intensities")
        return np.clip(restored, 0, 1).astype(np.float32), settings, False
    except (ValueError, TypeError, ArithmeticError, MemoryError) as error:
        return image, {**settings, "error": str(error)}, True
