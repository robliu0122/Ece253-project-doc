"""Ian's defocus deblurring module (B). Pass a grayscale float32 image in [0, 1].

Baselines (periodic FFT boundaries by default):
    apply(image, {"method": "wiener", "radius": 3, "regularization": 0.001})
    apply(image, {"method": "richardson_lucy", "radius": 3, "iterations": 15})

Boundary adaptations (tie pad_width to 3*radius and taper_width to 2*radius by default):
    apply(image, {"method": "wiener", "radius": 10, "regularization": 0.01,
                  "boundary": "reflect"})
    apply(image, {"method": "wiener", "radius": 10, "regularization": 0.01,
                  "boundary": "reflect_taper", "pad_width": 30, "taper_width": 20})

Radius, pad_width, and taper_width are measured in input pixels. Both methods use a
normalized uniform disk PSF. On failure, the input is returned unchanged with an
error message in params and failure=True.
"""

import numpy as np


def _disk_spectrum(shape, radius):
    """Center the disk at the FFT origin so filtering preserves alignment."""
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    disk = (x*x + y*y <= radius*radius).astype(np.float32)
    disk /= disk.sum()
    kernel = np.zeros(shape, dtype=np.float32)
    size = 2 * radius + 1
    kernel[:size, :size] = disk
    return np.fft.rfft2(np.roll(kernel, (-radius, -radius), axis=(0, 1)))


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
    gain = spectrum.conj() / (np.abs(spectrum)**2 + regularization)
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
        radius = _positive_integer(options.pop("radius", 3), "radius")
        if 2 * radius + 1 > min(image.shape):
            raise ValueError("disk diameter exceeds the image dimensions")
        settings.update(method=method, radius=radius)

        if method == "wiener":
            k = options.pop("regularization", 0.001)
            if isinstance(k, bool) or not isinstance(k, (int, float, np.integer, np.floating)) or not np.isfinite(k) or k <= 0:
                raise ValueError("regularization must be finite and positive")
            settings["regularization"] = float(k)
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

        if options:
            raise ValueError(f"unused parameters: {list(options)}")

        if boundary == "periodic":
            work = image
            spectrum = _disk_spectrum(work.shape, radius)
        else:
            work = np.pad(image, pad_width, mode="reflect")
            spectrum = _disk_spectrum(work.shape, radius)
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
