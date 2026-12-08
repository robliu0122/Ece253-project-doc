"""OCR harness -- shared Tesseract wrapper reading configs/ocr.yaml.

Frozen Tesseract configuration shared by every experiment so comparisons are fair.
Pin Tesseract to v5.3.x on every machine.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytesseract
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
OCR_CONFIG_PATH = REPO_ROOT / "configs" / "ocr.yaml"

TESSERACT_LANG = "eng"
TESSERACT_CONFIG = "--oem 1 --psm 6 --dpi 300 -c preserve_interword_spaces=1"
LONG_EDGE_PX = 2000


def _configure_tesseract_cmd() -> None:
    """Prefer PATH tesseract, then repo-local .venv, then the default Windows install dir."""
    if shutil.which("tesseract"):
        return
    candidates = [
        REPO_ROOT / ".venv" / "bin" / "tesseract",
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            pytesseract.pytesseract.tesseract_cmd = str(cand)
            return


def load_ocr_settings(config_path: Path = OCR_CONFIG_PATH) -> dict:
    """Load OCR settings from configs/ocr.yaml with safe defaults."""
    settings = {
        "lang": TESSERACT_LANG,
        "config": TESSERACT_CONFIG,
        "long_edge_px": LONG_EDGE_PX,
        "frozen": False,
    }
    if config_path.exists():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        tess = data.get("tesseract", {})
        prep = data.get("preprocessing", {})
        if tess.get("lang"):
            settings["lang"] = str(tess["lang"])
        if tess.get("cli_flags"):
            settings["config"] = str(tess["cli_flags"])
        else:
            oem = tess.get("oem", 1)
            psm = tess.get("psm", 6)
            dpi = tess.get("dpi", 300)
            spaces = tess.get("preserve_interword_spaces", 1)
            settings["config"] = (
                f"--oem {oem} --psm {psm} --dpi {dpi} "
                f"-c preserve_interword_spaces={spaces}"
            )
        if prep.get("long_edge_px"):
            settings["long_edge_px"] = int(prep["long_edge_px"])
        settings["frozen"] = bool(data.get("frozen", False))
    return settings


_ACTIVE = load_ocr_settings()
TESSERACT_LANG = _ACTIVE["lang"]
TESSERACT_CONFIG = _ACTIVE["config"]
LONG_EDGE_PX = _ACTIVE["long_edge_px"]


def _to_uint8_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        # Convert BGR/RGB to grayscale via standard luminance weights
        arr = arr[..., :3].mean(axis=2)
    if arr.dtype == np.uint8:
        return arr
    arr_f = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return np.round(arr_f * 255.0).astype(np.uint8)


def run_ocr(
    image: np.ndarray,
    lang: str | None = None,
    config: str | None = None,
) -> str:
    """Run OCR on a preprocessed image and return the raw transcription.

    image: grayscale float32 in [0, 1] (or uint8) page image.
    Returns the recognized text (case + punctuation preserved).
    """
    _configure_tesseract_cmd()
    img_u8 = _to_uint8_gray(image)
    return pytesseract.image_to_string(
        img_u8,
        lang=lang or TESSERACT_LANG,
        config=config or TESSERACT_CONFIG,
    )
