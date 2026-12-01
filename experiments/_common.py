"""Shared helpers for ECE 253 experiment scripts."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from openpyxl import load_workbook


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness.compute_cer import compute_cer  # noqa: E402
from harness.run_ocr import load_ocr_settings, run_ocr  # noqa: E402


DEFAULT_LOG_PATH = REPO_ROOT / "data" / "capture_log.xlsx"
DEFAULT_GT_DIR = REPO_ROOT / "data" / "ground_truth"
IMAGE_EXTS = (".jpg", ".jpeg", ".JPG", ".JPEG", ".png", ".PNG", ".tif", ".tiff")


def load_photo_rows(log_path: Path = DEFAULT_LOG_PATH) -> list[dict]:
    """Load the `photos` table from capture_log.xlsx (or capture_log.csv)."""
    if log_path.suffix.lower() == ".csv":
        with log_path.open("r", newline="", encoding="utf-8") as f:
            rows_csv = list(csv.DictReader(f))
            for rec in rows_csv:
                if rec.get("angle_deg") not in (None, ""):
                    rec["angle_deg"] = int(rec["angle_deg"])
            return rows_csv

    wb = load_workbook(log_path, data_only=True)
    ws = wb["photos"]
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []
    headers = [str(h) for h in rows[0]]
    out: list[dict] = []
    for raw in rows[1:]:
        if not raw or not raw[0]:
            continue
        rec = {h: ("" if v is None else v) for h, v in zip(headers, raw)}
        rec["angle_deg"] = int(rec["angle_deg"])
        out.append(rec)
    return out


def resolve_photo_path(expected_filename: str, repo_root: Path = REPO_ROOT) -> Path | None:
    """Resolve a photo path relative to repo_root, allowing case-insensitive extension fallback."""
    primary = repo_root / expected_filename
    if primary.exists():
        return primary
    parent = primary.parent
    stem_lower = primary.stem.lower()
    if parent.exists():
        for child in parent.iterdir():
            if child.is_file() and child.stem.lower() == stem_lower and child.suffix in IMAGE_EXTS:
                return child
    return None


def load_ground_truth(doc_id: str, gt_dir: Path = DEFAULT_GT_DIR) -> str:
    path = gt_dir / f"{doc_id}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing ground-truth file: {path}")
    return path.read_text(encoding="utf-8")


def resize_long_edge(image: np.ndarray, long_edge_px: int) -> np.ndarray:
    """Resize a 2-D grayscale image preserving aspect ratio so max(H, W) == long_edge_px."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest == long_edge_px:
        return image
    scale = long_edge_px / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, (new_w, new_h), interpolation=interp)


def load_gray_float32(image_path: Path, long_edge_px: int | None = None) -> np.ndarray:
    """Read an image as grayscale float32 in [0, 1], optionally resized to long_edge_px."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")
    if long_edge_px is not None:
        img = resize_long_edge(img, long_edge_px)
    return (img.astype(np.float32) / 255.0).clip(0.0, 1.0)


def render_pdf_gray_float32(pdf_path: Path, long_edge_px: int = 2000) -> np.ndarray:
    """Render a 1-page PDF to grayscale float32 in [0, 1] at long_edge_px (for dry-run smoke tests)."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    page = pdf[0]
    w_pt, h_pt = page.get_size()
    scale = long_edge_px / float(max(w_pt, h_pt))
    pil_img = page.render(scale=scale).to_pil().convert("L")
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    return resize_long_edge(arr, long_edge_px).astype(np.float32)


def ocr_and_cer(image: np.ndarray, reference_text: str) -> tuple[float, str]:
    """Run shared OCR harness and compute CER (empty output yields CER = 1.0)."""
    hyp = run_ocr(image)
    cer = float(compute_cer(reference_text, hyp))
    return cer, hyp


def get_long_edge_px() -> int:
    return int(load_ocr_settings()["long_edge_px"])
