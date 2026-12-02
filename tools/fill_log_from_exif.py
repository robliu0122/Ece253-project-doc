#!/usr/bin/env python3
"""Scan data/photos/ for captured photos and update data/capture_log.xlsx (+ CSV).

For each matched photo:
- Sets `captured = Y`
- Fills `device` (EXIF Make + Model) and `capture_time` (EXIF DateTimeOriginal,
  falling back to DateTimeDigitized / DateTime)
- Preserves existing manual fields (corners, exposure_notes, retake, notes)

Prints warnings for missing expected photos and extra/unexpected files in data/photos/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook
from PIL import ExifTags, Image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = REPO_ROOT / "data" / "capture_log.xlsx"
DEFAULT_RAW = REPO_ROOT / "data" / "photos"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
UNSUPPORTED_EXTS = {".heic", ".heif", ".webp"}


def extract_exif_metadata(image_path: Path) -> tuple[str, str]:
    """Return (device, capture_time) strings from EXIF, or empty strings if absent."""
    device = ""
    capture_time = ""
    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            if not exif:
                return device, capture_time

            make = str(exif.get(271, "") or "").strip()   # Make
            model = str(exif.get(272, "") or "").strip()  # Model
            if make and model:
                device = model if model.lower().startswith(make.lower()) else f"{make} {model}"
            else:
                device = model or make

            # Sub-IFD Exif (0x8769) holds DateTimeOriginal (36867) and DateTimeDigitized (36868)
            exif_ifd = {}
            try:
                exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
            except Exception:
                exif_ifd = {}

            raw_dt = (
                exif_ifd.get(36867)
                or exif_ifd.get(36868)
                or exif.get(306)
                or ""
            )
            if raw_dt:
                capture_time = str(raw_dt).strip()
    except Exception as exc:
        print(f"[WARN] Failed to read EXIF from {image_path}: {exc}")
    return device, capture_time


def sync_csv_from_sheet(ws, csv_path: Path) -> None:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return
    headers = [str(h) if h is not None else "" for h in rows[0]]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for row in rows[1:]:
            writer.writerow(["" if v is None else v for v in row])


def scan_raw_files(raw_dir: Path, owner_filter: str | None = None) -> tuple[dict[str, Path], list[Path], list[Path]]:
    """Index files under raw_dir by stem (case-insensitive) and flag duplicates/unsupported files."""
    search_root = raw_dir / owner_filter if owner_filter else raw_dir
    if not search_root.exists():
        return {}, [], []

    by_stem: dict[str, Path] = {}
    duplicates: list[Path] = []
    unsupported: list[Path] = []

    for path in sorted(search_root.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        if ext in UNSUPPORTED_EXTS:
            unsupported.append(path)
            continue
        if ext not in IMAGE_EXTS:
            continue
        key = path.stem.lower()
        if key in by_stem:
            duplicates.append(path)
        else:
            by_stem[key] = path
    return by_stem, duplicates, unsupported


def fill_log(
    log_path: Path,
    raw_dir: Path,
    owner_filter: str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    if not log_path.exists():
        raise FileNotFoundError(f"Capture log not found: {log_path}")

    wb = load_workbook(log_path)
    if "photos" not in wb.sheetnames:
        raise ValueError(f"Expected sheet 'photos' in {log_path}")
    ws = wb["photos"]

    headers = [str(cell.value) for cell in ws[1]]
    col_idx = {name: idx + 1 for idx, name in enumerate(headers)}
    required = ["photo_id", "owner", "expected_filename", "captured", "device", "capture_time"]
    for name in required:
        if name not in col_idx:
            raise ValueError(f"Missing required column {name!r} in photos sheet")

    files_by_stem, duplicates, unsupported = scan_raw_files(raw_dir, owner_filter)

    matched_stems: set[str] = set()
    matched_count = 0
    updated_count = 0
    missing_ids: list[str] = []

    for row_num in range(2, ws.max_row + 1):
        photo_id = str(ws.cell(row=row_num, column=col_idx["photo_id"]).value or "").strip()
        owner = str(ws.cell(row=row_num, column=col_idx["owner"]).value or "").strip()
        if not photo_id:
            continue
        if owner_filter and owner.lower() != owner_filter.lower():
            continue

        stem_key = photo_id.lower()
        file_path = files_by_stem.get(stem_key)
        if file_path is None:
            missing_ids.append(photo_id)
            continue

        matched_stems.add(stem_key)
        matched_count += 1

        # Warn if file is placed outside its expected owner folder or has non-.jpg extension
        expected_rel = str(ws.cell(row=row_num, column=col_idx["expected_filename"]).value or "").strip()
        expected_path = (REPO_ROOT / expected_rel).resolve()
        if file_path.resolve() != expected_path:
            print(f"[INFO] {photo_id}: found at {file_path.relative_to(REPO_ROOT)} (expected {expected_rel})")

        device, capture_time = extract_exif_metadata(file_path)

        prev_cap = str(ws.cell(row=row_num, column=col_idx["captured"]).value or "").strip()
        prev_dev = str(ws.cell(row=row_num, column=col_idx["device"]).value or "").strip()
        prev_time = str(ws.cell(row=row_num, column=col_idx["capture_time"]).value or "").strip()

        changed = False
        if prev_cap != "Y":
            ws.cell(row=row_num, column=col_idx["captured"], value="Y")
            changed = True
        if device and device != prev_dev:
            ws.cell(row=row_num, column=col_idx["device"], value=device)
            changed = True
        if capture_time and capture_time != prev_time:
            ws.cell(row=row_num, column=col_idx["capture_time"], value=capture_time)
            changed = True
        if changed:
            updated_count += 1

    extra_files = [p for k, p in files_by_stem.items() if k not in matched_stems]

    if not dry_run:
        wb.save(log_path)
        csv_path = log_path.with_suffix(".csv")
        sync_csv_from_sheet(ws, csv_path)

    scope = f"owner={owner_filter}" if owner_filter else "all owners"
    print(f"Summary ({scope}): matched={matched_count}, updated={updated_count}, missing={len(missing_ids)}, extra={len(extra_files)}")
    if duplicates:
        print(f"[WARN] Duplicate image stems ({len(duplicates)}):")
        for p in duplicates:
            print(f"  - {p}")
    if unsupported:
        print(f"[WARN] Unsupported image formats (convert to .jpg) ({len(unsupported)}):")
        for p in unsupported:
            print(f"  - {p}")
    if extra_files:
        print(f"[WARN] Extra/unmatched files in {raw_dir} ({len(extra_files)}):")
        for p in extra_files:
            print(f"  - {p}")
    if missing_ids:
        preview = ", ".join(missing_ids[:12])
        more = f" ... (+{len(missing_ids) - 12} more)" if len(missing_ids) > 12 else ""
        print(f"[WARN] Missing photos ({len(missing_ids)}): {preview}{more}")

    if dry_run:
        print("[DRY RUN] No files were modified.")
    else:
        print(f"Saved {log_path} and {log_path.with_suffix('.csv')}")

    return {
        "matched": matched_count,
        "updated": updated_count,
        "missing": len(missing_ids),
        "extra": len(extra_files),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fill capture_log.xlsx from EXIF data of photos in data/photos/.")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Path to capture_log.xlsx")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW, help="Directory containing raw photos")
    parser.add_argument("--owner", type=str, default=None, help="Optional owner filter (ian, tianyu, rob)")
    parser.add_argument("--dry-run", action="store_true", help="Report matches/warnings without saving")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fill_log(args.log, args.raw_dir, owner_filter=args.owner, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
