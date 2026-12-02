#!/usr/bin/env python3
"""Build the pre-filled 144-row capture log (data/capture_log.xlsx) and CSV copies.

Creates:
- data/capture_log.xlsx with two sheets:
    1. `photos`    (144 rows: 12 docs x 3 angles x 2 lights x 2 focus settings)
    2. `documents` (12 rows with metadata + full reference text)
- data/capture_log.csv           (CSV copy of `photos`)
- data/capture_log_documents.csv (CSV copy of `documents`)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
META_PATH = DATA_DIR / "printed_pages" / "documents_meta.json"
XLSX_PATH = DATA_DIR / "capture_log.xlsx"
PHOTOS_CSV_PATH = DATA_DIR / "capture_log.csv"
DOCS_CSV_PATH = DATA_DIR / "capture_log_documents.csv"

PHOTO_COLUMNS = [
    "photo_id",
    "doc_id",
    "owner",
    "split",
    "angle_deg",
    "light",
    "focus",
    "expected_filename",
    "captured",
    "device",
    "capture_time",
    "exposure_notes",
    "tl_x",
    "tl_y",
    "tr_x",
    "tr_y",
    "br_x",
    "br_y",
    "bl_x",
    "bl_y",
    "retake",
    "notes",
]

DOC_COLUMNS = [
    "doc_id",
    "owner",
    "split",
    "title",
    "source",
    "license",
    "font_sizes",
    "n_chars",
    "page_text_file",
    "reference_text",
]

ANGLES = [0, 20, 40]
LIGHTS = ["uniform", "shadow"]
FOCUS_MODES = [("sharp", "sharp"), ("defocus", "blur")]  # (focus_col, photo_id_suffix)


def build_rows() -> tuple[list[dict], list[dict]]:
    if not META_PATH.exists():
        raise FileNotFoundError(
            f"Missing {META_PATH}. Run `python tools/build_docs.py` first."
        )
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    doc_rows: list[dict] = []
    photo_rows: list[dict] = []

    for rec in meta:
        gt_rel = rec["page_text_file"]
        ref_text = (REPO_ROOT / gt_rel).read_text(encoding="utf-8").strip()
        doc_rows.append(
            {
                "doc_id": rec["doc_id"],
                "owner": rec["owner"],
                "split": rec["split"],
                "title": rec["title"],
                "source": rec["url"],
                "license": rec["license"],
                "font_sizes": rec["font_sizes"],
                "n_chars": rec["n_chars"],
                "page_text_file": gt_rel,
                "reference_text": ref_text,
            }
        )

        for angle in ANGLES:
            for light in LIGHTS:
                for focus_val, focus_tag in FOCUS_MODES:
                    photo_id = f"{rec['doc_id']}_a{angle}_{light}_{focus_tag}"
                    photo_rows.append(
                        {
                            "photo_id": photo_id,
                            "doc_id": rec["doc_id"],
                            "owner": rec["owner"],
                            "split": rec["split"],
                            "angle_deg": angle,
                            "light": light,
                            "focus": focus_val,
                            "expected_filename": f"data/photos/{rec['owner']}/{photo_id}.jpg",
                            "captured": "",
                            "device": "",
                            "capture_time": "",
                            "exposure_notes": "",
                            "tl_x": "",
                            "tl_y": "",
                            "tr_x": "",
                            "tr_y": "",
                            "br_x": "",
                            "br_y": "",
                            "bl_x": "",
                            "bl_y": "",
                            "retake": "",
                            "notes": "",
                        }
                    )

    return photo_rows, doc_rows


def style_sheet(ws, headers: list[str], widths: dict[str, int]) -> None:
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"

    for idx, col_name in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(idx)].width = widths.get(col_name, 14)


def write_workbook(photo_rows: list[dict], doc_rows: list[dict], xlsx_path: Path = XLSX_PATH) -> None:
    wb = Workbook()
    ws_photos = wb.active
    ws_photos.title = "photos"
    ws_photos.append(PHOTO_COLUMNS)
    for row in photo_rows:
        ws_photos.append([row.get(col, "") for col in PHOTO_COLUMNS])

    style_sheet(
        ws_photos,
        PHOTO_COLUMNS,
        {
            "photo_id": 24,
            "doc_id": 8,
            "owner": 9,
            "split": 8,
            "angle_deg": 10,
            "light": 10,
            "focus": 10,
            "expected_filename": 38,
            "captured": 10,
            "device": 22,
            "capture_time": 22,
            "exposure_notes": 22,
            "tl_x": 8,
            "tl_y": 8,
            "tr_x": 8,
            "tr_y": 8,
            "br_x": 8,
            "br_y": 8,
            "bl_x": 8,
            "bl_y": 8,
            "retake": 9,
            "notes": 26,
        },
    )

    ws_docs = wb.create_sheet("documents")
    ws_docs.append(DOC_COLUMNS)
    for row in doc_rows:
        ws_docs.append([row.get(col, "") for col in DOC_COLUMNS])

    style_sheet(
        ws_docs,
        DOC_COLUMNS,
        {
            "doc_id": 8,
            "owner": 9,
            "split": 8,
            "title": 24,
            "source": 48,
            "license": 15,
            "font_sizes": 28,
            "n_chars": 10,
            "page_text_file": 28,
            "reference_text": 60,
        },
    )

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx_path)


def write_csv(rows: list[dict], columns: list[str], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def main() -> None:
    photo_rows, doc_rows = build_rows()
    assert len(doc_rows) == 12, f"Expected 12 doc rows, got {len(doc_rows)}"
    assert len(photo_rows) == 144, f"Expected 144 photo rows, got {len(photo_rows)}"

    write_workbook(photo_rows, doc_rows, XLSX_PATH)
    write_csv(photo_rows, PHOTO_COLUMNS, PHOTOS_CSV_PATH)
    write_csv(doc_rows, DOC_COLUMNS, DOCS_CSV_PATH)

    # Prepare raw photo subdirectories
    for owner in ("ian", "tianyu", "rob"):
        (DATA_DIR / "photos" / owner).mkdir(parents=True, exist_ok=True)

    print(f"Wrote {XLSX_PATH.relative_to(REPO_ROOT)} (photos={len(photo_rows)}, documents={len(doc_rows)})")
    print(f"Wrote {PHOTOS_CSV_PATH.relative_to(REPO_ROOT)} and {DOCS_CSV_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
