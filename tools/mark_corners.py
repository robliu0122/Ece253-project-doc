#!/usr/bin/env python3
"""Interactive OpenCV page-corner annotation tool for ECE 253.

Click the four page corners in exact clockwise order:
    1. TL (top-left)
    2. TR (top-right)
    3. BR (bottom-right)
    4. BL (bottom-left)

Controls:
    Left-click     : place next corner (TL -> TR -> BR -> BL)
    u              : undo last corner
    r              : reset all corners on current photo
    Enter / Space  : confirm and save 4 corners to capture_log.xlsx (+ CSV)
    s              : skip current photo
    q / Esc        : quit (progress is saved after every confirmed photo so you can resume)

Coordinates are stored in full-resolution original image pixel coordinates
(as read by cv2.imread with default EXIF orientation applied).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from openpyxl import load_workbook


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = REPO_ROOT / "data" / "capture_log.xlsx"
CORNER_LABELS = ["TL", "TR", "BR", "BL"]
CORNER_COLS = ["tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y"]
IMAGE_EXTS = (".jpg", ".jpeg", ".JPG", ".JPEG", ".png", ".PNG")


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


def resolve_photo_path(expected_filename: str, repo_root: Path = REPO_ROOT) -> Path | None:
    """Resolve expected_filename, allowing case-insensitive .jpg/.jpeg/.png fallback."""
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


def compute_display_scale(width: int, height: int, max_dim: int) -> float:
    longest = max(width, height)
    if longest <= max_dim:
        return 1.0
    return max_dim / float(longest)


def display_to_orig(x_disp: int, y_disp: int, scale: float, width: int, height: int) -> tuple[int, int]:
    ox = int(round(x_disp / scale))
    oy = int(round(y_disp / scale))
    return max(0, min(width - 1, ox)), max(0, min(height - 1, oy))


def orig_to_display(x_orig: int, y_orig: int, scale: float) -> tuple[int, int]:
    return int(round(x_orig * scale)), int(round(y_orig * scale))


def is_convex_clockwise_quad(pts: list[tuple[int, int]]) -> bool:
    """Check whether 4 image-space points (y down) form a simple convex clockwise quad."""
    if len(pts) != 4:
        return False
    crosses = []
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        x2, y2 = pts[(i + 2) % 4]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        crosses.append(cross)
    # In image coordinates (x right, y down), TL->TR->BR->BL has positive cross products
    return all(c > 0 for c in crosses)


def write_corners_to_workbook(
    log_path: Path,
    row_num: int,
    col_idx: dict[str, int],
    corners: list[tuple[int, int]],
) -> None:
    """Persist four (x, y) corners for one photo row to capture_log.xlsx and .csv."""
    if len(corners) != 4:
        raise ValueError(f"Expected 4 corners, got {len(corners)}")
    wb = load_workbook(log_path)
    ws = wb["photos"]
    flat = [
        corners[0][0], corners[0][1],
        corners[1][0], corners[1][1],
        corners[2][0], corners[2][1],
        corners[3][0], corners[3][1],
    ]
    for col_name, val in zip(CORNER_COLS, flat):
        ws.cell(row=row_num, column=col_idx[col_name], value=int(val))
    wb.save(log_path)
    sync_csv_from_sheet(ws, log_path.with_suffix(".csv"))


def row_has_corners(ws, row_num: int, col_idx: dict[str, int]) -> bool:
    for col_name in CORNER_COLS:
        val = ws.cell(row=row_num, column=col_idx[col_name]).value
        if val is None or str(val).strip() == "":
            return False
    return True


def build_work_queue(
    log_path: Path,
    owner_filter: str | None = None,
    photo_id_filter: str | None = None,
    redo: bool = False,
    repo_root: Path = REPO_ROOT,
) -> tuple[list[tuple[int, str, Path]], dict[str, int]]:
    wb = load_workbook(log_path)
    if "photos" not in wb.sheetnames:
        raise ValueError(f"Expected sheet 'photos' in {log_path}")
    ws = wb["photos"]
    headers = [str(cell.value) for cell in ws[1]]
    col_idx = {name: idx + 1 for idx, name in enumerate(headers)}
    for req in ["photo_id", "owner", "expected_filename", *CORNER_COLS]:
        if req not in col_idx:
            raise ValueError(f"Missing required column {req!r} in photos sheet")

    queue: list[tuple[int, str, Path]] = []
    for row_num in range(2, ws.max_row + 1):
        photo_id = str(ws.cell(row=row_num, column=col_idx["photo_id"]).value or "").strip()
        owner = str(ws.cell(row=row_num, column=col_idx["owner"]).value or "").strip()
        expected = str(ws.cell(row=row_num, column=col_idx["expected_filename"]).value or "").strip()
        if not photo_id:
            continue
        if owner_filter and owner.lower() != owner_filter.lower():
            continue
        if photo_id_filter and photo_id.lower() != photo_id_filter.lower():
            continue
        if not redo and row_has_corners(ws, row_num, col_idx):
            continue
        img_path = resolve_photo_path(expected, repo_root=repo_root)
        if img_path is None:
            continue
        queue.append((row_num, photo_id, img_path))
    return queue, col_idx


def draw_overlay(
    base_disp: np.ndarray,
    corners_orig: list[tuple[int, int]],
    scale: float,
    photo_id: str,
    idx: int,
    total: int,
    warn_order: bool,
) -> np.ndarray:
    canvas_img = base_disp.copy()
    h, w = canvas_img.shape[:2]

    # Top status banner
    banner_h = 46
    overlay = canvas_img.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.78, canvas_img, 0.22, 0, canvas_img)

    if len(corners_orig) < 4:
        next_label = CORNER_LABELS[len(corners_orig)]
        status = f"{photo_id} ({idx}/{total}) | Click: {next_label} | [u] Undo  [r] Reset  [s] Skip  [q] Quit"
        color = (255, 255, 255)
    elif warn_order:
        status = f"{photo_id} ({idx}/{total}) | CHECK ORDER (TL->TR->BR->BL)! [u] Undo  [Enter] Save anyway"
        color = (0, 180, 255)
    else:
        status = f"{photo_id} ({idx}/{total}) | 4/4 OK | [Enter/Space] Save  [u] Undo  [s] Skip  [q] Quit"
        color = (120, 255, 120)

    cv2.putText(canvas_img, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

    disp_pts = [orig_to_display(x, y, scale) for x, y in corners_orig]
    if len(disp_pts) >= 2:
        line_color = (0, 165, 255) if warn_order else (0, 220, 0)
        for i in range(len(disp_pts) - 1):
            cv2.line(canvas_img, disp_pts[i], disp_pts[i + 1], line_color, 2, cv2.LINE_AA)
        if len(disp_pts) == 4:
            cv2.line(canvas_img, disp_pts[3], disp_pts[0], line_color, 2, cv2.LINE_AA)

    for i, (dx, dy) in enumerate(disp_pts):
        label = f"{i + 1}:{CORNER_LABELS[i]}"
        cv2.circle(canvas_img, (dx, dy), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas_img, (dx, dy), 7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            canvas_img,
            label,
            (dx + 10, dy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas_img


def annotate_interactive(
    log_path: Path,
    owner_filter: str | None = None,
    photo_id_filter: str | None = None,
    redo: bool = False,
    max_dim: int = 1100,
) -> None:
    queue, col_idx = build_work_queue(
        log_path,
        owner_filter=owner_filter,
        photo_id_filter=photo_id_filter,
        redo=redo,
    )
    if not queue:
        print("No unmarked photos found on disk matching your filters.")
        return

    print(f"Found {len(queue)} photo(s) to annotate. Click corners in order: TL -> TR -> BR -> BL.")
    window_name = "ECE 253 Corner Marker (TL -> TR -> BR -> BL)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    saved_count = 0
    skipped_count = 0

    for idx, (row_num, photo_id, img_path) in enumerate(queue, start=1):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Could not read image {img_path}; skipping.")
            skipped_count += 1
            continue

        orig_h, orig_w = img.shape[:2]
        scale = compute_display_scale(orig_w, orig_h, max_dim)
        if scale < 1.0:
            disp_img = cv2.resize(
                img,
                (int(round(orig_w * scale)), int(round(orig_h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            disp_img = img

        corners: list[tuple[int, int]] = []

        def on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
            if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
                ox, oy = display_to_orig(x, y, scale, orig_w, orig_h)
                corners.append((ox, oy))

        cv2.setMouseCallback(window_name, on_mouse)

        quit_requested = False
        while True:
            warn_order = len(corners) == 4 and not is_convex_clockwise_quad(corners)
            frame = draw_overlay(disp_img, corners, scale, photo_id, idx, len(queue), warn_order)
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(25) & 0xFF

            if key in (ord("u"), ord("U")):
                if corners:
                    corners.pop()
            elif key in (ord("r"), ord("R")):
                corners.clear()
            elif key in (ord("s"), ord("S")):
                print(f"[SKIP] {photo_id}")
                skipped_count += 1
                break
            elif key in (ord("q"), ord("Q"), 27):  # q or Esc
                print(f"[QUIT] Stopped at {photo_id}. Progress saved ({saved_count} saved, {skipped_count} skipped).")
                quit_requested = True
                break
            elif key in (13, 10, 32):  # Enter or Space
                if len(corners) == 4:
                    write_corners_to_workbook(log_path, row_num, col_idx, corners)
                    saved_count += 1
                    print(f"[SAVED] {photo_id}: TL={corners[0]} TR={corners[1]} BR={corners[2]} BL={corners[3]}")
                    break

        if quit_requested:
            break

    cv2.destroyAllWindows()
    print(f"Done. Saved {saved_count}, skipped {skipped_count}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mark page corners (TL, TR, BR, BL) on captured photos and save to capture_log.xlsx."
    )
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Path to capture_log.xlsx")
    parser.add_argument("--owner", type=str, default=None, help="Filter by owner (e.g. ian)")
    parser.add_argument("--photo-id", type=str, default=None, help="Annotate one specific photo_id")
    parser.add_argument("--redo", action="store_true", help="Include photos that already have corners")
    parser.add_argument("--max-dim", type=int, default=1100, help="Max display dimension in pixels")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotate_interactive(
        log_path=args.log,
        owner_filter=args.owner,
        photo_id_filter=args.photo_id,
        redo=args.redo,
        max_dim=args.max_dim,
    )


if __name__ == "__main__":
    main()
