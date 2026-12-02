# 2 · Pages and photos

[← back to README](../README.md)

## The 12 printed pages

- `data/printed_pages/D01.pdf … D12.pdf`: one US Letter page each, Times font, a 16 pt title plus
  three text blocks at **10 pt, 12 pt and 16 pt**. Text is from Wikipedia (CC BY-SA 4.0, see `SOURCES.md`).
- `data/page_text/D01.txt … D12.txt`: the exact text of each page, line by line. OCR is scored
  against this (it's the answer key).
- Made by `tools/build_docs.py`. Checked: each PDF fits on one page and OCR of the clean PDF is 0.0–0.13% wrong.

## Who has which page

| Member | Dev pages (tuning only) | Test pages (used once, at the end) |
|---|---|---|
| Ian | D01, D02 | D03, D04 |
| Tianyu | D05, D06 | D07, D08 |
| Rob | D09, D10 | D11, D12 |

4 pages per member × 12 conditions = 48 photos per member, 144 in total.
The final combined run uses only the **6 test pages** (72 photos).

## The 12 conditions per page

| Setting | Options | How it was done |
|---|---|---|
| Angle | `a0`, `a20`, `a40` | about 0° (straight down), 20°, 40° tilt; the proposal says "approximately" |
| Light | `uniform`, `shadow` | even room light, or a hand/object casting a shadow across the page |
| Focus | `sharp`, `blur` | sharp: tap-and-hold focus on the page. blur: lock focus on a hand ~10 cm from the lens, then shoot the page without moving the phone |

File name = page + condition, e.g. **`D05_a20_shadow_blur.jpg`** = page D05, ~20°, shadow, blurry.

## How the photos were processed

![before and after](figures/photo_before_after.png)

| Step | What happened | Where |
|---|---|---|
| 1. Shoot | 145 photos (IMG_0172 – IMG_0321), one condition across all 12 pages, then the next | `data/photos_original/` (not in git, 520 MB) |
| 2. Sort + rename | matched by capture time; page ID read by OCR where possible (76 of 144 confirmed, none disagreed); one duplicate dropped (IMG_0184) | `data/photos/rename_plan.csv` |
| 3. Crop | the printed box beside the page confused OCR, so each photo is cropped to the page plus a 2% margin (page edges stay visible for G). Blur shots reuse their sharp partner's crop | `data/photos/crop_boxes.csv` |
| 4. Turn upright | the phone lay flat, so iOS saved many photos sideways or upside down. Each sharp photo is turned to the rotation that OCR reads best; its blur partner follows | `crop_boxes.csv` (`rot90_ccw`) |
| 5. Log | phone model and time filled in from each photo's EXIF | `data/capture_log.xlsx` |

Result: **`data/photos/<owner>/`** has all 144 photos, cropped and upright, in git.
To redo steps 3–4: `.venv/bin/python tools/crop_to_page.py`.

Notes:
- A few blur shots are only lightly blurred (e.g. D01–D03 at 40° uniform). They stay in the set.
- Every blur photo was checked by eye after cropping: only the page is visible.

## Capture log (`data/capture_log.xlsx`)

One row per photo: page, owner, dev/test, angle, light, focus, file name, phone, time, and the
page-corner columns. Sheet 2 lists the 12 pages. `manifest.csv` is the same list as a plain CSV.

## Page corners

![corner marking](figures/mark_corners_example.png)

- **What:** the pixel positions of the paper's 4 corners in each photo, always in the order
  top-left → top-right → bottom-right → bottom-left.
- **Why:** to grade Tianyu's G. G finds the corners on its own; we compare against these to get
  the corner error and page overlap (IoU) the proposal promised. **Not needed for B.**
- **How:** `.venv/bin/python tools/mark_corners.py --owner ian`: click the 4 corners on each photo,
  `u` undo, `s` skip, `q` quit. Saves after every photo, so you can stop and resume.
- **Status:** not marked yet. Decide who does it (Tianyu, or a draft that someone checks).
