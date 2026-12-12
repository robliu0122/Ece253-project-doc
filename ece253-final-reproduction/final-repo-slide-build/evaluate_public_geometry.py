"""Evaluate fixed geometry methods on the 60 committed SmartDoc real frames.

No annotations enter the detector. Annotation polygons are used only for scoring.
The first annotated corner follows page orientation, whereas the detector starts at
the image's upper-left candidate. Corner scoring therefore permits cyclic alignment
of clockwise vertices, but no reflection or arbitrary permutation. Strict unaligned
error is retained as an additional diagnostic. Failed detections contribute zero IoU;
corner distance is reported only for returned, usable candidates, including wrong ones.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
sys.path.insert(0, str(WORKSPACE / 'photo-edit-deps'))
sys.path.insert(0, str(HERE))
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import geometry_local

METHODS = {
    'canny_baseline': {'method': 'canny', 'closing_kernel': 0},
    'otsu_baseline': {'method': 'otsu', 'closing_kernel': 0},
    'canny_closing3': {'method': 'canny', 'closing_kernel': 3},
}
CORNER_KEYS = ('tl_x', 'tl_y', 'tr_x', 'tr_y', 'br_x', 'br_y', 'bl_x', 'bl_y')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_input(path, long_edge=2000):
    # This public dataset has no EXIF rotation; dimensions are native 1920 x 1080.
    a = np.asarray(Image.open(path).convert('L'), dtype=np.float32) / 255.0
    h, w = a.shape
    scale = long_edge / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    # Float cubic interpolation can overshoot the module's [0, 1] input contract.
    clipped_pixels = int(np.count_nonzero((resized < 0) | (resized > 1)))
    return np.clip(resized, 0, 1).astype(np.float32), np.float32([nw / w, nh / h]), clipped_pixels, (w, h)


def polygon_iou(a, b):
    aa, bb = np.asarray(a, np.float32), np.asarray(b, np.float32)
    area_a, area_b = abs(cv2.contourArea(aa)), abs(cv2.contourArea(bb))
    intersection, _ = cv2.intersectConvexConvex(aa, bb)
    return float(max(0.0, min(1.0, intersection / max(area_a + area_b - intersection, 1e-12))))


def corner_errors(candidate, truth, diagonal):
    strict = float(np.linalg.norm(candidate - truth, axis=1).mean())
    distances = [float(np.linalg.norm(np.roll(candidate, -shift, axis=0) - truth, axis=1).mean()) for shift in range(4)]
    shift = int(np.argmin(distances))
    return distances[shift], distances[shift] / diagonal, strict, strict / diagonal, shift


def summarize(rows):
    returned = [r for r in rows if not r['failed']]
    return {
        'n_frames': len(rows), 'n_returned_candidates': len(returned),
        'n_failures': sum(r['failed'] for r in rows),
        'failure_rate': sum(r['failed'] for r in rows) / len(rows),
        'mean_iou_all_frames_failures_zero': statistics.mean(r['iou'] for r in rows),
        'median_iou_all_frames_failures_zero': statistics.median(r['iou'] for r in rows),
        'mean_corner_error_px_on_returned_candidates': statistics.mean(r['corner_error_px'] for r in returned) if returned else None,
        'mean_corner_error_diagonal_fraction_on_returned_candidates': statistics.mean(r['corner_error_diagonal_fraction'] for r in returned) if returned else None,
        'mean_strict_corner_error_diagonal_fraction_on_returned_candidates': statistics.mean(r['strict_corner_error_diagonal_fraction'] for r in returned) if returned else None,
        'failure_reasons': dict(Counter(r['failure_reason'] for r in rows if r['failed'])),
    }


def draw_overlay(path, records, out):
    original = Image.open(path).convert('RGB')
    original.thumbnail((960, 540))
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 20)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
    canvas = Image.new('RGB', (960, 3 * (540 + 56) + 44), 'white')
    for i, record in enumerate(records):
        block_y = i * 596
        panel = original.copy()
        draw = ImageDraw.Draw(panel)
        sx = panel.width / record['input_width']
        sy = panel.height / record['input_height']
        for corners, color in ((record['gt_corners'], '#00B45A'), (record['candidate_corners'], '#FF6400')):
            if corners is None:
                continue
            points = [(x * sx, y * sy) for x, y in corners]
            draw.line(points + points[:1], fill=color, width=4)
        canvas.paste(panel, (0, block_y + 52))
        text = f"{record['method']} | IoU {record['iou']:.3f} | " + ('FAILURE: unchanged input' if record['failed'] else f"corner error {100 * record['corner_error_diagonal_fraction']:.2f}% diagonal")
        ImageDraw.Draw(canvas).text((14, block_y + 14), text, font=font, fill='#193747')
    ImageDraw.Draw(canvas).text((14, canvas.height - 32), 'Green: annotated page | Orange: automatic candidate | No annotation used for detection', font=small, fill='#193747')
    canvas.save(out)


def draw_single_overlay(path, record, out):
    photo = Image.open(path).convert('RGB')
    photo.thumbnail((960, 540))
    canvas = Image.new('RGB', (960, 630), 'white')
    draw = ImageDraw.Draw(photo)
    sx, sy = photo.width / record['input_width'], photo.height / record['input_height']
    for corners, color in ((record['gt_corners'], '#00B45A'), (record['candidate_corners'], '#FF6400')):
        if corners is not None:
            points = [(x * sx, y * sy) for x, y in corners]
            draw.line(points + points[:1], fill=color, width=4)
    canvas.paste(photo, (0, 48))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 20)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
    status = 'No candidate returned' if record['failed'] else f"IoU {record['iou']:.3f}; corner error {100 * record['corner_error_diagonal_fraction']:.2f}% diagonal"
    draw.text((14, 12), 'Canny + closing: ' + status, fill='#193747', font=font)
    draw.text((14, 598), 'Green: annotation | Orange: automatic candidate | Example selected to show ' + ('failure' if record['failed'] else 'a returned candidate'), fill='#193747', font=small)
    canvas.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=WORKSPACE / 'final-repo')
    ap.add_argument('--out', type=Path, default=HERE / 'public_geometry')
    ap.add_argument('--metrics-only', action='store_true', help='Skip Windows-font-dependent overlays.')
    args = ap.parse_args()
    data = args.repo / 'data/public_smartdoc'
    selection_path = data / 'selection.csv'
    selection = list(csv.DictReader(selection_path.open(newline='', encoding='utf-8')))
    assert len(selection) == 60 and len({r['frame_id'] for r in selection}) == 60
    module_path = Path(geometry_local.__file__)
    source_hash = sha(module_path)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    records = []
    image_evidence = []
    for row in selection:
        path = data / row['file']
        image, scale, clipped_count, native_size = load_input(path)
        truth = np.array([float(row[k]) for k in CORNER_KEYS], dtype=np.float32).reshape(4, 2) * scale
        assert cv2.isContourConvex(truth) and abs(cv2.contourArea(truth)) > 0
        h, w = image.shape
        diagonal = math.hypot(w, h)
        image_evidence.append({'frame_id': row['frame_id'], 'file': row['file'], 'sha256': sha(path), 'native_size_wh': list(native_size), 'resized_size_wh': [w, h], 'clipped_pixels_after_resize': clipped_count})
        for name, params in METHODS.items():
            # Deliberately pass only image pixels and fixed settings, never row/GT.
            _, used, failed = geometry_local.apply(image, dict(params))
            candidate = used.get('candidate_corners_input')
            failed = bool(failed or candidate is None)
            record = {
                'frame_id': row['frame_id'], 'document': row['document'], 'background': row['background'],
                'method': name, 'failed': failed, 'failure_reason': used.get('failure_reason') if failed else '',
                'input_width': w, 'input_height': h, 'gt_corners': truth.tolist(),
                'candidate_corners': candidate, 'parameters': used,
                'iou': 0.0, 'corner_error_px': None, 'corner_error_diagonal_fraction': None,
                'strict_corner_error_px': None, 'strict_corner_error_diagonal_fraction': None,
                'prediction_cyclic_shift_to_gt_tltrbrbl': None,
            }
            if not failed:
                candidate_array = np.asarray(candidate, dtype=np.float32)
                record['iou'] = polygon_iou(candidate_array, truth)
                (record['corner_error_px'], record['corner_error_diagonal_fraction'],
                 record['strict_corner_error_px'], record['strict_corner_error_diagonal_fraction'],
                 record['prediction_cyclic_shift_to_gt_tltrbrbl']) = corner_errors(candidate_array, truth, diagonal)
            records.append(record)
    assert sha(module_path) == source_hash, 'Geometry module changed while evaluation was running.'
    summary = {name: summarize([r for r in records if r['method'] == name]) for name in METHODS}
    documents = sorted({r['document'] for r in selection})
    by_document = {name: {doc: summarize([r for r in records if r['method'] == name and r['document'] == doc]) for doc in documents} for name in METHODS}
    for name in METHODS:
        summary[name]['mean_iou_document_macro'] = statistics.mean(by_document[name][doc]['mean_iou_all_frames_failures_zero'] for doc in documents)
    full = {
        'dataset': {'name': 'SmartDoc 2015 Challenge 1', 'n_frames': len(selection), 'n_documents': len(documents), 'n_backgrounds': len({r['background'] for r in selection}), 'frames_per_document': dict(Counter(r['document'] for r in selection)), 'selection_sha256': sha(selection_path)},
        'geometry_module_sha256': source_hash, 'methods': METHODS,
        'input_long_edge_px': 2000, 'input_preprocessing': 'Full uncropped real frame, grayscale float32; aspect-preserving resize; clip to [0,1]. No annotation crop or oracle orientation.',
        'scoring': {'iou': 'Continuous convex polygon intersection/union; failed detection or unusable warp = 0.', 'corner_error': 'Mean Euclidean error of four corners / resized full-image diagonal. Clockwise candidate cyclically aligned to annotation TL/TR/BR/BL only during scoring. No reflection. Strict unaligned score also retained.', 'corner_population': 'Returned usable candidates only, including incorrect quadrilaterals; missing-candidate cases omitted from distance and counted explicitly as failures.', 'failure_rate': 'No returned usable candidate / all frames; distinct from incorrect returned candidates.', 'parameter_selection': 'Fixed before this public evaluation. No public-frame tuning.'},
        'summary': summary, 'by_document': by_document,
        'notes': ['No public OCR was run: clean-scan OCR references are unverified.', 'Annotations never enter the detector. Returned candidates are not necessarily correct detections.', 'Geometry is scored on full video frames; page orientation/US-Letter warp prior is not evaluated as OCR.', 'The two overlay examples are fixed selection rows 0 and 30, not chosen by result.'],
        'versions': {'python': sys.version.split()[0], 'numpy': np.__version__, 'opencv': cv2.__version__},
    }
    (out / 'summary.json').write_text(json.dumps(full, indent=2), encoding='utf-8')
    (out / 'per_frame.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    (out / 'input_manifest.json').write_text(json.dumps(image_evidence, indent=2), encoding='utf-8')
    fields = [k for k in records[0] if k not in ('gt_corners', 'candidate_corners', 'parameters')]
    with (out / 'per_frame.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in records)
    if args.metrics_only:
        print(json.dumps({'summary': summary, 'output': str(out), 'rows': len(records)}, indent=2))
        return
    for index in (0, 30):
        row = selection[index]
        draw_overlay(data / row['file'], [r for r in records if r['frame_id'] == row['frame_id']], out / f"overlay_{row['frame_id']}.png")
    # Explicit diagnostic examples, selected after evaluation. These do not alter
    # the full 60-frame averages, parameter settings or evaluated population.
    example_index = []
    for label, failed in [('failure', True), ('returned', False)]:
        record = next((r for r in records if r['method'] == 'canny_closing3' and r['failed'] == failed), None)
        if record is None:
            continue
        row = next(r for r in selection if r['frame_id'] == record['frame_id'])
        filename = f"appendix_canny3_{label}.png"
        draw_single_overlay(data / row['file'], record, out / filename)
        example_index.append({'file': filename, 'frame_id': record['frame_id'], 'selection': f'First {label} case in selection.csv after evaluation; diagnostic example, not representative performance estimate.'})
    (out / 'overlay_examples.json').write_text(json.dumps(example_index, indent=2), encoding='utf-8')
    print(json.dumps({'summary': summary, 'output': str(out), 'rows': len(records)}, indent=2))


if __name__ == '__main__':
    main()
