#!/usr/bin/env python3
"""Task 7: Tune and freeze defocus deblurring (B) parameters on DEV defocus photos only.

Search protocol (strictly dev defocus photos; NEVER reads test docs or transcriptions):
1. Wiener grid search: r in {4, 6, 8, 10, 12, 14} px x K in {0.001, 0.005, 0.01, 0.03, 0.05}
   (using reflect_taper boundary with pad_width = 3*r and taper_width = min(2*r, 16)).
2. Richardson-Lucy iterations in {10, 20, 30, 50} using the winning Wiener radius r.
3. Boundary padding/taper sweep at winning (r, K):
   pad_mult in {2, 3} (pad_width = pad_mult * r) x taper_width in {8, 16, 32} px
   (valid pairs where taper_width <= pad_width).

Scoring: median CER per document, then averaged across documents.
Outputs:
- results/tuning/wiener_grid_dev.csv
- results/tuning/rl_iters_dev.csv
- results/tuning/boundary_grid_dev.csv
- configs/deblur_frozen.yaml (with freeze date and gate threshold)
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments._common import (  # noqa: E402
    DEFAULT_LOG_PATH,
    get_long_edge_px,
    load_gray_float32,
    load_ground_truth,
    load_photo_rows,
    ocr_and_cer,
    resolve_photo_path,
)
from modules import deblur  # noqa: E402


DEFAULT_TUNING_DIR = REPO_ROOT / "results" / "tuning"
DEFAULT_GATE_YAML = REPO_ROOT / "results" / "gate" / "gate_threshold.yaml"
DEFAULT_FROZEN_OUT = REPO_ROOT / "configs" / "deblur_frozen.yaml"


def load_dev_defocus_items(
    log_path: Path,
    long_edge_px: int,
    owner_filter: str | None = None,
) -> list[dict]:
    rows = load_photo_rows(log_path)
    dev_rows = [
        r for r in rows
        if str(r["split"]).lower() == "dev" and str(r["focus"]).lower() == "defocus"
    ]
    if owner_filter:
        dev_rows = [r for r in dev_rows if str(r["owner"]).lower() == owner_filter.lower()]

    # Hard guard: never access split == "test"
    assert all(str(r["split"]).lower() == "dev" for r in dev_rows)

    items: list[dict] = []
    for r in dev_rows:
        img_path = resolve_photo_path(str(r["expected_filename"]), repo_root=REPO_ROOT)
        if img_path is None:
            continue
        doc_id = str(r["doc_id"])
        items.append(
            {
                "photo_id": str(r["photo_id"]),
                "doc_id": doc_id,
                "owner": str(r["owner"]),
                "split": "dev",
                "angle_deg": int(r["angle_deg"]),
                "light": str(r["light"]),
                "image": load_gray_float32(img_path, long_edge_px=long_edge_px),
                "reference_text": load_ground_truth(doc_id),
            }
        )
    return items


def score_config(items: list[dict], params: dict) -> dict:
    """Evaluate one deblur config on dev defocus items.

    Primary score: median CER per document, averaged across documents.
    """
    by_doc: dict[str, list[float]] = {}
    runtimes: list[float] = []
    failures = 0

    for item in items:
        t0 = time.perf_counter()
        restored, _, failed = deblur.apply(item["image"], params)
        dt_sec = time.perf_counter() - t0
        cer, _ = ocr_and_cer(restored, item["reference_text"])
        by_doc.setdefault(item["doc_id"], []).append(cer)
        runtimes.append(dt_sec)
        if failed:
            failures += 1

    doc_medians = [float(np.median(vals)) for vals in by_doc.values()]
    doc_means = [float(np.mean(vals)) for vals in by_doc.values()]
    return {
        "score_mean_doc_median_cer": float(np.mean(doc_medians)),
        "mean_doc_mean_cer": float(np.mean(doc_means)),
        "mean_runtime_sec": float(np.mean(runtimes)),
        "n_photos": len(items),
        "n_docs": len(by_doc),
        "failures": failures,
    }


def run_tuning(
    items: list[dict],
    radii: list[int],
    ks: list[float],
    rl_iters_list: list[int],
    pad_mults: list[int],
    taper_widths: list[int],
    tuning_dir: Path,
    gate_yaml: Path,
    frozen_out: Path,
    owner_filter: str | None = None,
) -> Path:
    tuning_dir.mkdir(parents=True, exist_ok=True)
    frozen_out.parent.mkdir(parents=True, exist_ok=True)

    # Raw defocus baseline on dev for reference
    raw_by_doc: dict[str, list[float]] = {}
    for item in items:
        cer, _ = ocr_and_cer(item["image"], item["reference_text"])
        raw_by_doc.setdefault(item["doc_id"], []).append(cer)
    raw_score = float(np.mean([float(np.median(v)) for v in raw_by_doc.values()]))
    print(f"Dev defocus raw baseline: mean(doc median CER) = {raw_score*100:.2f}% across {len(items)} photos ({len(raw_by_doc)} docs)")

    # Stage 1: Wiener radius x K grid
    wiener_rows: list[dict] = []
    print("--- Stage 1: Wiener radius x K grid (dev defocus only) ---")
    for r in radii:
        pad_w = 3 * r
        taper_w = min(2 * r, 16, pad_w)
        for k in ks:
            params = {
                "method": "wiener",
                "radius": r,
                "regularization": k,
                "boundary": "reflect_taper",
                "pad_width": pad_w,
                "taper_width": taper_w,
            }
            stats = score_config(items, params)
            row = {"radius": r, "regularization": k, "pad_width": pad_w, "taper_width": taper_w, **stats}
            wiener_rows.append(row)
            print(
                f"  r={r:2d}, K={k:<6g} | score={stats['score_mean_doc_median_cer']*100:6.2f}% "
                f"| runtime={stats['mean_runtime_sec']:.3f}s"
            )

    wiener_df = pd.DataFrame(wiener_rows).sort_values("score_mean_doc_median_cer")
    wiener_df.to_csv(tuning_dir / "wiener_grid_dev.csv", index=False)
    best_w = wiener_df.iloc[0]
    best_r = int(best_w["radius"])
    best_k = float(best_w["regularization"])
    print(f"Winner (Stage 1): r={best_r}, K={best_k} (score={best_w['score_mean_doc_median_cer']*100:.2f}%)")

    # Stage 2: Pad & taper width at winning (r, K)
    boundary_rows: list[dict] = []
    print("--- Stage 2: Pad & taper width sweep (dev defocus only) ---")
    for pad_mult in pad_mults:
        pad_w = pad_mult * best_r
        for taper_w in taper_widths:
            if taper_w > pad_w:
                continue
            params = {
                "method": "wiener",
                "radius": best_r,
                "regularization": best_k,
                "boundary": "reflect_taper",
                "pad_width": pad_w,
                "taper_width": taper_w,
            }
            stats = score_config(items, params)
            row = {"radius": best_r, "regularization": best_k, "pad_mult": pad_mult, "pad_width": pad_w, "taper_width": taper_w, **stats}
            boundary_rows.append(row)
            print(
                f"  pad={pad_w:2d} ({pad_mult}r), taper={taper_w:2d} | "
                f"score={stats['score_mean_doc_median_cer']*100:6.2f}%"
            )

    boundary_df = pd.DataFrame(boundary_rows).sort_values("score_mean_doc_median_cer")
    boundary_df.to_csv(tuning_dir / "boundary_grid_dev.csv", index=False)
    best_b = boundary_df.iloc[0]
    best_pad_w = int(best_b["pad_width"])
    best_pad_mult = int(best_b["pad_mult"])
    best_taper_w = int(best_b["taper_width"])
    print(f"Winner (Stage 2): pad_width={best_pad_w} ({best_pad_mult}r), taper_width={best_taper_w}")

    # Stage 3: RL iteration count at winning Wiener radius
    rl_rows: list[dict] = []
    print("--- Stage 3: Richardson-Lucy iterations (dev defocus only) ---")
    for iters in rl_iters_list:
        params = {
            "method": "richardson_lucy",
            "radius": best_r,
            "iterations": iters,
            "boundary": "reflect_taper",
            "pad_width": best_pad_w,
            "taper_width": best_taper_w,
        }
        stats = score_config(items, params)
        row = {"radius": best_r, "iterations": iters, "pad_width": best_pad_w, "taper_width": best_taper_w, **stats}
        rl_rows.append(row)
        print(
            f"  RL r={best_r:2d}, iters={iters:2d} | score={stats['score_mean_doc_median_cer']*100:6.2f}% "
            f"| runtime={stats['mean_runtime_sec']:.3f}s"
        )

    rl_df = pd.DataFrame(rl_rows).sort_values("score_mean_doc_median_cer")
    rl_df.to_csv(tuning_dir / "rl_iters_dev.csv", index=False)
    best_rl = rl_df.iloc[0]
    best_rl_iters = int(best_rl["iterations"])
    print(f"Winner (Stage 3): RL iterations={best_rl_iters} (score={best_rl['score_mean_doc_median_cer']*100:.2f}%)")

    # Attach tuned sharpness gate if available
    gate_section = {
        "threshold": deblur.DEFAULT_GATE_THRESHOLD,
        "crop_fraction": deblur.DEFAULT_GATE_CROP_FRACTION,
        "source": "default_placeholder_run_tune_gate_first",
    }
    if gate_yaml.exists():
        gdata = yaml.safe_load(gate_yaml.read_text(encoding="utf-8")) or {}
        try:
            gate_source = str(gate_yaml.resolve().relative_to(REPO_ROOT.resolve()))
        except ValueError:
            gate_source = str(gate_yaml)
        gate_section = {
            "threshold": float(gdata["threshold"]),
            "crop_fraction": float(gdata.get("crop_fraction", deblur.DEFAULT_GATE_CROP_FRACTION)),
            "sharp_skip_rate_dev": float(gdata.get("sharp_skip_rate", 0.0)),
            "defocus_trigger_rate_dev": float(gdata.get("defocus_trigger_rate", 0.0)),
            "source": gate_source,
        }

    frozen_payload = {
        "frozen_date": dt.date.today().isoformat(),
        "split_used": "dev_only",
        "owner_filter": owner_filter or "all",
        "dev_docs_used": sorted({it["doc_id"] for it in items}),
        "dev_defocus_photos_used": len(items),
        "dev_raw_defocus_score": round(raw_score, 6),
        "primary_method": "wiener",
        "wiener": {
            "method": "wiener",
            "radius": best_r,
            "regularization": best_k,
            "boundary": "reflect_taper",
            "pad_mult": best_pad_mult,
            "pad_width": best_pad_w,
            "taper_width": best_taper_w,
            "dev_score_mean_doc_median_cer": round(float(best_b["score_mean_doc_median_cer"]), 6),
        },
        "richardson_lucy": {
            "method": "richardson_lucy",
            "radius": best_r,
            "iterations": best_rl_iters,
            "boundary": "reflect_taper",
            "pad_width": best_pad_w,
            "taper_width": best_taper_w,
            "dev_score_mean_doc_median_cer": round(float(best_rl["score_mean_doc_median_cer"]), 6),
        },
        "gate": gate_section,
    }
    frozen_out.write_text(yaml.safe_dump(frozen_payload, sort_keys=False), encoding="utf-8")
    print(f"Wrote frozen config to {frozen_out}")
    return frozen_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 7: Tune and freeze B on dev defocus photos only.")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH, help="Path to capture_log.xlsx")
    parser.add_argument("--tuning-dir", type=Path, default=DEFAULT_TUNING_DIR, help="Directory for sweep CSVs")
    parser.add_argument("--gate-yaml", type=Path, default=DEFAULT_GATE_YAML, help="Path to gate_threshold.yaml")
    parser.add_argument("--out", type=Path, default=DEFAULT_FROZEN_OUT, help="Path for configs/deblur_frozen.yaml")
    parser.add_argument("--owner", type=str, default=None, help="Optional owner filter (e.g. ian)")
    parser.add_argument("--radii", nargs="+", type=int, default=[4, 6, 8, 10, 12, 14])
    parser.add_argument("--ks", nargs="+", type=float, default=[0.001, 0.005, 0.01, 0.03, 0.05])
    parser.add_argument("--rl-iters", nargs="+", type=int, default=[10, 20, 30, 50])
    parser.add_argument("--pad-mults", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--tapers", nargs="+", type=int, default=[8, 16, 32])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    long_edge = get_long_edge_px()
    items = load_dev_defocus_items(args.log, long_edge_px=long_edge, owner_filter=args.owner)
    if not items:
        raise SystemExit(
            "No captured DEV defocus photos found on disk. "
            "Capture dev photos under data/raw/<owner>/ first."
        )
    run_tuning(
        items=items,
        radii=args.radii,
        ks=args.ks,
        rl_iters_list=args.rl_iters,
        pad_mults=args.pad_mults,
        taper_widths=args.tapers,
        tuning_dir=args.tuning_dir,
        gate_yaml=args.gate_yaml,
        frozen_out=args.out,
        owner_filter=args.owner,
    )


if __name__ == "__main__":
    main()
