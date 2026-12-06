#!/usr/bin/env python3
"""In-pipeline illumination (L) comparison: fix blur + tilt first, then vary ONLY L.

The standalone L eval (experiments/eval_illumination.py) runs every L variant on the
raw photo, so its CER is dominated by blur and perspective -- the two things B and G
exist to remove. That confound makes it look like the background-normalization step
(normalized_sauvola) barely beats plain sauvola.

This experiment runs the frozen pipeline up to and including G -- gated Wiener deblur
(B1_pad_taper_gated from configs/deblur_frozen.yaml) then line-based rectification
(configs/geometry_lines_frozen.yaml) -- ONCE per photo, then OCRs the B+G result three
ways, changing only the illumination stage:
    - "none"               : B+G, no illumination (reference point)
    - "sauvola"            : B+G+L with plain Sauvola
    - "normalized_sauvola" : B+G+L with Rob's background-normalized Sauvola (pipeline default)

This isolates what L alone contributes on a clean (deblurred, rectified) page, which is
the fair test of whether normalized_sauvola earns its place as the default.

Run on the frozen TEST split (default) so it matches run_test.py.

Outputs (default results/illumination_inpipeline/):
- per_image.csv   one row per (photo, L variant)
- summary.csv     per-doc median then mean across docs, overall + by light + by focus
"""
from __future__ import annotations

import argparse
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
    resolve_photo_path,
)
from experiments.run_test import build_b_configs, load_optional_yaml, safe_apply_module  # noqa: E402
from harness.compute_cer import block_cers, compute_cer  # noqa: E402
from harness.run_ocr import run_ocr  # noqa: E402
from modules import deblur, geometry, illumination  # noqa: E402

L_VARIANTS = ["none", "sauvola", "normalized_sauvola"]
BLOCK_COLS = ("cer_title", "cer_pt10", "cer_pt12", "cer_pt16")

DEFAULT_DEBLUR_CFG = REPO_ROOT / "configs" / "deblur_frozen.yaml"
DEFAULT_GEOM_CFG = REPO_ROOT / "configs" / "geometry_lines_frozen.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "illumination_inpipeline"


def score(image: np.ndarray, reference: str) -> dict:
    hyp = run_ocr(image)
    out = {"cer": round(float(compute_cer(reference, hyp)), 6)}
    out.update({f"cer_{k}": round(v, 6) for k, v in block_cers(reference, hyp).items()})
    return out


def apply_L(variant: str, bg_image: np.ndarray):
    if variant == "none":
        return bg_image, {"method": "none"}, False
    return illumination.apply(bg_image, {"method": variant})


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    slices = [("overall", []), ("by_light", ["light"]), ("by_focus", ["focus"])]
    for breakdown, cols in slices:
        per_doc = df.groupby(["l_variant", *cols, "doc_id"], as_index=False).agg(
            doc_median_cer=("cer", "median"),
            **{f"doc_median_{c}": (c, "median") for c in BLOCK_COLS},
            n_images=("photo_id", "count"),
            failures=("failure", "sum"),
        )
        across = per_doc.groupby(["l_variant", *cols], as_index=False).agg(
            n_docs=("doc_id", "nunique"),
            n_images=("n_images", "sum"),
            mean_doc_median_cer=("doc_median_cer", "mean"),
            **{f"mean_doc_median_{c}": (f"doc_median_{c}", "mean") for c in BLOCK_COLS},
            total_failures=("failures", "sum"),
        )
        for _, r in across.iterrows():
            rows.append({
                "breakdown": breakdown,
                "l_variant": r["l_variant"],
                "light": r["light"] if "light" in cols else "all",
                "focus": r["focus"] if "focus" in cols else "all",
                "n_docs": int(r["n_docs"]),
                "n_images": int(r["n_images"]),
                "mean_doc_median_cer": round(float(r["mean_doc_median_cer"]), 6),
                **{f"mean_doc_median_{c}": round(float(r[f"mean_doc_median_{c}"]), 6) for c in BLOCK_COLS},
                "total_failures": int(r["total_failures"]),
            })
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="In-pipeline (B+G) illumination variant comparison.")
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    ap.add_argument("--split", type=str, default="test", help="split filter (default: test; '' for all)")
    ap.add_argument("--owner", type=str, default=None, help="optional owner filter (e.g. rob)")
    ap.add_argument("--deblur-cfg", type=Path, default=DEFAULT_DEBLUR_CFG)
    ap.add_argument("--geom-cfg", type=Path, default=DEFAULT_GEOM_CFG)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    deblur_cfg = load_optional_yaml(args.deblur_cfg)
    geom_cfg = load_optional_yaml(args.geom_cfg)
    b_params = build_b_configs(deblur_cfg)["B1_pad_taper_gated"]

    rows = load_photo_rows(args.log)
    if args.split:
        rows = [r for r in rows if str(r["split"]).lower() == args.split.lower()]
    if args.owner:
        rows = [r for r in rows if str(r["owner"]).lower() == args.owner.lower()]

    long_edge = get_long_edge_px()
    records: list[dict] = []
    total = len(rows)
    for idx, r in enumerate(rows, start=1):
        img_path = resolve_photo_path(str(r["expected_filename"]), repo_root=REPO_ROOT)
        if img_path is None:
            print(f"[skip] missing file: {r['expected_filename']}")
            continue
        doc_id = str(r["doc_id"])
        pid = str(r["photo_id"])
        gray = load_gray_float32(img_path, long_edge_px=long_edge)
        ref = load_ground_truth(doc_id)
        print(f"[{idx}/{total}] {pid} ({doc_id}, a={r['angle_deg']}, {r['light']}, {r['focus']})")

        # Run B+G ONCE (the expensive, shared part), then vary only L.
        t_bg = time.perf_counter()
        b_out, _, b_fail = deblur.apply(gray, b_params)
        g_out, _, g_fail, g_status = safe_apply_module(geometry, b_out, geom_cfg or None)
        bg_dt = time.perf_counter() - t_bg

        for variant in L_VARIANTS:
            t0 = time.perf_counter()
            l_out, _, l_fail = apply_L(variant, g_out)
            scores = score(l_out, ref)
            dt = bg_dt + (time.perf_counter() - t0)
            records.append({
                "photo_id": pid, "doc_id": doc_id, "owner": str(r["owner"]),
                "split": str(r["split"]), "angle_deg": int(r["angle_deg"]),
                "light": str(r["light"]), "focus": str(r["focus"]),
                "l_variant": variant, **scores,
                "runtime_sec": round(dt, 3),
                "failure": bool(b_fail or g_fail or (l_fail if variant != "none" else False)),
                "g_status": g_status,
            })

    if not records:
        raise SystemExit("No photos matched the filters / found on disk.")

    df = pd.DataFrame(records)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = args.out_dir / "per_image.csv"
    df.to_csv(per_image_path, index=False)
    summary = aggregate(df)
    summary_path = args.out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)

    print(f"\nWrote {per_image_path} ({len(df)} rows) and {summary_path}")
    overall = summary[summary["breakdown"] == "overall"].set_index("l_variant")["mean_doc_median_cer"]
    print("\nIn-pipeline page CER (B+G fixed; per-doc median, mean over docs):")
    for v in L_VARIANTS:
        if v in overall.index:
            label = "B+G" if v == "none" else f"B+G+{v}"
            print(f"  {label:28} {overall[v]*100:6.2f}%")


if __name__ == "__main__":
    main()
