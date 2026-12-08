#!/usr/bin/env python3
"""Standalone illumination (L) comparison: raw vs Otsu vs Sauvola vs Normalized+Sauvola.

For each captured photo, run every L variant directly on the grayscale page (no B, no G)
and score OCR CER against the ground-truth page. This isolates what the illumination stage
does, the real-photo version of Rob's single-photo pilot.

Outputs:
- results/illumination/per_image.csv   one row per (photo, method)
- results/illumination/summary.csv      per-doc median then across-doc mean, sliced by condition
- results/illumination/figures/panels_shadow.png   4-panel qualitative example
- results/illumination/figures/cer_by_light.png     mean page CER by method x lighting
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
from harness.compute_cer import block_cers, compute_cer  # noqa: E402
from harness.run_ocr import run_ocr  # noqa: E402
from modules import illumination  # noqa: E402

METHODS = ["raw", "otsu", "sauvola", "normalized_sauvola"]
BLOCK_COLS = ("cer_title", "cer_pt10", "cer_pt12", "cer_pt16")
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "illumination"


def score(image: np.ndarray, reference: str) -> dict:
    hyp = run_ocr(image)
    out = {"cer": round(float(compute_cer(reference, hyp)), 6)}
    out.update({f"cer_{k}": round(v, 6) for k, v in block_cers(reference, hyp).items()})
    return out


def run_variant(method: str, gray: np.ndarray):
    if method == "raw":
        return gray, {"method": "raw"}, False
    return illumination.apply(gray, {"method": method})


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Per-doc median, then mean across docs (team's frozen aggregation), by condition slice."""
    rows: list[dict] = []
    slices = [("overall", []), ("by_light", ["light"]),
              ("by_focus", ["focus"]), ("by_split", ["split"])]
    for breakdown, cols in slices:
        per_doc = df.groupby(["method", *cols, "doc_id"], as_index=False).agg(
            doc_median_cer=("cer", "median"),
            **{f"doc_median_{c}": (c, "median") for c in BLOCK_COLS},
            n_images=("photo_id", "count"),
            failures=("failure", "sum"),
        )
        across = per_doc.groupby(["method", *cols], as_index=False).agg(
            n_docs=("doc_id", "nunique"),
            n_images=("n_images", "sum"),
            mean_doc_median_cer=("doc_median_cer", "mean"),
            **{f"mean_doc_median_{c}": (f"doc_median_{c}", "mean") for c in BLOCK_COLS},
            total_failures=("failures", "sum"),
        )
        for _, r in across.iterrows():
            rows.append({
                "breakdown": breakdown,
                "method": r["method"],
                "light": r["light"] if "light" in cols else "all",
                "focus": r["focus"] if "focus" in cols else "all",
                "split": r["split"] if "split" in cols else "all",
                "n_docs": int(r["n_docs"]),
                "n_images": int(r["n_images"]),
                "mean_doc_median_cer": round(float(r["mean_doc_median_cer"]), 6),
                **{f"mean_doc_median_{c}": round(float(r[f"mean_doc_median_{c}"]), 6) for c in BLOCK_COLS},
                "total_failures": int(r["total_failures"]),
            })
    return pd.DataFrame(rows)


def figure_panels(items_by_id: dict, df: pd.DataFrame, out_path: Path) -> None:
    """4-panel qualitative view on the shadow photo where L helps most (raw -> norm)."""
    shadow = df[(df["light"] == "shadow") & (df["method"] == "normalized_sauvola")].copy()
    if shadow.empty:
        return
    raw_map = df[df["method"] == "raw"].set_index("photo_id")["cer"].to_dict()
    shadow["gain"] = shadow["photo_id"].map(lambda p: raw_map.get(p, 0.0)) - shadow["cer"]
    pid = shadow.sort_values("gain", ascending=False).iloc[0]["photo_id"]
    gray = items_by_id[pid]["image"]
    cer_of = {m: float(df[(df["photo_id"] == pid) & (df["method"] == m)]["cer"].iloc[0]) for m in METHODS}
    h, w = gray.shape
    y0, y1 = int(h * 0.30), int(h * 0.52)   # a text band, avoids the big title
    panels = []
    for m in METHODS:
        out, _, _ = run_variant(m, gray)
        panels.append((f"{m}\nCER {cer_of[m]*100:.1f}%", out[y0:y1, :]))
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.2 * len(panels)))
    for ax, (label, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Illumination on real shadow photo {pid}", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def figure_bars(summary: pd.DataFrame, out_path: Path) -> None:
    sub = summary[summary["breakdown"] == "by_light"]
    lights = sorted(sub["light"].unique())
    x = np.arange(len(METHODS))
    width = 0.8 / max(len(lights), 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, light in enumerate(lights):
        vals = [float(sub[(sub["method"] == m) & (sub["light"] == light)]["mean_doc_median_cer"].iloc[0]) * 100
                if not sub[(sub["method"] == m) & (sub["light"] == light)].empty else 0.0
                for m in METHODS]
        ax.bar(x + i * width, vals, width, label=light)
    ax.set_xticks(x + width * (len(lights) - 1) / 2)
    ax.set_xticklabels(METHODS, rotation=15)
    ax.set_ylabel("Page CER (%)  (per-doc median, mean over docs)")
    ax.set_title("Illumination: page CER by method and lighting")
    ax.legend(title="lighting")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Standalone illumination (L) OCR-CER comparison.")
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    ap.add_argument("--owner", type=str, default=None, help="filter owner (e.g. rob)")
    ap.add_argument("--split", type=str, default=None, help="filter split (dev/test)")
    ap.add_argument("--focus", type=str, default=None, help="filter focus (sharp/defocus)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_photo_rows(args.log)
    if args.owner:
        rows = [r for r in rows if str(r["owner"]).lower() == args.owner.lower()]
    if args.split:
        rows = [r for r in rows if str(r["split"]).lower() == args.split.lower()]
    if args.focus:
        rows = [r for r in rows if str(r["focus"]).lower() == args.focus.lower()]

    long_edge = get_long_edge_px()
    items_by_id: dict = {}
    records: list[dict] = []
    total = len(rows)
    for idx, r in enumerate(rows, start=1):
        img_path = resolve_photo_path(str(r["expected_filename"]), repo_root=REPO_ROOT)
        if img_path is None:
            print(f"[skip] missing file: {r['expected_filename']}")
            continue
        doc_id = str(r["doc_id"])
        gray = load_gray_float32(img_path, long_edge_px=long_edge)
        ref = load_ground_truth(doc_id)
        pid = str(r["photo_id"])
        items_by_id[pid] = {"image": gray}
        print(f"[{idx}/{total}] {pid}")
        for method in METHODS:
            t0 = time.perf_counter()
            out_img, used, fail = run_variant(method, gray)
            scores = score(out_img, ref)
            dt = time.perf_counter() - t0
            records.append({
                "photo_id": pid, "doc_id": doc_id, "owner": str(r["owner"]),
                "split": str(r["split"]), "angle_deg": int(r["angle_deg"]),
                "light": str(r["light"]), "focus": str(r["focus"]),
                "method": method, **scores,
                "runtime_sec": round(dt, 3), "failure": bool(fail),
                "notes": str(used.get("error", "")),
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
    figure_panels(items_by_id, df, args.out_dir / "figures" / "panels_shadow.png")
    figure_bars(summary, args.out_dir / "figures" / "cer_by_light.png")

    print(f"\nWrote {per_image_path} ({len(df)} rows) and {summary_path}")
    overall = summary[summary["breakdown"] == "overall"].set_index("method")["mean_doc_median_cer"]
    print("\nOverall page CER (per-doc median, mean over docs):")
    for m in METHODS:
        if m in overall.index:
            print(f"  {m:20} {overall[m]*100:6.2f}%")


if __name__ == "__main__":
    main()
