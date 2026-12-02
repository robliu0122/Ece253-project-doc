#!/usr/bin/env python3
"""Task 6: Tune the sharpness gate threshold on DEV photos only.

Computes Laplacian-variance sharpness scores on a central crop (default 60% x 60%)
at the common 2000 px long-edge resolution for all captured DEV photos (sharp vs.
defocus), plots their separation, and selects a threshold that prevents sharp photos
from being deblurred.

HARD GUARD: Never loads or inspects split == "test" photos.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    load_photo_rows,
    resolve_photo_path,
)
from modules import deblur  # noqa: E402


DEFAULT_OUT_DIR = REPO_ROOT / "results" / "gate"


def select_threshold(sharp_scores: np.ndarray, defocus_scores: np.ndarray) -> dict:
    """Choose threshold prioritizing 0% false-positive deblurring on sharp photos.

    Decision rule in modules.deblur:
        score > threshold  -> skip B (sharp)
        score <= threshold -> apply B (defocus)
    """
    if len(sharp_scores) == 0 or len(defocus_scores) == 0:
        raise ValueError("Need both sharp and defocus dev photos to tune the sharpness gate")

    min_sharp = float(np.min(sharp_scores))
    max_defocus = float(np.max(defocus_scores))

    if max_defocus < min_sharp:
        # Cleanly separable: geometric midpoint gives generous margin on log scale
        threshold = float(np.sqrt(max_defocus * min_sharp))
        separable = True
    else:
        # Overlapping distributions: prioritize never deblurring sharp photos
        # Set threshold just below min(sharp) so 100% of sharp dev controls skip B.
        threshold = float(min_sharp * 0.99)
        separable = False

    sharp_skip_rate = float(np.mean(sharp_scores > threshold))
    defocus_trigger_rate = float(np.mean(defocus_scores <= threshold))
    return {
        "threshold": threshold,
        "separable": separable,
        "min_sharp": min_sharp,
        "median_sharp": float(np.median(sharp_scores)),
        "max_defocus": max_defocus,
        "median_defocus": float(np.median(defocus_scores)),
        "sharp_skip_rate": sharp_skip_rate,
        "defocus_trigger_rate": defocus_trigger_rate,
        "n_sharp": int(len(sharp_scores)),
        "n_defocus": int(len(defocus_scores)),
    }


def save_gate_plot(df: pd.DataFrame, summary: dict, plot_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    rng = np.random.default_rng(0)

    for idx, (focus_label, color) in enumerate([("defocus", "#D95F02"), ("sharp", "#1B9E77")]):
        sub = df[df["focus"] == focus_label]
        if sub.empty:
            continue
        jitter = rng.uniform(-0.14, 0.14, size=len(sub))
        ax.scatter(
            sub["sharpness_score"].values,
            np.full(len(sub), idx) + jitter,
            c=color,
            alpha=0.82,
            s=46,
            edgecolors="black",
            linewidths=0.4,
            label=f"{focus_label} (n={len(sub)})",
        )

    thresh = summary["threshold"]
    ax.axvline(thresh, color="#2B4C7E", linestyle="--", linewidth=2.0, label=f"threshold = {thresh:.5g}")
    ax.set_xscale("log")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["defocus (apply B)", "sharp (skip B)"])
    ax.set_xlabel("Laplacian variance on central crop (log scale)")
    ax.set_title(
        f"Dev Sharpness Gate | sharp skip={summary['sharp_skip_rate']*100:.1f}%, "
        f"defocus trigger={summary['defocus_trigger_rate']*100:.1f}%"
    )
    ax.grid(True, which="both", axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)


def run_gate_tuning(
    log_path: Path,
    out_dir: Path,
    crop_fraction: float = deblur.DEFAULT_GATE_CROP_FRACTION,
    owner_filter: str | None = None,
) -> Path:
    rows = load_photo_rows(log_path)
    dev_rows = [r for r in rows if str(r["split"]).lower() == "dev"]
    if owner_filter:
        dev_rows = [r for r in dev_rows if str(r["owner"]).lower() == owner_filter.lower()]

    # Hard guard: never touch test rows
    assert all(str(r["split"]).lower() == "dev" for r in dev_rows)

    long_edge = get_long_edge_px()
    records: list[dict] = []
    for r in dev_rows:
        img_path = resolve_photo_path(str(r["expected_filename"]), repo_root=REPO_ROOT)
        if img_path is None:
            continue
        img = load_gray_float32(img_path, long_edge_px=long_edge)
        score = deblur.sharpness_score(img, crop_fraction=crop_fraction)
        records.append(
            {
                "photo_id": str(r["photo_id"]),
                "doc_id": str(r["doc_id"]),
                "owner": str(r["owner"]),
                "split": str(r["split"]),
                "angle_deg": int(r["angle_deg"]),
                "light": str(r["light"]),
                "focus": str(r["focus"]),
                "crop_fraction": crop_fraction,
                "sharpness_score": score,
            }
        )

    if not records:
        raise SystemExit(
            "No captured DEV photos found on disk. "
            "Save dev photos under data/photos/<owner>/ before running tune_gate.py."
        )

    df = pd.DataFrame(records)
    sharp_scores = df.loc[df["focus"] == "sharp", "sharpness_score"].to_numpy(dtype=np.float64)
    defocus_scores = df.loc[df["focus"] == "defocus", "sharpness_score"].to_numpy(dtype=np.float64)
    summary = select_threshold(sharp_scores, defocus_scores)

    df["gate_decision"] = np.where(df["sharpness_score"] > summary["threshold"], "skip", "deblur")

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "dev_gate_scores.csv"
    plot_path = out_dir / "dev_gate_plot.png"
    yaml_path = out_dir / "gate_threshold.yaml"

    df.to_csv(csv_path, index=False)
    save_gate_plot(df, summary, plot_path)

    payload = {
        "tuned_date": dt.date.today().isoformat(),
        "split_used": "dev_only",
        "owner_filter": owner_filter or "all",
        "crop_fraction": float(crop_fraction),
        "long_edge_px": int(long_edge),
        **summary,
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    print(f"Dev gate scores saved to {csv_path}")
    print(f"Plot saved to {plot_path}")
    print(
        f"Selected threshold={summary['threshold']:.6g} (separable={summary['separable']}): "
        f"sharp skip={summary['sharp_skip_rate']*100:.1f}% ({summary['n_sharp']}), "
        f"defocus trigger={summary['defocus_trigger_rate']*100:.1f}% ({summary['n_defocus']})"
    )
    if not summary["separable"]:
        print("[WARN] Sharp and defocus dev scores overlap; inspect dev_gate_plot.png before freezing.")
    return yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 6: Tune sharpness gate threshold on dev photos only.")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH, help="Path to capture_log.xlsx")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--crop-fraction", type=float, default=deblur.DEFAULT_GATE_CROP_FRACTION, help="Central crop fraction in (0, 1]")
    parser.add_argument("--owner", type=str, default=None, help="Optional owner filter (e.g. ian)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_gate_tuning(
        log_path=args.log,
        out_dir=args.out_dir,
        crop_fraction=args.crop_fraction,
        owner_filter=args.owner,
    )


if __name__ == "__main__":
    main()
