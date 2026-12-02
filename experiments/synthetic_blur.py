#!/usr/bin/env python3
"""Task 5: Synthetic defocus blur pairs, PSNR/SSIM/CER, and wrong-radius sensitivity.

For each sharp, 0-degree, uniform-light photo (12 docs; or rendered PDFs with --from-pdfs
for pre-capture smoke tests):
- Convert to grayscale float32 in [0, 1] at the common long-edge resolution (2000 px).
- Blur with a normalized disk PSF at r in {3, 6, 10} px + Gaussian noise (sigma = 0.005)
  with a recorded deterministic RNG seed.
- Deblur with:
    * raw_blurred (no deblurring)
    * B1_plain (Wiener, periodic)
    * B1_pad (Wiener, reflect pad)
    * B1_pad_taper (Wiener, reflect pad + cosine taper)
    * B2_rl (Richardson-Lucy)
- Also run wrong-radius mismatch tests at r_est = round(0.7 * r) and round(1.3 * r).
- Write per-image and summary CSVs to results/synthetic/ labeled "synthetic" everywhere.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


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
    render_pdf_gray_float32,
    resolve_photo_path,
)
from modules import deblur  # noqa: E402


DEFAULT_OUT_DIR = REPO_ROOT / "results" / "synthetic"
DEFAULT_FROZEN_CFG = REPO_ROOT / "configs" / "deblur_frozen.yaml"


def collect_sharp_frontal_inputs(
    log_path: Path,
    long_edge_px: int,
    owner_filter: str | None = None,
    doc_ids: list[str] | None = None,
    from_pdfs: bool = False,
) -> list[dict]:
    """Collect sharp, 0-deg, uniform-light images (preserving dev/test split)."""
    rows = load_photo_rows(log_path)
    targets = [
        r for r in rows
        if r["angle_deg"] == 0 and r["light"] == "uniform" and r["focus"] == "sharp"
    ]
    if owner_filter:
        targets = [r for r in targets if str(r["owner"]).lower() == owner_filter.lower()]
    if doc_ids:
        wanted = {d.upper() for d in doc_ids}
        targets = [r for r in targets if str(r["doc_id"]).upper() in wanted]

    items: list[dict] = []
    for r in targets:
        doc_id = str(r["doc_id"])
        if from_pdfs:
            pdf_path = REPO_ROOT / "data" / "printed_pages" / f"{doc_id}.pdf"
            if not pdf_path.exists():
                continue
            img = render_pdf_gray_float32(pdf_path, long_edge_px=long_edge_px)
            source_kind = "synthetic_from_pdf"
            source_path = str(pdf_path.relative_to(REPO_ROOT))
        else:
            path = resolve_photo_path(str(r["expected_filename"]), repo_root=REPO_ROOT)
            if path is None:
                continue
            img = load_gray_float32(path, long_edge_px=long_edge_px)
            source_kind = "synthetic_from_sharp_photo"
            source_path = str(path.relative_to(REPO_ROOT))

        items.append(
            {
                "photo_id": str(r["photo_id"]),
                "doc_id": doc_id,
                "owner": str(r["owner"]),
                "split": str(r["split"]),
                "source_kind": source_kind,
                "source_path": source_path,
                "sharp_img": img,
                "reference_text": load_ground_truth(doc_id),
            }
        )
    return items


def build_method_specs(radius_est: int, wiener_k: float, rl_iters: int) -> list[tuple[str, dict | None]]:
    pad_w = 3 * radius_est
    taper_w = min(2 * radius_est, pad_w)
    return [
        ("B1_plain", {"method": "wiener", "radius": radius_est, "regularization": wiener_k, "boundary": "periodic"}),
        ("B1_pad", {"method": "wiener", "radius": radius_est, "regularization": wiener_k, "boundary": "reflect", "pad_width": pad_w}),
        (
            "B1_pad_taper",
            {
                "method": "wiener",
                "radius": radius_est,
                "regularization": wiener_k,
                "boundary": "reflect_taper",
                "pad_width": pad_w,
                "taper_width": taper_w,
            },
        ),
        (
            "B2_rl",
            {
                "method": "richardson_lucy",
                "radius": radius_est,
                "iterations": rl_iters,
                "boundary": "reflect_taper",
                "pad_width": pad_w,
                "taper_width": taper_w,
            },
        ),
    ]


def run_synthetic_experiment(
    items: list[dict],
    radii: list[int],
    radius_factors: list[float],
    noise_sigma: float,
    wiener_k: float,
    rl_iters: int,
    base_seed: int,
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for item_idx, item in enumerate(items):
        sharp = item["sharp_img"]
        ref_text = item["reference_text"]
        sharp_cer, _ = ocr_and_cer(sharp, ref_text)
        print(f"[{item_idx + 1}/{len(items)}] {item['doc_id']} ({item['split']}, {item['source_kind']}) sharp_CER={sharp_cer*100:.2f}%")

        for r_idx, true_r in enumerate(radii):
            img_seed = base_seed + item_idx * 100 + r_idx
            rng = np.random.default_rng(img_seed)
            clean_blur = deblur.disk_blur(sharp, true_r)
            noise = rng.normal(0.0, noise_sigma, size=sharp.shape).astype(np.float32)
            blurred = np.clip(clean_blur + noise, 0.0, 1.0).astype(np.float32)

            # Raw blurred baseline (recorded at factor=1.0)
            t0 = time.perf_counter()
            blur_cer, _ = ocr_and_cer(blurred, ref_text)
            dt_blur = time.perf_counter() - t0
            psnr_blur = float(peak_signal_noise_ratio(sharp, blurred, data_range=1.0))
            ssim_blur = float(structural_similarity(sharp, blurred, data_range=1.0))
            records.append(
                {
                    "dataset_type": "synthetic",
                    "source_kind": item["source_kind"],
                    "photo_id": item["photo_id"],
                    "doc_id": item["doc_id"],
                    "owner": item["owner"],
                    "split": item["split"],
                    "seed": img_seed,
                    "noise_sigma": noise_sigma,
                    "true_radius": true_r,
                    "radius_factor": 1.0,
                    "radius_est": true_r,
                    "method": "raw_blurred",
                    "psnr_db": round(psnr_blur, 4),
                    "ssim": round(ssim_blur, 6),
                    "sharp_cer": round(sharp_cer, 6),
                    "cer": round(blur_cer, 6),
                    "cer_vs_blurred": 0.0,
                    "runtime_sec": round(dt_blur, 4),
                    "failure": False,
                }
            )

            for factor in radius_factors:
                r_est = max(1, int(round(factor * true_r)))
                for method_name, params in build_method_specs(r_est, wiener_k=wiener_k, rl_iters=rl_iters):
                    t0 = time.perf_counter()
                    restored, used_params, failure = deblur.apply(blurred, params)
                    deblur_dt = time.perf_counter() - t0
                    cer, _ = ocr_and_cer(restored, ref_text)
                    psnr = float(peak_signal_noise_ratio(sharp, restored, data_range=1.0))
                    ssim = float(structural_similarity(sharp, restored, data_range=1.0))

                    records.append(
                        {
                            "dataset_type": "synthetic",
                            "source_kind": item["source_kind"],
                            "photo_id": item["photo_id"],
                            "doc_id": item["doc_id"],
                            "owner": item["owner"],
                            "split": item["split"],
                            "seed": img_seed,
                            "noise_sigma": noise_sigma,
                            "true_radius": true_r,
                            "radius_factor": factor,
                            "radius_est": r_est,
                            "method": method_name,
                            "psnr_db": round(psnr, 4),
                            "ssim": round(ssim, 6),
                            "sharp_cer": round(sharp_cer, 6),
                            "cer": round(cer, 6),
                            "cer_vs_blurred": round(cer - blur_cer, 6),
                            "runtime_sec": round(deblur_dt, 4),
                            "failure": bool(failure),
                        }
                    )
                    print(
                        f"    r={true_r:2d} (x{factor:.1f}->r_est={r_est:2d}) | {method_name:14s} | "
                        f"PSNR={psnr:5.2f} dB | SSIM={ssim:.4f} | CER={cer*100:5.2f}% (blur={blur_cer*100:5.2f}%)"
                    )

    per_image_path = out_dir / "synthetic_per_image.csv"
    df = pd.DataFrame(records)
    df.to_csv(per_image_path, index=False)

    # Summary: per-split and overall, preserving "synthetic" label everywhere
    summary_rows: list[dict] = []
    for split_label, sub in list(df.groupby("split")) + [("all", df)]:
        grouped = sub.groupby(["method", "true_radius", "radius_factor"], as_index=False).agg(
            n_docs=("doc_id", "nunique"),
            mean_psnr_db=("psnr_db", "mean"),
            mean_ssim=("ssim", "mean"),
            mean_cer=("cer", "mean"),
            median_cer=("cer", "median"),
            mean_cer_vs_blurred=("cer_vs_blurred", "mean"),
            mean_runtime_sec=("runtime_sec", "mean"),
            failures=("failure", "sum"),
        )
        for _, row in grouped.iterrows():
            summary_rows.append(
                {
                    "dataset_type": "synthetic",
                    "split": split_label,
                    "method": row["method"],
                    "true_radius": int(row["true_radius"]),
                    "radius_factor": float(row["radius_factor"]),
                    "n_docs": int(row["n_docs"]),
                    "mean_psnr_db": round(float(row["mean_psnr_db"]), 4),
                    "mean_ssim": round(float(row["mean_ssim"]), 6),
                    "mean_cer": round(float(row["mean_cer"]), 6),
                    "median_cer": round(float(row["median_cer"]), 6),
                    "mean_cer_vs_blurred": round(float(row["mean_cer_vs_blurred"]), 6),
                    "mean_runtime_sec": round(float(row["mean_runtime_sec"]), 4),
                    "failures": int(row["failures"]),
                }
            )

    summary_path = out_dir / "synthetic_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Wrote {per_image_path} ({len(records)} rows) and {summary_path} ({len(summary_rows)} rows).")
    return per_image_path, summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 5: Synthetic defocus blur evaluation (PSNR/SSIM/CER + wrong-radius).")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH, help="Path to capture_log.xlsx")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--owner", type=str, default=None, help="Optional owner filter (ian, tianyu, rob)")
    parser.add_argument("--docs", nargs="*", default=None, help="Optional subset of doc IDs (e.g. D01 D02)")
    parser.add_argument("--radii", nargs="+", type=int, default=[3, 6, 10], help="True disk blur radii in px")
    parser.add_argument("--factors", nargs="+", type=float, default=[0.7, 1.0, 1.3], help="Radius estimation multipliers")
    parser.add_argument("--noise-sigma", type=float, default=0.005, help="Additive Gaussian noise sigma on [0, 1]")
    parser.add_argument("--wiener-k", type=float, default=0.01, help="Wiener regularization K")
    parser.add_argument("--rl-iters", type=int, default=15, help="Richardson-Lucy iteration count")
    parser.add_argument("--use-frozen", action="store_true", help="Load wiener_k and rl_iters from configs/deblur_frozen.yaml if present")
    parser.add_argument("--seed", type=int, default=20261201, help="Base deterministic RNG seed")
    parser.add_argument("--from-pdfs", action="store_true", help="Render data/printed_pages/Dxx.pdf instead of captured sharp photos (pre-capture smoke test)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wiener_k = args.wiener_k
    rl_iters = args.rl_iters
    if args.use_frozen and DEFAULT_FROZEN_CFG.exists():
        cfg = yaml.safe_load(DEFAULT_FROZEN_CFG.read_text(encoding="utf-8")) or {}
        wiener_k = float(cfg.get("wiener", {}).get("regularization", wiener_k))
        rl_iters = int(cfg.get("richardson_lucy", {}).get("iterations", rl_iters))

    long_edge = get_long_edge_px()
    items = collect_sharp_frontal_inputs(
        log_path=args.log,
        long_edge_px=long_edge,
        owner_filter=args.owner,
        doc_ids=args.docs,
        from_pdfs=args.from_pdfs,
    )
    if not items:
        raise SystemExit(
            "No sharp 0-deg uniform-light photos found on disk. "
            "Place captured photos in data/photos/<owner>/ first (or pass --from-pdfs for a pre-capture dry run)."
        )

    run_synthetic_experiment(
        items=items,
        radii=args.radii,
        radius_factors=args.factors,
        noise_sigma=args.noise_sigma,
        wiener_k=wiener_k,
        rl_iters=rl_iters,
        base_seed=args.seed,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
