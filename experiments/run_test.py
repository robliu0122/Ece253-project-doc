#!/usr/bin/env python3
"""Task 8: Run frozen evaluation on TEST documents only (Dec 3).

Evaluates two suites on all captured split == "test" photos using frozen configs:
1. B methods comparison (`suite = b_methods`):
   - raw
   - B1_plain, B1_plain_gated
   - B1_pad, B1_pad_gated
   - B1_pad_taper, B1_pad_taper_gated
   - B2_rl, B2_rl_gated
2. Team 8-combination pipeline (`suite = team_pipeline`) in fixed order B -> G -> L -> OCR:
   - raw, B, G, L, B+G, B+L, G+L, B+G+L
   Loads teammates' frozen configs (configs/geometry_frozen.yaml, configs/illumination_frozen.yaml)
   if present. If modules/geometry.py or modules/illumination.py is still unimplemented,
   falls back safely to passthrough, sets the module failure flag, and logs the status clearly.

Outputs:
- results/test/per_image.csv
- results/test/summary.csv (aggregated per doc first, then across docs, by condition)
- results/test/crops/ (best_gain.png, worst_loss.png, ringing_comparison.png, sharp_control.png)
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
from modules import brightness, deblur, geometry, illumination  # noqa: E402


DEFAULT_DEBLUR_CFG = REPO_ROOT / "configs" / "deblur_frozen.yaml"
DEFAULT_GEOM_CFG = REPO_ROOT / "configs" / "geometry_frozen.yaml"
DEFAULT_ILLUM_CFG = REPO_ROOT / "configs" / "illumination_frozen.yaml"
DEFAULT_BRIGHT_CFG = REPO_ROOT / "configs" / "brightness_frozen.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "test"


def ocr_scores(image: np.ndarray, reference: str) -> dict:
    """Full-page CER plus CER of each printed block (title, 10/12/16 pt) from one OCR pass."""
    from harness.compute_cer import block_cers, compute_cer
    from harness.run_ocr import run_ocr

    hyp = run_ocr(image)
    out = {"cer": round(float(compute_cer(reference, hyp)), 6)}
    out.update({f"cer_{k}": round(v, 6) for k, v in block_cers(reference, hyp).items()})
    return out


def load_optional_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def safe_apply_module(mod, image: np.ndarray, params: dict | None) -> tuple[np.ndarray, dict, bool, str]:
    """Call module.apply(image, params) safely, catching NotImplementedError stubs."""
    try:
        out, used, failed = mod.apply(image, params)
        return out, used, bool(failed), "ok"
    except NotImplementedError as exc:
        return image, {"stub_error": str(exc)}, True, "stub_not_implemented"


def build_b_configs(deblur_cfg: dict) -> dict[str, dict]:
    w = deblur_cfg.get("wiener", {})
    rl = deblur_cfg.get("richardson_lucy", {})
    g = deblur_cfg.get("gate", {})

    # PSF from the frozen config: Gaussian sigma (adaptation) or disk radius (proposal baseline)
    if w.get("psf") == "gaussian":
        psf = {"psf": "gaussian", "sigma": float(w["sigma"])}
        support = int(np.ceil(3 * float(w["sigma"])))
    else:
        psf = {"radius": int(w.get("radius", 8))}
        support = psf["radius"]
    k = float(w.get("regularization", 0.01))
    pad_w = int(w.get("pad_width", 3 * support))
    taper_w = int(w.get("taper_width", min(2 * support, pad_w)))
    rl_psf = {"psf": "gaussian", "sigma": float(rl["sigma"])} if rl.get("psf") == "gaussian" else {"radius": int(rl.get("radius", support))}
    rl_iters = int(rl.get("iterations", 20))
    gate_thresh = float(g.get("threshold", deblur.DEFAULT_GATE_THRESHOLD))
    gate_crop = float(g.get("crop_fraction", deblur.DEFAULT_GATE_CROP_FRACTION))

    base = {
        "B1_plain": {"method": "wiener", **psf, "regularization": k, "boundary": "periodic"},
        "B1_pad": {"method": "wiener", **psf, "regularization": k, "boundary": "reflect", "pad_width": pad_w},
        "B1_pad_taper": {"method": "wiener", **psf, "regularization": k, "boundary": "reflect_taper",
                         "pad_width": pad_w, "taper_width": taper_w},
        "B2_rl": {"method": "richardson_lucy", **rl_psf, "iterations": rl_iters, "boundary": "reflect_taper",
                  "pad_width": pad_w, "taper_width": taper_w},
    }
    wd = deblur_cfg.get("wiener_disk")
    if wd:  # best disk-PSF Wiener, to show what the Gaussian PSF adds
        base["B1disk_pad_taper"] = {"method": "wiener", "radius": int(wd["radius"]),
                                    "regularization": float(wd["regularization"]), "boundary": "reflect_taper",
                                    "pad_width": int(wd["pad_width"]), "taper_width": int(wd["taper_width"])}
    out: dict[str, dict] = {}
    for name, params in base.items():
        out[name] = dict(params)
        gated = dict(params)
        gated["gate_threshold"] = gate_thresh
        gated["gate_crop_fraction"] = gate_crop
        gated["gate_noise_aware"] = bool(g.get("noise_aware", False))
        out[f"{name}_gated"] = gated
    return out


def save_comparison_figure(
    panels: list[tuple[str, np.ndarray]],
    title: str,
    out_path: Path,
    crop_box: tuple[int, int, int, int] | None = None,
) -> None:
    """Save side-by-side grayscale comparison crops."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.6))
    if n == 1:
        axes = [axes]
    for ax, (label, img) in zip(axes, panels):
        view = img
        if crop_box is not None:
            y0, y1, x0, x1 = crop_box
            view = img[y0:y1, x0:x1]
        ax.imshow(view, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def center_crop_box(shape: tuple[int, int], size: int = 420) -> tuple[int, int, int, int]:
    h, w = shape
    ch = min(size, h)
    cw = min(size, w)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return y0, y0 + ch, x0, x0 + cw


def edge_crop_box(shape: tuple[int, int], size: int = 420) -> tuple[int, int, int, int]:
    """Top-left border crop to highlight periodic wrap-around ringing vs. pad+taper."""
    h, w = shape
    ch = min(size, h)
    cw = min(size, w)
    return 0, ch, 0, cw


BLOCK_COLS = ("cer_pt16", "cer_pt12", "cer_pt10", "cer_title")


def aggregate_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per document first, then across documents, by condition."""
    groupings = [
        ("overall", []),
        ("by_focus", ["focus"]),
        ("by_angle", ["angle_deg"]),
        ("by_light", ["light"]),
        ("by_angle_light_focus", ["angle_deg", "light", "focus"]),
    ]
    rows: list[dict] = []
    for breakdown, cols in groupings:
        doc_keys = ["suite", "config", *cols, "doc_id"]
        per_doc = df.groupby(doc_keys, as_index=False).agg(
            doc_mean_cer=("cer", "mean"),
            doc_median_cer=("cer", "median"),
            **{f"doc_median_{c}": (c, "median") for c in BLOCK_COLS},
            doc_mean_runtime=("runtime_sec", "mean"),
            doc_failures=("failure", "sum"),
            doc_n_images=("photo_id", "count"),
        )
        agg_keys = ["suite", "config", *cols]
        across = per_doc.groupby(agg_keys, as_index=False).agg(
            n_docs=("doc_id", "nunique"),
            n_images=("doc_n_images", "sum"),
            mean_doc_cer=("doc_mean_cer", "mean"),
            median_doc_cer=("doc_median_cer", "mean"),
            **{f"median_doc_{c}": (f"doc_median_{c}", "mean") for c in BLOCK_COLS},
            mean_runtime_sec=("doc_mean_runtime", "mean"),
            total_failures=("doc_failures", "sum"),
        )
        for _, r in across.iterrows():
            rows.append(
                {
                    "breakdown": breakdown,
                    "suite": r["suite"],
                    "config": r["config"],
                    "angle_deg": r["angle_deg"] if "angle_deg" in cols else "all",
                    "light": r["light"] if "light" in cols else "all",
                    "focus": r["focus"] if "focus" in cols else "all",
                    "n_docs": int(r["n_docs"]),
                    "n_images": int(r["n_images"]),
                    "mean_doc_cer": round(float(r["mean_doc_cer"]), 6),
                    "mean_doc_median_cer": round(float(r["median_doc_cer"]), 6),
                    **{f"mean_doc_median_{c}": round(float(r[f"median_doc_{c}"]), 6) for c in BLOCK_COLS},
                    "mean_runtime_sec": round(float(r["mean_runtime_sec"]), 4),
                    "total_failures": int(r["total_failures"]),
                }
            )
    return pd.DataFrame(rows)


def run_test_evaluation(
    items: list[dict],
    deblur_cfg: dict,
    geom_cfg: dict,
    illum_cfg: dict,
    out_dir: Path,
    bright_cfg: dict | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    b_configs = build_b_configs(deblur_cfg)
    primary_b_params = b_configs["B1_pad_taper_gated"]

    # Probe G and L once to report stub status upfront
    probe_img = items[0]["image"]
    _, _, _, g_probe = safe_apply_module(geometry, probe_img, geom_cfg or None)
    _, _, _, l_probe = safe_apply_module(illumination, probe_img, illum_cfg or None)
    if g_probe != "ok":
        print("[WARN] modules/geometry.py is not implemented yet -> G runs as passthrough stub (failure=True).")
    if l_probe != "ok":
        print("[WARN] modules/illumination.py is not implemented yet -> L runs as passthrough stub (failure=True).")

    records: list[dict] = []
    # Keep track of photo objects for example crops
    by_photo_id = {it["photo_id"]: it for it in items}

    for idx, item in enumerate(items, start=1):
        img = item["image"]
        ref_text = item["reference_text"]
        print(f"[{idx}/{len(items)}] {item['photo_id']} ({item['doc_id']}, a={item['angle_deg']}, {item['light']}, {item['focus']})")

        # Raw baseline (computed once, recorded in both suites)
        t0 = time.perf_counter()
        raw_scores = ocr_scores(img, ref_text)
        raw_dt = time.perf_counter() - t0
        raw_gate_score = deblur.sharpness_score(img, crop_fraction=primary_b_params["gate_crop_fraction"])
        for suite_name in ("b_methods", "team_pipeline"):
            records.append(
                {
                    "photo_id": item["photo_id"],
                    "doc_id": item["doc_id"],
                    "owner": item["owner"],
                    "split": "test",
                    "angle_deg": item["angle_deg"],
                    "light": item["light"],
                    "focus": item["focus"],
                    "suite": suite_name,
                    "config": "raw",
                    **raw_scores,
                    "runtime_sec": round(raw_dt, 4),
                    "failure": False,
                    "b_failure": False,
                    "g_failure": False,
                    "l_failure": False,
                    "gate_score": round(raw_gate_score, 8),
                    "gate_decision": "none",
                    "notes": "",
                }
            )

        # Pipeline input step (frozen Dec 6): clip to [0, 1] and brighten dark photos (no-op on all 144 of ours).
        # The raw baseline above stays the untouched photo.
        if bright_cfg is not None:
            img = brightness.apply(img, bright_cfg.get("params"))[0]

        # Suite 1: B methods comparison (ungated and gated)
        cached_primary_b_out = None
        cached_primary_b_meta = None
        cached_primary_b_fail = False
        cached_primary_b_dt = 0.0

        for cfg_name, b_params in b_configs.items():
            t0 = time.perf_counter()
            out_img, used, b_fail = deblur.apply(img, b_params)
            deblur_dt = time.perf_counter() - t0
            scores = ocr_scores(out_img, ref_text)
            total_dt = time.perf_counter() - t0

            if cfg_name == "B1_pad_taper_gated":
                cached_primary_b_out = out_img
                cached_primary_b_meta = used
                cached_primary_b_fail = b_fail
                cached_primary_b_dt = deblur_dt

            records.append(
                {
                    "photo_id": item["photo_id"],
                    "doc_id": item["doc_id"],
                    "owner": item["owner"],
                    "split": "test",
                    "angle_deg": item["angle_deg"],
                    "light": item["light"],
                    "focus": item["focus"],
                    "suite": "b_methods",
                    "config": cfg_name,
                    **scores,
                    "runtime_sec": round(total_dt, 4),
                    "failure": bool(b_fail),
                    "b_failure": bool(b_fail),
                    "g_failure": False,
                    "l_failure": False,
                    "gate_score": round(float(used.get("gate_score", raw_gate_score)), 8),
                    "gate_decision": str(used.get("gate_decision", "ungated")),
                    "notes": str(used.get("error", "")),
                }
            )

        # Suite 2: Team 7 non-empty subsets (B, G, L, B+G, B+L, G+L, B+G+L) in fixed order B -> G -> L -> OCR
        combos = [
            ("B", True, False, False),
            ("G", False, True, False),
            ("L", False, False, True),
            ("B+G", True, True, False),
            ("B+L", True, False, True),
            ("G+L", False, True, True),
            ("B+G+L", True, True, True),
        ]
        for combo_name, use_b, use_g, use_l in combos:
            t0 = time.perf_counter()
            cur = img
            b_fail = g_fail = l_fail = False
            notes: list[str] = []
            gate_score = raw_gate_score
            gate_decision = "none"

            if use_b:
                cur = cached_primary_b_out
                b_fail = cached_primary_b_fail
                gate_score = float(cached_primary_b_meta.get("gate_score", raw_gate_score))
                gate_decision = str(cached_primary_b_meta.get("gate_decision", "none"))
                extra_b_dt = cached_primary_b_dt
            else:
                extra_b_dt = 0.0

            if use_g:
                cur, _, g_fail, g_status = safe_apply_module(geometry, cur, geom_cfg or None)
                if g_status != "ok":
                    notes.append(f"G:{g_status}")
            if use_l:
                cur, _, l_fail, l_status = safe_apply_module(illumination, cur, illum_cfg or None)
                if l_status != "ok":
                    notes.append(f"L:{l_status}")

            scores = ocr_scores(cur, ref_text)
            total_dt = (time.perf_counter() - t0) + extra_b_dt
            records.append(
                {
                    "photo_id": item["photo_id"],
                    "doc_id": item["doc_id"],
                    "owner": item["owner"],
                    "split": "test",
                    "angle_deg": item["angle_deg"],
                    "light": item["light"],
                    "focus": item["focus"],
                    "suite": "team_pipeline",
                    "config": combo_name,
                    **scores,
                    "runtime_sec": round(total_dt, 4),
                    "failure": bool(b_fail or g_fail or l_fail),
                    "b_failure": bool(b_fail),
                    "g_failure": bool(g_fail),
                    "l_failure": bool(l_fail),
                    "gate_score": round(gate_score, 8),
                    "gate_decision": gate_decision,
                    "notes": ";".join(notes),
                }
            )

    df = pd.DataFrame(records)
    per_image_path = out_dir / "per_image.csv"
    df.to_csv(per_image_path, index=False)

    summary_df = aggregate_summary(df)
    summary_path = out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # Generate visual example crops from b_methods results
    b_df = df[df["suite"] == "b_methods"]
    raw_map = b_df[b_df["config"] == "raw"].set_index("photo_id")["cer"].to_dict()
    gated_df = b_df[b_df["config"] == "B1_pad_taper_gated"].copy()
    gated_df["delta_cer"] = gated_df["photo_id"].map(lambda pid: float(raw_map[pid])) - gated_df["cer"]

    # 1. Best gain (largest positive delta_cer = raw_cer - b_cer)
    if not gated_df.empty:
        best_row = gated_df.sort_values("delta_cer", ascending=False).iloc[0]
        it = by_photo_id[best_row["photo_id"]]
        out_b, _, _ = deblur.apply(it["image"], primary_b_params)
        save_comparison_figure(
            [
                (f"Raw (CER {raw_map[it['photo_id']]*100:.1f}%)", it["image"]),
                (f"B1 pad+taper gated (CER {best_row['cer']*100:.1f}%)", out_b),
            ],
            f"Best Gain: {it['photo_id']} (delta = {best_row['delta_cer']*100:+.1f} pp)",
            crops_dir / "best_gain.png",
            crop_box=center_crop_box(it["image"].shape),
        )

        # 2. Worst loss (most negative delta_cer)
        worst_row = gated_df.sort_values("delta_cer", ascending=True).iloc[0]
        it = by_photo_id[worst_row["photo_id"]]
        out_b, _, _ = deblur.apply(it["image"], primary_b_params)
        save_comparison_figure(
            [
                (f"Raw (CER {raw_map[it['photo_id']]*100:.1f}%)", it["image"]),
                (f"B1 pad+taper gated (CER {worst_row['cer']*100:.1f}%)", out_b),
            ],
            f"Worst Loss: {it['photo_id']} (delta = {worst_row['delta_cer']*100:+.1f} pp)",
            crops_dir / "worst_loss.png",
            crop_box=center_crop_box(it["image"].shape),
        )

        # 3. Ringing comparison on a defocused photo (periodic vs pad vs pad+taper near border)
        defocus_sub = gated_df[gated_df["focus"] == "defocus"]
        ring_row = defocus_sub.iloc[0] if not defocus_sub.empty else best_row
        it = by_photo_id[ring_row["photo_id"]]
        out_plain, _, _ = deblur.apply(it["image"], b_configs["B1_plain"])
        out_pad, _, _ = deblur.apply(it["image"], b_configs["B1_pad"])
        out_pt, _, _ = deblur.apply(it["image"], b_configs["B1_pad_taper"])
        save_comparison_figure(
            [
                ("Raw defocused (border)", it["image"]),
                ("B1 plain periodic", out_plain),
                ("B1 reflect pad", out_pad),
                ("B1 pad + taper", out_pt),
            ],
            f"Border Ringing Comparison: {it['photo_id']}",
            crops_dir / "ringing_comparison.png",
            crop_box=edge_crop_box(it["image"].shape),
        )

        # 4. Sharp control (ungated B over-sharpening vs gated passthrough)
        sharp_sub = gated_df[gated_df["focus"] == "sharp"]
        if not sharp_sub.empty:
            s_row = sharp_sub.iloc[0]
            it = by_photo_id[s_row["photo_id"]]
            out_ungated, _, _ = deblur.apply(it["image"], b_configs["B1_pad_taper"])
            out_gated, used_g, _ = deblur.apply(it["image"], primary_b_params)
            ungated_cer = float(
                b_df[(b_df["photo_id"] == it["photo_id"]) & (b_df["config"] == "B1_pad_taper")]["cer"].iloc[0]
            )
            save_comparison_figure(
                [
                    (f"Sharp raw (CER {raw_map[it['photo_id']]*100:.1f}%)", it["image"]),
                    (f"Ungated B1 (CER {ungated_cer*100:.1f}%)", out_ungated),
                    (f"Gated B1 [{used_g.get('gate_decision')}] (CER {s_row['cer']*100:.1f}%)", out_gated),
                ],
                f"Sharp Control & Gate: {it['photo_id']}",
                crops_dir / "sharp_control.png",
                crop_box=center_crop_box(it["image"].shape),
            )

    print(f"Wrote {per_image_path} ({len(records)} rows), {summary_path} ({len(summary_df)} rows), and crops in {crops_dir}")
    return per_image_path, summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 8: Frozen TEST set evaluation (B methods + 8 team combos).")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH, help="Path to capture_log.xlsx")
    parser.add_argument("--deblur-cfg", type=Path, default=DEFAULT_DEBLUR_CFG, help="Path to configs/deblur_frozen.yaml")
    parser.add_argument("--geom-cfg", type=Path, default=DEFAULT_GEOM_CFG, help="Optional configs/geometry_frozen.yaml")
    parser.add_argument("--illum-cfg", type=Path, default=DEFAULT_ILLUM_CFG, help="Optional configs/illumination_frozen.yaml")
    parser.add_argument("--bright-cfg", type=Path, default=DEFAULT_BRIGHT_CFG, help="configs/brightness_frozen.yaml")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--owner", type=str, default=None, help="Optional owner filter (e.g. ian)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.deblur_cfg.exists():
        raise SystemExit(
            f"Missing frozen deblur config: {args.deblur_cfg}. "
            "Run experiments/tune_gate.py and experiments/tune_deblur.py on DEV photos first."
        )

    rows = load_photo_rows(args.log)
    test_rows = [r for r in rows if str(r["split"]).lower() == "test"]
    if args.owner:
        test_rows = [r for r in test_rows if str(r["owner"]).lower() == args.owner.lower()]

    assert all(str(r["split"]).lower() == "test" for r in test_rows)

    long_edge = get_long_edge_px()
    items: list[dict] = []
    for r in test_rows:
        img_path = resolve_photo_path(str(r["expected_filename"]), repo_root=REPO_ROOT)
        if img_path is None:
            continue
        doc_id = str(r["doc_id"])
        items.append(
            {
                "photo_id": str(r["photo_id"]),
                "doc_id": doc_id,
                "owner": str(r["owner"]),
                "split": "test",
                "angle_deg": int(r["angle_deg"]),
                "light": str(r["light"]),
                "focus": str(r["focus"]),
                "image": load_gray_float32(img_path, long_edge_px=long_edge),
                "reference_text": load_ground_truth(doc_id),
            }
        )

    if not items:
        raise SystemExit(
            "No captured TEST photos found on disk. "
            "Place captured photos in data/photos/<owner>/ before running run_test.py."
        )

    deblur_cfg = load_optional_yaml(args.deblur_cfg)
    geom_cfg = load_optional_yaml(args.geom_cfg)
    illum_cfg = load_optional_yaml(args.illum_cfg)
    bright_cfg = load_optional_yaml(args.bright_cfg) or None

    run_test_evaluation(
        items=items,
        deblur_cfg=deblur_cfg,
        geom_cfg=geom_cfg,
        illum_cfg=illum_cfg,
        out_dir=args.out_dir,
        bright_cfg=bright_cfg,
    )


if __name__ == "__main__":
    main()
