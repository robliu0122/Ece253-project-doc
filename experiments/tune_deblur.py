#!/usr/bin/env python3
"""Task 7: Tune and freeze defocus deblurring (B) on DEV defocus photos only.

B's own case is a flat (0 deg), evenly lit, defocused page, so tuning uses those dev photos by
default (--angles / --lights widen it). Tilt and shadow are left to G and L.

Score: CER of the 16 pt block (harness.compute_cer.block_cers), median per document, then
averaged across documents. The 16 pt block is the text size that defocus leaves recoverable;
10 pt, 12 pt and full-page CER are written alongside for reporting.

Stages (every config uses reflect_taper boundaries):
  1a. Disk PSF (the proposal's B1 kernel): radius x K, for the record.
  1b. Gaussian PSF (fits real phone defocus better): sigma x K.
  2.  Pad width x taper width at the best Gaussian (sigma, K).
  3.  Richardson-Lucy iterations with the same Gaussian PSF, pad and taper.

Outputs: results/tuning/{disk_grid,gaussian_grid,boundary_grid,rl_iters}_dev.csv and
configs/deblur_frozen.yaml (with the tuned sharpness gate from results/gate/).
Test photos are never loaded (hard guard on split == "dev").
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import os
import sys
import time
from multiprocessing import Pool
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
from harness.compute_cer import block_cers, compute_cer  # noqa: E402
from harness.run_ocr import run_ocr  # noqa: E402
from modules import deblur  # noqa: E402

DEFAULT_TUNING_DIR = REPO_ROOT / "results" / "tuning"
DEFAULT_GATE_YAML = REPO_ROOT / "results" / "gate" / "gate_threshold.yaml"
DEFAULT_FROZEN_OUT = REPO_ROOT / "configs" / "deblur_frozen.yaml"
METRICS = ("pt16", "pt12", "pt10", "page")


def load_dev_items(log_path: Path, angles: list[int], lights: list[str], owner: str | None) -> list[dict]:
    rows = [
        r for r in load_photo_rows(log_path)
        if str(r["split"]).lower() == "dev" and str(r["focus"]).lower() == "defocus"
        and int(r["angle_deg"]) in angles and str(r["light"]).lower() in lights
        and (owner is None or str(r["owner"]).lower() == owner.lower())
    ]
    assert all(str(r["split"]).lower() == "dev" for r in rows)  # never touch test
    items = []
    for r in rows:
        path = resolve_photo_path(str(r["expected_filename"]), repo_root=REPO_ROOT)
        if path is not None:
            items.append({"photo_id": str(r["photo_id"]), "doc_id": str(r["doc_id"]), "path": str(path)})
    return items


_LONG_EDGE = None


def _evaluate(task):
    """Worker: deblur one photo with one config and score every block."""
    item, params = task
    image = load_gray_float32(Path(item["path"]), long_edge_px=_LONG_EDGE)
    t0 = time.perf_counter()
    failed = False
    if params is not None:
        image, _, failed = deblur.apply(image, dict(params))
    runtime = time.perf_counter() - t0
    reference = load_ground_truth(item["doc_id"])
    hypothesis = run_ocr(image)
    scores = block_cers(reference, hypothesis)
    scores["page"] = compute_cer(reference, hypothesis)
    return {"photo_id": item["photo_id"], "doc_id": item["doc_id"], "runtime_sec": runtime, "failure": failed, **scores}


def _init(long_edge):
    global _LONG_EDGE
    _LONG_EDGE = long_edge


def score_configs(pool, items, configs: list[dict | None], metric: str) -> list[dict]:
    """Return one summary row per config: per-doc median of each metric, averaged over docs."""
    tasks = [(it, cfg) for cfg in configs for it in items]
    results = pool.map(_evaluate, tasks)
    rows = []
    for c, cfg in enumerate(configs):
        df = pd.DataFrame(results[c * len(items):(c + 1) * len(items)])
        per_doc = df.groupby("doc_id")[list(METRICS)].median()
        row = {f"score_{m}": float(per_doc[m].mean()) for m in METRICS}
        row.update(score=row[f"score_{metric}"], mean_runtime_sec=float(df.runtime_sec.mean()),
                   failures=int(df.failure.sum()), n_photos=len(df), n_docs=int(df.doc_id.nunique()))
        rows.append(row)
    return rows


def sweep(pool, items, metric, configs, label_fn, out_csv: Path, title: str) -> pd.DataFrame:
    print(f"--- {title} ---")
    rows = score_configs(pool, items, configs, metric)
    table = []
    for cfg, row in zip(configs, rows):
        table.append({**label_fn(cfg), **row})
        print(f"  {label_fn(cfg)} | {metric}={row['score']*100:6.2f}% | page={row['score_page']*100:6.2f}%")
    df = pd.DataFrame(table).sort_values("score").reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    ap.add_argument("--tuning-dir", type=Path, default=DEFAULT_TUNING_DIR)
    ap.add_argument("--gate-yaml", type=Path, default=DEFAULT_GATE_YAML)
    ap.add_argument("--out", type=Path, default=DEFAULT_FROZEN_OUT)
    ap.add_argument("--owner", default=None)
    ap.add_argument("--angles", nargs="+", type=int, default=[0])
    ap.add_argument("--lights", nargs="+", default=["uniform"])
    ap.add_argument("--metric", choices=METRICS, default="pt16")
    ap.add_argument("--disk-radii", nargs="+", type=int, default=[3, 4, 5, 6, 8])
    ap.add_argument("--disk-ks", nargs="+", type=float, default=[0.02, 0.05, 0.1])
    ap.add_argument("--sigmas", nargs="+", type=float, default=[2.5, 3.0, 3.5, 4.0])
    ap.add_argument("--ks", nargs="+", type=float, default=[0.01, 0.015, 0.02, 0.03, 0.05])
    ap.add_argument("--pad-mults", nargs="+", type=int, default=[1, 2, 3], help="pad = mult * ceil(3 sigma)")
    ap.add_argument("--tapers", nargs="+", type=int, default=[4, 8, 16])
    ap.add_argument("--rl-iters", nargs="+", type=int, default=[10, 20, 30, 50, 80])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    os.environ["OMP_THREAD_LIMIT"] = "1"  # one Tesseract thread per worker
    items = load_dev_items(args.log, args.angles, [l.lower() for l in args.lights], args.owner)
    if not items:
        raise SystemExit("No captured DEV defocus photos match the filter.")
    args.tuning_dir.mkdir(parents=True, exist_ok=True)
    m = args.metric
    print(f"Tuning on {len(items)} dev defocus photos (angles={args.angles}, lights={args.lights}), metric={m}")

    with Pool(args.workers, initializer=_init, initargs=(get_long_edge_px(),)) as pool:
        raw = score_configs(pool, items, [None], m)[0]
        print(f"Raw (no deblur): {m}={raw['score']*100:.2f}%  page={raw['score_page']*100:.2f}%")

        def wiener(psf, k, pad=None, taper=8):
            cfg = {"method": "wiener", "regularization": k, "boundary": "reflect_taper", "taper_width": taper, **psf}
            if pad is not None:
                cfg["pad_width"] = pad
            return cfg

        disk = sweep(pool, items, m, [wiener({"radius": r}, k) for r, k in itertools.product(args.disk_radii, args.disk_ks)],
                     lambda c: {"radius": c["radius"], "regularization": c["regularization"]},
                     args.tuning_dir / "disk_grid_dev.csv", "Stage 1a: disk PSF radius x K")
        gauss = sweep(pool, items, m,
                      [wiener({"psf": "gaussian", "sigma": s}, k) for s, k in itertools.product(args.sigmas, args.ks)],
                      lambda c: {"sigma": c["sigma"], "regularization": c["regularization"]},
                      args.tuning_dir / "gaussian_grid_dev.csv", "Stage 1b: Gaussian PSF sigma x K")
        sigma, k = float(gauss.sigma[0]), float(gauss.regularization[0])
        support = int(np.ceil(3 * sigma))
        print(f"Winner (Stage 1b): sigma={sigma}, K={k}")

        bcfgs = [wiener({"psf": "gaussian", "sigma": sigma}, k, pad=pm * support, taper=t)
                 for pm, t in itertools.product(args.pad_mults, args.tapers) if t <= pm * support]
        bound = sweep(pool, items, m, bcfgs, lambda c: {"pad_width": c["pad_width"], "taper_width": c["taper_width"]},
                      args.tuning_dir / "boundary_grid_dev.csv", "Stage 2: pad x taper")
        pad, taper = int(bound.pad_width[0]), int(bound.taper_width[0])
        print(f"Winner (Stage 2): pad_width={pad}, taper_width={taper}")

        rcfgs = [{"method": "richardson_lucy", "psf": "gaussian", "sigma": sigma, "iterations": n,
                  "boundary": "reflect_taper", "pad_width": pad, "taper_width": taper} for n in args.rl_iters]
        rl = sweep(pool, items, m, rcfgs, lambda c: {"iterations": c["iterations"]},
                   args.tuning_dir / "rl_iters_dev.csv", "Stage 3: Richardson-Lucy iterations")
        print(f"Winner (Stage 3): RL iterations={int(rl.iterations[0])}")

    gate = {"threshold": deblur.DEFAULT_GATE_THRESHOLD, "crop_fraction": deblur.DEFAULT_GATE_CROP_FRACTION,
            "source": "default_placeholder_run_tune_gate_first"}
    if args.gate_yaml.exists():
        g = yaml.safe_load(args.gate_yaml.read_text(encoding="utf-8")) or {}
        gate = {"threshold": float(g["threshold"]), "crop_fraction": float(g.get("crop_fraction", 0.6)),
                "sharp_skip_rate_dev": float(g.get("sharp_skip_rate", 0.0)),
                "defocus_trigger_rate_dev": float(g.get("defocus_trigger_rate", 0.0)),
                "source": "results/gate/gate_threshold.yaml"}

    def scores(row):
        return {f"dev_{x}_cer": round(float(row[f"score_{x}"]), 4) for x in METRICS}

    payload = {
        "frozen_date": dt.date.today().isoformat(),
        "split_used": "dev_only",
        "tuning_photos": {"angles": args.angles, "lights": args.lights, "focus": "defocus",
                          "n_photos": len(items), "docs": sorted({i["doc_id"] for i in items})},
        "selection_metric": f"{m} CER (median per doc, mean over docs)",
        "dev_raw": {f"dev_{x}_cer": round(raw[f"score_{x}"], 4) for x in METRICS},
        "primary_method": "wiener",
        "wiener": {"method": "wiener", "psf": "gaussian", "sigma": sigma, "regularization": k,
                   "boundary": "reflect_taper", "pad_width": pad, "taper_width": taper, **scores(bound.iloc[0])},
        "richardson_lucy": {"method": "richardson_lucy", "psf": "gaussian", "sigma": sigma,
                            "iterations": int(rl.iterations[0]), "boundary": "reflect_taper",
                            "pad_width": pad, "taper_width": taper, **scores(rl.iloc[0])},
        "wiener_disk": {"method": "wiener", "radius": int(disk.radius[0]), "regularization": float(disk.regularization[0]),
                        "boundary": "reflect_taper", "pad_width": 3 * int(disk.radius[0]), "taper_width": 8,
                        **scores(disk.iloc[0])},
        "gate": gate,
    }
    args.out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"Wrote frozen config to {args.out}")


if __name__ == "__main__":
    main()
