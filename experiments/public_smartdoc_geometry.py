"""Score G on SmartDoc 2015 (60 frames with labelled page corners).

For each frame and method we take the homography G applied and push the 4 labelled corners
through it. A perfect rectification gives a rectangle with the A4 shape, so we report
  angle error  = mean |corner angle - 90°|
  shape error  = |width/height - 210/297| / (210/297)
'No G' scores the labelled corners as they are. Failed or skipped frames keep the
identity (they count as 'no change'). Corner-free G can't give IoU, so this works for both.
usage: .venv/bin/python experiments/public_smartdoc_geometry.py
"""
import sys, csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, yaml
from experiments._common import load_gray_float32
from modules import geometry, geometry_ratiofree

A4 = 210 / 297
cfg = yaml.safe_load(open(ROOT / "configs/geometry_lines_frozen.yaml"))
METHODS = {"corners (proposal G1+closing)": {"method": "corners"},
           "lines (pipeline G)": {"method": "lines", "lines": cfg["lines"]}}
if "--ratiofree" in sys.argv:
    METHODS["ratio-free (strokes + focal)"] = {"method": "ratiofree", "lines": {}}
if "--extra" in sys.argv:  # e.g. --extra '{"letter_height_px": 8}' adds a variant of the lines G
    extra = json.loads(sys.argv[sys.argv.index("--extra") + 1])
    METHODS["lines + " + ",".join(extra)] = {"method": "lines", "lines": {**cfg["lines"], **extra}}

def quad_scores(q):
    ang = []
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        u, v = a - b, c - b
        ang.append(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return float(np.mean(np.abs(np.array(ang) - 90))), float(abs(w / h - A4) / A4)

rows = []
for r in csv.DictReader(open(ROOT / "data/public_smartdoc/selection.csv")):
    img = load_gray_float32(ROOT / "data/public_smartdoc" / r["file"], 2000)
    from PIL import Image
    W0 = Image.open(ROOT / "data/public_smartdoc" / r["file"]).size[0]
    s = img.shape[1] / W0
    gt = np.array([[float(r[f"{c}_x"]), float(r[f"{c}_y"])] for c in ("tl", "tr", "br", "bl")]) * s
    out = {"frame": r["frame_id"]}
    out["no G"] = quad_scores(gt) + (True,)
    for name, gp in METHODS.items():
        _, u, fail = geometry_ratiofree.apply(img, gp["lines"]) if gp.get("method") == "ratiofree" else geometry.apply(img, gp)
        H = np.array(u["homography"]) if (u.get("homography") and not fail) else np.eye(3)
        q = (H @ np.c_[gt, np.ones(4)].T); q = (q[:2] / q[2]).T
        out[name] = quad_scores(q) + (bool(fail or u.get("skipped")),)
    rows.append(out)

names = ["no G"] + list(METHODS)
lines = ["| Method | Changed frames | Angle error (mean / median) | Shape error (mean / median) |", "|---|---|---|---|"]
for n in names:
    a = np.array([r[n][0] for r in rows]); sh = np.array([r[n][1] for r in rows]); ch = sum(not r[n][2] for r in rows) if n != "no G" else 0
    lines.append(f"| {n} | {ch}/60 | {a.mean():.1f}° / {np.median(a):.1f}° | {100*sh.mean():.1f}% / {100*np.median(sh):.1f}% |")
txt = "\n".join(lines); print(txt)
(ROOT / "results/public").mkdir(exist_ok=True)
(ROOT / ("results/public/smartdoc_geometry_summary" + ("_extra" if "--extra" in sys.argv else "") + ".md")).write_text(txt + "\n")
json.dump(rows, open(ROOT / "results/public/smartdoc_geometry_per_frame.json", "w"), indent=0)
