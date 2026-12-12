"""Verify published numerical tables from the saved rows, without running OCR."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as stats

BUILD = Path(__file__).resolve().parent / "final-repo-slide-build"
EVAL = BUILD / "evaluation_534"
METRICS = ("cer", "cer_pt16", "cer_pt12", "cer_pt10")
def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def load(name, root=EVAL):
    return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))

def grouped(rows):
    answer = {}
    for method in {r["method"] for r in rows}:
        group = [r for r in rows if r["method"] == method]
        docs = {r["doc_id"] for r in group}
        answer[method] = dict(n_docs=len(docs), n_images=len(group),
                              failures=sum(r["failed"] == "True" for r in group))
        for metric in METRICS:
            answer[method][metric] = stats.mean(
                stats.median(float(r[metric]) for r in group if r["doc_id"] == doc) for doc in docs)
    return answer

def compare(value, expected):
    if isinstance(expected, dict):
        assert value.keys() == expected.keys(), (value.keys(), expected.keys())
        for k in expected:
            compare(value[k], expected[k])
    else:
        assert math.isclose(value, expected, rel_tol=0, abs_tol=1e-12), (value, expected)

def select(rows, predicate):
    return [r for r in rows if predicate(r)]

def tilted(r): return r["angle_deg"] in ("20", "40")
def front(r): return r["angle_deg"] == "0"
def shadow(r): return r["light"] == "shadow"
def sharp(r): return r["focus"] == "sharp"
def blur(r): return r["focus"] == "defocus"

phases = {}
for label, count in [("dev_G", 48), ("dev_L", 24), ("test_comparisons", 102), ("test_pipeline", 576)]:
    rows = phases[label] = read(EVAL / (label + ".csv"))
    assert len(rows) == count == len({(r["photo_id"], r["method"]) for r in rows}), label
    if label.startswith("dev"):
        compare(grouped(rows), load(label + "_summary"))
r = phases["test_comparisons"]
compare({k: grouped(select(r, cond)) for k, cond in {"G": tilted, "L": shadow, "B": blur}.items()},
        load("test_comparisons_summary"))
r = phases["test_pipeline"]
subsets = {"all_test": r, "all_three": select(r, lambda x: tilted(x) and shadow(x) and blur(x)),
           "G_isolated": select(r, lambda x: tilted(x) and not shadow(x) and sharp(x)),
           "L_isolated": select(r, lambda x: front(x) and shadow(x) and sharp(x)),
           "B_isolated": select(r, lambda x: front(x) and not shadow(x) and blur(x))}
assert len({x["photo_id"] for x in r}) == 72
compare({k: grouped(v) for k, v in subsets.items()}, load("test_pipeline_summary"))

combined = {(row["photo_id"], row["method"]): row for row in subsets["all_three"]}
ids = {photo for photo, method in combined}
assert len(ids) == 12
assert all(combined[photo, "BGL"]["failed"] == "True" for photo in ids)
assert all(combined[photo, "BGL"][metric] == combined[photo, "BL"][metric]
           for photo in ids for metric in METRICS)
assert sum(float(combined[photo,"BGL"]["cer_pt16"]) < float(combined[photo,"raw"]["cer_pt16"])
           for photo in ids) == 10
assert all(float(combined[photo,"BGL"]["cer"]) < float(combined[photo,"raw"]["cer"]) for photo in ids)
rates = grouped(subsets["all_three"])
print(f'Combined 16 pt CER: {rates["raw"]["cer_pt16"]:.1%} -> {rates["BGL"]["cer_pt16"]:.1%}')
print(f'Combined full-page CER: {rates["raw"]["cer"]:.1%} -> {rates["BGL"]["cer"]:.1%}')

public = BUILD / "public_geometry"
p = read(public / "per_frame.csv")
summary = load("summary", public)
assert len(p) == len({(r["frame_id"], r["method"]) for r in p}) == 180
assert hashlib.sha256((BUILD / "geometry_local.py").read_bytes()).hexdigest() == summary["geometry_module_sha256"]
for method, s in summary["summary"].items():
    rows = [r for r in p if r["method"] == method]
    fails = [r for r in rows if r["failed"] == "True"]
    assert all(float(r["iou"]) == 0 for r in fails)
    compare(len(rows), s["n_frames"])
    compare(len(fails), s["n_failures"])
    compare(stats.mean(float(r["iou"]) for r in rows), s["mean_iou_all_frames_failures_zero"])
print("Verified: 750 saved OCR rows, 180 geometry rows, all OCR aggregate tables and public mean IoUs.")
