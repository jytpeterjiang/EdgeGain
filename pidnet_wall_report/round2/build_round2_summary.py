#!/usr/bin/env python3
"""Aggregate the frozen Round2 CSVs into the tables used by the Chinese report."""
from __future__ import annotations
import csv, json, statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = ["B0", "U2", "CB", "TW"]
SEEDS = [42, 43, 44]
METRICS = ["mIoU", "boundary_mIoU", "thin_mIoU", "thin_boundary_mIoU",
           "wall_iou", "boundary_wall_iou", "inner_error_rate",
           "outer_error_rate", "wall_fp_per_1000_inner", "pixel_accuracy"]

def read(path):
    return list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))

def role(model):
    return "official" if model == "official" else model.split("_")[0]

def aggregate(split_dir):
    rows = read(split_dir / "summary.csv")
    classes = read(split_dir / "per_class.csv")
    fence = {}
    for r in classes:
        if r["class"] == "fence":
            fence.setdefault(role(r["model"]), []).append(float(r["IoU"]))
    out = {}
    for role_ in ["official"] + GROUPS:
        sub = [r for r in rows if role(r["model"]) == role_]
        rec = {}
        for k in METRICS:
            vs = [float(r[k]) for r in sub]
            rec[k] = {"mean": st.mean(vs), "min": min(vs), "max": max(vs)}
        vs = fence.get(role_, [])
        rec["fence_iou"] = {"mean": st.mean(vs), "min": min(vs), "max": max(vs)}
        out[role_] = rec
    return out

def main():
    dev = aggregate(HERE / "dev3")
    val = aggregate(HERE / "val")
    # long-form means table (metric values are percentages *100 in the report)
    fields = ["split", "role", "metric", "mean", "min", "max"]
    with (HERE / "group_means.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for split, data in [("edge_dev3", dev), ("val", val)]:
            for role_ in ["official"] + GROUPS:
                for k in [x for x in METRICS if x != "wall_fp_per_1000_inner"] + ["fence_iou"]:
                    x = data[role_][k]
                    w.writerow({"split": split, "role": role_, "metric": k,
                                "mean": f"{x['mean']:.12f}",
                                "min": f"{x['min']:.12f}", "max": f"{x['max']:.12f}"})
    # contrasts in percentage points, negative inner is better
    with (HERE / "contrasts_pp.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "candidate", "reference", "metric", "delta_pp"])
        for split, data in [("edge_dev3", dev), ("val", val)]:
            for a, ref in [("U2", "B0"), ("CB", "B0"), ("TW", "B0"),
                           ("U2", "official"), ("B0", "official"),
                           ("U2", "CB")]:
                for k in METRICS + ["fence_iou"]:
                    delta = (data[a][k]["mean"] - data[ref][k]["mean"]) * 100
                    w.writerow([split, a, ref, k, f"{delta:.6f}"])
    (HERE / "aggregates.json").write_text(json.dumps(
        {"edge_dev3": dev, "val": val}, ensure_ascii=False, indent=2) + "\n")
    print("wrote group_means.csv contrasts_pp.csv aggregates.json")

if __name__ == "__main__":
    main()
