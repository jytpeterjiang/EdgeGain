#!/usr/bin/env python3
"""Apply the frozen Round2 selection rule to an edge_dev3 evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

SEEDS = [42, 43, 44]
GROUPS = ["U2", "CB", "TW"]
REF = "B0"


def mean(xs):
    return sum(xs) / len(xs)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, type=Path)
    ap.add_argument("--protocol", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    protocol = json.loads(args.protocol.read_text())
    if not protocol["frozen_before_candidate_training"]:
        raise SystemExit("refusing to select with an unfrozen protocol")
    if protocol["splits"]["development"] != "edge_dev3":
        raise SystemExit("unexpected selection split")

    summaries = {r["model"]: r for r in read_csv(args.eval_dir / "summary.csv")}
    classes = read_csv(args.eval_dir / "per_class.csv")
    fence = {}
    wall_boundary = {}
    for r in classes:
        if r["class"] == "fence":
            fence[r["model"]] = float(r["IoU"])
        if r["class"] == "wall":
            wall_boundary[r["model"]] = float(r["boundary_IoU"])

    required = ["official"] + [
        f"{g}_s{s}" for g in [REF] + GROUPS for s in SEEDS
    ]
    missing = [m for m in required if m not in summaries]
    if missing:
        raise SystemExit(f"missing evaluated models: {missing}")
    rows = read_csv(args.eval_dir / "summary.csv")
    if any(sum(r["model"] == m for r in rows) != 1 for m in required):
        raise SystemExit("duplicate model rows in summary.csv")

    per_model = {}
    for m in required:
        r = summaries[m]
        per_model[m] = {
            "mIoU": float(r["mIoU"]),
            "boundary_mIoU": float(r["boundary_mIoU"]),
            "thin_mIoU": float(r["thin_mIoU"]),
            "thin_boundary_mIoU": float(r["thin_boundary_mIoU"]),
            "wall_iou": float(r["wall_iou"]),
            "boundary_wall_iou": wall_boundary[m],
            "fence_iou": fence[m],
            "inner_error_rate": float(r["inner_error_rate"]),
            "outer_error_rate": float(r["outer_error_rate"]),
            "wall_fp_per_1000_inner": float(r["wall_fp_per_1000_inner"]),
        }

    r2 = {}
    for g in [REF] + GROUPS:
        rows = [per_model[f"{g}_s{s}"] for s in SEEDS]
        r2[g] = {}
        for k in rows[0]:
            vals = [x[k] for x in rows]
            r2[g][k] = {"mean": mean(vals), "min": min(vals), "max": max(vals),
                        "per_seed": dict(zip(SEEDS, vals))}

    comparisons = {}
    qualified = []
    for g in GROUPS:
        mean_checks = {
            "mean_inner_error_lower": (
                r2[g]["inner_error_rate"]["mean"]
                < r2[REF]["inner_error_rate"]["mean"]),
            "mean_fence_iou_higher": (
                r2[g]["fence_iou"]["mean"] > r2[REF]["fence_iou"]["mean"]),
            "mean_miou_not_lower": (
                r2[g]["mIoU"]["mean"] >= r2[REF]["mIoU"]["mean"]),
            "mean_boundary_within_0.001": (
                r2[g]["boundary_mIoU"]["mean"]
                >= r2[REF]["boundary_mIoU"]["mean"] - 0.001),
        }
        paired = []
        for s in SEEDS:
            a = per_model[f"{g}_s{s}"]
            b = per_model[f"{REF}_s{s}"]
            paired.append({
                "seed": s,
                "delta_inner_error": (
                    a["inner_error_rate"] - b["inner_error_rate"]),
                "delta_fence_iou": a["fence_iou"] - b["fence_iou"],
                "delta_miou": a["mIoU"] - b["mIoU"],
                "delta_boundary": a["boundary_mIoU"] - b["boundary_mIoU"],
                "inner_lower": a["inner_error_rate"] < b["inner_error_rate"],
                "fence_higher": a["fence_iou"] > b["fence_iou"],
            })
        seed_checks = {
            "inner_lower_in_at_least_2_of_3": (
                sum(x["inner_lower"] for x in paired) >= 2),
            "fence_higher_in_at_least_2_of_3": (
                sum(x["fence_higher"] for x in paired) >= 2),
        }
        checks = {**mean_checks, **seed_checks}
        comparisons[g] = {"checks": checks, "paired": paired}
        if all(checks.values()):
            qualified.append(g)

    order = {g: i for i, g in enumerate(["CB", "TW", "U2"])}
    qualified.sort(key=lambda g: (
        r2[g]["inner_error_rate"]["mean"],
        -r2[g]["fence_iou"]["mean"],
        -r2[g]["mIoU"]["mean"],
        order[g],
    ))
    selected = qualified[0] if qualified else None

    result = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": __import__("hashlib").sha256(
            args.protocol.read_bytes()).hexdigest(),
        "eval_dir": str(args.eval_dir),
        "selection_split": "edge_dev3",
        "per_model": per_model,
        "group_summary": r2,
        "comparisons": comparisons,
        "qualified": qualified,
        "selected": selected,
        "decision": (
            f"selected {selected}" if selected else
            "none passed; no new candidate selected; keep round-1 native_2 main"),
        "winner_selection_rule": protocol["selection"]["candidate_priority"],
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        g: {
            "checks": comparisons[g]["checks"] if g in comparisons else {},
            **{
                k: r2[g][k]["mean"] for k in (
                    "mIoU", "boundary_mIoU", "fence_iou", "inner_error_rate")
            },
        } for g in [REF] + GROUPS
    }, ensure_ascii=False, indent=2))
    print("QUALIFIED", qualified)
    print("SELECTED", selected)


if __name__ == "__main__":
    main()
