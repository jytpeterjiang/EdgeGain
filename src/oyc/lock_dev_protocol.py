#!/usr/bin/env python3
"""Freeze the edge_dev wall groups and candidate-selection rule before model rollout.

The groups use only ground-truth labels and input images, never predictions:
  * wall interior: 9x9 erosion of the mapped wall class (class 3);
  * large wall: highest quartile of interior pixel area among images with
    a non-empty interior;
  * dark wall: lowest quartile of mean grayscale intensity inside the same
    interior.
For n images with a non-empty interior we take ceil(n/4) in each ranking.
Ties are broken by image name ascending.  "ordinary" is the complement of
the union of the two groups (a group may be reported separately if it
overlaps the other).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from common import pairs, read
from diagnose_wall import wall_masks
from select_model import (BOUNDARY_TOLERANCE, COMPLEXITY, NEAR_TIE_INTERIOR_RATE)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="edge_dev")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() or args.csv.exists():
        raise FileExistsError("refusing to overwrite a frozen dev/selection protocol")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)

    files = pairs(args.split)
    rows = []
    for img_path, label_path in files:
        raw, gt = read((img_path, label_path))
        inner, outer, valid = wall_masks(gt)
        area = int(inner.sum())
        name = img_path.stem.replace("_leftImg8bit", "")
        if area:
            gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            gray_mean = float(gray[inner].mean())
        else:
            gray_mean = None
        rows.append({
            "image": name,
            "inner_area": area,
            "outer_area": int(outer.sum()),
            "wall_pixels": int(valid.sum()),
            "gray_mean": gray_mean,
        })
    eligible = [r for r in rows if r["inner_area"] > 0]
    if not eligible:
        raise RuntimeError("edge_dev has no wall interior; prespecified fallback B1 applies")
    n = len(eligible)
    k = int(math.ceil(n / 4.0))

    def top_by(metric, reverse):
        ordered = sorted(eligible, key=lambda r: (-r[metric] if reverse else r[metric], r["image"]))
        chosen = ordered[:k]
        threshold = chosen[-1][metric]
        return chosen, threshold

    large, large_threshold = top_by("inner_area", True)
    dark, dark_threshold = top_by("gray_mean", False)
    large_names = {r["image"] for r in large}
    dark_names = {r["image"] for r in dark}
    for r in rows:
        r["large_wall"] = r["image"] in large_names
        r["dark_wall"] = r["image"] in dark_names
        r["both_large_dark"] = r["large_wall"] and r["dark_wall"]
        r["ordinary"] = not r["large_wall"] and not r["dark_wall"]
    ordinary = [r for r in rows if r["ordinary"]]

    with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["image", "inner_area", "outer_area", "wall_pixels", "gray_mean",
                  "large_wall", "dark_wall", "both_large_dark", "ordinary"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    protocol = {
        "name": "edge_dev_groups_and_selection_protocol_v1",
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "split": args.split,
        "n_total": len(rows),
        "n_with_inner_wall": n,
        "n_without_inner_wall": len(rows) - n,
        "total_inner_pixels": int(sum(r["inner_area"] for r in rows)),
        "source_csv": str(args.csv),
        "source_csv_sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        "wall_interior_definition": "9x9 all-valid-wall erosion; outside image is non-wall; class 3 after common.read LUT",
        "large_wall": {
            "definition": "highest ceil(n_with_inner/4) wall interior areas among images with a non-empty interior",
            "n": len(large), "trim_quantile": 0.25,
            "threshold_inner_area_px": large_threshold,
            "tie_break": "image name ascending",
            "n_inner_pixels": sum(r["inner_area"] for r in large),
            "images": [r["image"] for r in large],
        },
        "dark_wall": {
            "definition": "lowest ceil(n_with_inner/4) mean grayscale intensities inside wall interior among images with a non-empty interior",
            "grayscale": "cv2.cvtColor(BGR image, cv2.COLOR_BGR2GRAY) then arithmetic mean over interior pixels",
            "n": len(dark), "trim_quantile": 0.25,
            "threshold_gray_mean": dark_threshold,
            "tie_break": "image name ascending",
            "n_inner_pixels": sum(r["inner_area"] for r in dark),
            "images": [r["image"] for r in dark],
        },
        "overlap": {
            "n_large_and_dark": len(large_names & dark_names),
            "images": sorted(large_names & dark_names),
        },
        "ordinary": {
            "definition": "complement of the union of the large-wall and dark-wall lists; includes any image with no wall interior",
            "n": len(ordinary),
            "n_inner_pixels": sum(r["inner_area"] for r in ordinary),
            "images": [r["image"] for r in ordinary],
        },
        "candidate_selection_rule": {
            "reference": "native_2",
            "candidate_names": ["A_w1", "B_beta05_w2", "B_beta1_w2", "B_beta2_w2", "C_aug_w2"],
            "qualification": [
                "candidate inner_error_rate < native_2 inner_error_rate",
                "candidate mIoU >= native_2 mIoU",
                f"candidate boundary_mIoU >= native_2 boundary_mIoU - {BOUNDARY_TOLERANCE}",
            ],
            "boundary_mIoU_tolerance_pp": 100 * BOUNDARY_TOLERANCE,
            "choose": "lowest inner_error_rate among qualified; within 0.01pp of that minimum choose higher mIoU, then simpler change, then name",
            "near_tie_inner_error_rate": NEAR_TIE_INTERIOR_RATE,
            "complexity": [k for k, _ in sorted(COMPLEXITY.items(), key=lambda kv: (kv[1], kv[0]))],
            "fallback": "retain native_2 and separately evaluate the lowest-inner-error candidate as exploratory",
            "selection_only_split": "edge_dev (150 images)",
            "train_split": "edge_train",
            "epoch_fixed_in_advance": 4,
            "single_seed": 42,
        },
    }
    write_json(args.out, protocol)
    print(json.dumps(protocol, ensure_ascii=False, indent=2))
    print("PROTOCOL_LOCKED " + str(args.out))


if __name__ == "__main__":
    main()
