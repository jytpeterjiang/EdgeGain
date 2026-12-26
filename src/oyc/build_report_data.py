#!/usr/bin/env python3
"""Assemble the final validation deliverables from the locked evaluator outputs.

This script only reads completed evaluation directories.  The five-image list
is reconstructed after baseline diagnosis from native_2 minus official; it is
never used to select or train a model.  Candidate selection itself is locked
separately by select_model.py using edge_dev only.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

from diagnose_wall import rank_reconstructed

ROLE_ORDER = ("official", "native_0", "native_2")
REFERENCE = "native_2"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    if not rows:
        raise ValueError(f"no rows for {path}")
    if fields is None:
        fields = list(rows[0])
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: ("" if r.get(k) is None else r.get(k)) for k in fields}
                    for r in rows)


def fnum(x):
    return None if x in (None, "") else float(x)


def inum(x):
    return 0 if x in (None, "") else int(float(x))


def mean_percent(a, b):
    return 100.0 * a / b if b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--final-val", type=Path, required=True)
    ap.add_argument("--val-groups", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    selection = json.loads(a.selection.read_text(encoding="utf-8"))
    groups = json.loads(a.val_groups.read_text(encoding="utf-8"))

    base_rows = read_csv(a.baseline / "summary.csv")
    val_rows = read_csv(a.final_val / "summary.csv")
    base_by = {r["model"]: r for r in base_rows}
    val_by = {r["model"]: r for r in val_rows}
    models = list(selection["models_for_val"])
    for name in ("official", "native_0", "native_2"):
        if name not in models:
            models.insert(0, name)
    # A user-provided historical head is kept separate from the selected model
    # and from the selection candidate list.
    for name in ("provided_native_2",):
        if name in base_by and name not in models:
            models.append(name)
    # Preserve order but remove duplicates.
    models = list(dict.fromkeys(models))
    missing = [m for m in models if m not in (val_by if m != "provided_native_2" else base_by)]
    if missing:
        raise KeyError(f"models missing from final validation outputs: {missing}")
    official_base = {r["image"]: r for r in read_csv(a.baseline / "per_image.csv")
                     if r["model"] == "official"}

    def role(name):
        if name in ROLE_ORDER:
            return "reference" if name == REFERENCE else "baseline"
        if name == selection["selected"]:
            return "selected"
        if name == selection.get("exploratory"):
            return "exploratory"
        if name == "provided_native_2":
            return "archival_user_supplied"
        return "other"

    selected_rows = []
    for name in models:
        src = base_by[name] if name == "provided_native_2" else val_by[name]
        row = dict(src)
        row["role"] = role(name)
        row["is_selected"] = str(name == selection["selected"]).lower()
        selected_rows.append(row)
    write_csv(a.out / "summary.csv", selected_rows,
              ["role", "is_selected"] + [k for k in val_rows[0] if k != "n_images"] +
              ["n_images"])

    # Per-image rows: use the final validation run for every model, plus the
    # separately preserved user-provided archival head.  Their common image set
    # is verified below before any aggregation.
    all_pi = {}
    for name in models:
        src = base_by[name] if name == "provided_native_2" else val_by[name]
        path = (a.baseline if name == "provided_native_2" else a.final_val) / "per_image.csv"
        all_pi[name] = {r["image"]: r for r in read_csv(path) if r["model"] == name}
    images = set(all_pi[models[0]])
    if len(images) != 500:
        raise AssertionError(f"final validation must contain all 500 images: {len(images)}")
    for name in models:
        if set(all_pi[name]) != images:
            raise AssertionError(f"image mismatch for {name}")
    # The native_2 baseline must be the same image-wise evaluation, no matter
    # which directory the selected candidate was evaluated in.
    if set(all_pi[REFERENCE]) != set(official_base):
        raise AssertionError("native_2 and official baseline image sets differ")

    ranked_primary = rank_reconstructed(
        [r for name in (REFERENCE, "official") for r in all_pi[name].values()],
        REFERENCE, "official", split="val", top=5)
    ranked_n0 = rank_reconstructed(
        [r for name in (REFERENCE, "native_0") for r in all_pi[name].values()],
        REFERENCE, "native_0", split="val", top=5)
    five = [r["image"] for r in ranked_primary]
    five_n0 = [r["image"] for r in ranked_n0]

    # Enrich per-image rows with fixed group membership and comparisons
    # relative to native_2 for report tables.  The raw evaluator columns stay.
    groups_json = groups
    large = set(groups_json["large_wall"]["images"])
    dark = set(groups_json["dark_wall"]["images"])
    ordinary = set(groups_json["ordinary"]["images"])
    five_set = set(five)
    for name in models:
        for image, row in all_pi[name].items():
            row["model"] = name
            row["role"] = role(name)
            row["group_five_reconstructed"] = str(image in five_set).lower()
            row["group_large_wall"] = str(image in large).lower()
            row["group_dark_wall"] = str(image in dark).lower()
            row["group_ordinary"] = str(image in ordinary).lower()
            row["net_inner_errors_vs_native_2"] = (
                int(row["inner_errors"]) - int(all_pi[REFERENCE][image]["inner_errors"]))
    pi_rows = [r for name in models for _, r in sorted(all_pi[name].items())]
    pi_fields = list(dict.fromkeys(["role"] + list(pi_rows[0])))
    write_csv(a.out / "per_image.csv", pi_rows, pi_fields)

    # All 19-class IoUs (full-resolution and fixed-boundary) for the final
    # validation models.  Use the final evaluation directory for baseline
    # models there, and the baseline directory for the archival head.
    pc_all = {}
    for name in models:
        src = base_by[name] if name == "provided_native_2" else val_by[name]
        path = (a.baseline if name == "provided_native_2" else a.final_val) / "per_class.csv"
        pc_all[name] = [r for r in read_csv(path) if r["model"] == name]
    pc_rows = []
    for name in models:
        for row in pc_all[name]:
            row = dict(row)
            row["role"] = role(name)
            pc_rows.append(row)
    write_csv(a.out / "per_class.csv", pc_rows,
              ["role"] + [k for k in read_csv(a.final_val / "per_class.csv")[0] if k != "role"])

    group_boundaries = {
        "all": ("全部 500 张", set(images)),
        "five": ("oyc 重建五图", five_set),
        "rest": ("其余 495 张", set(images) - five_set),
        "large_wall": ("大墙组", large),
        "dark_wall": ("暗墙组", dark),
        "ordinary": ("普通场景(大/暗补集)", ordinary),
        "large_dark_overlap": ("大墙且暗墙", large & dark),
    }
    group_rows = []
    for gkey, (glabel, gset) in group_boundaries.items():
        if not gset:
            continue
        for name in models:
            rows = [all_pi[name][im] for im in sorted(gset)]
            refrows = [all_pi[REFERENCE][im] for im in sorted(gset)]
            inner_area = sum(int(r["inner_area"]) for r in rows)
            inner_errors = sum(int(r["inner_errors"]) for r in rows)
            outer_area = sum(int(r["outer_area"]) for r in rows)
            outer_errors = sum(int(r["outer_errors"]) for r in rows)
            wall_fp = sum(int(r["wall_fp"]) for r in rows)
            n_with_inner = sum(int(r["inner_area"]) > 0 for r in rows)
            delta = [int(r["inner_errors"]) - int(rr["inner_errors"])
                     for r, rr in zip(rows, refrows) if int(r["inner_area"]) > 0]
            group_rows.append({
                "group": gkey, "description": glabel, "model": name, "role": role(name),
                "n_images": len(rows), "n_with_inner": n_with_inner,
                "inner_area": inner_area, "inner_errors": inner_errors,
                "inner_error_rate": inner_errors / inner_area if inner_area else None,
                "inner_error_rate_pct": mean_percent(inner_errors, inner_area),
                "outer_area": outer_area, "outer_errors": outer_errors,
                "outer_error_rate": outer_errors / outer_area if outer_area else None,
                "outer_error_rate_pct": mean_percent(outer_errors, outer_area),
                "wall_fp": wall_fp,
                "wall_fp_per_1000_inner": 1000 * wall_fp / inner_area if inner_area else None,
                "vs_official_new_wrong": sum(inum(r["new_wrong_vs_official"]) for r in rows),
                "vs_official_fixed": sum(inum(r["fixed_vs_official"]) for r in rows),
                "vs_native_2_new_wrong": sum(inum(r["new_wrong_vs_native_2"]) for r in rows),
                "vs_native_2_fixed": sum(inum(r["fixed_vs_native_2"]) for r in rows),
                "vs_native_2_net_new_wrong": sum(delta),
                "n_improved_vs_native_2": sum(d < 0 for d in delta),
                "n_degraded_vs_native_2": sum(d > 0 for d in delta),
                "n_tied_vs_native_2": sum(d == 0 for d in delta),
            })
    write_csv(a.out / "group_summary.csv", group_rows,
              list(group_rows[0]))

    five_rows = []
    rank_by = {r["image"]: r["rank"] for r in ranked_primary}
    for image in five:
        for name in models:
            r = all_pi[name][image]
            five_rows.append({
                "rank": rank_by[image], "image": image, "city": r["city"], "model": name,
                "role": role(name), "inner_area": r["inner_area"],
                "inner_errors": r["inner_errors"], "inner_error_rate_pct": meansafe(r),
                "outer_area": r["outer_area"], "outer_errors": r["outer_errors"],
                "outer_error_rate_pct": parse_or_blank(r["outer_error_rate"]),
                "wall_fp": r["wall_fp"],
                "delta_inner_errors_vs_official": int(r["inner_errors"]) - int(all_pi["official"][image]["inner_errors"]),
                "delta_inner_errors_vs_native_2": int(r["inner_errors"]) - int(all_pi[REFERENCE][image]["inner_errors"]),
                "new_wrong_vs_official": r["new_wrong_vs_official"],
                "fixed_vs_official": r["fixed_vs_official"],
                "new_wrong_vs_native_2": r["new_wrong_vs_native_2"],
                "fixed_vs_native_2": r["fixed_vs_native_2"],
                "inner_neighbour_change": r["inner_neighbour_change"],
                "top1_class": r["top1_class"], "top1_count": r["top1_count"],
                "top2_class": r["top2_class"], "top2_count": r["top2_count"],
                "top3_class": r["top3_class"], "top3_count": r["top3_count"],
            })
    write_csv(a.out / "five_per_image.csv", five_rows, list(five_rows[0]))

    def weight_info(name):
        ri = json.loads((a.baseline / "run_info.json").read_text())
        return {"path": ri["models"][name]["path"], "sha256": ri["models"][name]["sha256"]}

    # Total positive and signed net changes for transparency about the share.
    base_errors = sum(int(r["inner_errors"]) for r in all_pi[REFERENCE].values())
    off_errors = sum(int(r["inner_errors"]) for r in all_pi["official"].values())
    signed_total = base_errors - off_errors
    pos_total = sum(max(0, int(r["inner_errors"]) - int(all_pi["official"][r["image"]]["inner_errors"]))
                    for r in all_pi[REFERENCE].values())
    five_net = sum(int(x["net_new_wrong"]) for x in ranked_primary)
    five_json = {
        "split": "val", "n_total": 500,
        "wall_interior_definition": groups_json["wall_interior_definition"],
        "selection_status": "post-hoc validation diagnosis, never used for training or model selection",
        "old_list_available": False,
        "old_list_note": ("旧名单/旧逐图表未随工作区材料提供，检索仓库后也未找到；文档中的旧报告数字仅作历史"
                          "引用，不能补猜其余四张图名。"),
        "legacy_document_values": {
            "wall_inner_net_increase": 167480,
            "worst_five_net_increase_sum": 167138,
            "worst_five_share_percent": 99.8,
            "lindau_000047_000019_net_increase": 118090,
        },
        "reconstructed": {
            "name": "oyc 重建五图", "model": REFERENCE, "baseline": "official",
            "ranking_rule": "inner_area>0 and positive net_new_wrong, order (-net, image name)",
            "weights": {"model": weight_info(REFERENCE), "baseline": weight_info("official")},
            "images": five, "n": len(five), "entries": ranked_primary,
            "fast_share": {
                "five_net_sum": five_net,
                "signed_total_all_500": signed_total,
                "positive_total_all_500": pos_total,
                "share_of_signed_percent": 100 * five_net / signed_total if signed_total else None,
                "share_of_positive_percent": 100 * five_net / pos_total if pos_total else None,
            },
            "total_net_new_wrong_all_500": signed_total,
        },
        "native2_minus_native0": {
            "name": "仅增边权重效应（native_2 − native_0）", "model": REFERENCE,
            "baseline": "native_0", "ranking_rule": "same", "images": five_n0,
            "entries": ranked_n0, "n_positive": len(ranked_n0),
            "total_net_new_wrong_all_500": (
                sum(int(r["inner_errors"]) for r in all_pi[REFERENCE].values()) -
                sum(int(r["inner_errors"]) for r in all_pi["native_0"].values())),
        },
        "evidence": {
            "baseline_eval": str(a.baseline.resolve()),
            "final_val_eval": str(a.final_val.resolve()),
        },
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (a.out / "five_ids.json").write_text(json.dumps(five_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (a.out / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Compact facts file for the report writer / manual narrative.
    stats = {name: {
        "mIoU": float(val_by.get(name, base_by.get(name))["mIoU"]),
        "boundary_mIoU": float(val_by.get(name, base_by.get(name))["boundary_mIoU"]),
        "thin_mIoU": float(val_by.get(name, base_by.get(name))["thin_mIoU"]),
        "thin_boundary_mIoU": float(val_by.get(name, base_by.get(name))["thin_boundary_mIoU"]),
        "wall_iou": float(val_by.get(name, base_by.get(name))["wall_iou"]),
    } for name in models}
    (a.out / "final_metrics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("REPORT_DATA_DONE", a.out)
    print(json.dumps({"models": models, "five": five, "five_n0": five_n0,
                      "selected": selection["selected"], "exploratory": selection.get("exploratory")},
                     ensure_ascii=False, indent=2))


def meansafe(r):
    return 100.0 * int(r["inner_errors"]) / int(r["inner_area"]) if int(r["inner_area"]) else None


def parse_or_blank(s):
    return 100.0 * float(s) if s not in (None, "") else None


if __name__ == "__main__":
    main()
