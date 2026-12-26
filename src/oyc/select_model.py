#!/usr/bin/env python3
"""Lock the improved head on edge_dev, before any final-validation candidate run.

Pre-specified decision rule:
  candidate must have lower total wall-interior error rate than native_2,
  full-image mIoU not below native_2, and boundary mIoU no more than 0.10
  percentage points (0.001 absolute) below native_2.
  Among qualified heads choose the lowest wall-interior error rate.  If heads
  are within 0.01 percentage point (0.0001 absolute), choose the higher full
  mIoU, then the simpler change (A=only weight, C=weight+augmentation,
  B=weight+distillation), then the alphabetically earlier name.
  If none qualifies, retain native_2; report the lowest-interior-error
  candidate separately as exploratory comparison.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

ARTIFACTS = ("official", "native_0", "native_2")
COMPLEXITY = {"A_w1": 0, "C_aug_w2": 1, "B_beta05_w2": 2,
              "B_beta1_w2": 2, "B_beta2_w2": 2}
BOUNDARY_TOLERANCE = 0.001       # 0.10 percentage point
NEAR_TIE_INTERIOR_RATE = 0.0001  # 0.01 percentage point


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def evaluate_rule(rows, boundary_tolerance=BOUNDARY_TOLERANCE,
                  near_tie=NEAR_TIE_INTERIOR_RATE):
    """Pure selection function, used by the CLI and unit tests."""
    by = {r["model"]: r for r in rows}
    for required in ARTIFACTS:
        if required not in by:
            raise KeyError(f"missing reference model {required}")
    native2 = by["native_2"]
    base = {k: float(native2[k]) for k in
            ("inner_error_rate", "mIoU", "boundary_mIoU", "thin_boundary_mIoU")}
    candidates = []
    for name, row in by.items():
        if name in ARTIFACTS:
            continue
        m = {k: float(row[k]) for k in
             ("inner_error_rate", "mIoU", "boundary_mIoU", "thin_boundary_mIoU")}
        gates = {
            "lower_inner_error_than_native_2": m["inner_error_rate"] < base["inner_error_rate"],
            "full_mIoU_not_below_native_2": m["mIoU"] >= base["mIoU"],
            "boundary_mIoU_within_0.10pp": m["boundary_mIoU"] >= base["boundary_mIoU"] - boundary_tolerance,
        }
        candidates.append({
            "model": name, **m, "gates": gates, "qualified": all(gates.values()),
            "delta_inner_rate_pp": 100 * (m["inner_error_rate"] - base["inner_error_rate"]),
            "delta_mIoU_pp": 100 * (m["mIoU"] - base["mIoU"]),
            "delta_boundary_mIoU_pp": 100 * (m["boundary_mIoU"] - base["boundary_mIoU"]),
            "complexity": COMPLEXITY.get(name),
        })
    if not candidates:
        raise ValueError("no improved candidates found")
    qualified = [c for c in candidates if c["qualified"]]
    exploratory = None
    if qualified:
        best_rate = min(c["inner_error_rate"] for c in qualified)
        near = [c for c in qualified if c["inner_error_rate"] - best_rate <= near_tie]
        near.sort(key=lambda c: (-c["mIoU"], c["complexity"] if c["complexity"] is not None else 99, c["model"]))
        selected = near[0]["model"]
        reason = ("qualified; selected from qualified heads within 0.01pp of minimum interior "
                  "error by highest full mIoU, then simplest change, then name"
                  if len(near) > 1 else "qualified; unique lowest wall-interior error rate")
    else:
        selected = "native_2"
        exploratory = min(candidates, key=lambda c: (c["inner_error_rate"], c["model"]))["model"]
        reason = "no candidate qualified; retain native_2 and evaluate lowest-interior-error candidate as exploratory"
    models_for_val = list(dict.fromkeys(["official", "native_0", "native_2", selected]))
    if exploratory and exploratory not in models_for_val:
        models_for_val.append(exploratory)
    return {
        "rule": {
            "reference": "native_2",
            "qualification": [
                "candidate inner_error_rate < native_2 inner_error_rate",
                "candidate mIoU >= native_2 mIoU",
                f"candidate boundary_mIoU >= native_2 boundary_mIoU - {boundary_tolerance} (0.10pp)",
            ],
            "selection": "lowest inner_error_rate; exploit near tie <=0.0001 (0.01pp) by mIoU, then complexity A<C<B",
            "fallback": "retain native_2; lowest-inner-error candidate listed as exploratory",
        },
        "thresholds": {"boundary_mIoU_tolerance": boundary_tolerance,
                       "near_tie_inner_error_rate": near_tie},
        "reference_native_2": base,
        "candidates": sorted(candidates, key=lambda c: (-int(c["qualified"]),
                                                         c["inner_error_rate"], c["model"])),
        "qualified_candidates": [c["model"] for c in candidates if c["qualified"]],
        "selected": selected,
        "exploratory": exploratory,
        "models_for_val": models_for_val,
        "reason": reason,
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def _self_test():
    base = dict(model="native_2", inner_error_rate=0.05, mIoU=0.800,
                boundary_mIoU=0.300, thin_boundary_mIoU=0.35)
    art = dict(model="official", inner_error_rate=0.06, mIoU=0.79,
               boundary_mIoU=0.29, thin_boundary_mIoU=0.34)
    n0 = dict(model="native_0", inner_error_rate=0.055, mIoU=0.798,
              boundary_mIoU=0.298, thin_boundary_mIoU=0.345)

    def candidate(name, inner, miou, edge):
        return dict(model=name, inner_error_rate=inner, mIoU=miou,
                    boundary_mIoU=edge, thin_boundary_mIoU=edge)

    out = evaluate_rule([art, n0, base,
                         candidate("A_w1", 0.04, 0.801, 0.299),
                         candidate("B_beta1_w2", 0.038, 0.802, 0.299)])
    assert out["selected"] == "B_beta1_w2"
    assert out["models_for_val"][-1] == "B_beta1_w2"
    # Quantization: 0.00008 higher rate counts as a near tie; higher mIoU wins.
    out = evaluate_rule([art, n0, base,
                         candidate("B_beta1_w2", 0.040, 0.804, 0.300),
                         candidate("A_w1", 0.04008, 0.801, 0.300)])
    assert out["selected"] == "B_beta1_w2"
    # Boundary tolerance is 0.10pp: a 0.11pp fallback is disqualified.
    out = evaluate_rule([art, n0, base,
                         candidate("A_w1", 0.04, 0.801, 0.2989)])
    assert not out["qualified_candidates"] and out["selected"] == "native_2"
    assert out["exploratory"] == "A_w1"
    assert out["models_for_val"] == ["official", "native_0", "native_2", "A_w1"]
    # Any regression in full mIoU is disqualified, even a large interior gain.
    out = evaluate_rule([art, n0, base,
                         candidate("C_aug_w2", 0.01, 0.7999, 0.35)])
    assert out["selected"] == "native_2" and out["exploratory"] == "C_aug_w2"
    print("select_model self-test: PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-eval", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        _self_test()
    if not a.dev_eval:
        return
    if a.out is None:
        ap.error("--out required")
    if a.out.exists():
        raise FileExistsError(f"selection already locked: {a.out}")
    summary_path, image_path = a.dev_eval / "summary.csv", a.dev_eval / "per_image.csv"
    summary = read_csv(summary_path)
    out = evaluate_rule(summary)
    out["locked_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    out["dev_only"] = True
    out["dev_dataset"] = "edge_dev (150 images)"
    # The task permits baseline validation for reproduction and failure-case
    # diagnosis.  Only improved-candidate val evaluation is forbidden pre-lock.
    out["val_evaluated_before_lock"] = True
    out["val_prelock_models"] = ["official", "native_0", "native_2", "provided_native_2"]
    out["val_prelock_purpose"] = "baseline reproduction and failure-case diagnosis only; no improved candidate"
    out["improved_candidate_val_evaluated_before_lock"] = False
    out["evidence"] = {
        "directory": str(a.dev_eval.resolve()),
        "summary_csv_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "per_image_csv_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
    }
    info_path = a.dev_eval / "run_info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text())
        out["evidence"]["run_info_sha256"] = hashlib.sha256(info_path.read_bytes()).hexdigest()
        out["candidate_weights"] = {
            m: {"path": v["path"], "sha256": v["sha256"]}
            for m, v in info.get("models", {}).items() if m not in ARTIFACTS
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("SELECT_DONE " + out["selected"])


if __name__ == "__main__":
    main()
