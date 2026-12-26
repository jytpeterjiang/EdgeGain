#!/usr/bin/env python3
"""Wall-specific diagnostics and the frozen, post-hoc five-image ranking.

Wall = Cityscapes class 3 (after the LUT in common.read).  The interior is
defined without looking at any prediction: a label pixel is interior iff its
entire 9x9 neighbourhood is valid wall.  The remaining valid wall pixels form
the outer wall ring.  This includes the outer image border, which acts as
non-wall for the erosion.

The ranking implemented by ``rank_reconstructed`` is deliberately post-hoc:
images are selected on a named validation split using a named baseline pair
(normally native_2 - official), never on training data.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

CLASSES = (
    "road,sidewalk,building,wall,fence,pole,traffic light,traffic sign,"
    "vegetation,terrain,sky,person,rider,car,truck,bus,train,motorcycle,bicycle"
).split(",")
WALL = 3
KERNEL_SIZE = 9


def wall_masks(gt: np.ndarray):
    """Return (interior, outer_ring, valid_wall) boolean masks.

    gt uses 255 for ignore.  cv2.erode has a zero border, so labels outside
    the image can never make a border pixel interior.
    """
    gt = np.asarray(gt)
    if gt.ndim != 2:
        raise ValueError(f"expected a 2-D label map, got {gt.shape}")
    valid_wall = (gt != 255) & (gt == WALL)
    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
    interior = cv2.erode(valid_wall.astype(np.uint8), kernel,
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    return interior, valid_wall & ~interior, valid_wall


def neighbour_change_density(labels: np.ndarray, region: np.ndarray) -> float | None:
    """Adjacent-pair label change rate strictly inside ``region``.

    This is a cheap proxy for prediction texture/fragmentation inside a wall.
    Both pixels of a pair must be interior, so the wall ring cannot contribute.
    """
    pairs = 0
    changes = 0
    for a, b, both in (
        (labels[:-1, :], labels[1:, :], region[:-1, :] & region[1:, :]),
        (labels[:, :-1], labels[:, 1:], region[:, :-1] & region[:, 1:]),
    ):
        pairs += int(both.sum())
        changes += int((both & (a != b)).sum())
    return float(changes / pairs) if pairs else None


def wall_stats(gt: np.ndarray, pred: np.ndarray, baseline: np.ndarray | None = None) -> dict:
    """Compute all wall diagnostics for one prediction.

    ``net = new_wrong - fixed``; all counts below are measured inside the
    frozen interior.  A positive net is a wall-specific regression, not a
    claim about other classes.
    """
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    inner, outer, _ = wall_masks(gt)
    if pred.shape != gt.shape:
        raise ValueError(f"pred shape {pred.shape} != gt shape {gt.shape}")
    inner_area = int(inner.sum())
    inner_err = inner & (pred != WALL)
    inner_errors = int(inner_err.sum())
    outer_area = int(outer.sum())
    outer_errors = int((outer & (pred != WALL)).sum())
    # Wall false positives are outside the true wall class altogether:
    # valid non-wall pixels that the model predicts as wall. Ignore (255) is
    # excluded. This is separate from errors on the true-wall outer ring.
    wall_fp = int(((gt != 255) & (gt != WALL) & (pred == WALL)).sum())

    out = {
        "wall_pixels": int((gt == WALL).sum()),
        "inner_area": inner_area,
        "inner_errors": inner_errors,
        "inner_error_rate": (inner_errors / inner_area) if inner_area else None,
        "outer_area": outer_area,
        "outer_errors": outer_errors,
        "outer_error_rate": (outer_errors / outer_area) if outer_area else None,
        "wall_fp": wall_fp,
        "inner_neighbour_change": neighbour_change_density(pred, inner),
    }
    for rank in range(1, 4):
        out[f"top{rank}_class"] = None
        out[f"top{rank}_count"] = None
    if inner_area:
        counts = np.bincount(pred[inner_err].astype(np.int64), minlength=19)
        order = sorted(range(19), key=lambda k: (-int(counts[k]), k))
        for rank, k in enumerate(order[:3], 1):
            out[f"top{rank}_class"] = CLASSES[k]
            out[f"top{rank}_count"] = int(counts[k])

    if baseline is not None:
        baseline = np.asarray(baseline)
        if baseline.shape != gt.shape:
            raise ValueError("baseline shape does not match gt")
        new_wrong = inner & (baseline == WALL) & (pred != WALL)
        fixed = inner & (baseline != WALL) & (pred == WALL)
        out.update(
            new_wrong=int(new_wrong.sum()),
            fixed=int(fixed.sum()),
            net_new_wrong=int(new_wrong.sum() - fixed.sum()),
            baseline_inner_errors=int((inner & (baseline != WALL)).sum()),
        )
    return out


def rank_reconstructed(rows: Iterable[dict], model: str, base: str,
                       split: str = "val", top: int = 5) -> list[dict]:
    """Rank positive net wall regressions for model minus base.

    Only images with a non-empty frozen wall interior and positive net are
    eligible.  Order is (-net_new_wrong, image name), fixed before scoring.
    """
    by_model: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row["split"] != split:
            continue
        by_model.setdefault(row["model"], {})[row["image"]] = row
    if model not in by_model or base not in by_model:
        raise KeyError(f"models not present in {split}: {model}, {base}")
    if by_model[model].keys() != by_model[base].keys():
        raise ValueError("model and base have different image sets")
    ranked = []
    for image, row in by_model[model].items():
        area = int(row["inner_area"])
        if area <= 0:
            continue
        net = int(row["inner_errors"]) - int(by_model[base][image]["inner_errors"])
        if net > 0:
            ranked.append({
                "image": image,
                "inner_area": area,
                "model_inner_errors": int(row["inner_errors"]),
                "base_inner_errors": int(by_model[base][image]["inner_errors"]),
                "net_new_wrong": net,
            })
    ranked.sort(key=lambda x: (-x["net_new_wrong"], x["image"]))
    for i, entry in enumerate(ranked[:top], 1):
        entry["rank"] = i
    return ranked[:top]


def _self_test() -> None:
    # No wall: all rates must be missing, not silently zero.
    gt = np.zeros((24, 32), np.uint8)
    s = wall_stats(gt, gt.copy())
    assert s["inner_area"] == 0 and s["inner_error_rate"] is None
    assert s["outer_area"] == 0 and s["outer_error_rate"] is None

    # A simple all-wall rectangle; compare to a direct 9x9 erosion.
    gt = np.zeros((30, 40), np.uint8)
    gt[3:23, 5:35] = WALL
    base = gt.copy()
    base[3:27, 5:35] = 0
    s = wall_stats(gt, base.copy(), gt.copy())
    valid = gt == WALL
    expected = valid.copy()
    for y in range(valid.shape[0]):
        for x in range(valid.shape[1]):
            # Slices reaching outside the image must count as non-wall, even
            # though Python's out-of-range slice would be empty (and .all()
            # would return True on an empty array).
            expected[y, x] = (valid[y, x] and 0 <= y - 4 and y + 5 <= valid.shape[0]
                              and 0 <= x - 4 and x + 5 <= valid.shape[1]
                              and valid[y-4:y+5, x-4:x+5].all())
    assert s["inner_area"] == int(expected.sum()) == (20 - 8) * (30 - 8)
    assert s["inner_errors"] == s["inner_area"]
    assert s["outer_area"] == int((valid & ~expected).sum())
    assert s["outer_errors"] == s["outer_area"] and s["wall_fp"] == 0
    assert s["new_wrong"] == s["inner_area"] and s["fixed"] == 0
    assert s["top1_class"] == "road"

    # Ignore holes shrink the interior (and outside-image is always non-wall).
    hole = gt.copy()
    hole[12, 15] = 255
    hi, ho, hv = wall_masks(hole)
    assert not hi[12, 15] and not hv[12, 15]
    assert not hi[12, 18] and not hi[16, 15]
    assert hi.sum() < expected.sum() and (ho & ~hv).sum() == 0

    # Perfect prediction: no errors at all.
    perfect = wall_stats(gt, gt.copy())
    assert perfect["inner_errors"] == perfect["outer_errors"] == perfect["wall_fp"] == 0

    # A valid non-wall pixel predicted as wall is a wall false positive; an
    # ignore pixel predicted as wall is not counted in the valid region.
    fp = base.copy()
    fp[0, 0] = WALL
    assert wall_stats(gt, fp)["wall_fp"] == 1
    gt_ignore = gt.copy()
    gt_ignore[0, 0] = 255
    assert wall_stats(gt_ignore, fp)["wall_fp"] == 0

    # Cancellation: one correction and one equally sized new error => net zero.
    new = gt.copy()
    new[9, 9] = 0
    new[11, 11] = 0
    official = gt.copy()
    official[9, 9] = 0
    official[10, 10] = 0
    canc = wall_stats(gt, new, official)
    assert canc["inner_errors"] == canc["baseline_inner_errors"] == 2
    assert canc["new_wrong"] == 1 and canc["fixed"] == 1 and canc["net_new_wrong"] == 0

    # The net identity and five+rest restoration hold on synthetic rows.
    rows = []
    rng = np.random.default_rng(7)
    for name in ["z", "a", "m", "b", "q"]:
        n = int(rng.integers(0, 7))
        rows.append(dict(split="val", model="new", image=name, inner_area=100,
                         inner_errors=n + 5))
        rows.append(dict(split="val", model="base", image=name, inner_area=100,
                         inner_errors=n + 1))
    ranked = rank_reconstructed(rows, "new", "base", top=5)
    assert len(ranked) == 5
    assert [r["image"] for r in ranked[:2]] == ["a", "b"]  # tie broken by name
    assert sum(r["net_new_wrong"] for r in ranked) == (
        sum(r["inner_errors"] for r in rows if r["model"] == "new") -
        sum(r["inner_errors"] for r in rows if r["model"] == "base"))
    assert sum(r["net_new_wrong"] for r in ranked[:1]) + sum(
        r["net_new_wrong"] for r in ranked[1:]) == sum(r["net_new_wrong"] for r in ranked)

    # Neighbour density is bounded and non-zero for a checkerboard interior.
    inner, _, _ = wall_masks(gt)
    label = np.zeros_like(gt)
    label[5::2, 7::2] = 1
    d = neighbour_change_density(label, inner)
    assert d is not None and 0 <= d <= 1 and d > 0
    print("diagnose_wall self-test: PASS (9 checks)")


def _load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--rank-csv", type=Path)
    ap.add_argument("--model", default="native_2")
    ap.add_argument("--base", default="official")
    ap.add_argument("--split", default="val")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--run-info", type=Path,
                    help="optional eval run_info.json for weight hashes")
    a = ap.parse_args()
    if a.self_test:
        _self_test()
    if not a.rank_csv:
        return
    if a.out is None:
        ap.error("--out is required with --rank-csv")
    rows = _load_rows(a.rank_csv)
    entries = rank_reconstructed(rows, a.model, a.base, a.split, a.top)
    payload = {
        "name": f"{a.split} {a.model} minus {a.base} reconstructed top-{a.top}",
        "split": a.split,
        "model": a.model,
        "base": a.base,
        "ranking_rule": "net_new_wrong = model.inner_errors - base.inner_errors; "
                        "inner_area>0 and net>0; sort (-net_new_wrong, image)",
        "inner_definition": "9x9 all-valid-wall erosion; zero outside image; ignore!=wall",
        "source_csv": str(a.rank_csv),
        "entries": entries,
        "full_ranked_count": len(rank_reconstructed(rows, a.model, a.base, a.split, 1000000)),
    }
    import hashlib
    payload["source_csv_sha256"] = hashlib.sha256(a.rank_csv.read_bytes()).hexdigest()
    if a.run_info and a.run_info.is_file():
        info = json.loads(a.run_info.read_text())
        payload["model_weight_sha256"] = info.get("models", {}).get(a.model, {}).get("sha256")
        payload["base_weight_sha256"] = info.get("models", {}).get(a.base, {}).get("sha256")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
