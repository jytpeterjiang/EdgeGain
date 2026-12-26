#!/usr/bin/env python3
"""Cross-check the user-supplied legacy edge_primary head against five_ids.json.

This is a post-report supplement.  It does not modify the frozen selection or
the original five_ids.json; it writes a separate read-only reconciliation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-dir", type=Path, required=True)
    ap.add_argument("--five-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    top5_path = a.legacy_dir / "top5.json"
    top5 = json.loads(top5_path.read_text(encoding="utf-8"))
    per_image_path = a.legacy_dir / "per_image.csv"
    summary_path = a.legacy_dir / "summary.csv"
    rows = read_csv(per_image_path)
    legacy = {r["image"]: r for r in rows if r["model"] == "legacy_edge_primary"}
    official = {r["image"]: r for r in rows if r["model"] == "official"}
    summary = {r["model"]: r for r in read_csv(summary_path)}
    frozen = json.loads(a.five_json.read_text(encoding="utf-8"))
    current_images = list(frozen["reconstructed"]["images"])
    legacy_images = [e["image"] for e in top5["entries"]]

    fields = [
        "rank", "image", "city", "inner_area",
        "official_inner_errors", "legacy_inner_errors",
        "legacy_inner_error_rate_pct", "new_wrong_vs_official",
        "fixed_vs_official", "net_new_wrong_vs_official",
        "top1_class", "top1_count", "top2_class", "top2_count",
        "top3_class", "top3_count",
    ]
    out_rows = []
    for e in top5["entries"]:
        r = legacy[e["image"]]
        o = official[e["image"]]
        out_rows.append({
            "rank": e["rank"],
            "image": e["image"],
            "city": r["city"],
            "inner_area": e["inner_area"],
            "official_inner_errors": e["base_inner_errors"],
            "legacy_inner_errors": e["model_inner_errors"],
            "legacy_inner_error_rate_pct": f"{100 * float(r['inner_error_rate']):.4f}",
            "new_wrong_vs_official": r["new_wrong_vs_official"],
            "fixed_vs_official": r["fixed_vs_official"],
            "net_new_wrong_vs_official": r["net_new_wrong_vs_official"],
            "top1_class": r["top1_class"],
            "top1_count": r["top1_count"],
            "top2_class": r["top2_class"],
            "top2_count": r["top2_count"],
            "top3_class": r["top3_class"],
            "top3_count": r["top3_count"],
        })
    with (a.out_dir / "legacy_top5.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)

    all_legacy = list(legacy.values())
    total_net = sum(int(r["net_new_wrong_vs_official"]) for r in all_legacy)
    positive = [int(r["net_new_wrong_vs_official"]) for r in all_legacy
                if int(r["net_new_wrong_vs_official"]) > 0]
    total_new = sum(int(r["new_wrong_vs_official"]) for r in all_legacy)
    total_fixed = sum(int(r["fixed_vs_official"]) for r in all_legacy)
    top_net = sum(e["net_new_wrong"] for e in top5["entries"])
    top_new = sum(int(legacy[e["image"]]["new_wrong_vs_official"]) for e in top5["entries"])
    top_fixed = sum(int(legacy[e["image"]]["fixed_vs_official"]) for e in top5["entries"])
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "post-report supplementary check; does not change locked selection or final val",
        "legacy_eval_name": "legacy_edge_primary_val",
        "split": "val",
        "n_images": len(legacy),
        "model": "legacy_edge_primary",
        "baseline": "official",
        "legacy_weight_sha256": top5.get("model_weight_sha256"),
        "official_weight_sha256": top5.get("base_weight_sha256"),
        "legacy_top5_images": legacy_images,
        "reconstructed_top5_images": current_images,
        "same_image_set": set(legacy_images) == set(current_images),
        "same_order": legacy_images == current_images,
        "legacy_top5_sum_net_new_wrong": top_net,
        "legacy_top5_sum_new_wrong": top_new,
        "legacy_top5_sum_fixed": top_fixed,
        "legacy_all_images_net_new_wrong": total_net,
        "legacy_positive_images": len(positive),
        "legacy_positive_sum_net_new_wrong": sum(positive),
        "legacy_top5_share_of_total_percent": 100 * top_net / total_net,
        "legacy_top5_share_of_positive_percent": 100 * top_net / sum(positive),
        "legacy_new_wrong_all": total_new,
        "legacy_fixed_all": total_fixed,
        "legacy_summary": summary["legacy_edge_primary"],
        "official_summary": summary["official"],
        "sources": {
            "top5.json": sha256(top5_path),
            "per_image.csv": sha256(per_image_path),
            "summary.csv": sha256(summary_path),
            "five_ids.json": sha256(a.five_json),
        },
        "interpretation": (
            "The legacy edge_primary checkpoint, evaluated by the same locked evaluator "
            "and ranking rule, returns the same five-image set as the reconstructed "
            "current-baseline top five. Positions 4 and 5 are interchanged."
        ),
    }
    assert payload["same_image_set"]
    (a.out_dir / "legacy_five_verification.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("legacy verification: PASS")
    print(json.dumps({k: payload[k] for k in (
        "legacy_top5_images", "same_image_set", "same_order",
        "legacy_top5_sum_net_new_wrong", "legacy_top5_share_of_total_percent",
        "legacy_top5_share_of_positive_percent")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
