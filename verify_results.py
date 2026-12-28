"""Recompute published EdgeGain metrics from the archived tables, offline.

Run with Python 3.10+ from any working directory. The optional argument points
to a different submission root. No model is executed or deserialized.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from urllib.parse import urlsplit


METHODS = ("E0", "E1", "E2_full", "G3_full", "B_full")
MLP_SHA256 = "e8ba3fcaaf26417f6d911be3d84cc4c78b3d4e7b0c060a3df8872e4c1b3b31b2"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def compare(row, **values):
    """Allow floating-point rounding when comparing pooled metrics."""
    name = row.get("method", row.get("model"))
    for key, value in values.items():
        require(math.isclose(value, float(row[key]), rel_tol=1e-8, abs_tol=1e-9),
                f"{name} {key} expected {row[key]}, computed {value}")


def artifacts(root):
    training = root / "output/training"
    final = read_json(training / "final/config.json")
    expected = {
        "PIDNet_S_Cityscapes_val.pt": final["pid_hash"],
        "native_2_ep4.pt": final["edge_hash"],
        "final/epoch4.pt": MLP_SHA256,
    }
    for name in ("B", "G3"):
        expected[f"{name}/gain.joblib"] = read_json(training / name / "config.json")["gain_hash"]
    for filename, digest in expected.items():
        sha = hashlib.sha256()
        with (root / "model_weights" / filename).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
        require(sha.hexdigest() == digest, f"Weight hash mismatch for {filename}")

    splits = root / "src/splits"
    edge = read_json(splits / "edge_splits.json")
    train = {Path(p).stem for p in edge["edge_train"]}
    dev = {Path(p).stem for p in edge["edge_dev"]}
    val = [Path(p).stem for p in read_json(splits / "splits.json")["val"]]
    require(len(train) == len(edge["edge_train"]) == 2825, "Training split")
    require(len(dev) == len(edge["edge_dev"]) == 150, "Development split")
    require(len(val) == len(set(val)) == 500, "Validation split")
    require(len(train | dev | set(val)) == 3475, "Overlapping data splits")

    folds = read_json(training / "folds.json")["folds"]
    require(len(folds) == 5 and all(len(f) == 565 for f in folds), "Fold sizes")
    require({im for f in folds for im in f} == train == set(final["images"]), "Fold coverage")
    # The same city and sequence must never occur in two different folds.
    groups = [{tuple(im.split("_")[:2]) for im in fold} for fold in folds]
    require(len(set.union(*groups)) == sum(map(len, groups)) == 1830, "Sequence overlap")
    print("PASS  Five weight files and five sequence-disjoint folds")
    return val


def main_table(root, names):
    folder = root / "output/val500"
    counts = read_json(folder / "counts.json")
    records = defaultdict(list)
    for row in read_csv(folder / "per_image.csv"):
        records[row["method"]].append(row)
    summary = {r["method"]: r for r in read_csv(folder / "summary.csv")}
    print("\nTable 1 and Figure 1   IoU and rates in percent")
    print("Method        mIoU  B-mIoU   Thin B   Points    Valid  Band hit   Median ms   Band net")
    for name in METHODS:
        data, rows = counts[name], records[name]
        require([r["image"] for r in rows] == names, f"{name} image order")
        require(len(data) == len(names) and all(len(x) == 81 for x in data), f"{name} counts")
        fields = ("selected", "selected_valid", "changed_valid", "fixed", "damaged")
        for row, vector in zip(rows, data):
            require([int(row[k]) for k in fields] == vector[:5], f"{name} {row['image']} counts")
            require(0 <= vector[0] <= 2048, f"{name} point budget")

        # Pool pixels first. The five counters precede four vectors of 19 classes.
        total = [sum(column) for column in zip(*data)]

        def iou(start, classes):
            return mean(total[i] / total[i + 19] for i in range(start, start + classes)
                        if total[i + 19])

        full, boundary, thin = iou(5, 19), iou(43, 19), iou(48, 3)
        fixed = sum(int(r["edge_fixed"]) for r in rows)
        damaged = sum(int(r["edge_damaged"]) for r in rows)
        hits = sum(int(r["selected_edge"]) for r in rows)
        ms = median(float(r["ms"]) for r in rows)
        selected, valid = total[:2]
        points = selected / len(rows)
        compare(summary[name], mIoU=full, boundary_mIoU=boundary, thin_boundary_mIoU=thin,
                selected=selected, selected_valid=valid, selected_edge=hits, avg_k=points,
                edge_fixed=fixed, edge_damaged=damaged, edge_net=fixed - damaged, median_ms=ms)
        valid_pct = band_pct = "-"
        if selected:
            compare(summary[name], edge_hit=hits / selected)
            valid_pct = f"{100 * valid / selected:.2f}"
            band_pct = f"{100 * hits / selected:.2f}"
        print(f"{name:<10} {100*full:7.3f} {100*boundary:7.3f} {100*thin:8.3f} {points:8.1f}"
              f" {valid_pct:>8} {band_pct:>9} {ms:11.2f} {fixed-damaged:10,d}")


def contours(root, names):
    folder = root / "output/contours"
    summary = {r["model"]: r for r in read_csv(folder / "summary.csv") if r["group"] == "500"}
    models = ("E0", "E1", "B_full")
    grouped = {m: defaultdict(list) for m in models}
    for row in read_csv(folder / "per_image_class.csv"):
        if row["model"] in grouped:
            grouped[row["model"]][row["category"]].append(row)

    print("\nTable 2   Contour scores in percent, ASSD in pixels")
    print("Method     Precision   Recall    BF1@3     ASSD   Pairs")
    for model, classes in grouped.items():
        require(len(classes) == 19, f"{model} contour classes")
        precision, recall, f1, distance = [], [], [], []
        pairs = 0
        for label, rows in classes.items():
            require(len(rows) == 500 and {r["image"] for r in rows} == set(names),
                    f"{model} {label} contour coverage")

            def total(key):
                return sum(int(r[key]) for r in rows)

            p, r = total("p3") / total("p"), total("g3") / total("g")
            precision.append(100 * p)
            recall.append(100 * r)
            f1.append(200 * p * r / (p + r) if p + r else 0)
            # Only ASSD uses shared support for E0 and EdgeGain. E1 uses its own
            # image-class pairs with both predicted and annotated contours.
            valid = [a for a in rows if int(a["p"]) and int(a["g"])
                     and (model == "E1" or a["shared"] == "1")]
            pairs += len(valid)
            distance.append(sum(float(a["distance_sum"]) for a in valid)
                            / sum(int(a["p"]) + int(a["g"]) for a in valid))

        # Average the class F1 scores after computing each harmonic mean.
        pr, rec, bf, assd = map(mean, (precision, recall, f1, distance))
        compare(summary[model], precision3=pr, recall3=rec, BF1_3=bf, ASSD=assd, pairs=pairs)
        print(f"{model:<10} {pr:9.3f} {rec:8.3f} {bf:8.3f} {assd:8.3f} {pairs:7,d}")


def campus(root):
    rows = list(read_csv(root / "output/campus.csv"))
    require(len(rows) == 17, "Expected 17 center crops")
    for key in ("photo_id", "filename", "source_url", "source_sha256"):
        require(len({r[key] for r in rows}) == 17, f"Duplicate campus {key}")
    for row in rows:
        url = urlsplit(row["source_url"])
        require(url.hostname == "www.bnbu.edu.cn" and url.scheme == "https", "Photo source")
        require((row["center_crop_width"], row["center_crop_height"]) == ("2048", "1024"),
                f"Unexpected crop for {row['photo_id']}")
    # Full-frame football edits belong to a separate example in Figure 4.
    selected = sum(int(r["B_full_selected"]) for r in rows)
    edits = [int(r["B_full_changes_vs_E1"]) for r in rows]
    require((selected, sum(edits), median(edits)) == (34724, 13187, 807), "Campus totals")
    print(f"\nSection 5.3   {len(rows)} crops, {selected:,} selected, {sum(edits):,} changes"
          f" vs E1, median {median(edits)}, mean {mean(edits):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().root.resolve()
    names = artifacts(root)
    main_table(root, names)
    contours(root, names)
    campus(root)
    print("PASS  Archived metrics agree with the summary tables.")


if __name__ == "__main__":
    main()
