#!/usr/bin/env python3
"""Convert the preregistered Round-2 sampling proposal into canonical split lists.

The selection is made once, before any Round-2 model is trained.  The new
development split is disjoint from edge_train_r2 by construction _and_ by
image path / sequence verification.  This script only reads image paths and
labels for count checks; it does not score any model.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from common import DATA, REPO, pairs, read, save_json, sha

SEED = 20261226


def seq_id(path):
    return "_".join(Path(path).name.split("_")[:2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposal", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args()
    if args.out.exists() and not args.replace:
        raise FileExistsError(args.out)
    p = json.loads(args.proposal.read_text())
    assert p["seed"] == SEED and p["n"] == 150

    old = json.loads((REPO / "results/edge/splits.json").read_text())
    old_train = old["edge_train"]
    old_dev = old["edge_dev"]
    old_dev_names = {Path(x.replace("\\", "/")).name for x in old_dev}

    train_abs_prefix = (DATA / "leftImg8bit/train").resolve()
    dev = []
    for raw in p["dev"]:
        path = Path(raw).resolve()
        assert path.is_file(), path
        rel = path.relative_to(train_abs_prefix).as_posix()
        dev.append("data\\leftImg8bit\\train\\" + rel.replace("/", "\\"))
    dev_set = set(dev)
    assert len(dev_set) == 150
    assert not (dev_set & set(old_dev))
    assert not (dev_set & old_dev_names)
    assert dev_set <= set(old_train)
    train = [x for x in old_train if x not in dev_set]
    assert len(train) == 2675 and len(set(train)) == 2675
    assert not (dev_set & set(train))
    assert not ({seq_id(x) for x in dev} & {seq_id(x) for x in train})
    assert all(not re.match(r"^\d", Path(x.replace("\\", "/")).name) for x in dev)

    # Verify the physical split against the original pairs and compute the
    # wall-only sampling facts that justify this as a wall-oriented dev set.
    sel = pairs_from_manifest(dev, "edge_dev3")
    areas = []
    city = Counter()
    for img, label in sel:
        _, gt = read((img, label))
        areas.append(int((gt == 3).sum()))
        city[Path(img).name.split("_")[0]] += 1
    out = {
        "protocol": "round2_weighted_distillation_v1",
        "seed": SEED,
        "selection": p["selection"],
        "dev_split": "edge_dev3",
        "train_split": "edge_train_r2",
        "n": len(dev),
        "n_train": len(train),
        "n_wall": int(sum(a > 0 for a in areas)),
        "wall_pixels": int(sum(areas)),
        "quota": p["quota"],
        "cities": dict(sorted(city.items())),
        "edge_dev3": dev,
        "edge_train_r2": train,
    }
    save_json(args.out, out)
    print(json.dumps({k: out[k] for k in (
        "n", "n_train", "n_wall", "wall_pixels", "quota", "cities")},
        ensure_ascii=False, indent=2))
    print(f"FROZEN {args.out} sha256={sha(args.out)}")


def pairs_from_manifest(rel_paths, split):
    """Resolve a locally defined *train* manifest without mutating splits.json."""
    from common import LUT, DATA
    import cv2
    out = []
    for rel in rel_paths:
        name = rel.replace("\\", "/").split("/")[-1]
        city = name.split("_")[0]
        img = DATA / "leftImg8bit/train" / city / name
        label = DATA / "gtFine/train" / city / name.replace("_leftImg8bit", "_gtFine_labelIds")
        if not (img.is_file() and label.is_file()):
            gt = DATA / "gtFine_trainvaltest/gtFine"
            label = gt / "train" / city / name.replace("_leftImg8bit", "_gtFine_labelIds")
        for q in (img, label):
            if not q.is_file():
                raise FileNotFoundError(q)
        out.append((img, label))
    return out


if __name__ == "__main__":
    main()
