#!/usr/bin/env python3
"""Evaluate an official PIDNet-S trunk with one or more frozen classification heads.

This is the shared evaluator for dev selection and final validation.  It uses
the exact image size, label LUT, normalization, interpolation and boundary
counters from the historical oyc pipeline.  It never updates any parameter.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import (CLASSES, DEVICE, PID, REPO, bs, init, pairs, pidnet, read, scores, sha, tensor, up)
from diagnose_wall import wall_stats


def _head_from_path(model, name, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise TypeError(f"{name}: expected a plain tensor state_dict in {path}")
    model.load_state_dict(state, strict=True)
    return model.eval().to(DEVICE)


def _confusion(gt, pred):
    valid = (gt != 255) & (gt < 19) & (pred < 19)
    flat = (gt[valid].astype(np.int64) * 19 + pred[valid].astype(np.int64))
    return np.bincount(flat, minlength=19 * 19).reshape(19, 19).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["edge_dev", "edge_dev3", "val", "edge_train", "val100"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--head", action="append", required=True,
                    help="name or name=/path/to/head_state_dict.pt; name 'official' is the official head")
    ap.add_argument("--limit", type=int, help="smoke tests only; never use for reported values")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"choose a fresh output directory: {args.out}")
    args.out.mkdir(parents=True)
    init()
    torch.set_num_threads(args.threads)
    started = dt.datetime.now().astimezone()
    t0 = time.time()
    specs = []
    for item in args.head:
        if "=" in item:
            name, path = item.split("=", 1)
            path = Path(path).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
        else:
            name, path = item, None
        if name in [x[0] for x in specs]:
            raise ValueError(f"duplicate head name: {name}")
        specs.append((name, path))
    if not specs or specs[0][0] != "official":
        raise ValueError("official head is required as the first head")

    net = pidnet()
    base_head = net.final_layer
    heads = {}
    model_info = {}
    for name, path in specs:
        if name == "official":
            if path is not None:
                raise ValueError("official must not have a path")
            head = base_head
            wpath, wsha = str(PID), sha(PID)
        else:
            head = _head_from_path(copy.deepcopy(base_head), name, path)
            wpath, wsha = str(path), sha(path)
        head.requires_grad_(False)
        head.eval()
        heads[name] = head
        model_info[name] = {"path": wpath, "sha256": wsha, "state_dict_keys": list(head.state_dict())}
    net.requires_grad_(False)
    net.final_layer = torch.nn.Identity()
    net.eval()

    files = pairs(args.split, args.limit)
    rows, class_rows, summaries, confusions = [], [], [], {}
    confusions = {name: np.zeros((19, 19), np.int64) for name in heads}
    total_counts = {name: np.zeros(81, np.int64) for name in heads}
    for index, (img_path, label_path) in enumerate(files):
        raw, gt = read((img_path, label_path))
        image = img_path.stem.replace("_leftImg8bit", "")
        city = image.split("_")[0]
        fixed = bs.fixed_masks(gt, 3, 19)
        zero = np.zeros_like(gt, dtype=bool)
        preds = {}
        counts_by_name = {}
        with torch.inference_mode():
            feat = net(tensor(raw[None]))[1]
            for name, head in heads.items():
                logits = up(head(feat), gt.shape)
                pred = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
                if pred.shape != gt.shape or int(pred.max()) >= 19:
                    raise AssertionError((name, image, pred.shape, int(pred.max())))
                counts = bs.stats(pred, pred, gt, zero, 19, 3, fixed)
                preds[name] = pred
                counts_by_name[name] = counts

        for name, pred in preds.items():
            counts = counts_by_name[name]
            m = scores(counts)
            inter, union, binter, bunion = np.split(counts[5:], 4)
            conf = _confusion(gt, pred)
            confusions[name] += conf
            total_counts[name] += counts
            if not np.array_equal(conf.diagonal(), inter):
                raise AssertionError(f"full confusion diagonal mismatch: {name} {image}")
            if not np.array_equal(union, conf.sum(0) + conf.sum(1) - conf.diagonal()):
                raise AssertionError(f"full union mismatch: {name} {image}")
            stats = wall_stats(gt, pred)
            for base in ("official", "native_2"):
                if base in preds:
                    s = wall_stats(gt, pred, preds[base])
                    for k in ("new_wrong", "fixed", "net_new_wrong"):
                        stats[f"{k}_vs_{base}"] = s[k]
            row = {
                "split": args.split,
                "image": image,
                "city": city,
                "model": name,
                **{k: ("" if v is None else v) for k, v in stats.items()},
                "mIoU": m["mIoU"],
                "boundary_mIoU": m["boundary_mIoU"],
                "thin_mIoU": m["thin_mIoU"],
                "thin_boundary_mIoU": m["thin_boundary_mIoU"],
                "wall_iou": float(inter[3] / union[3]) if union[3] else None,
                "boundary_wall_iou": float(binter[3] / bunion[3]) if bunion[3] else None,
            }
            rows.append(row)
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(files):
            print(f"{args.split} {index+1}/{len(files)} {image} elapsed={time.time()-t0:.1f}s",
                  flush=True)

    # Aggregate additive counters first, then compute the same global scores as
    # historical oyc.  The full-resolution confusion matrix is an independent
    # check of the full-image IoU part and is saved for report calculations.
    for name in heads:
        mine = [r for r in rows if r["model"] == name]
        total = total_counts[name]
        m = scores(total)
        inter, union, binter, bunion = np.split(total[5:], 4)
        conf = confusions[name]
        acc = conf.diagonal().sum() / conf.sum() if conf.sum() else None
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = conf.diagonal() / (conf.sum(0) + conf.sum(1) - conf.diagonal())
            expected_iou = inter / union
        if not np.allclose(iou, expected_iou, equal_nan=True):
            raise AssertionError(f"global confusion IoU mismatch: {name}")
        sums = {}
        for key in ("inner_area", "inner_errors", "outer_area", "outer_errors",
                    "wall_pixels", "wall_fp"):
            sums[key] = int(sum(r[key] for r in mine))
        summary = {
            "split": args.split, "n_images": len(mine), "model": name,
            "mIoU": m["mIoU"], "boundary_mIoU": m["boundary_mIoU"],
            "thin_mIoU": m["thin_mIoU"], "thin_boundary_mIoU": m["thin_boundary_mIoU"],
            "wall_iou": float(iou[3]),
            "boundary_wall_iou": float(binter[3] / bunion[3]) if bunion[3] else None,
            "pixel_accuracy": float(acc),
            **sums,
            "inner_error_rate": (sums["inner_errors"] / sums["inner_area"]) if sums["inner_area"] else None,
            "outer_error_rate": (sums["outer_errors"] / sums["outer_area"]) if sums["outer_area"] else None,
            "wall_fp_per_1000_inner": (sums["wall_fp"] / sums["inner_area"] * 1000) if sums["inner_area"] else None,
        }
        for base in ("official", "native_2"):
            if base in heads:
                for metric in ("new_wrong", "fixed", "net_new_wrong"):
                    key = f"{metric}_vs_{base}"
                    summary[key] = int(sum(r[key] for r in mine))
        dens = [float(r["inner_neighbour_change"]) for r in mine
                if r["inner_neighbour_change"] not in (None, "")]
        summary["inner_neighbour_change_mean"] = float(np.mean(dens)) if dens else None
        summaries.append(summary)
        # Per-class full and boundary counters are exact sums across the split.
        for c, cls in enumerate(CLASSES):
            class_rows.append({
                "split": args.split, "model": name, "class_id": c, "class": cls,
                "inter": int(inter[c]), "union": int(union[c]),
                "false_negative": int(conf.sum(1)[c] - inter[c]),
                "false_positive": int(conf.sum(0)[c] - inter[c]),
                "IoU": float(inter[c] / union[c]) if union[c] else None,
                "boundary_inter": int(binter[c]), "boundary_union": int(bunion[c]),
                "boundary_IoU": float(binter[c] / bunion[c]) if bunion[c] else None,
            })

    # Save deterministic, UTF-8 BOM CSVs so spreadsheet tools open them cleanly.
    def save(name, records, fields):
        path = args.out / name
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for rec in records:
                w.writerow({k: ("" if rec.get(k) is None else rec.get(k)) for k in fields})

    # Union of fields keeps any optional comparison column present for every row.
    pi_fields = []
    for r in rows:
        for k in r:
            if k not in pi_fields:
                pi_fields.append(k)
    save("per_image.csv", rows, pi_fields)
    save("summary.csv", summaries, list(summaries[0]))
    save("per_class.csv", class_rows, list(class_rows[0]))
    with (args.out / "confusion.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "model", "true_class_id", "true_class"] + [f"pred_{i}_{c}" for i, c in enumerate(CLASSES)])
        for name in heads:
            for i in range(19):
                w.writerow([args.split, name, i, CLASSES[i]] + confusions[name][i].tolist())
    info = {
        "command": sys.argv,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - t0, 3),
        "split": args.split, "n_images": len(files), "limit": args.limit,
        "models": model_info, "device": str(torch.device(DEVICE)),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "platform": platform.platform(), "python": sys.version.split()[0],
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
                                   capture_output=True).stdout.strip(),
        "git_status": subprocess.run(["git", "status", "--porcelain"], cwd=REPO, text=True,
                                     capture_output=True).stdout.splitlines(),
    }
    (args.out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print(f"EVAL_DONE {args.split} images={len(files)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
