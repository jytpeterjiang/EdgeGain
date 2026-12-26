#!/usr/bin/env python3
"""Zero-training comparison: current official PIDNet-S teacher vs PIDNet-L-Val.

Both models are evaluated with the same image path, label LUT, normalization,
upsampling and boundary/wall counters as eval_models.py.  This script only
screens whether the official L checkpoint is a plausible teacher; it does not
train or select a student model.
"""
from __future__ import annotations

import argparse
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

from common import (CLASSES, DEVICE, L_PID, PID, REPO, bs, init, pairs,
                    pidnet, pidnet_large, read, scores, sha, tensor, up)
from diagnose_wall import wall_stats


def _confusion(gt, pred):
    valid = (gt != 255) & (gt < 19) & (pred < 19)
    flat = gt[valid].astype(np.int64) * 19 + pred[valid].astype(np.int64)
    return np.bincount(flat, minlength=19 * 19).reshape(19, 19).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["edge_dev3", "edge_dev", "val"], default="edge_dev3")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="smoke tests only")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"choose a fresh output directory: {args.out}")
    args.out.mkdir(parents=True)
    init()
    started = dt.datetime.now().astimezone()
    t0 = time.time()
    files = pairs(args.split, args.limit)
    nets = {
        "official_S": (pidnet(), str(PID), sha(PID)),
        "official_L_val": (pidnet_large(), str(L_PID), sha(L_PID)),
    }
    for net, _, _ in nets.values():
        net.requires_grad_(False)
        net.eval()
    total_counts = {name: np.zeros(81, np.int64) for name in nets}
    confusions = {name: np.zeros((19, 19), np.int64) for name in nets}
    wall_totals = {name: {k: 0 for k in ("inner_area", "inner_errors", "outer_area",
                                        "outer_errors", "wall_pixels", "wall_fp")}
                   for name in nets}
    rows = []
    for index, (img_path, label_path) in enumerate(files):
        raw, gt = read((img_path, label_path))
        image = img_path.stem.replace("_leftImg8bit", "")
        city = image.split("_")[0]
        fixed = bs.fixed_masks(gt, 3, 19)
        zero = np.zeros_like(gt, dtype=bool)
        for name, (net, _, _) in nets.items():
            with torch.inference_mode():
                outputs = net(tensor(raw[None]))
                logits = outputs[1] if isinstance(outputs, (list, tuple)) else outputs
                pred = up(logits, gt.shape).argmax(1)[0].to(torch.uint8).cpu().numpy()
            counts = bs.stats(pred, pred, gt, zero, 19, 3, fixed)
            total_counts[name] += counts
            confusions[name] += _confusion(gt, pred)
            st = wall_stats(gt, pred)
            for k in wall_totals[name]:
                wall_totals[name][k] += int(st[k])
            m = scores(counts)
            inter, union, binter, bunion = np.split(counts[5:], 4)
            rows.append({
                "split": args.split, "image": image, "city": city, "model": name,
                "mIoU": m["mIoU"], "boundary_mIoU": m["boundary_mIoU"],
                "thin_mIoU": m["thin_mIoU"],
                "thin_boundary_mIoU": m["thin_boundary_mIoU"],
                "wall_iou": float(inter[3] / union[3]) if union[3] else None,
                "boundary_wall_iou": float(binter[3] / bunion[3]) if bunion[3] else None,
                "inner_area": st["inner_area"], "inner_errors": st["inner_errors"],
                "outer_area": st["outer_area"], "outer_errors": st["outer_errors"],
                "wall_fp": st["wall_fp"],
            })
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(files):
            print(f"{args.split} {index+1}/{len(files)} {image} elapsed={time.time()-t0:.1f}s",
                  flush=True)

    summaries, class_rows = [], []
    for name, (_, path, digest) in nets.items():
        total = total_counts[name]
        m = scores(total)
        inter, union, binter, bunion = np.split(total[5:], 4)
        conf = confusions[name]
        acc = float(conf.diagonal().sum() / conf.sum()) if conf.sum() else None
        w = wall_totals[name]
        summary = {
            "split": args.split, "n_images": len(files), "model": name,
            "weight_path": path, "weight_sha256": digest,
            "mIoU": m["mIoU"], "boundary_mIoU": m["boundary_mIoU"],
            "thin_mIoU": m["thin_mIoU"],
            "thin_boundary_mIoU": m["thin_boundary_mIoU"],
            "wall_iou": float(inter[3] / union[3]) if union[3] else None,
            "boundary_wall_iou": float(binter[3] / bunion[3]) if bunion[3] else None,
            "pixel_accuracy": acc,
            **w,
            "inner_error_rate": (w["inner_errors"] / w["inner_area"]
                                 if w["inner_area"] else None),
            "outer_error_rate": (w["outer_errors"] / w["outer_area"]
                                 if w["outer_area"] else None),
            "wall_fp_per_1000_inner": (w["wall_fp"] / w["inner_area"] * 1000
                                       if w["inner_area"] else None),
        }
        summaries.append(summary)
        for c, cls in enumerate(CLASSES):
            class_rows.append({
                "split": args.split, "model": name, "class_id": c, "class": cls,
                "IoU": float(inter[c] / union[c]) if union[c] else None,
                "boundary_IoU": float(binter[c] / bunion[c]) if bunion[c] else None,
                "union": int(union[c]), "boundary_union": int(bunion[c]),
            })

    def save_csv(path, records):
        if records:
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(records[0]))
                w.writeheader()
                for row in records:
                    w.writerow({k: ("" if v is None else v) for k, v in row.items()})

    save_csv(args.out / "per_image.csv", rows)
    save_csv(args.out / "summary.csv", summaries)
    save_csv(args.out / "per_class.csv", class_rows)
    info = {
        "command": sys.argv, "started_at": started.isoformat(timespec="seconds"),
        "finished_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - t0, 3), "split": args.split,
        "n_images": len(files), "limit": args.limit,
        "device": str(torch.device(DEVICE)),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "platform": platform.platform(), "python": sys.version.split()[0],
        "peak_cuda_memory_bytes": (int(torch.cuda.max_memory_allocated())
                                    if torch.cuda.is_available() else None),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                   text=True, capture_output=True).stdout.strip(),
        "git_status": subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                                     text=True, capture_output=True).stdout.splitlines(),
    }
    (args.out / "run_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for s in summaries:
        print(json.dumps(s, ensure_ascii=False))
    print(f"LARGE_TEACHER_EVAL_DONE {args.split} images={len(files)} elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
