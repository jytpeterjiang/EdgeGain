# Final pre-registered evaluation of selected PIDNet variants on a target split (val) + latency.
# Usage: python src/final_eval_edge.py --plan path/to/plan.json --split val
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from edge_metrics import GTContext, image_metric_counts, summarize_counts
from pidnet_infer import ROOT, load_model, load_input_tensor, predict_recipe

BWS = (3, 1)
BIOUS = (2,)
METRIC_KEYS = [
    "mIoU", "pixel_acc", "thin_mIoU", "pole_IoU", "tl_IoU", "ts_IoU",
    "bIoU_w3", "bIoU_w1", "thin_bIoU_w3", "BIoU_d2", "thin_BIoU_d2", "trimap_acc",
    "person_IoU", "rider_IoU", "iou_sidewalk", "iou_road", "iou_car", "iou_wall", "iou_fence",
]


def get_items(split):
    manifest = json.loads((ROOT / "results" / "edge" / "splits.json").read_text(encoding="utf-8"))
    rels = manifest["val"] if split in ("val", "val100") else manifest[split]
    img_sub = "val" if split in ("val", "val100") else "train"
    gt_split = "val" if split in ("val", "val100") else split
    val100_stems = {p.stem for p in (ROOT / "cache" / "val100").glob("*.npz")}
    items = []
    for rel in rels:
        p = ROOT / rel
        stem = p.stem.replace("_leftImg8bit", "")
        if split == "val100" and stem not in val100_stems:
            continue
        img_path = ROOT / "data" / "leftImg8bit" / img_sub / p.parent.name / f"{stem}_leftImg8bit.png"
        gt_path = ROOT / "cache" / "edge_gt" / gt_split / f"{stem}.npy"
        items.append((stem, img_path, gt_path, stem in val100_stems))
    return items


@torch.inference_mode()
def run_ckpt_eval(ckpt_path, items, tag_to_recipe, save_preds=True, out_root=None):
    # Evaluates one checkpoint with all its recipes, sharing trunk passes across recipes by flip setting.
    model = load_model(ckpt_path)
    per_recipe = {t: [] for t in tag_to_recipe}
    t0 = time.time()
    for idx, (stem, img_path, gt_path, _) in enumerate(items):
        x, _ = load_input_tensor(img_path)
        m_by_flip = {}
        gt = torch.from_numpy(np.load(gt_path)).cuda()
        ctx = GTContext(gt, bws=BWS, bious=(), trimap_r=4)
        for tag in tag_to_recipe:
            r = tag_to_recipe[tag]
            fl = bool(r.get("flip", False))
            if fl not in m_by_flip:
                m = model(x)[1]
                if fl:
                    m = 0.5 * (m + model(x.flip(-1))[1].flip(-1))
                m_by_flip[fl] = m
            sem_up = F.interpolate(m_by_flip[fl], size=(x.shape[-2], x.shape[-1]),
                                   mode=r.get("up_mode", "bilinear"), align_corners=True)[0]
            pred = sem_up.argmax(0)
            per_recipe[tag].append(image_metric_counts(pred, ctx, bws=BWS, bious=BIOUS))
            if save_preds:
                pred_np = pred.to(torch.uint8).cpu().numpy()
                save_dir = Path(out_root) / "preds" / tag
                save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_dir / f"{stem}.png"), pred_np)
        if (idx + 1) % 100 == 0 or idx + 1 == len(items):
            print(f"  [{ckpt_path or 'official'}] {idx+1}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()

    v100_idx = [i for i, it in enumerate(items) if it[3]]
    summary = {}
    for tag in tag_to_recipe:
        entry = {"full": summarize_counts(per_recipe[tag], BWS, BIOUS),
                 "odd": summarize_counts(per_recipe[tag][0::2], BWS, BIOUS),
                 "even": summarize_counts(per_recipe[tag][1::2], BWS, BIOUS)}
        if v100_idx and split_is_val(items):
            entry["val100"] = summarize_counts([per_recipe[tag][i] for i in v100_idx], BWS, BIOUS)
        summary[tag] = entry
    return summary


def split_is_val(items):
    return all("/val/" in str(it[1]).replace("\\", "/") for it in items[:5]) and len(items) >= 100


def measure_plan_latencies(plan, val_items, n_imgs=16, warmup=8, runs=40):
    # Latency depends on architecture + recipe (flip, up_mode), not head weight values.
    # Measure each distinct recipe on a clean official model, interleaved to cancel thermal drift.
    imgs = []
    for _, img_path, _, _ in val_items[:n_imgs]:
        x, _ = load_input_tensor(img_path)
        imgs.append(x)
    recipes_by_tag = {p["tag"]: p["recipe"] for p in plan}
    recipe_keys = sorted({(bool(r.get("flip", False)), r.get("up_mode", "bilinear")) for r in recipes_by_tag.values()})
    tags = list(recipes_by_tag.keys())
    all_lat = {t: {"median_ms": 0.0} for t in tags}
    model = load_model(None)
    with torch.inference_mode():
        for fl, mode in recipe_keys:
            r = {"flip": fl, "up_mode": mode}
            for i in range(warmup):
                predict_recipe(model, imgs[i % len(imgs)], r).argmax(0)
    torch.cuda.synchronize()
    raw_times = {rk: [] for rk in recipe_keys}
    torch.cuda.reset_peak_memory_stats()
    for it in range(runs):
        for rk in recipe_keys:
            r = {"flip": rk[0], "up_mode": rk[1]}
            x = imgs[(it + len(raw_times[rk])) % len(imgs)]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                pred = predict_recipe(model, x, r).argmax(0)
                _ = pred.shape
            torch.cuda.synchronize()
            raw_times[rk].append((time.perf_counter() - t0) * 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    summary_by_rk = {}
    for rk in recipe_keys:
        ts = sorted(raw_times[rk])
        summary_by_rk[rk] = {"mean_ms": sum(ts) / len(ts), "median_ms": ts[len(ts) // 2],
                             "p95_ms": ts[int(len(ts) * 0.95)], "peak_vram_mb_during_timing": peak_mb}
    for t in tags:
        r = recipes_by_tag[t]
        all_lat[t] = summary_by_rk[(bool(r.get("flip", False)), r.get("up_mode", "bilinear"))]
        print(f"  LATENCY {t}: median={all_lat[t]['median_ms']:.1f} ms, mean={all_lat[t]['mean_ms']:.1f} ms", flush=True)
    del model, imgs
    torch.cuda.empty_cache()
    return all_lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--latency", action="store_true", help="Force latency measurement on any split")
    a = ap.parse_args()

    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    out_dir = Path(a.out_dir) if a.out_dir else ROOT / "results" / "edge" / f"final_{a.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    items = get_items(a.split)
    print(f"Evaluating {len(plan)} plan entries on {a.split} ({len(items)} images)", flush=True)

    # Group plan tags by ckpt
    ckpts = {}
    for p in plan:
        ckpts.setdefault(p.get("ckpt") or "", {})[p["tag"]] = p["recipe"]

    results = {}
    for ck, tag_map in ckpts.items():
        summary = run_ckpt_eval(ck if ck else None, items, tag_map, save_preds=True, out_root=out_dir)
        results.update(summary)

    latencies = {}
    if (a.split == "val" or a.latency) and not a.skip_latency:
        # Add pure official baseline timing reference if not already in plan
        plan_for_lat = list(plan)
        latencies = measure_plan_latencies(plan_for_lat, items)

    (out_dir / "summary.json").write_text(json.dumps({"results": results, "latency": latencies}, indent=2), encoding="utf-8")

    rows = []
    for p in plan:
        tag = p["tag"]
        for sub_key in (["full", "val100"] if "val100" in results[tag] else ["full"]):
            s = results[tag][sub_key]
            row = {"tag": tag, "subset": sub_key, "ckpt": p.get("ckpt") or "official", "recipe": json.dumps(p["recipe"])}
            for k in METRIC_KEYS:
                row[k] = round(s[k], 4) if k in s else ""
            if tag in latencies and sub_key == "full":
                row["median_ms"] = round(latencies[tag]["median_ms"], 2)
                row["mean_ms"] = round(latencies[tag]["mean_ms"], 2)
            rows.append(row)
    with (out_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Print compact comparison table on full split
    print(f"\n=== Results on {a.split} (full {len(items)} images) ===")
    base_s = next((results[p["tag"]]["full"] for p in plan if (p.get("ckpt") is None and not p["recipe"].get("flip"))), None)
    for p in plan:
        s = results[p["tag"]]["full"]
        lat = f" {latencies[p['tag']]['median_ms']:.1f}ms" if p["tag"] in latencies else ""
        delta = f" | dmIoU={s['mIoU']-base_s['mIoU']:+.2f} dbIoU={s['bIoU_w3']-base_s['bIoU_w3']:+.2f} dBIoU2={s['BIoU_d2']-base_s['BIoU_d2']:+.2f}" if base_s else ""
        print(f"{p['tag']:34s} mIoU={s['mIoU']:.2f} bIoU={s['bIoU_w3']:.2f} BIoU2={s['BIoU_d2']:.2f} "
              f"thin={s['thin_mIoU']:.2f} trimap={s['trimap_acc']:.2f}{lat}{delta}", flush=True)


if __name__ == "__main__":
    main()
