"""独立端到端计时：从内存中的原图 BGR 到最终标签图，包含低清前向、特征计算、选点预测、局部高清与回写。"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from local_refine import TileGrid, load_model, read_rgb_tensor, block_rank_select
from boundary_selector import band, features, predict_scores


def live_low_signals(model, bgr, mean, std):
    x = read_rgb_tensor(bgr, mean, std).cuda()
    x0 = F.interpolate(x, size=(512, 1024), mode="bilinear", align_corners=False, antialias=True)
    with torch.inference_mode():
        lo = model(x0)
    c = lo[1].shape[1]
    z = F.interpolate(lo[1].float(), size=(1024, 2048), mode="bilinear", align_corners=False)
    p = z.softmax(1)
    a = z.argmax(1)[0].cpu().numpy()
    u = (-torch.special.xlogy(p, p).sum(1) / np.log(c)).clamp(0, 1)[0].cpu().numpy()
    b = torch.sigmoid(F.interpolate(lo[2].float(), size=(1024, 2048), mode="bilinear", align_corners=False)[0, 0]).cpu().numpy()
    return a, u, b, x


def make_selection(method, a, u, b, trees, grid, radius=5, budget=0.25):
    if method in ("entropy_25", "local_entropy_25"):
        region = band(a, radius)
        idx = np.flatnonzero(region)
        score = u.ravel()[idx]
        order = idx[np.argsort(-score.astype(float), kind="stable")]
        k = min(len(idx), max(1, round(budget * len(idx)))) if len(idx) else 0
        sel = np.zeros_like(region)
        sel.flat[order[:k]] = True
        return sel, grid.tiles_from_mask(sel)
    region = band(a, radius)
    idx = np.flatnonzero(region)
    cols = trees["gain_tree"][0]
    reg = trees["gain_tree"][1]
    s = reg.predict(features(a, u, b, idx)[:, cols]) if len(idx) else np.empty(0)
    s_map = np.zeros_like(u)
    s_map.ravel()[idx] = np.clip(s, -1, 1)
    if method == "local_F_positive":
        order = idx[np.argsort(-s.astype(float), kind="stable")]
        pos_n = int(np.count_nonzero(s > 0))
        k = min(pos_n, min(len(idx), max(1, round(budget * len(idx)))))
        sel = np.zeros_like(region)
        sel.flat[order[:k]] = True
        return sel, grid.tiles_from_mask(sel)
    if method.startswith("local_block"):
        k_block = int(method.replace("local_block", "").replace("_F", ""))
        return block_rank_select(s_map, region, grid, k_block, budget)
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/local/timing.csv")
    ap.add_argument("--time-n", type=int, default=100)
    ap.add_argument("--cache", default="cache/val")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    model = load_model(root / "reference/PIDNet/PIDNet-main/configs/cityscapes/pidnet_small_cityscapes.yaml",
                       root / "reference/PIDNet/PIDNet-main/pretrained_models/cityscapes/PIDNet_S_Cityscapes_val.pt")
    import pickle
    with open(root / "results/local/trees_full_label.pkl", "rb") as f:
        trees = pickle.load(f)
    grid = TileGrid()

    all_val = sorted((root / args.cache).glob("*.npz"))
    val_files = all_val[::max(1, len(all_val) // 100)][:args.time_n]
    stems = [p.stem for p in val_files]
    imgs = {p.stem.replace("_leftImg8bit", ""): p for p in (root / "data/leftImg8bit/val").rglob("*_leftImg8bit.png")}
    bgrs = [cv2.imread(str(imgs[s])) for s in stems]

    # 预热 20 次完整流程
    for i in range(20):
        bgr = bgrs[i % 10]
        a, u, b, x = live_low_signals(model, bgr, mean, std)
        sel, tiles = make_selection("local_F_positive", a, u, b, trees, grid)
        maps = grid.local_labels(model, bgr, tiles, mean, std)
        _ = grid.write_back(a, sel, maps)
        hi = model(x)
    torch.cuda.synchronize()

    methods = ["low", "high_full", "local_F_positive", "local_entropy_25",
               "local_block4_F", "local_block8_F", "local_block15_F"]
    times = {m: [] for m in methods}
    times["dual_full_offline"] = []
    stage_rows = []
    for bgr in bgrs:
        for m in methods:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if m == "low":
                a, u, b, x = live_low_signals(model, bgr, mean, std)
                out = a
            elif m == "high_full":
                xx = read_rgb_tensor(bgr, mean, std).cuda()
                with torch.inference_mode():
                    hi = model(xx)
                out = F.interpolate(hi[1].float(), size=(1024, 2048), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
            else:
                a, u, b, x = live_low_signals(model, bgr, mean, std)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                sel, tiles = make_selection(m, a, u, b, trees, grid)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                maps = grid.local_labels(model, bgr, tiles, mean, std)
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                out = grid.write_back(a, sel, maps)
                if m in ("local_F_positive", "local_block4_F", "local_block8_F"):
                    stage_rows.append(dict(name=m, low_ms=(t1-t0)*1000, select_ms=(t2-t1)*1000,
                                           tile_infer_ms=(t3-t2)*1000, writeback_ms=(time.perf_counter()-t3)*1000))
            torch.cuda.synchronize()
            times[m].append((time.perf_counter() - t0) * 1000.0)
        # 双整图离线基线（低清整图 + 高清整图 + 选点回写）
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        a, u, b, x = live_low_signals(model, bgr, mean, std)
        with torch.inference_mode():
            hi = model(x)
        lhi = F.interpolate(hi[1].float(), size=(1024, 2048), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
        sel, _ = make_selection("local_F_positive", a, u, b, trees, grid)
        out = np.where(sel, lhi, a)
        torch.cuda.synchronize()
        times["dual_full_offline"].append((time.perf_counter() - t0) * 1000.0)

    rows = [dict(name=k, mean_ms=float(np.mean(v)), median_ms=float(np.median(v)),
                 std_ms=float(np.std(v)), n=len(v)) for k, v in times.items()]
    with open(root / args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name", "mean_ms", "median_ms", "std_ms", "n"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['name']:22s} median={r['median_ms']:.1f} ms  mean={r['mean_ms']:.1f} ms  std={r['std_ms']:.1f} ms")
    if stage_rows:
        skeys = ["name", "low_ms", "select_ms", "tile_infer_ms", "writeback_ms"]
        with open(root / "results/local/timing_stages.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=skeys)
            w.writeheader()
            for r in stage_rows:
                w.writerow(r)


if __name__ == "__main__":
    main()
