"""对比 CPU sklearn 树打分与 GPU PyTorch 精确树遍历在端到端局部精修中的延迟。"""
import argparse
import csv
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from local_refine import TileGrid, load_model, block_rank_select
from measure_timing import live_low_signals
from boundary_selector import band, features
from gpu_trees import TorchTreeEnsemble


def run_local(model, grid, bgr, trees, backend_gpu, use_gpu, mode, k_block=4, mean=None, std=None):
    a, u, b, _ = live_low_signals(model, bgr, mean, std)
    region = band(a, 5)
    idx = np.flatnonzero(region)
    x = features(a, u, b, idx)
    if not use_gpu:
        s = trees["gain_tree"][1].predict(x)
    else:
        s = backend_gpu.predict_tensor("gain_tree", torch.from_numpy(x).cuda()).cpu().numpy()
    s_map = np.zeros_like(u)
    s_map.ravel()[idx] = np.clip(s, -1, 1)
    if mode == "block":
        sel, tiles = block_rank_select(s_map, region, grid, k_block, 0.25)
    else:
        order = idx[np.argsort(-s.astype(float), kind="stable")]
        pos_n = int(np.count_nonzero(s > 0))
        k = min(pos_n, min(len(idx), max(1, round(0.25 * len(idx)))))
        sel = np.zeros_like(region)
        sel.flat[order[:k]] = True
        tiles = grid.tiles_from_mask(sel)
    maps = grid.local_labels(model, bgr, tiles, mean, std)
    return grid.write_back(a, sel, maps), s, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="results/local/timing_tree_backends.csv")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    model = load_model(root / "reference/PIDNet/PIDNet-main/configs/cityscapes/pidnet_small_cityscapes.yaml",
                       root / "reference/PIDNet/PIDNet-main/pretrained_models/cityscapes/PIDNet_S_Cityscapes_val.pt")
    with open(root / "results/local/trees_full_label.pkl", "rb") as f:
        trees = pickle.load(f)
    backend_gpu = TorchTreeEnsemble({"gain_tree": trees["gain_tree"][1]},
                                    {"gain_tree": trees["gain_tree"][0]}, dtype=torch.float64)
    grid = TileGrid()
    all_val = sorted((root / "cache/val").glob("*.npz"))
    val_files = all_val[::max(1, len(all_val) // args.n)][:args.n]
    imgs = {p.stem.replace("_leftImg8bit", ""): p for p in (root / "data/leftImg8bit/val").rglob("*_leftImg8bit.png")}
    bgrs = [cv2.imread(str(imgs[p.stem])) for p in val_files]

    configs = [
        ("cpu_sklearn_block4", False, "block", 4),
        ("gpu_torch_block4", True, "block", 4),
        ("cpu_sklearn_F_pos", False, "pos", 0),
        ("gpu_torch_F_pos", True, "pos", 0),
    ]
    times = {c[0]: [] for c in configs}
    sel_diff = {c[0]: [] for c in configs}
    for _ in range(5):
        for c in configs:
            run_local(model, grid, bgrs[0], trees, backend_gpu, c[1], c[2], c[3], mean, std)

    for bgr in bgrs:
        for name, use_gpu, mode, k in configs:
            ref_out, _, ref_sel = run_local(model, grid, bgr, trees, backend_gpu, False, mode, k, mean, std)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out, s, sel = run_local(model, grid, bgr, trees, backend_gpu, use_gpu, mode, k, mean, std)
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - t0) * 1000.0)
            sel_diff[name].append(float(np.mean(sel != ref_sel)))

    rows = [dict(name=k, median_ms=float(np.median(v)), mean_ms=float(np.mean(v)),
                 sel_diff_frac_vs_cpu=float(np.mean(sel_diff[k])), n=len(v)) for k, v in times.items()]
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['name']:24s} median={r['median_ms']:.1f} ms  mean={r['mean_ms']:.1f} ms  sel_diff={r['sel_diff_frac_vs_cpu']:.2e}")


if __name__ == "__main__":
    main()
