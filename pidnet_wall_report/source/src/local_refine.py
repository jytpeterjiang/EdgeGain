"""局部高清精修：核心块划分、按需局部推理、坐标回写与端到端计时。

与 boundary_selector.py 共享特征、选点树与评价口径。计时范围是从内存中的原图张量
到最终标签图的完整流程（不含磁盘解码，另单独统计纯推理延迟作参照）。
"""
import argparse
import csv
import json
import pickle
import time
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PIDNET_DIR = ROOT / "reference" / "PIDNet" / "PIDNet-main"
sys.path.insert(0, str(PIDNET_DIR))
sys.path.insert(0, str(PIDNET_DIR / "tools"))
import _init_paths  # noqa: E402,F401
from configs import config, update_config  # noqa: E402
import models  # noqa: E402
from boundary_selector import (  # noqa: E402
    band, features, training_rows, fit_trees, selections, fixed_masks, stats, metrics,
)


def load_model(cfg_path, weights_path):
    class Args:
        pass
    args = Args()
    args.cfg = str(cfg_path)
    args.opts = ["MODEL.PRETRAINED", str(weights_path), "GPUS", "(0,)"]
    update_config(config, args)
    model = models.pidnet.get_seg_model(config, imgnet_pretrained=False)
    model.eval().cuda()
    return model


def read_rgb_tensor(bgr, mean, std):
    rgb = bgr.astype(np.float32)[:, :, ::-1] / 255.0
    norm = (rgb - mean) / std
    return torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).float()


class TileGrid:
    """1024x2048 原图划分为 4x8 个 256x256 核心块，每边留 context 像素上下文。"""
    def __init__(self, h=1024, w=2048, core=256, context=32):
        self.h, self.w, self.core, self.ctx = h, w, core, context
        self.rows = h // core
        self.cols = w // core
        self.n_tiles = self.rows * self.cols
        self.out_size = core + 2 * context

    def tile_id(self, r, c):
        return r * self.cols + c

    def local_labels(self, model, bgr, tile_ids, mean, std, batch_size=8):
        """返回 dict tile_id -> 256x256 uint8 类别图；tile_ids 为空时不调用模型。"""
        tile_ids = sorted(set(int(t) for t in tile_ids))
        if not tile_ids:
            return {}
        ctx, size = self.ctx, self.out_size
        padded = cv2.copyMakeBorder(bgr, ctx, ctx, ctx, ctx, cv2.BORDER_REFLECT_101)
        crops = []
        for tid in tile_ids:
            tr, tc = divmod(tid, self.cols)
            y0, x0 = tr * self.core, tc * self.core
            crops.append(padded[y0:y0 + size, x0:x0 + size])
        result = {}
        with torch.inference_mode():
            for i in range(0, len(tile_ids), batch_size):
                sub = np.stack(crops[i:i + batch_size]).astype(np.float32)[:, :, :, ::-1] / 255.0
                sub = (sub - mean) / std
                t = torch.from_numpy(sub.transpose(0, 3, 1, 2)).float().cuda()
                logits = model(t)
                if isinstance(logits, (list, tuple)):
                    logits = logits[1]
                up = F.interpolate(logits.float(), size=(size, size), mode="bilinear",
                                   align_corners=False).argmax(1).cpu().numpy()
                for j, tid in enumerate(tile_ids[i:i + batch_size]):
                    m = ctx
                    result[tid] = up[j, m:size - m, m:size - m].astype(np.uint8)
        return result

    def write_back(self, low, sel_mask, tile_maps):
        out = low.copy()
        for tid, sub in tile_maps.items():
            tr, tc = divmod(tid, self.cols)
            y0, x0 = tr * self.core, tc * self.core
            region = out[y0:y0 + self.core, x0:x0 + self.core]
            sel_sub = sel_mask[y0:y0 + self.core, x0:x0 + self.core]
            region[sel_sub] = sub[sel_sub]
        return out

    def tiles_from_mask(self, sel_mask):
        out = set()
        for r in range(self.rows):
            for c in range(self.cols):
                if sel_mask[r*self.core:(r+1)*self.core, c*self.core:(c+1)*self.core].any():
                    out.add(self.tile_id(r, c))
        return out


def fit_or_load_trees(fit_dir, models_path, radius, max_samples, seed):
    if models_path.exists():
        with models_path.open("rb") as f:
            return pickle.load(f)
    rng = np.random.default_rng(seed)
    rows = []
    for f in sorted(Path(fit_dir).glob("*.npz")):
        z = np.load(f)
        data = (z["low"], z["high"], z["u"], z["b"], z["gt"])
        r = training_rows(*data, radius, max_samples, rng, 0.3)
        if r is not None:
            rows.append(r)
    x, wrong, gain, weight, joint = [np.concatenate(it) for it in zip(*rows)]
    trees = fit_trees(x, wrong, gain, weight, joint, seed)
    models_path.parent.mkdir(parents=True, exist_ok=True)
    with models_path.open("wb") as f:
        pickle.dump(trees, f)
    return trees


def build_local_labels(model, grid, fit_dir, img_root, mean, std, radius, max_samples, seed):
    """对每个拟合图的全部 32 个核心块运行局部模型，得到无选择偏差的局部反事实预测。"""
    xs, wrongs, gains, weights, joints = [], [], [], [], []
    agree = []
    imgs = {p.stem.replace("_leftImg8bit", ""): p for p in Path(img_root).rglob("*_leftImg8bit.png")}
    rng = np.random.default_rng(seed)
    for f in sorted(Path(fit_dir).glob("*.npz")):
        stem = f.stem
        bgr = cv2.imread(str(imgs[stem]))
        maps = grid.local_labels(model, bgr, range(grid.n_tiles), mean, std)
        high_loc = np.zeros((grid.h, grid.w), dtype=np.int32)
        for tid, sub in maps.items():
            tr, tc = divmod(tid, grid.cols)
            high_loc[tr*grid.core:(tr+1)*grid.core, tc*grid.core:(tc+1)*grid.core] = sub
        z = np.load(f)
        a, hf, u, b, gt = z["low"], z["high"], z["u"], z["b"], z["gt"]
        valid = (gt != 255)
        agree.append((high_loc[valid] == hf[valid]).mean())
        r = training_rows(a, high_loc, u, b, gt, radius, max_samples, rng, 0.3)
        if r is not None:
            xs.append(r[0]); wrongs.append(r[1]); gains.append(r[2]); weights.append(r[3]); joints.append(r[4])
    arrays = [np.concatenate(it) for it in (xs, wrongs, gains, weights, joints)]
    trees = fit_trees(*arrays, seed)
    return trees, {"mean_local_vs_full_agreement": float(np.mean(agree)), "fit_images": len(xs)}


def block_rank_select(s_map, region, grid, k, budget):
    """按核心块内正收益之和排前 k 块，块内只改 s>0 的候选点（上限 budget）。"""
    pos = np.maximum(s_map, 0.0)
    sums = np.zeros(grid.n_tiles)
    for r in range(grid.rows):
        for c in range(grid.cols):
            tid = grid.tile_id(r, c)
            sub_p = pos[r*grid.core:(r+1)*grid.core, c*grid.core:(c+1)*grid.core]
            sub_c = region[r*grid.core:(r+1)*grid.core, c*grid.core:(c+1)*grid.core]
            sums[tid] = sub_p[sub_c].sum()
    order = np.argsort(-sums, kind="stable")[:k]
    chosen_tiles = set(int(t) for t in order if sums[t] > 0)
    sel = np.zeros_like(region)
    if chosen_tiles:
        cand_mask = region & (s_map > 0)
        for tid in chosen_tiles:
            tr, tc = divmod(tid, grid.cols)
            sel[tr*grid.core:(tr+1)*grid.core, tc*grid.core:(tc+1)*grid.core] |= \
                cand_mask[tr*grid.core:(tr+1)*grid.core, tc*grid.core:(tc+1)*grid.core]
        total_cand = int(region.sum())
        cap = min(total_cand, max(1, round(budget * total_cand)))
        n_sel = int(sel.sum())
        if n_sel > cap:
            flat = np.flatnonzero(sel)
            keep = flat[np.argsort(-s_map.ravel()[flat], kind="stable")[:cap]]
            sel = np.zeros_like(region)
            sel.flat[keep] = True
            chosen_tiles = grid.tiles_from_mask(sel)
    return sel, chosen_tiles


def save_qualitative(path, bgr, gt, low, high, local_f, local_g, tiles_vis):
    from extract_cache import colorize
    def to_bgr(arr):
        return cv2.cvtColor(colorize(arr), cv2.COLOR_RGB2BGR)
    ov = bgr.copy()
    ov[tiles_vis] = (0.6 * ov[tiles_vis] + 0.4 * np.array([0, 255, 255])).astype(np.uint8)
    diff = (low != gt)
    changed_map = low.copy()
    changed_map[diff] = low[diff]
    panels = [bgr, to_bgr(gt), to_bgr(low), to_bgr(high), to_bgr(local_f), to_bgr(local_g), ov, to_bgr(high)]
    titles = ["RGB", "GT (trainId)", "Low 512x1024", "High full 1024x2048",
              "Local F-positive", "Local G-positive", "Triggered tiles (yellow)", "Full High ref"]
    for p, t in zip(panels, titles):
        cv2.putText(p, t, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    row1 = np.concatenate(panels[:4], axis=1)
    row2 = np.concatenate(panels[4:], axis=1)
    canvas = np.concatenate([row1, row2], axis=0)
    canvas = cv2.resize(canvas, (2048, 512), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(PIDNET_DIR / "configs" / "cityscapes" / "pidnet_small_cityscapes.yaml"))
    ap.add_argument("--weights", default=str(PIDNET_DIR / "pretrained_models" / "cityscapes" / "PIDNet_S_Cityscapes_val.pt"))
    ap.add_argument("--cache", default="cache/val")
    ap.add_argument("--fit-cache", default="cache/fit")
    ap.add_argument("--img-root", default="data/leftImg8bit")
    ap.add_argument("--calibration", default="results/offline_B/calibration.npz")
    ap.add_argument("--out", default="results/local")
    ap.add_argument("--val-n", type=int, default=100)
    ap.add_argument("--time-n", type=int, default=100)
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    model = load_model(a.cfg, a.weights)
    grid = TileGrid()

    # 预热模型与 cudnn benchmark
    bgr_w = cv2.imread(str(next(Path(a.img_root).glob("*/*/*_leftImg8bit.png"))))
    for _ in range(10):
        xw = read_rgb_tensor(bgr_w, mean, std).cuda()
        _ = model(xw)
        _ = grid.local_labels(model, bgr_w, [0, 5, 17], mean, std)
    torch.cuda.synchronize()

    cal = np.load(a.calibration)
    lookup = (cal["risk"], cal["gain_U"], cal["joint"])
    trees = fit_or_load_trees(a.fit_cache, out / "trees_full_label.pkl", a.radius, 4096, a.seed)
    loc_cache = out / "trees_local_label.pkl"
    if loc_cache.exists():
        with loc_cache.open("rb") as f:
            trees_loc = pickle.load(f)
        if (out / "context_loss.json").exists():
            ctx_info = json.loads((out / "context_loss.json").read_text(encoding="utf-8"))
        else:
            ctx_info = {}
    else:
        trees_loc, ctx_info = build_local_labels(model, grid, a.fit_cache, a.img_root, mean, std, a.radius, 4096, a.seed)
        with loc_cache.open("wb") as f:
            pickle.dump(trees_loc, f)
        (out / "context_loss.json").write_text(json.dumps(ctx_info, indent=2), encoding="utf-8")
        print("Local vs full agreement on fit:", ctx_info, flush=True)

    imgs = {p.stem.replace("_leftImg8bit", ""): p for p in Path(a.img_root).rglob("*_leftImg8bit.png")}
    all_val = sorted(Path(a.cache).glob("*.npz"))
    val_files = all_val[::max(1, len(all_val) // a.val_n)][:a.val_n]
    step = max(1, len(val_files) // a.time_n)
    time_set = {p.stem for p in val_files[::step][:a.time_n]}

    configs = [
        ("low", "offline", "low"),
        ("high_full", "offline", "high"),
        ("entropy_25", "offline", ("entropy", 0.25)),
        ("gain_tree_F_25", "offline", ("gain_tree", 0.25)),
        ("structure_G_25", "offline", ("structure_gain_tree", 0.25)),
        ("local_F_positive", "local", ("gain_positive", 0.25)),
        ("local_G_positive", "local", ("structure_positive", 0.25)),
        ("local_F_loc_positive", "local_loc", ("gain_positive", 0.25)),
        ("local_entropy_25", "local", ("entropy", 0.25)),
        ("local_block4_F", "block", 4),
        ("local_block8_F", "block", 8),
        ("local_block15_F", "block", 15),
    ]
    totals = {name: np.zeros(81, dtype=np.int64) for name, _, _ in configs}
    block_stats = {name: [] for name, mode, _ in configs if mode != "offline"}
    timing = {name: [] for name, _, _ in configs}
    timing["dual_full_offline"] = []
    timing["low_pipeline_only"] = []

    with torch.inference_mode():
        for vi, f in enumerate(val_files):
            z = np.load(f)
            low_c, high_c, u, b, gt = z["low"], z["high"], z["u"], z["b"], z["gt"]
            fixed = fixed_masks(gt, a.width, 19)
            sels_f, scores_f = select_with_scores(low_c, u, b, trees, lookup, a.radius, "B", a.seed + vi)
            sels_loc, _ = select_with_scores(low_c, u, b, trees_loc, lookup, a.radius, "B", a.seed + vi)

            for name, mode, spec in configs:
                if mode == "offline":
                    if spec == "low":
                        sel = np.zeros_like(low_c, dtype=bool)
                    elif spec == "high":
                        sel = np.ones_like(low_c, dtype=bool)
                    else:
                        sel = sels_f[spec]
                    totals[name] += stats(low_c, high_c, gt, sel, 19, a.width, fixed)

            bgr = cv2.imread(str(imgs[f.stem]))
            f_region = band(low_c, a.radius)
            local_finals = {}
            cache_tiles = {}
            for bname, bmode, bspec in configs:
                if bmode == "offline":
                    continue
                if bmode in ("local", "local_loc"):
                    method, q = bspec
                    sel = (sels_f if bmode == "local" else sels_loc)[(method, q)]
                    tiles = grid.tiles_from_mask(sel)
                elif bmode == "block":
                    sel, tiles = block_rank_select(scores_f["gain_score"], f_region, grid, bspec, 0.25)
                missing = tiles - set(cache_tiles)
                if missing:
                    cache_tiles.update(grid.local_labels(model, bgr, missing, mean, std))
                maps = {t: cache_tiles[t] for t in tiles}
                final_map = grid.write_back(low_c, sel, maps)
                totals[bname] += stats(low_c, final_map, gt, sel, 19, a.width, fixed)
                local_finals[bname] = final_map
                block_stats[bname].append((sel.sum(), len(tiles)))

            if len(local_finals) and vi in {0, 1, 2, 5, 10, 20, 30, 50}:
                tiles_vis = np.zeros_like(low_c, dtype=bool)
                for tid in grid.tiles_from_mask(sels_f[("gain_positive", 0.25)]):
                    tr, tc = divmod(tid, grid.cols)
                    tiles_vis[tr*grid.core:(tr+1)*grid.core, tc*grid.core:(tc+1)*grid.core] = True
                ex_dir = out / "examples"
                ex_dir.mkdir(exist_ok=True)
                save_qualitative(ex_dir / f"{f.stem}.jpg", bgr, gt, low_c, high_c,
                                 local_finals["local_F_positive"], local_finals["local_G_positive"], tiles_vis)

            if f.stem in time_set:
                # 预热低清流程
                x = read_rgb_tensor(bgr, mean, std).cuda()
                x0 = F.interpolate(x, size=(512, 1024), mode="bilinear", align_corners=False, antialias=True)
                _ = model(x0)
                torch.cuda.synchronize()
                for name, mode, spec in configs:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    xx = read_rgb_tensor(bgr, mean, std).cuda()
                    xx0 = F.interpolate(xx, size=(512, 1024), mode="bilinear", align_corners=False, antialias=True)
                    lo = model(xx0)
                    a_live = F.interpolate(lo[1].float(), size=(1024, 2048), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
                    torch.cuda.synchronize()
                    if name == "low":
                        torch.cuda.synchronize()
                        timing[name].append((time.perf_counter() - t0) * 1000.0)
                        continue
                    if mode == "offline":
                        hi = model(xx)
                        lhi = F.interpolate(hi[1].float(), size=(1024, 2048), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
                        sel = sels_f[spec] if spec != "high" else np.ones_like(a_live, dtype=bool)
                        final_map = np.where(sel, lhi, a_live)
                        torch.cuda.synchronize()
                        timing[name].append((time.perf_counter() - t0) * 1000.0)
                    else:
                        if mode in ("local", "local_loc"):
                            sel = (sels_f if mode == "local" else sels_loc)[spec]
                            tiles = grid.tiles_from_mask(sel)
                        else:
                            sel, tiles = block_rank_select(scores_f["gain_score"], f_region, grid, spec, 0.25)
                        maps = grid.local_labels(model, bgr, tiles, mean, std)
                        final_map = grid.write_back(a_live, sel, maps)
                        torch.cuda.synchronize()
                        timing[name].append((time.perf_counter() - t0) * 1000.0)
                # 低清 + 高清双整图基线
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                xx = read_rgb_tensor(bgr, mean, std).cuda()
                xx0 = F.interpolate(xx, size=(512, 1024), mode="bilinear", align_corners=False, antialias=True)
                lo = model(xx0)
                hi = model(xx)
                a_l = F.interpolate(lo[1].float(), size=(1024, 2048), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
                h_l = F.interpolate(hi[1].float(), size=(1024, 2048), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
                _ = np.where(sels_f[("gain_positive", 0.25)], h_l, a_l)
                torch.cuda.synchronize()
                timing["dual_full_offline"].append((time.perf_counter() - t0) * 1000.0)

    summary = []
    for name, mode, spec in configs:
        m = metrics(totals[name])
        entry = dict(name=name, **m)
        if name in block_stats:
            arr = np.array(block_stats[name], dtype=float)
            entry["mean_selected_px"] = float(arr[:, 0].mean())
            entry["mean_tiles"] = float(arr[:, 1].mean())
            entry["skip_rate"] = float((arr[:, 1] == 0).mean())
            entry["input_area_ratio"] = float(0.25 + arr[:, 1].mean() * 4.8828125 / 100.0)
        summary.append(entry)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        fields = ["name", "selected", "selected_valid", "changed_valid", "fixed", "damaged",
                  "net_per_100", "mIoU", "boundary_mIoU", "mean_selected_px", "mean_tiles", "skip_rate", "input_area_ratio"]
        w = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)
    trows = [dict(name=name, mean_ms=float(np.mean(arr)), median_ms=float(np.median(arr)),
                  std_ms=float(np.std(arr)), n=len(arr)) for name, arr in timing.items() if arr]
    with (out / "timing.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=["name", "mean_ms", "median_ms", "std_ms", "n"])
        w.writeheader()
        w.writerows(trows)
    for r in summary:
        print(f"{r['name']:24s} mIoU={r['mIoU']:.4f} b_mIoU={r['boundary_mIoU']:.4f} tiles={r.get('mean_tiles', 0):.1f} area={r.get('input_area_ratio', 1):.3f}", flush=True)
    for r in trows:
        print(f"TIME {r['name']:24s} median={r['median_ms']:.1f} ms mean={r['mean_ms']:.1f} ms", flush=True)


def select_with_scores(a, u, b, trees, lookup, radius, source, seed):
    scores = {}
    sels = {}
    for m, q, sel in selections(a, u, b, radius, [0.25], lookup, seed, source, trees, scores):
        sels[(m, q)] = sel
    return sels, scores


if __name__ == "__main__":
    main()
