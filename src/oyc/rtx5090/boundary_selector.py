"""PIDNet-S 分割后边缘精修实验。Python 3.10+，pip install numpy scipy scikit-learn threadpoolctl

# 所有命令均在项目根目录执行；缓存输出到根目录下的 cache/
1. python src/boundary_selector.py --self-test
2. 由已有的分割推理循环导出每张图的缓存。下面假设模型输出为
   [辅助类别 logits, 主类别 logits, 边界 logits]，使用前核对输出及边界头权重。
   x 为已归一化的原分辨率 1 x 3 x H x W 图像，y 为 H x W 连续类别 ID，
   无标注时 y=None。fit、val、extra 中的图像标识互不相同。示例:

    from boundary_selector import save_logits
    import torch
    import torch.nn.functional as F
    model.eval()
    with torch.inference_mode():
        x0 = F.interpolate(x, size=(512, 1024), mode='bilinear',
                           align_corners=False, antialias=True)
        lo = model(x0)
        hi = model(x)
        save_logits(f"cache/{split}/{image_id}.npz", lo[1], hi[1],
                    x.shape[-2:], gt=y, boundary_logit=lo[2])

   仅有语义输出时传入两个主输出张量，省略 boundary_logit，运行时加 --proxy。
   或直接 np.savez(path,low=a,high=r,u=h,b=b,gt=y)，全部数组 H x W。
3. python src/boundary_selector.py --fit cache/fit --eval cache/val --out tree_results
   可选 --extra cache/extra --budgets 0.10 0.25 0.50 --examples 5
   仅用 low、u、b 排名；high 只用于生成候选结果、拟合收益和离线测评。
   脚本不含数据集、网络或权重，运行时间不代表模型推理延迟。
   建议按图片或拍摄序列划分 fit / eval，切勿混用同一场景的相邻裁剪。
4. 查看 summary.csv，每个预算分别比较：
   entropy 高熵、gain_UB 原分箱、gain_tree_ub 同输入回归、
   gain_tree_no_b 去掉 B、risk_tree 同输入预测初始错误、gain_tree 预测净收益。
   gain_positive 只用正收益点（至多 K 个），单独看覆盖量，不与固定 K 混报。
   --proxy 表示用预测轮廓接近度替代 B。此时不能检验 D 分支价值。
   mIoU / boundary_mIoU 为 0 到 1 的比例，后者是固定宽度的多类边缘实现。
   net_per_100 是每 100 个选中且有标注的点中，改对数减改错数。
   gain_ranks.csv 为评估集按图内分数五等分的诊断结果，1 为最高分组。
   仅用有效标注统计，先排名再忽略无效位置。若排序有效，高分组应有更高实际净收益。
   默认导出前 3 张评估图的策略分数和选点掩码，extra 无标注图全部导出。
   fit_rows.npz 存储拟合用的小样本、特征和权重，可用 fit_trees 重新拟合。

   研究参考：Jitkrittum et al., When Does Confidence-Based Cascade Deferral Suffice?
   NeurIPS 2023, Table 1, Diff-01。此处把分类器的对错差用于同一模型的
   两种分辨率，并用树回归预测边缘像素的净收益。不是该论文的复现实验。
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from scipy.ndimage import maximum_filter, minimum_filter, distance_transform_edt


def save_logits(path, low_logits, high_logits, hw, gt=None, boundary_logit=None,
                align_corners=False):
    """一次一张。先插值浮点 logits 再取类别。GT 须在输出坐标系，忽略值 255。"""
    import torch
    import torch.nn.functional as F

    def up(t):
        if t.ndim != 4 or t.shape[0] != 1:
            raise ValueError("Expected logits [1,C,H,W]")
        return F.interpolate(t.float(), size=tuple(hw), mode="bilinear",
                             align_corners=align_corners)[0]
    with torch.inference_mode():
        c = low_logits.shape[1]
        if c < 2 or high_logits.shape[1] != c:
            raise ValueError("Mismatch between semantic heads")
        z = up(low_logits)
        p = z.softmax(0)
        data = dict(low=z.argmax(0).cpu().numpy().astype(np.int32),
                    u=(-torch.special.xlogy(p, p).sum(0) / np.log(c)).clamp(0, 1).cpu().numpy())
        del p, z
        data["high"] = up(high_logits).argmax(0).cpu().numpy().astype(np.int32)
        if boundary_logit is not None:
            if boundary_logit.shape[1] != 1:
                raise ValueError("Boundary head needs a single logit channel")
            data["b"] = up(boundary_logit)[0].sigmoid().cpu().numpy()
        if gt is not None:
            if torch.is_tensor(gt):
                gt = gt.detach().cpu().numpy()
            data["gt"] = np.asarray(gt).squeeze()
            if data["gt"].shape != tuple(hw):
                raise ValueError("GT and output must be aligned")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data)


def band(a, radius):
    """像素周围 (2r+1) x (2r+1) 窗口内至少有两类（与 scipy maximum/minimum_filter 等价）。"""
    size = 2 * radius + 1
    a = np.asarray(a)
    if 0 <= a.min() and a.max() < 255:
        import cv2
        k = np.ones((size, size), np.uint8)
        au = a.astype(np.uint8, copy=False)
        mx = cv2.dilate(au, k, borderType=cv2.BORDER_REPLICATE)
        mn = cv2.erode(au, k, borderType=cv2.BORDER_REPLICATE)
        return mx != mn
    return maximum_filter(a, size, mode="nearest") != minimum_filter(a, size, mode="nearest")


def read(path, classes, proxy, labeled=True):
    with np.load(path, allow_pickle=False) as z:
        a, high, u = [z[k] for k in ("low", "high", "u")]
        gt = z["gt"] if labeled else None
        if proxy:
            edge = band(a, 1)
            b = np.exp(-distance_transform_edt(~edge)/3) if edge.any() else np.zeros_like(u)
        elif "b" in z:
            b = z["b"]
        else:
            raise ValueError(f"{path}: missing b. Use --proxy for the whole experiment.")
    if a.ndim != 2 or not a.size:
        raise ValueError(f"{path}: expected nonempty H x W arrays")
    for x in (a, high, u, b) + ((gt,) if labeled else ()):
        if x.shape != a.shape:
            raise ValueError(f"{path}: shapes differ")
    for x in (a, high) + ((gt,) if labeled else ()):
        bad = (x < 0) | (x >= classes)
        if x is gt and labeled:
            bad &= x != 255
        if not np.issubdtype(x.dtype, np.integer) or bad.any():
            raise ValueError(f"{path}: bad label IDs. Map to train IDs before caching.")
    for v in (u, b):
        if not np.isfinite(v).all() or v.min() < -1e-5 or v.max() > 1.00001:
            raise ValueError(f"{path}: u and b must be finite probabilities/scores in [0,1]")
    return a, high, np.clip(u, 0, 1), np.clip(b, 0, 1), gt


def bins(u, b):
    # 10 档 sqrt(U) 给予低熵区更多分辨率。B 等宽分为 5 档。
    i = np.minimum((np.sqrt(u.astype(float)) * 10).astype(int), 9)
    j = np.minimum((b.astype(float) * 5).astype(int), 4)
    return i * 5 + j


def fit_one(table, a, high, u, b, gt, radius):
    valid = band(a, radius) & (gt != 255)
    k = bins(u[valid], b[valid])
    wrong = (a[valid] != gt[valid]).astype(float)
    gain = wrong - (high[valid] != gt[valid]).astype(float)
    for i, v in enumerate((None, wrong, gain)):
        table[i] += np.bincount(k, weights=v, minlength=50)


def rates(table, prior=100):
    n, err, gain = table
    if not n.sum():
        raise ValueError("No valid prediction-band pixels in calibration split")
    def smooth(z, counts):
        mean = z.sum() / counts.sum()
        return (z + prior * mean) / (counts + prior)
    def marginal(v):
        return v.reshape(10, 5).sum(axis=1)
    return smooth(err, n), smooth(marginal(gain), marginal(n)), smooth(gain, n)


def features(a, u, b, idx):
    """U、B、至预测轮廓距离、5x5 邻域中与中心类别不同的像素比例。
    idx 为最终预测坐标系中的一维下标。只读取低分辨率一侧的信息。
    """
    if not len(idx):
        return np.empty((0, 4), dtype=np.float32)
    thin = band(a, 1)
    import cv2
    # OpenCV 精确 L2 距离变换与 distance_transform_edt 误差仅浮点精度，速度快约 15 倍
    distance = cv2.distanceTransform((~thin).astype(np.uint8), cv2.DIST_L2, 0).ravel()[idx]
    other = np.zeros(len(idx), np.float32)
    row, col = np.unravel_index(idx, a.shape)
    here = a[row, col]
    padded = np.pad(a, 2, mode='edge')
    for k in range(5):
        for l in range(5):
            if (k,l) != (2,2):
                other += (padded[row+k, col+l] != here)
    return np.column_stack([u.ravel()[idx], b.ravel()[idx], distance,
                            other / 24.0]).astype(np.float32)


def structure_gain(a, high, gt, idx):
    """只改中心像素时，中心与上下左右邻居的同类关系错误减少量 / 有效邻居数。

    跳过图外邻居与 gt == 255 的邻居；中心点本身有效但没有有效邻居时记为 0。
    """
    if not len(idx):
        return np.empty(0, dtype=np.float32)
    a32, h32, g32 = (np.asarray(v, dtype=np.int32) for v in (a, high, gt))
    pad_a = np.pad(a32, 1, mode='edge')
    pad_h = np.pad(h32, 1, mode='edge')
    pad_g = np.pad(g32, 1, constant_values=-1)
    r, c = np.unravel_index(idx, a.shape)
    rp, cp = r + 1, c + 1
    total_err_before = np.zeros(len(idx), np.float32)
    total_err_after = np.zeros(len(idx), np.float32)
    n_valid = np.zeros(len(idx), np.float32)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rn, cn = rp + dr, cp + dc
        neighbor_gt = pad_g[rn, cn]
        valid = (neighbor_gt >= 0) & (neighbor_gt != 255)
        gt_same = pad_g[rn, cn] == g32.ravel()[idx]
        before_same = pad_a[rn, cn] == a32.ravel()[idx]
        after_same = pad_a[rn, cn] == h32.ravel()[idx]
        total_err_before += (valid & (before_same != gt_same)).astype(np.float32)
        total_err_after += (valid & (after_same != gt_same)).astype(np.float32)
        n_valid += valid.astype(np.float32)
    out = np.zeros(len(idx), dtype=np.float32)
    ok = n_valid > 0
    out[ok] = (total_err_before[ok] - total_err_after[ok]) / n_valid[ok]
    return out


def training_rows(a, high, u, b, gt, radius, limit, rng, structure_weight=0.3):
    idx = np.flatnonzero(band(a, radius) & (gt != 255))
    n = len(idx)
    if n == 0:
        return None
    if n > limit:
        idx = rng.choice(idx, size=limit, replace=False)
    # 只在有标注的拟合集生成监督目标。0 包括两次都对和两次都错。
    y = gt.ravel()[idx]
    wrong = (a.ravel()[idx] != y).astype(np.float32)
    gain = wrong - (high.ravel()[idx] != y).astype(np.float32)
    sgain = structure_gain(a, high, gt, idx)
    joint = (1.0 - structure_weight) * gain + structure_weight * sgain
    # 每张图均匀抽样，按入样概率的倒数恢复不同图片的相对像素权重。
    weight = np.full(len(idx), n / len(idx), dtype=np.float64)
    return features(a, u, b, idx), wrong, gain, weight, joint


def fit_trees(x, wrong, gain, weight, joint=None, seed=42):
    """先验固定的模型复杂度。验证图片不用于拟合、选择轮数或早停。"""
    if len(x) == 0:
        raise ValueError("No valid edge pixels in fit images")
    if joint is None:
        joint = gain
    models = {}
    for name, cols, target in [
            ("risk_tree", [0, 1, 2, 3], wrong),
            ("gain_tree_ub", [0, 1], gain),
            ("gain_tree_no_b", [0, 2, 3], gain),
            ("gain_tree", [0, 1, 2, 3], gain),
            ("structure_gain_tree", [0, 1, 2, 3], joint)]:
        reg = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=60, max_leaf_nodes=15,
            learning_rate=0.08, min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=False, random_state=seed)
        reg.fit(x[:, cols], target, sample_weight=weight / weight.mean())
        models[name] = cols, reg
    return models


def predict_scores(models, x):
    result = {}
    for name, (cols, reg) in models.items():
        pred = reg.predict(x[:, cols]) if len(x) else np.empty(0)
        result[name] = np.clip(pred, 0 if name == "risk_tree" else -1, 1)
    return result


def selections(a, u, b, radius, budgets, lookup, seed, source="B", models=None,
               export_scores=None):
    """只根据初始预测及其信号选点，绝不读取 GT 或高分辨率候选。"""
    mask = band(a, radius)
    idx = np.flatnonzero(mask)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    risk, gain_u, gain_ub = lookup
    ub = bins(u.ravel()[idx], b.ravel()[idx])
    scores = [("random", None), ("entropy", u.ravel()[idx]),
              ("boundary" if source == "B" else "proximity", b.ravel()[idx]),
              ("risk_U" + source, risk[ub]), ("gain_U", gain_u[ub//5]),
              ("gain_U" + source, gain_ub[ub])]
    if models is not None:
        forecasts = predict_scores(models, features(a, u, b, idx))
        if source == "P":
            forecasts["gain_tree_up"] = forecasts.pop("gain_tree_ub")
        scores.extend(forecasts.items())
        scores.append(("gain_positive", forecasts["gain_tree"]))
        scores.append(("structure_positive", forecasts["structure_gain_tree"]))
        if export_scores is not None:
            gain_map = np.full(a.shape, np.nan, np.float64)
            gain_map.flat[idx] = forecasts["gain_tree"]
            export_scores["gain_score"] = gain_map
            joint_map = np.full(a.shape, np.nan, np.float64)
            joint_map.flat[idx] = forecasts["structure_gain_tree"]
            export_scores["structure_gain_score"] = joint_map
    yield "low", 0., np.zeros_like(mask)
    yield "high", None, np.ones_like(mask)
    yield "all_band", 1., mask
    for method, score in scores:
        # 每种方法共用同一随机顺序处理并列，每张图的多个预算使用同一排序。
        order = idx if score is None else idx[np.argsort(-score.astype(float), kind="stable")]
        if method in ("gain_positive", "structure_positive"):
            # 按分数降序，移除末尾的非正点，不强行用满预算。
            order = order[:np.count_nonzero(score > 0)]
        for q in budgets:
            k = min(len(idx), max(1, round(q*len(idx)))) if len(idx) else 0
            take = np.zeros_like(mask)
            take.flat[order[:k]] = True
            yield method, q, take


def hist(x, c):
    return np.bincount(x.astype(np.int64, copy=False), minlength=c)


def stats(a, high, gt, selected, classes, width, fixed):
    """可相加的像素计数。预测与真值分别生成各自的边缘带。"""
    valid, safe, ground, gt_full, gt_band = fixed
    out = np.where(selected, high, a)
    pred_band = band(out, width) & safe
    good = valid & (out == gt)
    base_good = valid & (a == gt)
    head = [selected.sum(), (selected & valid).sum(), (valid & (out != a)).sum(),
            (good & ~base_good).sum(), (base_good & ~good).sum()]
    parts = [np.array(head, dtype=np.int64)]
    for pm, gm, target in ((valid, valid, gt_full), (pred_band, ground, gt_band)):
        inter = hist(out[pm & gm & good], classes)
        union = hist(out[pm], classes) + target - inter
        parts.extend((inter, union))
    return np.concatenate(parts)


def fixed_masks(gt, width, c):
    valid = gt != 255
    import cv2
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    safe = cv2.dilate((~valid).astype(np.uint8), k, borderType=cv2.BORDER_REPLICATE) == 0
    ground = band(gt, width) & safe
    return valid, safe, ground, hist(gt[valid], c), hist(gt[ground], c)


def fraction(x, y):
    return float(x/y) if y else float("nan")


def metrics(arr):
    n, v, change, fixes, harms = arr[:5]
    i, z, bi, bz = np.split(arr[5:], 4)
    def mean(i, z):
        ok = z > 0
        return float(np.mean(i[ok]/z[ok])) if ok.any() else float("nan")
    return dict(selected=int(n), selected_valid=int(v), changed_valid=int(change),
                fixed=int(fixes), damaged=int(harms), net_per_100=fraction(100*(fixes-harms), v),
                mIoU=mean(i, z), boundary_mIoU=mean(bi, bz))


def record_bins(diag, a, high, u, gt, candidate):
    valid = candidate & (gt != 255)
    k = np.minimum((u[valid].astype(float)*5).astype(int), 4)
    wrong = a[valid] != gt[valid]
    improves = wrong & (high[valid] == gt[valid])
    harms = ~wrong & (high[valid] != gt[valid])
    for i, v in enumerate((None, wrong, improves, harms)):
        diag[i] += np.bincount(k, weights=v, minlength=5)


def csvwrite(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    def files(folder):
        paths = sorted(Path(folder).glob("*.npz"))
        if not paths:
            raise ValueError(f"No .npz files in {folder}")
        return paths
    fit, val = files(args.fit), files(args.eval)
    extra = files(args.extra) if args.extra else []
    paths = fit + val + extra
    if len({p.stem for p in paths}) != len(paths) or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Use unique image IDs and separate images across splits")
    root = Path(args.out)
    root.mkdir(exist_ok=True, parents=True)
    if any(root.resolve() == p.parent.resolve() for p in paths):
        raise ValueError("Output must be separate from inputs")
    source = "P" if args.proxy else "B"
    table = np.zeros((3, 50))
    rows = []
    sample_rng = np.random.default_rng(args.seed)
    for path in fit:
        data = read(path, args.classes, args.proxy)
        fit_one(table, *data, args.radius)
        row = training_rows(*data, args.radius, args.max_samples, sample_rng,
                            args.structure_weight)
        if row is not None:
            rows.append(row)
    if not rows:
        raise ValueError("No valid edge pixels in fitting split")
    x, wrong, gain, weight, joint = [np.concatenate(items) for items in zip(*rows)]
    del rows
    np.savez_compressed(root/"fit_rows.npz", x=x, wrong=wrong, gain=gain, weight=weight,
                        joint=joint, seed=args.seed, source=source, radius=args.radius)
    models = fit_trees(x, wrong, gain, weight, joint, args.seed)
    print("Training examples by label:", dict(zip(["-1","0","+1"],
          np.bincount((gain+1).astype(int),minlength=3).tolist())))
    if not np.any(gain):
        print("Warning: no changes in correctness in the sample. Check inputs and alignment.")
    lookup = rates(table)
    np.savez(root/"calibration.npz", counts=table, risk=lookup[0], gain_U=lookup[1],
             joint=lookup[2], source=source, radius=args.radius)
    (root/"run.json").write_text(json.dumps(dict(config=vars(args), fit=[p.stem for p in fit],
        evaluation=[p.stem for p in val], extra=[p.stem for p in extra]), indent=2), encoding="utf-8")
    totals, individual, diag = {}, [], np.zeros((4, 5))
    ranks = np.zeros((5, 4))
    for j, path in enumerate(val+extra):
        labeled = j < len(val)
        a, high, u, b, gt = read(path, args.classes, args.proxy, labeled)
        region = band(a, args.radius)
        if labeled:
            fixed = fixed_masks(gt, args.width, args.classes)
            record_bins(diag, a, high, u, gt, region)
        export = (not labeled) or (j < args.examples)
        if export:
            samples = dict(low=a, high=high, region=region)
        score_export = {}
        for method, q, sel in selections(a, u, b, args.radius, args.budgets,
                                          lookup, args.seed+j, source, models,
                                          score_export):
            if labeled:
                s = stats(a, high, gt, sel, args.classes, args.width, fixed)
                key = (method, q)
                totals[key] = totals.get(key, 0) + s
                individual.append(dict(image=path.stem, method=method, band_fraction=q,
                                       band_size=int(region.sum()), **metrics(s)))
            if export and method in ("entropy", "gain_U"+source, "gain_tree", "gain_positive",
                                     "structure_gain_tree", "structure_positive"):
                key = f"{method}_{q:g}"
                samples[key + "_mask"] = sel
                samples[key] = np.where(sel, high, a)
        if labeled:
            # 仅用于诊断。按分数排序完成后，才用真值核对分组的实际效果。
            locations = np.flatnonzero(region)
            np.random.default_rng(args.seed+j).shuffle(locations)
            pred = score_export['gain_score'].ravel()
            locations = locations[np.argsort(-pred[locations], kind='stable')]
            for group, pos in enumerate(np.array_split(locations, 5)):
                pos = pos[gt.ravel()[pos] != 255]
                before = a.ravel()[pos] == gt.ravel()[pos]
                after = high.ravel()[pos] == gt.ravel()[pos]
                ranks[group] += [len(pos), pred[pos].sum(dtype=float),
                                 (~before & after).sum(), (before & ~after).sum()]
        if export:
            samples.update(score_export)
            dest = root/("examples" if labeled else "extra")
            dest.mkdir(exist_ok=True)
            np.savez_compressed(dest/path.name, **samples)
    summary = [dict(method=m, band_fraction=q, **metrics(s)) for (m, q), s in totals.items()]
    csvwrite(root/"summary.csv", summary)
    csvwrite(root/"per_image.csv", individual)
    csvwrite(root/"entropy_bins.csv", [
        dict(u_min=i/5, u_max=(i+1)/5, valid=int(n), error_rate=fraction(e,n),
             fix_rate=fraction(f,n), harm_rate=fraction(h,n), net_per_100=fraction(100*(f-h),n))
        for i,(n,e,f,h) in enumerate(diag.T)])
    csvwrite(root/"gain_ranks.csv", [
        dict(rank_group=i+1, valid=int(n), mean_score=fraction(score,n),
             fixed=int(f), damaged=int(h), actual_net_per_100=fraction(100*(f-h),n))
        for i,(n,score,f,h) in enumerate(ranks)])
    print(f"Calibration {len(fit)}, evaluation {len(val)}, extra {len(extra)}. Results: {root}")


def self_test():
    y = np.zeros((10, 24), dtype=np.uint8)
    y[:, 12:] = 1
    a = y.copy()
    a[:, 11] = 1
    r = y.copy()
    r[:, 10] = 1
    r[:, 1] = 1                  # 带外不能修改
    b = np.zeros_like(y, dtype=float)
    b[:, 11] = .96
    u = b*.12
    u[:, [1, 10]] = .95
    t = np.zeros((3, 50))
    fit_one(t, a, r, u, b, y, 2)
    assert t[0].sum() == 40 and t[2].sum() == 0
    fixed = fixed_masks(y, 1, 2)
    for m, q, sel in selections(a, u, b, 2, [.25, .5], rates(t), 12):
        if m != "high":
            assert not (sel & ~band(a,2)).any()
            assert sel.sum() == round(q*40)
        scores = metrics(stats(a, r, y, sel, 2, 1, fixed))
        if m == "gain_UB" and q == .25:
            assert scores["net_per_100"] == 100 and scores["boundary_mIoU"] == 1
        if m == "entropy" and q == .25:
            assert scores["net_per_100"] == -100
    for m, _, sel in selections(y*0, u, b, 2, [.25], rates(t), 12):
        assert m == "high" or not sel.any()
    # 合成数据中同一类信号总是对应同一方向的变化，测试学习、排序与掩码。
    samples = training_rows(a, r, u, b, y, 2, 100, np.random.default_rng(0))
    trees = fit_trees(*(np.tile(q, (60,1) if q.ndim==2 else 60) for q in samples))
    for m, q, sel in selections(a, u, b, 2, [.25, .5], rates(t), 12, models=trees):
        if m != "high":
            assert not (sel & ~band(a,2)).any()
        if m == "gain_tree" and q == .25:
            assert (sel == (b > .9)).all()
        if m in ("gain_positive", "structure_positive"):
            assert sel.sum() <= round(q*40)
    for m, _, sel in selections(y*0, u, b, 2, [.25], rates(t), 12, models=trees):
        assert m == "high" or not sel.any()
    # 组员指南 5.2 的手算例子：GT = 车*6 路*2，Low = 车*3 路*5。
    y1 = np.array([[0, 0, 0, 0, 0, 0, 1, 1]])
    a1 = np.array([[0, 0, 0, 1, 1, 1, 1, 1]])
    h4 = np.array([[0, 0, 0, 0, 1, 1, 1, 1]])
    h5 = np.array([[0, 0, 0, 1, 0, 1, 1, 1]])
    sg4 = structure_gain(a1, h4, y1, np.array([3]))[0]
    sg5 = structure_gain(a1, h5, y1, np.array([4]))[0]
    assert np.isclose(sg4, 0.0) and np.isclose(sg5, -1.0)
    j4 = 0.7 * 1.0 + 0.3 * sg4
    j5 = 0.7 * 1.0 + 0.3 * sg5
    assert np.isclose(j4, 0.7) and np.isclose(j5, 0.4)
    # 无有效邻居与忽略邻居的处理
    assert structure_gain(np.zeros((1,1),int), np.ones((1,1),int), np.array([[0]]), np.array([0]))[0] == 0.0
    a = np.zeros((3,3), int)
    h = a.copy()
    h[1,1] = 1
    g = np.full_like(a, 255)
    g[1,1] = 1
    assert structure_gain(a,h,g,np.array([4]))[0] == 0
    g[0,1] = 1
    assert structure_gain(a,h,g,np.array([4]))[0] == -1
    print("Synthetic checks passed, including ignored neighbors. No real model inference was run.")


def main():
    p = argparse.ArgumentParser(description="Offline evaluation of PIDNet-S boundary refinement")
    p.add_argument("--fit")
    p.add_argument("--eval")
    p.add_argument("--extra")
    p.add_argument("--out", default="tree_results")
    p.add_argument("--max-samples", type=int, default=4096,
                   help="maximum supervised pixels per training image for tree models")
    p.add_argument("--classes", type=int, default=19)
    p.add_argument("--radius", type=int, default=5)
    p.add_argument("--width", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--budgets", type=float, nargs="+", default=[.25])
    p.add_argument("--structure-weight", type=float, default=0.3,
                   help="weight of structure gain in joint gain label (default 0.3)")
    p.add_argument("--proxy", action="store_true", help="Use contour proximity, not the D head")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.fit or not a.eval:
        p.error("--fit and --eval are required")
    if not 2 <= a.classes <= 255 or min(a.width,a.radius,a.max_samples) < 1 or min(a.seed,a.examples) < 0:
        p.error("Invalid classes, radius, width, seed or examples")
    if len(set(a.budgets)) != len(a.budgets) or not all(0 < q < 1 for q in a.budgets):
        p.error("Use distinct fractions between 0 and 1. all_band is included automatically.")
    run(a)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
