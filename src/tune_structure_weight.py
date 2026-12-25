"""在调试用图上为联合收益中的结构权重做扫描，只用 fit 拟合、dev 选参。"""
import argparse
import csv
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from boundary_selector import training_rows, features, selections, fixed_masks, stats, metrics, fit_trees


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="cache/fit")
    ap.add_argument("--dev", default="cache/dev")
    ap.add_argument("--out", default="results/weight_sweep_dev.csv")
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--budget", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from boundary_selector import structure_gain, band
    rng = np.random.default_rng(a.seed)
    xs, gains, sgains, weights = [], [], [], []
    for f in sorted(Path(a.fit).glob("*.npz")):
        z = np.load(f)
        a0, h, u, b, gt = z["low"], z["high"], z["u"], z["b"], z["gt"]
        idx = np.flatnonzero(band(a0, a.radius) & (gt != 255))
        n = len(idx)
        sub = rng.choice(idx, size=min(n, 4096), replace=False) if n > 4096 else idx
        y = gt.ravel()[sub]
        gain = (a0.ravel()[sub] != y).astype(np.float32) - (h.ravel()[sub] != y).astype(np.float32)
        xs.append(features(a0, u, b, sub))
        gains.append(gain)
        sgains.append(structure_gain(a0, h, gt, sub))
        weights.append(np.full(len(sub), n / max(1, len(sub)), dtype=np.float64))
    x = np.concatenate(xs)
    gain = np.concatenate(gains)
    sgain = np.concatenate(sgains)
    weight = np.concatenate(weights)
    print(f"Fit samples: {len(x)}, mean pixel gain {gain.mean():.4f}, mean structure gain {sgain.mean():.4f}", flush=True)

    dev_data = []
    for f in sorted(Path(a.dev).glob("*.npz")):
        z = np.load(f)
        dev_data.append((f.stem, z["low"], z["high"], z["u"], z["b"], z["gt"]))

    rows = []
    for w in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        joint = (1.0 - w) * gain + w * sgain
        target = gain if w == 0.0 else joint
        reg = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=60, max_leaf_nodes=15,
            learning_rate=0.08, min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=False, random_state=a.seed)
        reg.fit(x, target, sample_weight=weight / weight.mean())
        tot = np.zeros(81, dtype=np.int64)
        nets = []
        for stem, a0, h, u, b, gt in dev_data:
            fixed = fixed_masks(gt, a.width, 19)
            region = band(a0, a.radius)
            idx = np.flatnonzero(region)
            score = reg.predict(features(a0, u, b, idx))
            order = idx[np.argsort(-score, kind="stable")]
            k = min(len(idx), max(1, round(a.budget * len(idx))))
            sel = np.zeros_like(region)
            sel.flat[order[:k]] = True
            tot += stats(a0, h, gt, sel, 19, a.width, fixed)
        m = metrics(tot)
        rows.append(dict(structure_weight=w, mIoU=m["mIoU"], boundary_mIoU=m["boundary_mIoU"],
                         net_per_100=m["net_per_100"], fixed=m["fixed"], damaged=m["damaged"]))
        print(f"w={w:.1f}: mIoU={m['mIoU']:.4f} boundary_mIoU={m['boundary_mIoU']:.4f} net/100={m['net_per_100']:.2f}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        wcsv = csv.DictWriter(f, list(rows[0]))
        wcsv.writeheader()
        wcsv.writerows(rows)


if __name__ == "__main__":
    main()
