"""从实测结果生成 CVPR 论文与幻灯片使用的图表。"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import cv2

from extract_cache import colorize, PALETTE

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fig_method_bars(offline_rows, out_path):
    mapping = [
        ("low", "A: Low 512x1024"),
        ("high", "B: High 1024x2048"),
        ("random", "C: Random"),
        ("entropy", "D: Entropy"),
        ("risk_tree", "E: Risk tree"),
        ("gain_tree", "F: Pixel gain"),
        ("structure_gain_tree", "G: Joint gain"),
        ("gain_tree_no_b", "F w/o B"),
    ]
    labels, bm, m = [], [], []
    for key, lab in mapping:
        r = next((r for r in offline_rows if r["method"] == key and r["band_fraction"] in ("0.25", "0.25") ), None)
        if r is None and key in ("low", "high"):
            r = next(r for r in offline_rows if r["method"] == key)
        labels.append(lab)
        m.append(float(r["mIoU"]) * 100)
        bm.append(float(r["boundary_mIoU"]) * 100)
    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(8.6, 3.4), dpi=200)
    w = 0.38
    ax1.bar(x - w/2, m, w, label="Full mIoU (%)", color="#4C78A8")
    ax2 = ax1.twinx()
    ax2.bar(x + w/2, bm, w, label="Boundary mIoU (%)", color="#F58518")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    ax1.set_ylabel("Full mIoU (%)", color="#4C78A8")
    ax2.set_ylabel("Boundary mIoU (%)", color="#F58518")
    ax1.set_ylim(0, max(m) * 1.2)
    ax2.set_ylim(0, max(bm) * 2.2)
    for xi, v in zip(x - w/2, m):
        ax1.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color="#2F5B85")
    for xi, v in zip(x + w/2, bm):
        ax2.text(xi, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="#B85E0B")
    ax1.set_title("Equal 25% candidate-band budget on fixed 100-image Cityscapes val subset")
    fig.tight_layout()
    fig.savefig(out_path)
    fig.savefig(str(out_path).replace(".pdf", ".png"))
    plt.close(fig)


def fig_weight_sweep(rows, out_path):
    w = [float(r["structure_weight"]) for r in rows]
    bm = [float(r["boundary_mIoU"]) * 100 for r in rows]
    n100 = [float(r["net_per_100"]) for r in rows]
    fig, ax1 = plt.subplots(figsize=(5.2, 3.1), dpi=200)
    ax1.plot(w, bm, "o-", color="#4C78A8", label="Boundary mIoU (%)")
    ax1.set_xlabel("Structure weight w in joint gain (1-w)G_pixel + w G_struct")
    ax1.set_ylabel("Boundary mIoU (%)", color="#4C78A8")
    ax1.tick_params(axis="y", labelcolor="#4C78A8")
    ax1.set_ylim(min(bm) - 0.6, max(bm) + 0.4)
    ax2 = ax1.twinx()
    ax2.plot(w, n100, "s--", color="#E45756", label="Net corrected per 100")
    ax2.set_ylabel("Net corrected per 100 selected", color="#E45756")
    ax2.set_ylim(5, 36)
    ax2.tick_params(axis="y", labelcolor="#E45756")
    ax1.set_title("Structure-weight sweep on 30 dev images (fit = 100)")
    fig.tight_layout()
    fig.savefig(out_path)
    fig.savefig(str(out_path).replace(".pdf", ".png"))
    plt.close(fig)


def fig_gain_ranks(rows, out_path):
    groups = [int(r["rank_group"]) for r in rows]
    pred = [float(r["mean_score"]) * 100 for r in rows]
    actual = [float(r["actual_net_per_100"]) for r in rows]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(4.8, 3.0), dpi=200)
    ax.bar(x - 0.18, pred, 0.36, label="Predicted gain ×100", color="#BAB0AC")
    ax.bar(x + 0.18, actual, 0.36, label="Actual net per 100", color="#4C78A8")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Top 20%\n(grp 1)", "2", "3", "4", "Bottom 20%\n(grp 5)"], fontsize=8)
    ax.set_ylabel("Gain score / net corrected per 100")
    ax.set_title("Score quantiles vs actual refinement gain")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    fig.savefig(str(out_path).replace(".pdf", ".png"))
    plt.close(fig)


def fig_quality_speed(offline_rows, local_rows, timing_rows, out_path):
    def t_row(n):
        return next((float(r["median_ms"]) for r in timing_rows if r["name"] == n), None)
    r_low = next(r for r in offline_rows if r["method"] == "low")
    r_high = next(r for r in offline_rows if r["method"] == "high")
    r_off = next(r for r in offline_rows if r["method"] == "gain_tree" and r["band_fraction"] == "0.25")
    t = {k: t_row(k) for k in ("low", "high_full", "dual_full_offline",
                                "local_F_positive", "local_entropy_25",
                                "local_block4_F", "local_block8_F", "local_block15_F")}
    points = [
        ("Low only", t["low"], float(r_low["boundary_mIoU"]) * 100, (10, -14), "#4C78A8"),
        ("High full only", t["high_full"], float(r_high["boundary_mIoU"]) * 100, (12, -12), "#4C78A8"),
        ("Low + High full (offline)", t["dual_full_offline"], float(r_off["boundary_mIoU"]) * 100, (-60, 12), "#7F7F7F"),
    ]
    labels_loc = {
        "local_F_positive": ("Local F (25.4 tiles)", (10, -12)),
        "local_entropy_25": ("Local entropy (18.2 tiles)", (12, 6)),
        "local_block4_F": ("K=4", (-38, -24)),
        "local_block8_F": ("K=8", (12, 4)),
        "local_block15_F": ("K=15", (10, -16)),
    }
    for r in local_rows:
        if r["name"] in labels_loc and t[r["name"]]:
            lab, off = labels_loc[r["name"]]
            points.append((lab, t[r["name"]], float(r["boundary_mIoU"]) * 100, off, "#F58518"))
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=200)
    for name, x, y, off, col in points:
        ax.scatter(x, y, color=col, s=46, zorder=3)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=off, fontsize=8)
    ax.set_xlabel("End-to-end median latency per image (ms, RTX 4060 Laptop)")
    ax.set_ylabel("Boundary mIoU (%)")
    ax.set_title("Boundary accuracy vs end-to-end latency (100 val images)")
    ax.set_xlim(20, 620)
    ax.set_ylim(8.0, 23.5)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    fig.savefig(str(out_path).replace(".pdf", ".png"))
    plt.close(fig)


def fig_qualitative_crops(val_files, local_summary_dir, out_path, n_rows=2):
    from boundary_selector import fixed_masks, stats, metrics, band
    rows_im = []
    chosen = [val_files[0], val_files[min(len(val_files)-1, 30)], val_files[min(len(val_files)-1, 80)]][:n_rows]
    for p in chosen:
        z = np.load(p)
        low, high, gt = z["low"], z["high"], z["gt"]
        stem = p.stem
        img_bgr = cv2.imread(str(ROOT / "data" / "leftImg8bit" / "val" / stem.split("_")[0] / f"{stem}_leftImg8bit.png"))
        # 找低清与高清差异较多且 GT 有变化的 384x384 裁剪窗口
        diff = (low != high) & (gt != 255)
        from scipy.ndimage import uniform_filter
        density = uniform_filter(diff.astype(np.float32), 129)
        cy, cx = np.unravel_index(np.argmax(density), density.shape)
        r0, r1 = max(0, min(1024 - 384, cy - 192)), max(0, min(1024 - 384, cy - 192)) + 384
        c0, c1 = max(0, min(2048 - 384, cx - 192)), max(0, min(2048 - 384, cx - 192)) + 384
        sl = np.s_[r0:r1, c0:c1]
        b_crop = img_bgr[sl]
        gt_crop = colorize(gt[sl])
        low_crop = colorize(low[sl])
        high_crop = colorize(high[sl])
        # 用 Local F-positive 离线结果（低清与整图高清替换掩码）做并列展示
        local_dir = ROOT / "results" / "offline_B" / "examples" / f"{stem}.npz"
        f_pred = low.copy()
        if local_dir.exists():
            ez = np.load(local_dir)
            if "gain_positive_0.25_mask" in ez:
                f_pred = np.where(ez["gain_positive_0.25_mask"], high, low)
        f_crop = colorize(f_pred[sl])
        # 差异强调：低清与 GT 不同的像素标红
        err_low = (low[sl] != gt[sl]) & (gt[sl] != 255)
        gt_hl = gt_crop.copy()
        gt_hl[err_low] = [255, 40, 40]
        panels = [cv2.cvtColor(b_crop, cv2.COLOR_BGR2RGB), gt_crop, low_crop, high_crop, f_crop, gt_hl]
        rows_im.append(panels)
    fig, axes = plt.subplots(len(rows_im), 6, figsize=(13.2, 2.3 * len(rows_im)), dpi=180)
    titles = ["RGB (384×384 crop)", "GT (red = low-err)", "Low 512×1024", "High full", "F-positive (25%)", "GT with low errors"]
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, fontsize=9)
    for i in range(len(rows_im)):
        for j in range(6):
            axes[i, j].imshow(rows_im[i][j], interpolation="nearest", aspect="equal")
            axes[i, j].axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(str(out_path).replace(".pdf", ".png"), bbox_inches="tight")
    plt.close(fig)


def fig_pipeline_diagram(out_path):
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EEF3FA", ec="#4C78A8"):
        r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1.2)
        ax.add_patch(r)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=8.2)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333333"))

    box(0.1, 1.8, 1.5, 1.0, "Input RGB\n1024×2048")
    box(2.0, 2.1, 1.5, 0.7, "Downscale\n512×1024")
    box(4.0, 2.1, 1.6, 0.7, "Frozen\nPIDNet-S", fc="#DCE8F8")
    box(6.0, 2.0, 1.8, 0.9, "Band (11×11)\n+ U, B, d, a\n+ gain trees")
    box(8.3, 2.0, 1.5, 0.9, "Select points\n(gain > 0 /\nbudget)", fc="#FFF3D6", ec="#D59B0F")
    arrow(1.6, 2.3, 2.0, 2.45)
    arrow(3.5, 2.45, 4.0, 2.45)
    arrow(5.6, 2.45, 6.0, 2.45)
    arrow(7.8, 2.45, 8.3, 2.45)

    box(2.0, 0.3, 2.0, 1.1, "Core tiles 256×256\n(4×8 = 32 tiles)\n+ 32 px context → 320²", fc="#FDF0EE", ec="#E45756")
    box(4.6, 0.3, 1.7, 1.1, "Same frozen\nPIDNet-S on\nselected tiles", fc="#DCE8F8")
    box(6.8, 0.3, 1.6, 1.1, "Strip margin,\nwrite back only\nselected pixels", fc="#E8F5E9", ec="#54A24B")
    box(8.7, 0.3, 1.2, 1.1, "Final\nlabel map", fc="#E8F5E9", ec="#54A24B")
    arrow(0.85, 1.8, 2.2, 1.4)
    ax.text(1.25, 1.62, "original pixels", fontsize=6.8)
    arrow(9.05, 2.0, 3.2, 1.4)
    arrow(4.0, 0.85, 4.6, 0.85)
    arrow(6.3, 0.85, 6.8, 0.85)
    arrow(8.4, 0.85, 8.7, 0.85)
    fig.tight_layout()
    fig.savefig(out_path)
    fig.savefig(str(out_path).replace(".pdf", ".png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="report/paper/figs")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    off_b_path = ROOT / "results" / "offline_B" / "summary.csv"
    off_rows = read_csv(off_b_path)
    fig_method_bars(off_rows, out / "fig_methods_bar.pdf")

    sw_path = ROOT / "results" / "weight_sweep_dev.csv"
    if sw_path.exists():
        fig_weight_sweep(read_csv(sw_path), out / "fig_weight_sweep.pdf")

    gr_path = ROOT / "results" / "offline_B" / "gain_ranks.csv"
    if gr_path.exists():
        fig_gain_ranks(read_csv(gr_path), out / "fig_gain_ranks.pdf")

    loc_sum = ROOT / "results" / "local" / "summary.csv"
    loc_time = ROOT / "results" / "local" / "timing.csv"
    if loc_sum.exists() and loc_time.exists():
        fig_quality_speed(off_rows, read_csv(loc_sum), read_csv(loc_time), out / "fig_quality_speed.pdf")

    val_files = sorted((ROOT / "cache" / "val").glob("*.npz"))
    if val_files:
        fig_qualitative_crops(val_files, out, out / "fig_qualitative.pdf", n_rows=3)

    fig_pipeline_diagram(out / "fig_pipeline.pdf")
    print("Figures written to", out)


if __name__ == "__main__":
    main()
