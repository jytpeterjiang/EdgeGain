# Publication figures for the surgical PIDNet-S boundary/thin-structure study.
# Reads measured summary.json and saved prediction PNGs; never invents numbers.
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pidnet_infer import ROOT
from extract_cache import PALETTE, colorize

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "pdf.fonttype": 42,
})


def make_tradeoff_and_deltas(summary_path, out_dir, base_tag, order=None, labels=None):
    data = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    res, lat = data["results"], data["latency"]
    tags = order or list(res.keys())
    labels = labels or {t: t for t in tags}
    base = res[base_tag]["full"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Delta bar charts vs official baseline for key metrics
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
    m1 = [("bIoU_w3", "Boundary mIoU (7x7)"), ("BIoU_d2", "Boundary IoU (d=2px)"), ("thin_bIoU_w3", "Thin boundary mIoU")]
    m2 = [("mIoU", "Full mIoU"), ("thin_mIoU", "Thin-class mIoU"), ("pole_IoU", "Pole IoU")]
    colors = ["#2b6cb0", "#3182ce", "#63b3ed"]
    for ax, metrics, title in zip(axes, (m1, m2), ("Boundary and contour gains", "Overall and thin-class gains")):
        n = len(tags) - 1
        x = np.arange(n)
        width = 0.25
        other_tags = [t for t in tags if t != base_tag]
        for j, (k, lab) in enumerate(metrics):
            deltas = [res[t]["full"][k] - base[k] for t in other_tags]
            pos = x + (j - 1) * width
            bars = ax.bar(pos, deltas, width, label=lab, color=colors[j], edgecolor="white", linewidth=0.5)
            for b, v in zip(bars, deltas):
                va = "bottom" if v >= 0 else "top"
                y = v + (0.04 if v >= 0 else -0.04)
                ax.text(b.get_x() + b.get_width() / 2, y, f"{v:+.2f}", ha="center", va=va, fontsize=7)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([labels.get(t, t) for t in other_tags], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Change vs. official baseline (percentage points)")
        ax.set_title(title)
        ax.legend(fontsize=7.5, loc="best", frameon=True)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        all_vals = [res[t]["full"][k] - base[k] for t in other_tags for k, _ in metrics]
        lo, hi = min(all_vals + [0]), max(all_vals + [0])
        ax.set_ylim(lo - abs(lo - hi) * 0.18 - 0.3, hi + abs(lo - hi) * 0.18 + 0.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_edge_deltas.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Quality vs latency scatter (boundary mIoU and BIoU_d2)
    if lat and all(t in lat for t in tags):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for t in tags:
            x = lat[t]["median_ms"]
            y = res[t]["full"]["bIoU_w3"]
            is_base = t == base_tag
            is_flip = "flip" in labels.get(t, t).lower()
            ax.scatter(x, y, s=75 if not is_base else 95, color="#718096" if is_base else "#2b6cb0",
                       marker="s" if is_flip else "o",
                       edgecolor="black", linewidth=0.7, zorder=3)
            ax.annotate(labels.get(t, t), (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8)
        ax.set_xlabel("Median GPU latency per 1024x2048 image (ms, forward + upsample + argmax)")
        ax.set_ylabel("Boundary mIoU (%), 7x7 band")
        ax.set_title("Accuracy-latency trade-off on RTX 4060 Laptop")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.margins(0.16)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"fig_edge_tradeoff.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)


def make_qualitative_figure(out_dir, preds_root, base_tag, ours_tag, stems_with_boxes, gt_dir, img_root, tag_labels=None):
    # stems_with_boxes: list of (stem, (x0, y0, x1, y1)) in original 1024x2048 coords
    out_dir = Path(out_dir)
    preds_root = Path(preds_root)
    tag_labels = tag_labels or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    n_rows = len(stems_with_boxes)
    fig, axes = plt.subplots(n_rows, 5, figsize=(13.5, 2.55 * n_rows))
    col_titles = ["RGB image (zoom)", "Ground truth", tag_labels.get(base_tag, "Official PIDNet-S"),
                  tag_labels.get(ours_tag, "Ours (surgical FT)"), "Change map (green=fix, red=harm)"]
    for r, (stem, (x0, y0, x1, y1)) in enumerate(stems_with_boxes):
        city = stem.split("_")[0]
        bgr = cv2.imread(str(img_root / city / f"{stem}_leftImg8bit.png"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[y0:y1, x0:x1]
        gt = np.load(gt_dir / f"{stem}.npy")[y0:y1, x0:x1].astype(np.int32)
        pred_b = cv2.imread(str(preds_root / "preds" / base_tag / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1].astype(np.int32)
        pred_o = cv2.imread(str(preds_root / "preds" / ours_tag / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1].astype(np.int32)
        gt_vis = colorize(gt)
        pb_vis = colorize(pred_b)
        po_vis = colorize(pred_o)
        valid = gt != 255
        change = np.ones_like(rgb, dtype=np.uint8) * 40
        fixed = valid & (pred_b != gt) & (pred_o == gt)
        harmed = valid & (pred_b == gt) & (pred_o != gt)
        unchanged_bad = valid & (pred_b != gt) & (pred_o != gt)
        change[unchanged_bad] = [90, 90, 90]
        change[fixed] = [0, 230, 80]
        change[harmed] = [255, 40, 40]
        # Dim non-boundary pixels in change map slightly by blending with darkened GT boundaries
        panels = [rgb, gt_vis, pb_vis, po_vis, change]
        for c, (im, title) in enumerate(zip(panels, col_titles)):
            ax = axes[r, c]
            ax.imshow(im)
            ax.axis("off")
            if r == 0:
                ax.set_title(title, fontsize=9.5)
        axes[r, 0].set_ylabel(f"{city}\n{n_fix_per(stem, base_tag, ours_tag, preds_root)}", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_edge_qualitative.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def n_fix_per(stem, base_tag, ours_tag, preds_root):
    b = cv2.imread(str(preds_root / "preds" / base_tag / f"{stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int32)
    o = cv2.imread(str(preds_root / "preds" / ours_tag / f"{stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int32)
    diff = int((b != o).sum())
    return f"{diff}px changed"
