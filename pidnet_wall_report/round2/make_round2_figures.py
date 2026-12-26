#!/usr/bin/env python3
"""Round2 figures from the frozen CSV outputs (English labels avoid missing CJK fonts)."""
from pathlib import Path
import csv, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
GROUPS = ["B0", "U2", "CB", "TW"]
OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)

def rd(p):
    return list(csv.DictReader(p.open(encoding="utf-8-sig", newline="")))

def vals(split_dir, role, metric):
    rows = rd(split_dir / "summary.csv")
    out = []
    for r in rows:
        rl = "official" if r["model"] == "official" else r["model"].split("_")[0]
        if rl == role:
            out.append(float(r[metric]))
    return out

def fence(split_dir, role):
    rows = rd(split_dir / "per_class.csv")
    out = []
    for r in rows:
        rl = "official" if r["model"] == "official" else r["model"].split("_")[0]
        if rl == role and r["class"] == "fence":
            out.append(float(r["IoU"]))
    return out

def fancy(ax, title, ylabel):
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

# Figure 1: the six pre-registered gates at edge_dev3, mean + seed spread.
fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8))
specs = [
    ("inner_error_rate", "Wall-inner error rate (%; lower is better)", 100, "inner"),
    ("fence_iou", "Fence IoU (%; higher is better)", 100, "fence"),
    ("mIoU", "Full mIoU (%; higher is better)", 100, "mIoU"),
    ("boundary_mIoU", "Boundary mIoU (%; higher is better)", 100, "boundary"),
]
x = np.arange(len(GROUPS))
for ax, (metric, title, scale, label) in zip(axes.flat, specs):
    means, mins, maxs, seeds = [], [], [], []
    for g in GROUPS:
        vs = fence(HERE / "dev3", g) if metric == "fence_iou" else vals(HERE / "dev3", g, metric)
        means.append(np.mean(vs) * scale); mins.append(min(vs) * scale); maxs.append(max(vs) * scale); seeds.append(vs)
    colors = ["#8c8c8c", "#d64545", "#4878b8", "#d08a1f"]
    bars = ax.bar(x, means, color=colors, width=.65, zorder=2)
    ax.errorbar(x, means, yerr=[np.array(means) - np.array(mins), np.array(maxs) - np.array(means)],
                fmt="none", ecolor="black", capsize=3, lw=1.1, zorder=4)
    for i, sv in enumerate(seeds):
        ax.scatter(np.full(3, i) + np.array([-.11, 0, .11]), np.array(sv) * scale,
                   s=12, color="black", zorder=5)
    pad = max(maxs) - min(mins)
    for i, v in enumerate(means):
        ax.text(i, maxs[i] + pad * .025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, GROUPS)
    if metric == "inner_error_rate":
        ax.set_ylim(min(mins) - pad * .5, max(maxs) + pad * .8)
    else:
        ax.set_ylim(min(mins) - pad * .55, max(maxs) + pad * .45)
    fancy(ax, title, "percent")
fig.suptitle("Round2 edge_dev3 (150 images, 3 seeds): bars=mean, whiskers=range, dots=seed", fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, .96])
fig.savefig(OUT / "round2_dev3_selection.png", dpi=180)
plt.close(fig)

# Figure 2: post-selection full val reporting, mean + seed spread for the 4 groups.
all_roles = ["official"] + GROUPS
fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))
specs = [
    ("mIoU", "Full mIoU (%)", 100, "mIoU"),
    ("boundary_mIoU", "Boundary mIoU (%)", 100, "boundary"),
    ("wall_iou", "Wall IoU (%)", 100, "wall"),
    ("fence_iou", "Fence IoU (%)", 100, "fence"),
    ("inner_error_rate", "Wall-inner error (%)", 100, "inner"),
    ("thin_boundary_mIoU", "Thin boundary mIoU (%)", 100, "thin-boundary"),
]
x = np.arange(len(all_roles))
colors = ["#444444", "#8c8c8c", "#d64545", "#4878b8", "#d08a1f"]
for ax, (metric, title, scale, label) in zip(axes.flat, specs):
    means, mins, maxs = [], [], []
    for g in all_roles:
        vs = fence(HERE / "val", g) if metric == "fence_iou" else vals(HERE / "val", g, metric)
        means.append(np.mean(vs) * scale); mins.append(min(vs) * scale); maxs.append(max(vs) * scale)
    ax.bar(x, means, color=colors, width=.68, zorder=2)
    ax.errorbar(x, means, yerr=[np.array(means) - np.array(mins), np.array(maxs) - np.array(means)],
                fmt="none", ecolor="black", capsize=2.5, lw=1.0, zorder=4)
    pad = max(maxs) - min(mins)
    for i, v in enumerate(means):
        ax.text(i, maxs[i] + pad * .025, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, all_roles, rotation=12)
    ax.set_ylim(min(mins) - pad * .6, max(maxs) + pad * .45)
    fancy(ax, title, "percent")
fig.suptitle("Round2 full val (500 images; evaluated once after dev3 selection): bars=mean, whiskers=range across 3 seeds", fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, .96])
fig.savefig(OUT / "round2_val_metrics.png", dpi=180)
plt.close(fig)
print("wrote", OUT)
