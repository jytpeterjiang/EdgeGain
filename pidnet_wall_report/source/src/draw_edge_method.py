# Draw vector method schematic comparing original boundary semantic supervision vs ours.
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]


def box(ax, x, y, w, h, text, fc="#edf2f7", ec="#4a5568", fontsize=8.5, lw=1.0, tc="black", bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                       linewidth=lw, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color="#4a5568", style="-|>", lw=1.2, ls="-"):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
                        linewidth=lw, color=color, linestyle=ls)
    ax.add_patch(a)


def main():
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Panel A: Official supervision
    ax.text(0.01, 0.95, "(a) Official PIDNet training supervision (reference)", fontsize=10, fontweight="bold", color="#2d3748")
    box(ax, 0.02, 0.66, 0.17, 0.18, "Frozen / pretrained\nPIDNet-S trunk\nP / D / I branches", fc="#e2e8f0")
    box(ax, 0.25, 0.73, 0.16, 0.13, "D-branch head\nseghead_d (aux.)", fc="#e2e8f0", fontsize=8)
    box(ax, 0.25, 0.55, 0.16, 0.13, "Main head\nfinal_layer", fc="#e2e8f0", fontsize=8)
    arrow(ax, 0.19, 0.75, 0.25, 0.79)
    arrow(ax, 0.19, 0.70, 0.25, 0.62)

    box(ax, 0.47, 0.73, 0.21, 0.13, "Threshold > 0.8 on\npredicted boundary", fc="#fff5f5", ec="#c53030", fontsize=8, tc="#9b2c2c")
    arrow(ax, 0.41, 0.79, 0.47, 0.79, color="#c53030")
    box(ax, 0.47, 0.52, 0.21, 0.14, "Semantic loss (loss_sb) on\npredicted-boundary pixels\n+ OHEM CE + boundary BCE", fc="#fff5f5", ec="#c53030", fontsize=8, tc="#742a2a")
    arrow(ax, 0.41, 0.62, 0.47, 0.59, color="#c53030")
    arrow(ax, 0.575, 0.73, 0.575, 0.66, color="#c53030")

    box(ax, 0.74, 0.55, 0.23, 0.31,
        "Blind spot:\nMissed contours (seghead_d\nprob < 0.8) receive zero\nboundary-focused semantic\nsupervision; thin objects\nand faint edges stay blurry",
        fc="#fffaf0", ec="#dd6b20", fontsize=8.2, tc="#7b341e")
    arrow(ax, 0.68, 0.60, 0.74, 0.63, color="#dd6b20", ls="--")

    # Panel B: Our surgical adaptation
    ax.text(0.01, 0.42, "(b) Ours: surgical head adaptation with ground-truth boundary-band supervision", fontsize=10, fontweight="bold", color="#1a365d")
    box(ax, 0.02, 0.13, 0.17, 0.20, "PIDNet-S trunk\n+ dfm fusion\n(frozen, eval-mode BN,\nno_grad forward)", fc="#e2e8f0", fontsize=8)
    box(ax, 0.25, 0.15, 0.17, 0.16, "Only final_layer\ntrained: 150,419 params\n(1.95% of network)", fc="#ebf8ff", ec="#2b6cb0", lw=1.5, tc="#1a365d", bold=True, fontsize=8)
    arrow(ax, 0.19, 0.23, 0.25, 0.23, color="#2b6cb0")

    box(ax, 0.47, 0.24, 0.21, 0.13, "Upsample stride-8 logits\n(bilinear train / bicubic opt.)", fc="#ebf8ff", ec="#2b6cb0", fontsize=8)
    arrow(ax, 0.42, 0.23, 0.47, 0.28, color="#2b6cb0")

    box(ax, 0.02, 0.03, 0.17, 0.075, "Ground-truth\nlabels y (target only)", fc="#f0fff4", ec="#38a169", fontsize=7.8, tc="#22543d")
    box(ax, 0.47, 0.05, 0.21, 0.14, "GT label band B_r(y)\ncomputed from ground-truth\nclass transitions (radius r)",
        fc="#f0fff4", ec="#38a169", fontsize=8, tc="#22543d")
    arrow(ax, 0.19, 0.068, 0.47, 0.10, color="#38a169", ls="--")

    box(ax, 0.74, 0.15, 0.23, 0.20,
        "Boundary-targeted loss\nL_OHEM + λ_band · L_band-CE\n(+ λ_sIoU · L_band-SoftIoU)\nNo threshold on D-branch prob",
        fc="#f0fff4", ec="#38a169", lw=1.3, fontsize=8.2, tc="#22543d")
    arrow(ax, 0.68, 0.29, 0.74, 0.27, color="#38a169")
    arrow(ax, 0.68, 0.12, 0.74, 0.20, color="#38a169")

    fig.tight_layout()
    out_dir = ROOT / "report" / "paper" / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_edge_method.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_edge_method.pdf/png to", out_dir)


if __name__ == "__main__":
    main()
