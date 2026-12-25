# Generate measured figures for the boundary-band head adaptation paper and slides.
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pidnet_infer import ROOT
from extract_cache import colorize

PAPER_FIGS = ROOT / "report" / "paper" / "figs"
SLIDES_FIGS = ROOT / "report" / "slides" / "figs"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "pdf.fonttype": 42,
})


def save_both(fig, name):
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    SLIDES_FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_FIGS / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(SLIDES_FIGS / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_ablation_dev():
    dev = json.loads((ROOT / "results/edge/dev_matrix/summary.json").read_text(encoding="utf-8"))["results"]
    fast = json.loads((ROOT / "results/edge/select/select_fast_results.json").read_text(encoding="utf-8"))

    def m(tag):
        return dev[tag]["full"]

    b_ref = m("Official (bilinear/bicubic/flip recipes)__bil")
    chain = [
        ("Official + bicubic\n(no FT)", m("Official (bilinear/bicubic/flip recipes)__bic")),
        ("Std head FT\n(multi-scale)", m("M7_std_multiscale_ep4__bil")),
        ("+ GT band CE\n(multi-scale, r=4)", m("M6_ms_lb2_ep2_multiscale__bil")),
        ("+ Native scale\n(s=1.0, band CE)", m("M2_lb2_nat_ep4__bil")),
        ("+ CE (1) & sIoU (2)\n(native scale)", m("M1_ce1_siou2_nat_ep6__bil")),
    ]
    # Scale range ablation at matched config (lambda_band=2, band_r=4, final_only, epoch 4)
    b_full = fast["official_base"]["bilinear"]["full"]
    sc_tags = [
        ("s in [0.5, 2.0]\n(original range)", fast["H_fonly_lb2_lr1e3__epoch_4"]["bilinear"]["full"]),
        ("s in [0.75, 1.5]", fast["B2_long6_s75_15_lb2__epoch_4"]["bilinear"]["full"]),
        ("s = 1.0\n(native scale)", fast["B2_native_scale_lb2__epoch_4"]["bilinear"]["full"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.5))
    # Panel A: bIoU_w3 gain along loss/scale chain
    ax = axes[0]
    names = [c[0] for c in chain]
    db = [c[1]["bIoU_w3"] - b_ref["bIoU_w3"] for c in chain]
    cols = ["#a0aec0", "#90cdf4", "#4299e1", "#3182ce", "#2b6cb0"]
    bars = ax.barh(range(len(chain))[::-1], db, color=cols, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", lw=0.8)
    for b, v in zip(bars, db):
        ax.text(v + 0.03, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(list(range(len(chain))[::-1]))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlim(0, 1.95)
    ax.set_xlabel("Delta Boundary mIoU (7x7) vs official, pp")
    ax.set_title("(a) Head-adaptation chain (single pass)")
    ax.grid(axis="x", alpha=0.25, ls="--")

    # Panel B: mIoU change along same chain
    ax = axes[1]
    dm = [c[1]["mIoU"] - b_ref["mIoU"] for c in chain]
    bars = ax.barh(list(range(len(chain)))[::-1], dm, color=cols, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", lw=0.8)
    for b, v in zip(bars, dm):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", fontsize=8.5)
    ax.set_yticks(list(range(len(chain)))[::-1])
    ax.set_yticklabels(["" for _ in chain])
    ax.set_xlim(-0.08, 0.45)
    ax.set_xlabel("Delta full mIoU vs official, pp")
    ax.set_title("(b) Overall mIoU change (same runs)")
    ax.grid(axis="x", alpha=0.25, ls="--")

    # Panel C: scale range ablation (bIoU and thin_mIoU deltas)
    ax = axes[2]
    x = np.arange(len(sc_tags))
    w = 0.35
    db_s = [s["bIoU_w3"] - b_full["bIoU_w3"] for _, s in sc_tags]
    dt_s = [s["thin_mIoU"] - b_full["thin_mIoU"] for _, s in sc_tags]
    b1 = ax.bar(x - w / 2, db_s, w, label="Delta Boundary mIoU", color="#2b6cb0", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w / 2, dt_s, w, label="Delta thin-class mIoU", color="#38a169", edgecolor="black", linewidth=0.5)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.06), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in sc_tags], fontsize=8.5)
    ax.set_ylim(-0.15, 1.85)
    ax.set_ylabel("Gain vs official baseline, pp")
    ax.set_title("(c) Training scale augmentation ablation (dev)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25, ls="--")

    fig.tight_layout()
    save_both(fig, "fig_edge_ablation")


def fig_qualitative_val():
    preds_root = ROOT / "results" / "edge" / "final_val"
    gt_dir = ROOT / "cache" / "edge_gt" / "val"
    img_root = ROOT / "data" / "leftImg8bit" / "val"
    b_tag, o_tag = "Official_bil", "Ours_CEband_nat_bil"

    rows_rank = json.loads((ROOT / "results" / "edge" / "val_qual_ranking.json").read_text(encoding="utf-8"))
    chosen = [
        next(r[0] for r in rows_rank if r[0].startswith("frankfurt_")),
        next(r[0] for r in rows_rank if r[0].startswith("munster_")),
        next(r[0] for r in rows_rank if r[0].startswith("lindau_") and r[3] > 800),
        "lindau_000045_000019",  # limitation case: wall erosion
    ]
    print("Qualitative stems:", chosen)

    def zoom_window(mask):
        ys, xs = np.nonzero(mask)
        if len(xs) < 20:
            return (700, 420, 1300, 900)
        cx, cy = int(np.median(xs)), int(np.median(ys))
        w, h = 640, 440
        x0 = min(max(0, cx - w // 2), 2048 - w)
        y0 = min(max(0, cy - h // 2), 1024 - h)
        return (x0, y0, x0 + w, y0 + h)

    fig, axes = plt.subplots(len(chosen), 5, figsize=(15.0, 5.4))
    titles = ["RGB image (zoom)", "Ground truth", "Official PIDNet-S", "Ours (head FT, single pass)",
              "Change map (green=fix, red=harm)"]
    for r, stem in enumerate(chosen):
        city = stem.split("_")[0]
        bgr = cv2.imread(str(img_root / city / f"{stem}_leftImg8bit.png"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = np.load(gt_dir / f"{stem}.npy").astype(np.int32)
        pb = cv2.imread(str(preds_root / "preds" / b_tag / f"{stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int32)
        po = cv2.imread(str(preds_root / "preds" / o_tag / f"{stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int32)
        valid = gt != 255
        fixed = valid & (pb != gt) & (po == gt)
        harmed = valid & (pb == gt) & (po != gt)
        wall_harm = valid & (gt == 3) & (pb == gt) & (po != gt)
        # Center window on the phenomenon the row illustrates
        focus = wall_harm if r == len(chosen) - 1 else (fixed & ((gt == 5) | (gt == 6) | (gt == 7) | fixed))
        dens = cv2.boxFilter(focus.astype(np.float32), -1, (200, 160))
        cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
        w, h = 680, 300
        x0 = min(max(0, cx - w // 2), 2048 - w)
        y0 = min(max(0, cy - h // 2), 1024 - h)
        sl = np.s_[y0:y0 + h, x0:x0 + w]

        # Change map with visible GT boundary contours (white) on dark label background
        from edge_metrics import morph_band as _mb
        import torch as _torch
        gb_line = _mb(_torch.from_numpy(gt).cuda(), 1).cpu().numpy()
        ch_vis = (colorize(gt[sl]) * 0.42).astype(np.uint8)
        ch_vis[gb_line[sl]] = (ch_vis[gb_line[sl]] * 0.5 + 110).astype(np.uint8)
        f_s = fixed[sl]
        h_s = harmed[sl]
        ch_vis[f_s] = [30, 240, 90]
        ch_vis[h_s] = [255, 45, 45]
        panels = [rgb[sl], colorize(gt[sl]), colorize(pb[sl]), colorize(po[sl]), ch_vis]
        nf, nh = int(f_s.sum()), int(h_s.sum())
        for c, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=10)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.5)
        label = f"{city}" + ("\n(limitation)" if r == len(chosen) - 1 else f"\n({nf}/{nh})")
        axes[r, 0].text(0.0, -0.05, label, transform=axes[r, 0].transAxes, fontsize=7.5, va="top")

    fig.tight_layout(h_pad=1.0, pad=0.4)
    save_both(fig, "fig_edge_qualitative")


def fig_main_results_and_tradeoff():
    data = json.loads((ROOT / "results/edge/final_val/summary.json").read_text(encoding="utf-8"))
    res, lat = data["results"], data["latency"]

    # Figure A: Paired matched-recipe improvements on official val (two panels: single-pass bilinear, matched flip bilinear)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6))
    panels_cfg = [
        ("Single-pass bilinear (19.2 ms for all)", "Official_bil", [
            ("Ours: band CE (nat.)", "Ours_CEband_nat_bil"),
            ("Ours: band CE+sIoU (nat.)", "Ours_CEband_sIoU_nat_bil"),
        ]),
        ("Matched horizontal flip bilinear (36.9 ms for all)", "Official_fbil", [
            ("Ours: band CE (nat.)", "Ours_CEband_nat_fbil"),
            ("Ours: band CE+sIoU (nat.)", "Ours_CEband_sIoU_nat_fbil"),
        ]),
    ]
    metrics = [
        ("bIoU_w3", "Boundary mIoU"),
        ("thin_bIoU_w3", "Thin-boundary mIoU"),
        ("BIoU_d2", "Boundary IoU (2px)"),
        ("thin_mIoU", "Thin mIoU"),
        ("mIoU", "Full mIoU"),
    ]
    colors = ["#2b6cb0", "#dd6b20"]
    for ax, (title, base_t, ours_list) in zip(axes, panels_cfg):
        b = res[base_t]["full"]
        x = np.arange(len(metrics)) * 1.42
        w = 0.36
        for j, (lab, t) in enumerate(ours_list):
            vals = [res[t]["full"][k] - b[k] for k, _ in metrics]
            bars = ax.bar(x + (j - 0.5) * w, vals, w, label=lab, color=colors[j], edgecolor="black", linewidth=0.5)
            for bb, v in zip(bars, vals):
                shift_x = -0.09 if j == 0 else 0.09
                ax.text(bb.get_x() + bb.get_width() / 2 + shift_x, v + (0.025 if v >= 0 else -0.035),
                        f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.0, fontweight="bold")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in metrics], rotation=15, ha="right", fontsize=8)
        ax.set_ylabel("Delta vs matched official model, pp")
        ax.set_title(title, pad=26)
        ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.97, 1.0, 0.15), ncol=1, frameon=False)
        ax.grid(axis="y", alpha=0.25, ls="--")
        ax.set_ylim(-0.45, 1.25)
        ax.set_xlim(-0.7, x[-1] + 0.7)
    fig.tight_layout()
    save_both(fig, "fig_edge_val_gains")

    # Figure B: Zoomed two-panel Quality vs latency scatter on official val (no overlapping labels)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))
    p1 = [
        ("Official_bil", "Official bilinear", "#4a5568", "o", (0.12, 0.10)),
        ("Official_bic", "Official bicubic", "#718096", "o", (0.52, 0.42)),
        ("Ours_CEband_nat_bil", "Ours band CE", "#2b6cb0", "o", (0.52, 0.70)),
        ("Ours_CEband_sIoU_nat_bil", "Ours CE+sIoU", "#dd6b20", "^", (0.52, 0.85)),
    ]
    p2 = [
        ("Official_fbil", "Official flip (bil.)", "#4a5568", "s", (0.06, 0.08)),
        ("Official_fbic", "Official flip (bic.)", "#718096", "s", (0.64, 0.44)),
        ("Ours_CEband_nat_fbil", "Ours band CE (bil.)", "#2b6cb0", "s", (0.30, 0.24)),
        ("Ours_CEband_sIoU_nat_fbil", "Ours CE+sIoU (bil.)", "#dd6b20", "^", (0.04, 0.84)),
        ("Ours_CEband_nat_fbic", "Ours band CE (bic.)", "#38a169", "D", (0.46, 0.90)),
    ]
    for ax, pts, title in ((ax1, p1, "(a) Single forward pass"), (ax2, p2, "(b) Horizontal-flip self-ensemble")):
        for t, lab, col, mk, frac in pts:
            x = lat[t]["median_ms"]
            y = res[t]["full"]["bIoU_w3"]
            ax.scatter(x, y, s=75, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=4)
            ax.annotate(f"{lab} ({y:.2f}%)", xy=(x, y), xycoords="data",
                        xytext=frac, textcoords="axes fraction", ha="left", va="center",
                        fontsize=7.8, color=col,
                        arrowprops=dict(arrowstyle="-", lw=0.6, color="#a0aec0", shrinkA=2, shrinkB=6), zorder=5)
        ax.set_xlabel("Median GPU latency per 1024x2048 image (ms)")
        ax.grid(True, alpha=0.3, ls="--")
        ax.set_title(title)
    ax1.set_ylabel("Boundary mIoU on Cityscapes val (%)")
    ax1.set_xlim(18.0, 22.4)
    ax1.set_ylim(25.0, 26.0)
    ax2.set_xlim(35.5, 39.8)
    ax2.set_ylim(25.65, 26.95)
    fig.tight_layout()
    save_both(fig, "fig_edge_tradeoff")


def fig_qual_slides():
    # Larger 3-row qualitative figure for video legibility (2 fixes + 1 limitation)
    preds_root = ROOT / "results" / "edge" / "final_val"
    gt_dir = ROOT / "cache" / "edge_gt" / "val"
    img_root = ROOT / "data" / "leftImg8bit" / "val"
    b_tag, o_tag = "Official_bil", "Ours_CEband_nat_bil"
    chosen = [
        ("frankfurt_000001_002512", False),
        ("munster_000154_000019", False),
        ("lindau_000045_000019", True),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(15.5, 9.0))
    titles = ["RGB (zoom)", "Ground truth", "Official (single pass)", "Ours (head FT)", "Changes (green=fix, red=harm)"]
    from edge_metrics import morph_band as _mb
    import torch as _torch
    for r, (stem, is_lim) in enumerate(chosen):
        city = stem.split("_")[0]
        bgr = cv2.imread(str(img_root / city / f"{stem}_leftImg8bit.png"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = np.load(gt_dir / f"{stem}.npy").astype(np.int32)
        pb = cv2.imread(str(preds_root / "preds" / b_tag / f"{stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int32)
        po = cv2.imread(str(preds_root / "preds" / o_tag / f"{stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.int32)
        valid = gt != 255
        fixed = valid & (pb != gt) & (po == gt)
        harmed = valid & (pb == gt) & (po != gt)
        wall_harm = valid & (gt == 3) & (pb == gt) & (po != gt)
        focus = wall_harm if is_lim else fixed
        dens = cv2.boxFilter(focus.astype(np.float32), -1, (200, 160))
        cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
        w, h = 680, 400
        x0 = min(max(0, cx - w // 2), 2048 - w)
        y0 = min(max(0, cy - h // 2), 1024 - h)
        sl = np.s_[y0:y0 + h, x0:x0 + w]
        gb_line = _mb(_torch.from_numpy(gt).cuda(), 1).cpu().numpy()
        ch_vis = (colorize(gt[sl]) * 0.45).astype(np.uint8)
        ch_vis[gb_line[sl]] = (ch_vis[gb_line[sl]] * 0.5 + 100).astype(np.uint8)
        ch_vis[fixed[sl]] = [25, 235, 85]
        ch_vis[harmed[sl]] = [255, 45, 45]
        panels = [rgb[sl], colorize(gt[sl]), colorize(pb[sl]), colorize(po[sl]), ch_vis]
        for c, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=14, fontweight="bold")
        cap = "LIMITATION: wall erosion" if is_lim else f"{city} (improvement)"
        axes[r, 0].text(0.02, 0.04, cap, transform=axes[r, 0].transAxes, fontsize=11.5,
                        color="#b91c1c" if is_lim else "#1d4ed8", fontweight="bold", va="bottom", ha="left",
                        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=2.5))
    fig.tight_layout(h_pad=1.0, pad=0.5)
    SLIDES_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(SLIDES_FIGS / "fig_edge_qual_slides.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_ablation_dev()
    fig_qualitative_val()
    fig_main_results_and_tradeoff()
    fig_qual_slides()
    print("All paper/slide figures generated.")
