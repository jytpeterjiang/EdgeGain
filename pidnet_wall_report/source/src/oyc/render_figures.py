#!/usr/bin/env python3
"""Render the locked five-image diagnostic collages and report charts.

All model predictions in this script use the same official trunk, image
normalisation, interpolation and class palette as eval_models.py.  A single
crop rectangle per image is computed once and used in every panel.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from common import CLASSES, DEVICE, REPO, init, pairs, pidnet, read, tensor, up
from diagnose_wall import wall_masks
from eval_models import _head_from_path

WALL = 3
PAL = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
    [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
    [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100],
    [0, 80, 100], [0, 0, 230], [119, 11, 32],
], dtype=np.uint8)
PAL_BGR = PAL[:, ::-1].copy()
PANEL_W, PANEL_H, LABEL_H = 512, 256, 30


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def colorize(labels):
    out = np.zeros((*labels.shape, 3), np.uint8)
    ok = labels < 19
    out[ok] = PAL_BGR[labels[ok]]
    return out


def fit_panel(img):
    h, w = img.shape[:2]
    scale = min(PANEL_W / w, PANEL_H / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_NEAREST if img is not None else cv2.INTER_AREA
    res = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((PANEL_H, PANEL_W, 3), 24, np.uint8)
    y = (PANEL_H - nh) // 2
    x = (PANEL_W - nw) // 2
    canvas[y:y + nh, x:x + nw] = res
    out = cv2.copyMakeBorder(canvas, LABEL_H, 0, 0, 0, cv2.BORDER_CONSTANT,
                             value=(30, 30, 30))
    cv2.putText(out, "", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (240, 240, 240), 1, cv2.LINE_AA)
    return out


def labelled(img, text):
    out = fit_panel(img)
    cv2.putText(out, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (240, 240, 240), 1, cv2.LINE_AA)
    return out


def diff_panel(gt, pred, baseline, inner):
    new = inner & (baseline == WALL) & (pred != WALL)
    fixed = inner & (baseline != WALL) & (pred == WALL)
    # Neutral background; only *changed* wall-interior pixels are coloured.
    # BGR: red = new error, green = fixed error.
    out = np.full((*gt.shape, 3), 24, np.uint8)
    out[inner] = (78, 78, 78)
    out[new] = (0, 0, 255)
    out[fixed] = (0, 220, 0)
    return out, int(new.sum()), int(fixed.sum())


def crop_box(gt, preds, improved_name):
    inner, _, _ = wall_masks(gt)
    err = inner & ((preds["official"] != gt) | (preds["native_2"] != gt) |
                   (preds.get(improved_name, preds["native_2"]) != gt))
    if not err.any():
        err = inner
    if not err.any():
        return 0, gt.shape[0], 0, gt.shape[1]
    ys, xs = np.where(err)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    # Include context and enforce a minimum window without ever leaving the image.
    pad_y = max(48, (384 - (y1 - y0)) // 2)
    pad_x = max(64, (768 - (x1 - x0)) // 2)
    y0, y1 = max(0, y0 - pad_y), min(gt.shape[0], y1 + pad_y)
    x0, x1 = max(0, x0 - pad_x), min(gt.shape[1], x1 + pad_x)
    return y0, y1, x0, x1


def load_heads(selection, base_run_info):
    net = pidnet()
    base_head = net.final_layer
    net.requires_grad_(False)
    net.final_layer = torch.nn.Identity()
    net.eval()
    model_info = json.loads(Path(base_run_info).read_text())["models"]
    heads = {}
    for name in ("official", "native_0", "native_2"):
        if name == "official":
            heads[name] = base_head.eval()
        else:
            p = Path(model_info[name]["path"])
            heads[name] = _head_from_path(copy.deepcopy(base_head), name, p)
    # The pre-registered fallback is often native_2 itself.  For the visual
    # diagnosis always show the best exploratory candidate even when no model
    # qualified and the selected model is the native_2 fallback.
    improved = selection.get("exploratory") or selection["selected"]
    if improved not in heads:
        path = Path(selection["candidate_weights"][improved]["path"])
        heads[improved] = _head_from_path(copy.deepcopy(base_head), improved, path)
    return net, heads


def make_grid(image, gt, raw, preds, masks, improved_name, crop, title_suffix=""):
    y0, y1, x0, x1 = crop
    inner, _, _ = masks
    s = (slice(y0, y1), slice(x0, x1))
    panels = [
        labelled(raw[s], "Input image"),
        labelled(colorize(gt[s]), "Ground truth"),
        labelled(colorize(preds["official"][s]), "Official"),
        labelled(colorize(preds["native_0"][s]), "native_0 (ordinary fine-tune)"),
        labelled(colorize(preds["native_2"][s]), "native_2 (edge-weight fine-tune)"),
        labelled(colorize(preds[improved_name][s]),
                f"improved (exploratory): {improved_name}" + title_suffix),
    ]
    d1, n1, f1 = diff_panel(gt, preds["native_2"], preds["official"], inner)
    d2, n2, f2 = diff_panel(gt, preds[improved_name], preds["native_2"], inner)
    panels.append(labelled(d1[s], f"native_2 vs official: new={n1}, fixed={f1}"))
    panels.append(labelled(d2[s], f"improved vs native_2: new={n2}, fixed={f2}"))
    top = np.hstack(panels[:4])
    bottom = np.hstack(panels[4:])
    return np.vstack([top, bottom])


def render_images(report_dir, five_data, selection, base_run_info, extra_images=()):
    val = pairs("val")
    by_name = {}
    for pair in val:
        image = Path(pair[0]).stem.replace("_leftImg8bit", "")
        by_name[image] = pair
    net, heads = load_heads(selection, base_run_info)
    improved_name = selection.get("exploratory") or selection["selected"]
    five = five_data["reconstructed"]["images"]
    extra_images = list(extra_images)
    crops = {}
    os_mkdir = (report_dir / "figures").mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(five + extra_images, 1):
        if image in crops:
            continue
        raw, gt = read(by_name[image])
        inner, _, _ = wall_masks(gt)
        with torch.inference_mode():
            feat = net(tensor(raw[None]))[1]
            preds = {}
            for name, head in heads.items():
                preds[name] = up(head(feat), gt.shape).argmax(1)[0].to(torch.uint8).cpu().numpy()
        crop = crop_box(gt, preds, improved_name)
        crop_list = [int(v) for v in crop]
        crops[image] = crop_list
        grid = make_grid(image, gt, raw, preds, (inner, None, None), improved_name, crop)
        if image in five:
            fname = f"five_{five.index(image) + 1:02d}_{image}.png"
            cv2.imwrite(str(report_dir / "figures" / fname), grid,
                        [cv2.IMWRITE_PNG_COMPRESSION, 4])
        else:
            fname = f"counterexample_{image}.png"
            cv2.imwrite(str(report_dir / "figures" / fname), grid,
                        [cv2.IMWRITE_PNG_COMPRESSION, 4])
        print("FIG", image, fname, flush=True)
    (report_dir / "figures" / "five_crops.json").write_text(
        json.dumps({"coordinates": "y0,y1,x0,x1 in original 1024x2048 image; same for all panels per image",
                    "crops": crops}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def bar_charts(report_dir, group_rows, summary_rows, five_data, selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = report_dir / "figures"
    order = list(dict.fromkeys(r["model"] for r in summary_rows))
    colors = {m: c for m, c in zip(order, ["#444444", "#8c8c8c", "#c44e52",
                                            "#4c72b0", "#55a868", "#8172b2"])}
    groups = [("all", "all 500"), ("five", "fixed 5"), ("rest", "rest 495"),
              ("large_wall", "large wall"), ("dark_wall", "dark wall"),
              ("ordinary", "ordinary")]
    models = [m for m in order if m != "provided_native_2"]
    valid_groups = {g for g, _ in groups}
    vals = {(g, m): None for g, _ in groups for m in models}
    for r in group_rows:
        if r["group"] in valid_groups and r["model"] in models:
            vals[(r["group"], r["model"])] = float(r["inner_error_rate_pct"])
    fig, ax = plt.subplots(figsize=(14, 5.6))
    x = np.arange(len(groups))
    width = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        y = [vals[(g, m)] for g, _ in groups]
        ax.bar(x - 0.4 + width * (i + 0.5), y, width, label=m, color=colors.get(m))
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in groups])
    ax.set_ylabel("Wall-interior error rate (%) [lower is better]")
    ax.set_title("Wall-interior error rate by locked group (validation 500 images)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(figdir / "group_inner_error_rate.png", dpi=170)
    plt.close(fig)

    # Overall metrics: mIoU, boundary mIoU, wall IoU on the full validation set.
    metrics = [("mIoU", "Full mIoU (%)"), ("boundary_mIoU", "Boundary mIoU (%)"),
               ("thin_boundary_mIoU", "Thin-class boundary mIoU (%)"), ("wall_iou", "Wall IoU (%)")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    colors2 = [colors.get(m, "#777777") for m in models]
    for ax, (key, title) in zip(axes, metrics):
        values = [100 * float(next(r[key] for r in summary_rows if r["model"] == m))
                  for m in models]
        bars = ax.bar(range(len(models)), values, color=colors2)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=30, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7)
        if values:
            lo = min(values)
            hi = max(values)
            pad = max(0.05, (hi - lo) * 0.4)
            ax.set_ylim(max(0, lo - pad), hi + pad)
    fig.suptitle("Final validation metrics (single seed; full 500-image set)", y=1.02)
    fig.tight_layout()
    fig.savefig(figdir / "final_metrics.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    entries = five_data["reconstructed"]["entries"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    y = np.arange(len(entries))
    vals5 = [e["net_new_wrong"] for e in entries]
    ax.barh(y, vals5, color="#c44e52")
    ax.set_yticks(y)
    ax.set_yticklabels([e["image"] for e in entries], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Net new wall-interior errors: native_2 - official")
    ax.set_title("Reconstructed post-hoc five images (higher = worse)")
    for i, v in enumerate(vals5):
        ax.text(v, i, f" {v:,}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figdir / "five_net_new_wrong.png", dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-dir", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--five-ids", type=Path, required=True)
    ap.add_argument("--baseline-eval", type=Path, required=True)
    ap.add_argument("--extra-image", action="append", default=[])
    ap.add_argument("--skip-images", action="store_true")
    a = ap.parse_args()
    init()
    selection = json.loads(a.selection.read_text(encoding="utf-8"))
    five_data = json.loads(a.five_ids.read_text(encoding="utf-8"))
    if not a.skip_images:
        render_images(a.report_dir, five_data, selection,
                      a.baseline_eval / "run_info.json", a.extra_image)
    group_rows = read_csv(a.report_dir / "group_summary.csv")
    summary_rows = read_csv(a.report_dir / "summary.csv")
    bar_charts(a.report_dir, group_rows, summary_rows, five_data, selection)
    print("FIGURES_DONE", a.report_dir / "figures", flush=True)


if __name__ == "__main__":
    main()
