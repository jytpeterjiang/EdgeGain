"""用官方 PIDNet-S 权重导出低清/高清预测与边界分数缓存，供 boundary_selector.py 使用。

按拍摄序列（city + sequence）划分 fit / dev，避免相邻帧跨组；val 使用官方验证集。
"""
import argparse
import json
from pathlib import Path
import sys
import time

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
from boundary_selector import save_logits, band  # noqa: E402

LABEL_MAPPING = {
    -1: 255, 0: 255, 1: 255, 2: 255, 3: 255, 4: 255, 5: 255, 6: 255,
    7: 0, 8: 1, 9: 255, 10: 255, 11: 2, 12: 3, 13: 4, 14: 255, 15: 255,
    16: 255, 17: 5, 18: 255, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11,
    25: 12, 26: 13, 27: 14, 28: 15, 29: 255, 30: 255, 31: 16, 32: 17, 33: 18,
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PALETTE = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
    [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
    [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100], [0, 80, 100],
    [0, 0, 230], [119, 11, 32],
], dtype=np.uint8)


def colorize(ids):
    out = np.zeros(ids.shape + (3,), dtype=np.uint8)
    ok = ids < 19
    out[ok] = PALETTE[ids[ok]]
    out[ids == 255] = 255
    return out


def convert_label(raw):
    gt = np.full(raw.shape, 255, dtype=np.int32)
    for k, v in LABEL_MAPPING.items():
        if k >= 0:
            gt[raw == k] = v
    return gt


def sequence_key(stem):
    parts = stem.split("_")
    return "_".join(parts[:2])


def plan_splits(img_root, fit_n, dev_n, extra_n):
    train_paths = sorted((img_root / "train").glob("*/*_leftImg8bit.png"))
    sequences = {}
    for p in train_paths:
        sequences.setdefault(sequence_key(p.stem), []).append(p)
    fit, dev, used_seq = [], [], []
    for name in sorted(sequences):
        if len(fit) < fit_n:
            fit.extend(sequences[name])
            used_seq.append(name)
        else:
            break
    fit = fit[:fit_n]
    dev_seq_names = []
    for name in sorted(sequences):
        if name in used_seq:
            continue
        if len(dev) < dev_n:
            dev.extend(sequences[name])
            dev_seq_names.append(name)
        else:
            break
    dev = dev[:dev_n]
    assert not ({sequence_key(p.stem) for p in fit} & {sequence_key(p.stem) for p in dev})
    val = sorted((img_root / "val").glob("*/*_leftImg8bit.png"))
    test = sorted((img_root / "test").glob("*/*_leftImg8bit.png"))
    extra = [test[i * (len(test) // max(1, extra_n))] for i in range(extra_n)] if extra_n else []
    return {"fit": fit, "dev": dev, "val": val, "extra": extra,
            "fit_sequences": used_seq, "dev_sequences": dev_seq_names}


def load_image(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = bgr.astype(np.float32)[:, :, ::-1] / 255.0
    norm = (rgb - MEAN) / STD
    x = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).float().cuda()
    return bgr, x


def build_model(cfg_path, weight_path):
    class Args:
        pass
    args = Args()
    args.cfg = str(cfg_path)
    args.opts = ["MODEL.PRETRAINED", str(weight_path), "GPUS", "(0,)"]
    update_config(config, args)
    model = models.pidnet.get_seg_model(config, imgnet_pretrained=False)
    model.eval().cuda()
    return model


def run_group(model, items, out_dir, gt_dir=None, skip_existing=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    skipped = 0
    for path in items:
        stem = path.stem.replace("_leftImg8bit", "")
        out_path = out_dir / f"{stem}.npz"
        if skip_existing and out_path.exists():
            skipped += 1
            continue
        gt = None
        if gt_dir is not None:
            lbl_path = gt_dir / path.parent.name / f"{stem}_gtFine_labelIds.png"
            gt = convert_label(cv2.imread(str(lbl_path), cv2.IMREAD_GRAYSCALE))
        _, x = load_image(path)
        with torch.inference_mode():
            x0 = F.interpolate(x, size=(512, 1024), mode="bilinear",
                               align_corners=False, antialias=True)
            lo = model(x0)
            hi = model(x)
            save_logits(out_path, lo[1], hi[1], x.shape[-2:], gt=gt,
                        boundary_logit=lo[2], align_corners=False)
        done += 1
    return done, skipped


def save_alignment_preview(items, gt_dir, cache_dir, preview_dir, n=10):
    preview_dir.mkdir(parents=True, exist_ok=True)
    for path in items[:n]:
        stem = path.stem.replace("_leftImg8bit", "")
        with np.load(cache_dir / f"{stem}.npz") as z:
            low, high, u, b, gt = (z[k] for k in ("low", "high", "u", "b", "gt"))
        img_bgr = cv2.imread(str(path))
        band_m = band(low, 5)
        overlay = img_bgr.copy()
        overlay[band_m] = (0.5 * overlay[band_m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        panels = [img_bgr, cv2.cvtColor(colorize(gt), cv2.COLOR_RGB2BGR),
                  cv2.cvtColor(colorize(low), cv2.COLOR_RGB2BGR),
                  cv2.cvtColor(colorize(high), cv2.COLOR_RGB2BGR), overlay,
                  cv2.applyColorMap((np.clip(u, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)]
        for p, title in zip(panels, ["RGB", "GT(trainId)", "Low 512x1024", "High 1024x2048",
                                     "Candidate band r=5", "Uncertainty U"]):
            cv2.putText(p, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
        canvas = np.concatenate([np.concatenate(panels[:3], axis=1),
                                 np.concatenate(panels[3:], axis=1)], axis=0)
        canvas = cv2.resize(canvas, (1536, 768), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(preview_dir / f"{stem}_alignment.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    p = argparse.ArgumentParser(description="Export PIDNet-S Cityscapes caches")
    p.add_argument("--img-root", type=Path, default=ROOT / "data" / "leftImg8bit")
    p.add_argument("--gt-root", type=Path, default=ROOT / "data" / "gtFine_trainvaltest" / "gtFine")
    p.add_argument("--cache-root", type=Path, default=ROOT / "cache")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--cfg", type=Path, default=PIDNET_DIR / "configs" / "cityscapes" / "pidnet_small_cityscapes.yaml")
    p.add_argument("--weights", type=Path, default=PIDNET_DIR / "pretrained_models" / "cityscapes" / "PIDNet_S_Cityscapes_val.pt")
    p.add_argument("--fit-n", type=int, default=100)
    p.add_argument("--dev-n", type=int, default=30)
    p.add_argument("--extra-n", type=int, default=50)
    p.add_argument("--skip-existing", action="store_true")
    a = p.parse_args()

    model = build_model(a.cfg, a.weights)
    splits = plan_splits(a.img_root, a.fit_n, a.dev_n, a.extra_n)
    (a.results_dir / "splits.json").parent.mkdir(parents=True, exist_ok=True)
    manifest = {k: [str(p.relative_to(ROOT)) for p in v] for k, v in splits.items() if isinstance(v, list) and (not v or isinstance(v[0], Path))}
    (a.results_dir / "splits.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Split counts:", {k: len(v) for k, v in splits.items() if isinstance(v, list) and (not v or isinstance(v[0], Path))})

    t0 = time.time()
    for split, gt_sub in [("fit", a.gt_root / "train"), ("dev", a.gt_root / "train"),
                          ("val", a.gt_root / "val"), ("extra", None)]:
        items = splits[split]
        if not items:
            continue
        done, skipped = run_group(model, items, a.cache_root / split, gt_sub, a.skip_existing)
        print(f"{split}: exported {done}, skipped {skipped}, elapsed {time.time()-t0:.1f}s", flush=True)

    save_alignment_preview(splits["val"], a.gt_root / "val", a.cache_root / "val",
                           a.results_dir / "alignment", n=10)
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
