# Search space harness for inference-time refinements on held-out edge_dev (never touches val for tuning).
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from edge_metrics import MetricAccumulator, GTContext
from edge_refine import refine_logits, DEFAULT_CFG

ROOT = Path(__file__).resolve().parents[1]


class DevCache:
    def __init__(self, split="edge_dev", bws=(3, 1), bious=(), device="cuda", limit=None):
        self.device = torch.device(device)
        self.files = sorted((ROOT / "cache" / "edge_logits" / split).glob("*.pt"))
        if limit:
            self.files = self.files[:limit]
        self.packs, self.ctxs = [], []
        t0 = time.time()
        for f in self.files:
            pack = torch.load(f, map_location=self.device, weights_only=False)
            self.packs.append({k: v.float().to(self.device) for k, v in pack.items()})
            gt = torch.from_numpy(np.load(ROOT / "cache" / "edge_gt" / split / f"{f.stem}.npy")).to(self.device)
            self.ctxs.append(GTContext(gt, bws=bws, bious=bious, trimap_r=4).to(self.device))
        torch.cuda.synchronize()
        self.load_s = time.time() - t0
        self.bious = bious

    def evaluate(self, cfg, keys=None, bious=None):
        acc = MetricAccumulator(19, boundary_widths=(3, 1), bious=self.bious if bious is None else bious)
        t0 = time.time()
        with torch.inference_mode():
            for pack, ctx in zip(self.packs, self.ctxs):
                logits = refine_logits(pack.get("p"), pack.get("m"), pack.get("d"),
                                       pack.get("pf"), pack.get("mf"), pack.get("df"),
                                       cfg=cfg)
                acc.update(logits.argmax(0), ctx)
        torch.cuda.synchronize()
        s = acc.summary()
        s["_eval_s"] = round(time.time() - t0, 2)
        return s


def brief(s):
    keys = ["mIoU", "bIoU_w3", "bIoU_w1", "thin_bIoU_w3", "thin_mIoU", "trimap_acc", "pole_IoU", "tl_IoU", "ts_IoU"]
    if "BIoU_d2" in s:
        keys.insert(2, "BIoU_d2")
    return " ".join(f"{k}={s[k]:.2f}" for k in keys)


def run_stage(name, cfgs, dev, out_dir, sort_key="bIoU_w3", min_miou_delta=None, baseline_miou=None):
    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{name}.jsonl"
    print(f"\n=== Stage {name}: {len(cfgs)} configs ===", flush=True)
    t0 = time.time()
    for i, cfg in enumerate(cfgs):
        s = dev.evaluate(cfg)
        row = {"cfg": cfg, "metrics": s}
        rows.append(row)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if (i + 1) % 10 == 0 or i == 0:
            print(f"[{i+1}/{len(cfgs)}] {brief(s)} ({s['_eval_s']}s) cfg={ {k: v for k, v in cfg.items() if k in ('up_mode','align_corners','shift_x','shift_y','wf','p_alpha','sharp_beta','sharp_gate','jbf_sigma_b','thin_bias','thin_bias_B')} }", flush=True)
    valid = rows
    if min_miou_delta is not None and baseline_miou is not None:
        valid = [r for r in rows if r["metrics"]["mIoU"] >= baseline_miou + min_miou_delta]
    valid_sorted = sorted(valid, key=lambda r: r["metrics"][sort_key], reverse=True)
    print(f"--- Top 8 by {sort_key} ({name}) in {time.time()-t0:.1f}s ---", flush=True)
    for r in valid_sorted[:8]:
        print(f"  {r['metrics'][sort_key]:.3f} | {brief(r['metrics'])} | { {k: v for k, v in r['cfg'].items() if r['cfg'].get(k) != DEFAULT_CFG.get(k)} }", flush=True)
    return valid_sorted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out_dir = ROOT / "results" / "edge" / "inf_search"
    dev = DevCache("edge_dev", bws=(3, 1), bious=(), limit=a.limit)
    print(f"Loaded {len(dev.packs)} edge_dev images to GPU in {dev.load_s:.1f}s, mem={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    base = dev.evaluate({})
    print("Baseline (align_corners=True bilinear, no flip):", brief(base), f"({base['_eval_s']}s)", flush=True)
    base_f = dev.evaluate({"align_corners": False})
    print("Baseline (align_corners=False bilinear):", brief(base_f), flush=True)

    # Stage 1: upsampling mode & align_corners & shift (no flip)
    if a.stage in ("all", "1"):
        cfgs = []
        for mode, ac in [("bilinear", True), ("bilinear", False), ("bicubic", True), ("bicubic", False)]:
            for sx in (-2, -1, 0, 1, 2):
                for sy in (-2, -1, 0, 1, 2):
                    cfgs.append({"up_mode": mode, "align_corners": ac, "shift_x": sx, "shift_y": sy})
        run_stage("stage1_grid", cfgs, dev, out_dir, sort_key="bIoU_w3",
                  min_miou_delta=-0.3, baseline_miou=base["mIoU"])

    # Stage 2: wider shifts on align_corners=True and False (bilinear) + coarse shift
    if a.stage in ("all", "2"):
        cfgs = []
        for ac in (True, False):
            for sx in range(-6, 9, 2):
                for sy in range(-6, 9, 2):
                    cfgs.append({"up_mode": "bilinear", "align_corners": ac, "shift_x": sx, "shift_y": sy})
        run_stage("stage2_shift", cfgs, dev, out_dir, sort_key="bIoU_w3",
                  min_miou_delta=-0.3, baseline_miou=base["mIoU"])

    # Stage 3: flip self-ensemble (wf) and auxiliary seghead_p fusion (p_alpha)
    if a.stage in ("all", "3"):
        cfgs = []
        for mode in ("bilinear", "bicubic"):
            for wf in (0.0, 0.25, 0.5):
                for pa in (0.0, 0.05, 0.1, 0.2, 0.3):
                    cfgs.append({"up_mode": mode, "align_corners": True, "wf": wf, "p_alpha": pa})
        run_stage("stage3_flip_phead", cfgs, dev, out_dir, sort_key="bIoU_w3",
                  min_miou_delta=-0.3, baseline_miou=base["mIoU"])

    # Stage 4: logit unsharp masking (global vs D-branch B gated), tested standalone and on flip+bicubic base
    if a.stage in ("all", "4"):
        for tag, base_c in [("plain", {}), ("fbase", {"wf": 0.5, "up_mode": "bicubic"})]:
            cfgs = []
            for gate in ("all", "B"):
                for sigma in (1.0, 1.5, 2.5):
                    for beta in (0.3, 0.6, 1.0, 1.5):
                        c = dict(base_c, sharp_beta=beta, sharp_sigma=sigma, sharp_gate=gate)
                        cfgs.append(c)
            run_stage(f"stage4_sharpen_{tag}", cfgs, dev, out_dir, sort_key="bIoU_w3",
                      min_miou_delta=-0.3, baseline_miou=base["mIoU"])

    # Stage 5: D-branch guided joint bilateral smoothing and thin-class priors on flip+bicubic base
    if a.stage in ("all", "5"):
        for tag, base_c in [("plain", {}), ("fbase", {"wf": 0.5, "up_mode": "bicubic"})]:
            cfgs = []
            for sb in (0.04, 0.1, 0.2):
                for ss in (2.0,):
                    cfgs.append(dict(base_c, jbf_sigma_b=sb, jbf_sigma_s=ss, jbf_radius=3))
            for tb in (-0.5, -0.2, 0.2, 0.5, 1.0):
                cfgs.append(dict(base_c, thin_bias=tb))
            for tbb in (0.5, 1.0, 2.0, 4.0):
                cfgs.append(dict(base_c, thin_bias_B=tbb))
            run_stage(f"stage5_jbf_thin_{tag}", cfgs, dev, out_dir, sort_key="bIoU_w3",
                      min_miou_delta=-0.3, baseline_miou=base["mIoU"])


if __name__ == "__main__":
    main()
