# Tune dual-head logit blending weight alpha strictly on held-out edge_dev (never touches val).
# Official head and fine-tuned head share the same frozen trunk features at inference (one backbone pass).
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pidnet_infer import ROOT, load_model, load_input_tensor
from edge_metrics import MetricAccumulator, GTContext

FT_MODELS = {
    "CEband_nat": str(ROOT / "results" / "edge" / "finetune" / "B2_native_scale_lb2" / "epoch_4.pt"),
    "CEband_sIoU_nat": str(ROOT / "results" / "edge" / "finetune" / "B3_nat_ce1_siou2_6ep" / "epoch_6.pt"),
}


@torch.inference_mode()
def dump_stride8_m(ckpt, split, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(ckpt)
    manifest = json.loads((ROOT / "results" / "edge" / "splits.json").read_text(encoding="utf-8"))
    rels = manifest[split]
    t0 = time.time()
    for i, rel in enumerate(rels):
        stem = Path(rel).stem.replace("_leftImg8bit", "")
        fpath = out_dir / f"{stem}.pt"
        if fpath.exists():
            continue
        img_sub = "val" if split == "val" else "train"
        city = Path(rel).parent.name
        img_path = ROOT / "data" / "leftImg8bit" / img_sub / city / f"{stem}_leftImg8bit.png"
        x, _ = load_input_tensor(img_path)
        m = model(x)[1][0].half().cpu()
        mf = model(x.flip(-1))[1][0].flip(-1).half().cpu()
        torch.save({"m": m, "mf": mf}, fpath)
        if (i + 1) % 50 == 0 or i + 1 == len(rels):
            print(f"dump {ckpt} {split}: {i+1}/{len(rels)} ({time.time()-t0:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()


def evaluate_alpha_on_dev():
    split = "edge_dev"
    manifest = json.loads((ROOT / "results" / "edge" / "splits.json").read_text(encoding="utf-8"))
    stems = [Path(rel).stem.replace("_leftImg8bit", "") for rel in manifest[split]]
    ctxs = []
    for stem in stems:
        gt = torch.from_numpy(np.load(ROOT / "cache" / "edge_gt" / split / f"{stem}.npy")).cuda()
        ctxs.append(GTContext(gt, bws=(3, 1), bious=(), trimap_r=4).to("cuda"))

    # Preload official stride-8 logits to GPU (half precision -> float per use)
    off_m, off_mf = [], []
    for stem in stems:
        pack = torch.load(ROOT / "cache" / "edge_logits" / split / f"{stem}.pt", map_location="cuda", weights_only=False)
        off_m.append(pack["m"].cuda().half())
        off_mf.append(pack["mf"].cuda().half())

    alphas = [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]
    rows = []
    for name, ckpt in FT_MODELS.items():
        ft_dir = ROOT / "cache" / "edge_ft_m" / name / split
        ft_m, ft_mf = [], []
        for stem in stems:
            pack = torch.load(ft_dir / f"{stem}.pt", map_location="cuda", weights_only=False)
            ft_m.append(pack["m"].cuda().half())
            ft_mf.append(pack["mf"].cuda().half())

        for flip in (False, True):
            for up_mode in ("bilinear",):
                for alpha in alphas:
                    accs = [MetricAccumulator(19, (3, 1), ()), MetricAccumulator(19, (3, 1), ()),
                            MetricAccumulator(19, (3, 1), ())]
                    with torch.inference_mode():
                        for i, ctx in enumerate(ctxs):
                            if flip:
                                om = (off_m[i].float() + off_mf[i].float()) * 0.5
                                fm = (ft_m[i].float() + ft_mf[i].float()) * 0.5
                            else:
                                om = off_m[i].float()
                                fm = ft_m[i].float()
                            blend = (1.0 - alpha) * om + alpha * fm
                            logits = F.interpolate(blend.unsqueeze(0), size=(1024, 2048), mode=up_mode, align_corners=True)[0]
                            pred = logits.argmax(0)
                            accs[0].update(pred, ctx)
                            accs[1 + (i % 2)].update(pred, ctx)
                    full, odd, even = [a.summary() for a in accs]
                    rows.append({"model": name, "flip": flip, "up_mode": up_mode, "alpha": alpha,
                                 "full": full, "odd": odd, "even": even})
                    print(f"{name:16s} flip={int(flip)} a={alpha:.2f} | mIoU={full['mIoU']:.2f} bIoU={full['bIoU_w3']:.2f} "
                          f"thin={full['thin_mIoU']:.2f} | dbIoU_odd={odd['bIoU_w3']:.2f} dbIoU_even={even['bIoU_w3']:.2f}", flush=True)
        del ft_m, ft_mf
        torch.cuda.empty_cache()

    out_path = ROOT / "results" / "edge" / "head_blend_dev.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n=== Pre-registered blend selection on edge_dev: max bIoU_w3 s.t. mIoU >= baseline & odd/even bIoU positive ===")
    base_bil = next(r for r in rows if r["model"] == "CEband_nat" and not r["flip"] and r["alpha"] == 0.0)["full"]
    base_f = next(r for r in rows if r["model"] == "CEband_nat" and r["flip"] and r["alpha"] == 0.0)["full"]
    base_odd = next(r for r in rows if r["model"] == "CEband_nat" and not r["flip"] and r["alpha"] == 0.0)["odd"]["bIoU_w3"]
    base_even = next(r for r in rows if r["model"] == "CEband_nat" and not r["flip"] and r["alpha"] == 0.0)["even"]["bIoU_w3"]
    base_f_odd = next(r for r in rows if r["model"] == "CEband_nat" and r["flip"] and r["alpha"] == 0.0)["odd"]["bIoU_w3"]
    base_f_even = next(r for r in rows if r["model"] == "CEband_nat" and r["flip"] and r["alpha"] == 0.0)["even"]["bIoU_w3"]
    for flip in (False, True):
        ref = base_f if flip else base_bil
        b_odd = base_f_odd if flip else base_odd
        b_even = base_f_even if flip else base_even
        cand = [r for r in rows if r["flip"] == flip and r["full"]["mIoU"] >= ref["mIoU"]
                and r["odd"]["bIoU_w3"] > b_odd and r["even"]["bIoU_w3"] > b_even]
        cand.sort(key=lambda r: r["full"]["bIoU_w3"], reverse=True)
        print(f"-- flip={flip} (baseline mIoU={ref['mIoU']:.2f}, bIoU={ref['bIoU_w3']:.2f}) top 5 --")
        for r in cand[:5]:
            print(f"  {r['model']} a={r['alpha']}: mIoU={r['full']['mIoU']:.2f} ({r['full']['mIoU']-ref['mIoU']:+.2f}) "
                  f"bIoU={r['full']['bIoU_w3']:.2f} ({r['full']['bIoU_w3']-ref['bIoU_w3']:+.2f}) "
                  f"thin={r['full']['thin_mIoU']:.2f} ({r['full']['thin_mIoU']-ref['thin_mIoU']:+.2f})")


if __name__ == "__main__":
    for name, ckpt in FT_MODELS.items():
        dump_stride8_m(ckpt, "edge_dev", ROOT / "cache" / "edge_ft_m" / name / "edge_dev")
    evaluate_alpha_on_dev()
