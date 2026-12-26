# Evaluate official baseline and fine-tuned head checkpoints on held-out edge_dev (and final val on demand).
# All selection uses per-image counts on edge_dev only; val is touched only with --split val on explicit finalists.
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from edge_metrics import GTContext, MetricAccumulator, image_metric_counts, summarize_counts
from pidnet_infer import ROOT, load_model, load_input_tensor, OFFICIAL_WEIGHTS, measure_latency_ms


def list_split_items(split):
    manifest = json.loads((ROOT / "results" / "edge" / "splits.json").read_text(encoding="utf-8"))
    if split == "val":
        rels = manifest["val"]
        img_sub = "val"
    elif split == "val100":
        val100_stems = {p.stem for p in (ROOT / "cache" / "val100").glob("*.npz")}
        rels = [p for p in manifest["val"] if Path(p).stem.replace("_leftImg8bit", "") in val100_stems]
        img_sub = "val"
    else:
        rels = manifest[split]
        img_sub = "train"
    items = []
    gt_root = ROOT / "cache" / "edge_gt"
    for rel in rels:
        p = ROOT / rel
        stem = p.stem.replace("_leftImg8bit", "")
        gt_path = gt_root / split / f"{stem}.npy"
        if not gt_path.exists() and split in ("edge_dev", "val"):
            raise FileNotFoundError(gt_path)
        img_path = ROOT / "data" / "leftImg8bit" / img_sub / p.parent.name / f"{stem}_leftImg8bit.png"
        items.append((stem, img_path, gt_path))
    return items


def run_model_fast(model, items, recipes):
    # Fast screening on GPU: accumulators for full/odd/even, shares non-flip forward pass across recipes
    ctxs = []
    xs_cpu = []
    import cv2
    from pidnet_infer import preprocess_bgr
    for _, img_path, gt_path in items:
        gt = torch.from_numpy(np.load(gt_path)).cuda()
        ctxs.append(GTContext(gt, bws=(3, 1), bious=(), trimap_r=4).to("cuda"))
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        xs_cpu.append(preprocess_bgr(bgr))
    accs = {name: [MetricAccumulator(19, (3, 1), ()) for _ in range(3)] for name in recipes}
    with torch.inference_mode():
        for idx, (x_cpu, ctx) in enumerate(zip(xs_cpu, ctxs)):
            x = x_cpu.cuda()
            m_by_flip = {}
            for name, r in recipes.items():
                fl = bool(r.get("flip", False))
                if fl not in m_by_flip:
                    m = model(x)[1]
                    if fl:
                        m = 0.5 * (m + model(x.flip(-1))[1].flip(-1))
                    m_by_flip[fl] = m
                sem_up = F.interpolate(m_by_flip[fl], size=(x.shape[-2], x.shape[-1]),
                                       mode=r.get("up_mode", "bilinear"), align_corners=True)[0]
                pred = sem_up.argmax(0)
                accs[name][0].update(pred, ctx)
                accs[name][1 + (idx % 2)].update(pred, ctx)
    out = {}
    for name in recipes:
        full, odd, even = [a.summary() for a in accs[name]]
        out[name] = {"full": full, "odd": odd, "even": even, "val100": None}
    del ctxs, xs_cpu
    torch.cuda.empty_cache()
    return out


def run_model_on_items(model, items, recipes, recipes_fn=None):
    # Detailed evaluation including Boundary IoU (d=2), returns summary dict per recipe
    bws = (3, 1)
    bious = (2,)
    stems = [it[0] for it in items]
    ctxs = []
    for stem, img_path, gt_path in items:
        gt = torch.from_numpy(np.load(gt_path)).cuda()
        ctxs.append(GTContext(gt, bws=bws, bious=(), trimap_r=4).to("cuda"))
    per_recipe = {name: [] for name in recipes}
    t0 = time.time()
    with torch.inference_mode():
        for idx, ((stem, img_path, _), ctx) in enumerate(zip(items, ctxs)):
            x, _ = load_input_tensor(img_path)
            logits_by_flip = {}
            for name, r in recipes.items():
                fl = bool(r.get("flip", False))
                if fl not in logits_by_flip:
                    m = model(x)[1]
                    if fl:
                        m = 0.5 * (m + model(x.flip(-1))[1].flip(-1))
                    logits_by_flip[fl] = m
                sem_up = F.interpolate(logits_by_flip[fl], size=(x.shape[-2], x.shape[-1]),
                                       mode=r.get("up_mode", "bilinear"), align_corners=True)[0]
                pred = sem_up.argmax(0)
                per_recipe[name].append(image_metric_counts(pred, ctx, bws=bws, bious=bious))
            if (idx + 1) % 50 == 0 or idx + 1 == len(items):
                print(f"  {idx+1}/{len(items)} images ({time.time()-t0:.1f}s)", flush=True)
    del ctxs
    torch.cuda.empty_cache()
    summary = {}
    for name in recipes:
        full = summarize_counts(per_recipe[name], bws=bws, bious=bious)
        half_a = summarize_counts(per_recipe[name][0::2], bws=bws, bious=bious)
        half_b = summarize_counts(per_recipe[name][1::2], bws=bws, bious=bious)
        summary[name] = {"full": full, "odd": half_a, "even": half_b, "val100": None}
    return summary


BRIEF_KEYS = ("mIoU", "bIoU_w3", "BIoU_d2", "bIoU_w1", "thin_mIoU", "thin_bIoU_w3", "trimap_acc", "pole_IoU", "tl_IoU", "ts_IoU")


def brief(s):
    return " ".join(f"{k}={s[k]:.2f}" for k in BRIEF_KEYS if k in s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="select", choices=["select", "custom"])
    ap.add_argument("--runs", nargs="*", default=None, help="Specific run names; default all dirs under finetune/")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "edge" / "select"))
    ap.add_argument("--resume", action="store_true", help="Merge into existing select_results.json (skip already-evaluated tags)")
    ap.add_argument("--include-flip", action="store_true")
    ap.add_argument("--force-tags", action="store_true", help="Re-evaluate even if tag exists (for adding flip recipes)")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = list_split_items("edge_dev")

    recipes = {
        "bilinear": dict(flip=False, up_mode="bilinear"),
        "bicubic": dict(flip=False, up_mode="bicubic"),
    }
    if a.include_flip:
        recipes["flip_bilinear"] = dict(flip=True, up_mode="bilinear")
        recipes["flip_bicubic"] = dict(flip=True, up_mode="bicubic")

    runner = (lambda m, it, rp: run_model_fast(m, it, rp)) if a.fast else (lambda m, it, rp: run_model_on_items(m, it, rp, None))

    results = {}
    res_name = "select_fast_results.json" if a.fast else "select_results.json"
    res_file = out_dir / res_name
    if a.resume and res_file.exists():
        results = json.loads(res_file.read_text(encoding="utf-8"))
        print(f"Loaded {len(results)} existing entries to merge/skip from {res_name}.", flush=True)

    if "official_base" not in results:
        base_model = load_model(None)
        s = runner(base_model, items, recipes)
        results["official_base"] = s
        print(f"[official_base] bilinear: {brief(s['bilinear']['full'])}", flush=True)
        del base_model
        torch.cuda.empty_cache()

    ft_root = ROOT / "results" / "edge" / "finetune"
    run_dirs = sorted([d for d in ft_root.iterdir() if d.is_dir() and (not a.runs or d.name in a.runs)])
    for rd in run_dirs:
        epochs = sorted(rd.glob("epoch_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        for ep in epochs:
            tag = f"{rd.name}__{ep.stem}"
            if tag in results and not a.force_tags:
                continue
            model = load_model(ep)
            s = runner(model, items, recipes)
            results[tag] = s
            b = s["bilinear"]["full"]
            b2 = b.get("BIoU_d2", float("nan"))
            print(f"[{tag}] bilinear: mIoU={b['mIoU']:.2f} bIoU={b['bIoU_w3']:.2f} BIoU_d2={b2:.2f} "
                  f"thin={b['thin_mIoU']:.2f} pole={b['pole_IoU']:.2f} | bicubic bIoU={s['bicubic']['full']['bIoU_w3']:.2f}", flush=True)
            res_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
            del model
            torch.cuda.empty_cache()

    # Pre-registered selection rule on edge_dev (single-pass bilinear):
    # Constraint: mIoU >= baseline - 0.3; require positive bIoU_w3 delta on BOTH odd and even halves of edge_dev.
    base_b = results["official_base"]["bilinear"]
    base_full = base_b["full"]
    candidates = []
    for tag, s in results.items():
        if tag == "official_base" or "bilinear" not in s:
            continue
        m = s["bilinear"]
        f = m["full"]
        if f["mIoU"] < base_full["mIoU"] - 0.3:
            continue
        d_odd = m["odd"]["bIoU_w3"] - base_b["odd"]["bIoU_w3"]
        d_even = m["even"]["bIoU_w3"] - base_b["even"]["bIoU_w3"]
        d_all = f["bIoU_w3"] - base_full["bIoU_w3"]
        both_pos = (d_odd > 0) and (d_even > 0)
        score = d_all if both_pos else d_all - 10.0
        candidates.append((score, tag, d_all, d_odd, d_even, f, s.get("bicubic", {}).get("full", {})))
    candidates.sort(key=lambda x: x[0], reverse=True)
    print("\n=== Top 15 checkpoints by bIoU_w3 delta (mIoU constraint + odd/even consistency bonus) ===")
    for sc, tag, dall, do, de, f, bc in candidates[:15]:
        bc_b = bc.get('bIoU_w3', float('nan'))
        bc_m = bc.get('mIoU', float('nan'))
        print(f"  {tag:42s} dbIoU={dall:+.2f} (odd {do:+.2f}, even {de:+.2f}) dmIoU={f['mIoU']-base_full['mIoU']:+.2f} "
              f"dThin={f['thin_mIoU']-base_full['thin_mIoU']:+.2f} | bicubic bIoU={bc_b:.2f} mIoU={bc_m:.2f}")
    (out_dir / "selection_summary.json").write_text(json.dumps([
        {"tag": t, "score": sc, "dbIoU": dall, "dbIoU_odd": do, "dbIoU_even": de, "bilinear_full": f, "bicubic_full": bc}
        for sc, t, dall, do, de, f, bc in candidates
    ], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
