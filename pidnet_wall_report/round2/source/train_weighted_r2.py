#!/usr/bin/env python3
"""Round-2 controlled class-weighted teacher distillation on PIDNet-S.

Protocol: results/edge/r2_protocol.json (frozen before training).
Split:    results/edge/splits_r2.json -- edge_train_r2 / edge_dev3.

Every group starts from the official classification head and updates only that
150,419-parameter head.  Relative to round-1 B2, only the per-pixel weighting
of the *existing* interior all-class distillation loss changes:
  B0  beta=0 (matched no-distillation control)
  U2  uniform weights, beta=2 (round-1-style control)
  CB  w_c proportional to N_c^-0.5 over eligible pixels in the batch, beta=2
  TW  w_wall=w_fence=2, all other classes=1, beta=2

The weighted loss is a weighted mean (sum(w_i KL_i) / sum(w_i)); therefore the
total distill scale is kept at the same beta rather than being inflated by a
side effect of the weighting.  backbone, mask, T, beta and optimizer are fixed.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from common import (CLASSES, DEVICE, MEAN, PID, REPO, STD, init, pairs, pidnet, read,
                    save_json, sha, tensor)
from common import up
from train_heads import CLASS_W, Crops, gt_band, objective

SEED = 42
EPOCHS = 4
BATCH = 4
LR = 0.001
WEIGHT_DECAY = 0.0005
BAND_R = 4
TEMPERATURE = 2.0
AUG_PROBABILITY = 0.30
BRIGHTNESS_RANGE = (0.70, 1.15)
BLUR_SIGMA = 0.8
NO_IGNORE_KERNEL = 9

GROUPS = {
    "B0": dict(edge_weight=2.0, beta=0.0, weight_mode="none"),
    "U2": dict(edge_weight=2.0, beta=2.0, weight_mode="uniform"),
    "CB": dict(edge_weight=2.0, beta=2.0, weight_mode="class_balanced"),
    "TW": dict(edge_weight=2.0, beta=2.0, weight_mode="targeted"),
}
SEEDS = (42, 43, 44)
SPLIT_MANIFEST = REPO / "results/edge/splits_r2.json"
PROTOCOL = REPO / "results/edge/r2_protocol.json"


def sample_seed(seed: int, epoch: int, index: int) -> int:
    state = np.random.SeedSequence([int(seed), int(epoch), int(index)]).generate_state(1, dtype=np.uint32)
    return int(state[0])


class DeterministicCrops(Crops):
    """Original Crops, but each (epoch, original-index) gets its own RNG state.

    Therefore shuffled position cannot change a crop, and increasing batch size
    or changing augmentation settings cannot change the base crop schedule.
    """
    def __init__(self, files, epoch, seed=SEED):
        super().__init__(files)
        self.epoch, self.seed = int(epoch), int(seed)

    def __getitem__(self, i):
        state = random.getstate()
        random.seed(sample_seed(self.seed, self.epoch, int(i)))
        try:
            return super().__getitem__(i)
        finally:
            random.setstate(state)


class TrainingCrops(Dataset):
    """Add one of two label-preserving photometric changes, with its own RNG."""
    def __init__(self, files, epoch, augment, seed=SEED):
        self.base = DeterministicCrops(files, epoch, seed)
        self.epoch, self.augment, self.seed = int(epoch), bool(augment), int(seed)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        bgr, gt = self.base[i]
        kind = 0
        if self.augment:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(i), 0xA06]))
            if float(rng.random()) < AUG_PROBABILITY:
                if float(rng.random()) < 0.5:
                    factor = float(rng.uniform(*BRIGHTNESS_RANGE))
                    bgr = np.clip(bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)
                    kind = 1
                else:
                    bgr = cv2.GaussianBlur(bgr, (3, 3), sigmaX=BLUR_SIGMA,
                                           borderType=cv2.BORDER_REFLECT_101)
                    kind = 2
        return np.ascontiguousarray(bgr), np.ascontiguousarray(gt), np.int64(kind)


def sample_order(n: int, epoch: int, seed: int = SEED) -> list[int]:
    g = torch.Generator(device="cpu").manual_seed(int(seed) * 1000 + int(epoch))
    return torch.randperm(n, generator=g).tolist()


def make_loader(files, epoch, workers, seed=SEED):
    dataset = TrainingCrops(files, epoch, False, seed)
    subset = Subset(dataset, sample_order(len(files), epoch, seed))
    return DataLoader(subset, batch_size=BATCH, shuffle=False, drop_last=True,
                      num_workers=workers, pin_memory=DEVICE == "cuda",
                      persistent_workers=workers > 0)


def normalized_rgb(images):
    rgb = images.to(DEVICE, non_blocking=True).flip(-1).float() / 255.0
    return ((rgb - rgb.new_tensor(MEAN)) / rgb.new_tensor(STD)).permute(0, 3, 1, 2).contiguous()


def pixel_weights(labels, weight_mode, num_classes=19):
    """Per-pixel distillation weights for already-selected eligible pixels."""
    if weight_mode == "uniform":
        return torch.ones_like(labels, dtype=torch.float32)
    if weight_mode == "targeted":
        w = torch.ones(num_classes, dtype=torch.float32, device=labels.device)
        w[3] = 2.0
        w[4] = 2.0
        return w[labels.long()]
    if weight_mode == "class_balanced":
        counts = torch.bincount(labels.long(), minlength=num_classes).to(torch.float32)
        w = torch.zeros(num_classes, dtype=torch.float32, device=labels.device)
        present = counts > 0
        w[present] = counts[present].rsqrt()
        return w[labels.long()]
    raise ValueError(f"unknown weight_mode: {weight_mode}")


def distillation_loss(student_logits, teacher_logits, y, temperature=TEMPERATURE,
                      weight_mode="uniform"):
    """Teacher-KL over fixed eligible interior pixels, optionally class-weighted.

    Selection: valid label, outside the ground band (r=4), 9x9 neighbourhood
    entirely valid (no ignore), and teacher prediction correct.  The 19-class
    sum happens inside KL before averaging over selected pixels.  T^2 scales
    the gradient relative to the regular cross-entropy.  With weighted mode the
    loss is sum(w_i KL_i)/sum(w_i), so the global beta stays comparable.
    """
    hw = y.shape[-2:]
    logp = (up(student_logits, hw) / float(temperature)).log_softmax(1)
    with torch.no_grad():
        teacher_logp = (up(teacher_logits, hw) / float(temperature)).log_softmax(1)
        teacher_prob = teacher_logp.exp()
        teacher_prediction = teacher_prob.argmax(1)
        valid = y != 255
        no_ignore = F.max_pool2d((y == 255).float().unsqueeze(1),
                                 kernel_size=NO_IGNORE_KERNEL, stride=1,
                                 padding=NO_IGNORE_KERNEL // 2).squeeze(1) == 0
        select = valid & ~gt_band(y, BAND_R) & no_ignore & (teacher_prediction == y)
    if not bool(select.any()):
        # Keep a connected zero so an optimizer step and finite-loss checks
        # still work when a crop has no eligible pixels.
        return logp.sum() * 0.0
    # logp is [B,C,H,W] while select is [B,H,W]; PyTorch's boolean-mask
    # indexing requires the mask axes to match the leading tensor axes.
    student_sel = logp.permute(0, 2, 3, 1)[select]
    teacher_sel = teacher_prob.permute(0, 2, 3, 1)[select]
    if weight_mode == "uniform":
        kl = F.kl_div(student_sel, teacher_sel, reduction="batchmean")
    else:
        kl_pixel = F.kl_div(student_sel, teacher_sel, reduction="none").sum(dim=1)
        w = pixel_weights(y[select], weight_mode)
        kl = (w * kl_pixel).sum() / w.sum()
    return (float(temperature) ** 2) * kl


def candidate_loss(logits, teacher_logits, y, cw, band, edge_weight, beta,
                   temperature=TEMPERATURE, weight_mode="uniform"):
    """Return (total, base, extra); beta=0 is exactly the original objective."""
    base = objective(logits, y, cw, band, edge_weight)
    if beta == 0:
        return base, base, base.new_zeros(())
    if teacher_logits is None:
        raise ValueError("teacher logits required when beta > 0")
    extra = distillation_loss(logits, teacher_logits, y, temperature, weight_mode)
    return base + float(beta) * extra, base, extra


def _seed_digest(files, seed=SEED, epochs=EPOCHS):
    values = []
    for epoch in range(epochs):
        for i in sample_order(len(files), epoch, seed):
            values.append(f"{epoch}:{i}:{sample_seed(seed, epoch, i)}")
    h = hashlib.sha256()
    h.update("\n".join(values).encode())
    return h.hexdigest()


def _self_test():
    """Synthetic loss tests + one real student step; no validation image is read."""
    torch.manual_seed(SEED)
    cw = torch.tensor(CLASS_W, device=DEVICE)
    logits = torch.randn(1, 19, 16, 16, device=DEVICE, requires_grad=True)
    y = torch.randint(0, 19, (1, 64, 64), device=DEVICE)
    band = gt_band(y, BAND_R)
    base = objective(logits, y, cw, band, 2.0)
    total, got_base, extra = candidate_loss(logits, None, y, cw, band, 2.0, 0.0)
    assert torch.equal(total, base) and torch.equal(got_base, base) and extra.item() == 0
    assert abs(total.item() - base.item()) < 1e-7

    y_flat = torch.zeros_like(y)
    equal_teacher = torch.zeros_like(logits.detach())
    equal_teacher[:, 0] = 1.0
    identical = distillation_loss(equal_teacher, equal_teacher, y_flat)
    assert torch.isfinite(identical) and abs(float(identical)) < 1e-6
    # The extra loss must use temperature-scaled softmax, then multiply by T^2.
    teacher = torch.randn_like(logits.detach())
    teacher[:, 0] += 2.0
    scaled_student = (up(logits, y_flat.shape[-2:]) / TEMPERATURE).log_softmax(1)
    scaled_teacher = (up(teacher, y_flat.shape[-2:]) / TEMPERATURE).log_softmax(1)
    t_pred = scaled_teacher.argmax(1)
    no_ignore = F.max_pool2d((y_flat == 255).float().unsqueeze(1), kernel_size=9,
                             stride=1, padding=4).squeeze(1) == 0
    eligible = ((y_flat != 255) & ~gt_band(y_flat, BAND_R) & no_ignore
                & (t_pred == y_flat))
    assert int(eligible.sum()) > 0
    reference = (TEMPERATURE ** 2) * F.kl_div(
        scaled_student.permute(0, 2, 3, 1)[eligible],
        scaled_teacher.exp().permute(0, 2, 3, 1)[eligible], reduction="batchmean")
    assert torch.allclose(distillation_loss(logits, teacher, y_flat), reference,
                          atol=1e-6, rtol=1e-5)

    # Weighting contract: weighted mean over the selected pixels, with
    # sqrt-count inverse weights for CB and fixed wall/fence upweights for TW.
    torch.manual_seed(17)
    coord = torch.arange(y.shape[-1], device=DEVICE)
    y_div = ((coord // 16).view(1, -1, 1) * 4
             + (coord // 16).view(1, 1, -1)).expand(1, y.shape[-2], y.shape[-1]).long()
    teacher_div = torch.full((1, 19, *y_div.shape[-2:]), -2.0, device=DEVICE)
    teacher_div.scatter_(1, y_div.unsqueeze(1), 5.0)
    scaled_student_div = (up(logits, y_div.shape[-2:]) / TEMPERATURE).log_softmax(1)
    scaled_teacher_div = (teacher_div / TEMPERATURE).log_softmax(1)
    t_pred_div = scaled_teacher_div.argmax(1)
    no_ignore_div = F.max_pool2d((y_div == 255).float().unsqueeze(1), kernel_size=9,
                                 stride=1, padding=4).squeeze(1) == 0
    eligible_div = ((y_div != 255) & ~gt_band(y_div, BAND_R) & no_ignore_div
                    & (t_pred_div == y_div))
    labels_div = y_div[eligible_div]
    assert len(torch.unique(labels_div)) >= 2
    ss = scaled_student_div.permute(0, 2, 3, 1)[eligible_div]
    ts = scaled_teacher_div.exp().permute(0, 2, 3, 1)[eligible_div]
    kl_pixel = F.kl_div(ss, ts, reduction="none").sum(1)
    for wm in ("class_balanced", "targeted"):
        w = pixel_weights(labels_div, wm)
        expected = (TEMPERATURE ** 2) * (w * kl_pixel).sum() / w.sum()
        got = distillation_loss(logits, teacher_div, y_div, weight_mode=wm)
        assert torch.allclose(got, expected, atol=1e-6, rtol=1e-5), (wm, got, expected)
    assert torch.allclose(distillation_loss(logits, teacher_div, y_div, weight_mode="uniform"),
                          (TEMPERATURE ** 2) * kl_pixel.mean(), atol=1e-6, rtol=1e-5)
    tw_test = pixel_weights(torch.tensor([3, 4, 0, 1], device=DEVICE), "targeted")
    assert torch.equal(tw_test, torch.tensor([2., 2., 1., 1.], device=DEVICE))
    cb_single = pixel_weights(torch.zeros(7, dtype=torch.long, device=DEVICE),
                              "class_balanced")
    # A single present class gives identical raw weights; the loss normalizes
    # by their sum, so its effective average weight is one.
    assert torch.all(cb_single > 0)
    assert torch.allclose(cb_single, cb_single[:1].expand_as(cb_single))
    cb_mixed = pixel_weights(torch.tensor([0, 0, 0, 1, 1, 1, 1], device=DEVICE),
                             "class_balanced")
    assert float(cb_mixed[0]) > float(cb_mixed[3])  # fewer class-0 pixels => larger weight

    empty_y = torch.full_like(y, 255)
    empty = distillation_loss(logits, teacher, empty_y)
    assert torch.isfinite(empty) and empty.item() == 0
    empty.backward(retain_graph=True)
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and logits.grad.abs().sum() == 0
    logits.grad = None

    net = pidnet()
    ref = net.final_layer
    student = copy.deepcopy(ref).eval()
    net.requires_grad_(False)
    net.final_layer = torch.nn.Identity()
    net.eval()
    assert sum(p.numel() for p in student.parameters()) == 150419
    opt = torch.optim.SGD(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
                          momentum=0.9, nesterov=True)
    feat = torch.randn(1, 128, 16, 16, device=DEVICE)
    y2 = torch.randint(0, 19, (1, 64, 64), device=DEVICE)
    band2 = gt_band(y2, BAND_R)
    logits2 = student(feat)
    with torch.no_grad():
        teacher_logits = ref(feat)
    loss, loss_base, loss_extra = candidate_loss(logits2, teacher_logits, y2, cw,
                                                  band2, 2.0, 0.5)
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    net_before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    ref_before = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    student_before = {k: v.detach().clone() for k, v in student.state_dict().items()}
    assert all(p.grad is None for p in net.parameters())
    assert all(p.grad is None for p in ref.parameters())
    opt.step()
    assert all(torch.equal(v, net.state_dict()[k]) for k, v in net_before.items())
    assert all(torch.equal(v, ref.state_dict()[k]) for k, v in ref_before.items())
    assert any(not torch.equal(v, student.state_dict()[k]) for k, v in student_before.items())

    with torch.no_grad():
        before_pred = up_logits(student(feat), y2.shape[-2:])
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "head.pt"
        torch.save(student.state_dict(), path)
        loaded = copy.deepcopy(ref).eval()
        loaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        loaded.to(DEVICE)
        with torch.no_grad():
            after_pred = up_logits(loaded(feat), y2.shape[-2:])
        assert torch.equal(before_pred.argmax(1), after_pred.argmax(1))
        assert torch.allclose(before_pred, after_pred, atol=0, rtol=0)

    # Data provenance checks: frozen round-2 train/dev manifests have no image
    # or sequence overlap; the deterministic crop schedule is repeatable.
    tr = pairs("edge_train_r2")
    dv = pairs("edge_dev3")
    assert len(tr) == 2675 and len(dv) == 150
    assert not ({str(x[0]) for x in tr} & {str(x[0]) for x in dv})
    tr_seq = {"_".join(x[0].name.split("_")[:2]) for x in tr}
    dv_seq = {"_".join(x[0].name.split("_")[:2]) for x in dv}
    assert len(dv_seq) == 150 and not (tr_seq & dv_seq)
    assert len(GROUPS) == 4
    assert {g["weight_mode"] for g in GROUPS.values()} == {
        "none", "uniform", "class_balanced", "targeted"}
    tr4 = tr[:4]
    ds_a = TrainingCrops(tr4, 0, False)
    ds_a2 = TrainingCrops(tr4, 0, False)
    ds_c = TrainingCrops(tr4, 0, True)
    for i in range(4):
        a = ds_a[i]
        b = ds_a2[i]
        c = ds_c[i]
        assert a[0].shape == (1024, 1024, 3) and a[1].shape == (1024, 1024)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
        assert np.array_equal(a[1], c[1])
    assert sample_order(100, 0, 42) == sample_order(100, 0, 42)
    assert sample_order(100, 0, 42) != sample_order(100, 0, 43)
    assert set(sample_order(100, 0)) == set(range(100))
    assert len({_seed_digest(tr4, s) for s in SEEDS}) == 3
    print("train_weighted_r2 self-test: PASS", flush=True)


def up_logits(logits, hw):
    return up(logits, hw)


def train(args):
    init()
    if DEVICE != "cuda" and not args.smoke:
        raise RuntimeError("formal training requires CUDA; --smoke is for CPU syntax checks")
    if args.out.exists():
        raise FileExistsError(f"choose a fresh output directory: {args.out}")
    args.out.mkdir(parents=True)
    cfg = GROUPS[args.group]
    epochs = 1 if args.smoke else EPOCHS
    tr = pairs("edge_train_r2", 4 if args.smoke else None)
    # Only path cardinality; never read validation pixels in training.
    n_dev = len(pairs("edge_dev3"))
    assert len(tr) == (4 if args.smoke else 2675) and n_dev == 150
    assert not ({str(a[0]) for a in tr} & {str(a[0]) for a in pairs("edge_dev3")})
    seed = int(args.seed)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)
    config = {
        "group": args.group, "edge_weight": cfg["edge_weight"],
        "beta": cfg["beta"], "distillation_temperature": TEMPERATURE if cfg["beta"] else None,
        "weight_mode": cfg["weight_mode"],
        "distill_weight_formula": {
            "none": None, "uniform": "mean over selected pixels",
            "class_balanced": "w_c ∝ N_c^-0.5; sum(w_i KL_i)/sum(w_i)",
            "targeted": "w_wall=w_fence=2, others=1; sum(w_i KL_i)/sum(w_i)",
        }[cfg["weight_mode"]],
        "augment": False,
        "distill_selection": ("valid & ~gt_band(y,4) & all(non-ignore in 9x9) & "
                              "official_argmax==y") if cfg["beta"] else None,
        "seed": seed, "epochs": epochs, "batch_size": BATCH, "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY, "momentum": 0.9, "nesterov": True,
        "band_r_train": BAND_R, "crop": 1024, "horizontal_flip": True,
        "protocol": "round2_weighted_distillation_v1",
        "protocol_sha256": sha(PROTOCOL),
        "split_manifest_sha256": sha(SPLIT_MANIFEST),
        "train_split": "edge_train_r2", "dev_split": "edge_dev3",
        "train_size": len(tr), "dev_size_checked": n_dev,
        "val_used": False, "official_weight": str(PID), "official_weight_sha256": sha(PID),
        "official_head_sha256": hashlib.sha256(
            b"".join(v.detach().cpu().numpy().tobytes() for v in
                     pidnet().final_layer.state_dict().values())).hexdigest(),
        "schedule_digest_sha256": _seed_digest(tr, seed, epochs),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
                                   capture_output=True).stdout.strip(),
        "git_status": subprocess.run(["git", "status", "--porcelain"], cwd=REPO, text=True,
                                     capture_output=True).stdout.splitlines(),
        "command": sys.argv, "smoke": args.smoke, "workers": args.workers,
        "started_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "checkpoint": "final_head.pt",
    }
    save_json(args.out / "config.json", config)
    print(json.dumps(config, ensure_ascii=False, indent=2), flush=True)

    net = pidnet()
    ref = net.final_layer
    student = copy.deepcopy(ref).eval()
    net.requires_grad_(False)
    assert all(not p.requires_grad for p in net.parameters())
    net.final_layer = torch.nn.Identity()
    opt = torch.optim.SGD(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
                          momentum=0.9, nesterov=True)
    cw = torch.tensor(CLASS_W, device=DEVICE)
    history = []
    start = time.perf_counter()
    for ep in range(epochs):
        loader = make_loader(tr, ep, args.workers, seed)
        sums = {k: 0.0 for k in ("total", "base", "extra")}
        steps = len(loader)
        for i, (images, y, kind) in enumerate(loader):
            x = normalized_rgb(images)
            y = y.to(DEVICE, non_blocking=True).long()
            band = gt_band(y, BAND_R)
            with torch.no_grad():
                feat = net(x)[1]
            opt.param_groups[0]["lr"] = LR * (
                1 - (ep * len(loader) + i) / (epochs * len(loader))) ** 0.9
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                teacher_logits = ref(feat) if cfg["beta"] else None
            logits = student(feat)
            loss, base_loss, extra_loss = candidate_loss(
                logits, teacher_logits, y, cw, band, cfg["edge_weight"], cfg["beta"],
                weight_mode=cfg["weight_mode"])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at epoch {ep}, step {i}")
            sums["total"] += float(loss.detach())
            sums["base"] += float(base_loss.detach())
            sums["extra"] += float(extra_loss.detach())
            loss.backward()
            opt.step()
            if i == 0 or (i + 1) % 100 == 0:
                print(f"group={args.group} seed={seed} epoch={ep+1} step={i+1}/{steps} "
                      f"loss={sums['total']/(i+1):.6f} lr={opt.param_groups[0]['lr']:.6f} "
                      f"elapsed={time.perf_counter()-start:.1f}s", flush=True)
        record = {
            "epoch": ep + 1, "steps": steps,
            "mean_total_loss": sums["total"] / steps,
            "mean_base_loss": sums["base"] / steps,
            "mean_distill_extra": sums["extra"] / steps,
            "last_lr": opt.param_groups[0]["lr"],
            "elapsed_seconds": time.perf_counter() - start,
        }
        history.append(record)
        save_json(args.out / "history.json", history)
        torch.save(student.state_dict(), args.out / f"ep{ep+1}.pt")
        torch.save({
            "epoch": ep + 1, "optimizer": opt.state_dict(), "student": student.state_dict(),
            "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
            "python_random": random.getstate(), "history": history,
        }, args.out / f"training_state_ep{ep+1}.pt")
        print("EPOCH_DONE " + json.dumps(record), flush=True)
        del loader
    torch.save(student.state_dict(), args.out / "final_head.pt")
    config["finished_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    config["elapsed_seconds"] = time.perf_counter() - start
    config["final_head_sha256"] = sha(args.out / "final_head.pt")
    save_json(args.out / "config.json", config)
    print(f"TRAIN_DONE {args.group} elapsed={config['elapsed_seconds']:.1f}s "
          f"head_sha256={config['final_head_sha256']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=sorted(GROUPS))
    ap.add_argument("--seed", type=int, choices=SEEDS, default=42)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        _self_test()
    elif a.group:
        if a.out is None:
            ap.error("--out required with --group")
        train(a)
    else:
        ap.error("choose --self-test or --group")
