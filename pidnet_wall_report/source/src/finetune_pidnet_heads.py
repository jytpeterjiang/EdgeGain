# Fine-tune only small PIDNet-S heads on frozen trunk with GT boundary-band supervision.
# Frozen trunk runs under no_grad, so 1024x1024 crops fit comfortably on an 8GB laptop GPU.
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
PIDNET_DIR = ROOT / "reference" / "PIDNet" / "PIDNet-main"
sys.path.insert(0, str(PIDNET_DIR))
sys.path.insert(0, str(PIDNET_DIR / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import _init_paths  # noqa: E402,F401
from configs import config, update_config  # noqa: E402
import models  # noqa: E402

from extract_cache import MEAN, STD, LABEL_MAPPING  # noqa: E402
from edge_metrics import MetricAccumulator, GTContext  # noqa: E402


def build_model(weights_path):
    args = type("Args", (), {"cfg": str(PIDNET_DIR / "configs" / "cityscapes" / "pidnet_small_cityscapes.yaml"),
                             "opts": ["MODEL.PRETRAINED", str(weights_path), "GPUS", "(0,)"]})()
    update_config(config, args)
    model = models.pidnet.get_seg_model(config, imgnet_pretrained=False)
    raw = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw)
    sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
    model_sd = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k in model_sd}, strict=True)
    model.cuda()
    # Keep all BatchNorm in eval mode to preserve pretrained statistics on small batches
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    return model


def trunk_prefix_until_l5(model, x):
    # Runs conv1..pag4 and spp/i-branch under no_grad; returns (x_relu_before_l5, x_d5_input, x_i, temp_d) so layer5_ can run with grad
    with torch.no_grad():
        width_output = x.shape[-1] // 8
        height_output = x.shape[-2] // 8
        x0 = model.conv1(x)
        x0 = model.layer1(x0)
        x0 = model.relu(model.layer2(model.relu(x0)))
        x_ = model.layer3_(x0)
        x_d = model.layer3_d(x0)
        xi = model.relu(model.layer3(x0))
        x_ = model.pag3(x_, model.compression3(xi))
        x_d = x_d + F.interpolate(model.diff3(xi), size=[height_output, width_output], mode="bilinear", align_corners=False)
        xi = model.relu(model.layer4(xi))
        x_ = model.layer4_(model.relu(x_))
        x_d = model.layer4_d(model.relu(x_d))
        x_ = model.pag4(x_, model.compression4(xi))
        x_d = x_d + F.interpolate(model.diff4(xi), size=[height_output, width_output], mode="bilinear", align_corners=False)
        temp_d = x_d
        x_d_in = model.relu(x_d)
        x_relu = model.relu(x_)
        x_i = F.interpolate(model.spp(model.layer5(xi)), size=[height_output, width_output], mode="bilinear", align_corners=False)
    return x_relu, x_d_in, x_i, temp_d


def trunk_forward(model, x):
    # Exact copy of PIDNet.forward feature computation before the prediction heads (frozen, no_grad)
    with torch.no_grad():
        width_output = x.shape[-1] // 8
        height_output = x.shape[-2] // 8
        x0 = model.conv1(x)
        x0 = model.layer1(x0)
        x0 = model.relu(model.layer2(model.relu(x0)))
        x_ = model.layer3_(x0)
        x_d = model.layer3_d(x0)
        xi = model.relu(model.layer3(x0))
        x_ = model.pag3(x_, model.compression3(xi))
        x_d = x_d + F.interpolate(model.diff3(xi), size=[height_output, width_output], mode="bilinear", align_corners=False)
        temp_p = x_

        xi = model.relu(model.layer4(xi))
        x_ = model.layer4_(model.relu(x_))
        x_d = model.layer4_d(model.relu(x_d))
        x_ = model.pag4(x_, model.compression4(xi))
        x_d = x_d + F.interpolate(model.diff4(xi), size=[height_output, width_output], mode="bilinear", align_corners=False)
        temp_d = x_d

        x_p5 = model.layer5_(model.relu(x_))
        x_d5 = model.layer5_d(model.relu(x_d))
        x_i = F.interpolate(model.spp(model.layer5(xi)), size=[height_output, width_output], mode="bilinear", align_corners=False)
    return temp_p, x_p5, x_i, x_d5, temp_d


def gt_label_band(gt, radius):
    # gt: (B, H, W) long with 255 ignore; True where (2r+1)x(2r+1) window contains >=2 labels (replicate border)
    r = radius
    xp = F.pad(gt.float().unsqueeze(1), (r, r, r, r), mode="replicate")
    mx = F.max_pool2d(xp, 2 * r + 1, stride=1, padding=0)
    mn = -F.max_pool2d(-xp, 2 * r + 1, stride=1, padding=0)
    valid = gt != 255
    return ((mx != mn)[:, 0]) & valid


def ohem_from_nll(nll_map, target, prob_t, thres=0.9, min_kept=131072):
    # Sync-free OHEM on GPU: no .item() calls, threshold and reduction stay as CUDA tensors
    valid = target != 255
    n_valid = valid.sum()
    with torch.no_grad():
        prob_true = prob_t[valid]
        sorted_p, _ = torch.sort(prob_true)
        idx = torch.clamp(n_valid - 1, min=0, max=min_kept - 1)
        min_val = sorted_p[idx]
        thresh = torch.maximum(min_val, torch.tensor(thres, device=nll_map.device))
        keep = (valid & (prob_t < thresh)).float()
    denom = keep.sum().clamp(min=1.0)
    return (nll_map * keep).sum() / denom


def lovasz_grad(gt_sorted):
    # Berman et al. Lovasz extension gradient for sorted binary indicator (gt_sorted: (N, K) sorted desc along dim 0)
    gts = gt_sorted.sum(dim=0, keepdim=True)
    intersection = gts - torch.cumsum(gt_sorted, dim=0)
    union = gts + torch.cumsum(1.0 - gt_sorted, dim=0)
    jaccard = 1.0 - intersection / union.clamp(min=1.0)
    jaccard[1:] = jaccard[1:] - jaccard[:-1].clone()
    return jaccard


def lovasz_softmax_band(log_prob, target, band_mask, num_classes=19):
    # Sync-free Lovasz-Softmax on GT boundary band: fixed per-image outputs, zero .item() host syncs
    probs = log_prob.exp()
    losses = []
    c_idx = torch.arange(num_classes, device=target.device).view(1, num_classes)
    for b in range(log_prob.shape[0]):
        valid_b = (target[b] != 255) & band_mask[b]
        t_b = target[b][valid_b]
        p_b = probs[b][:, valid_b].transpose(0, 1)
        fg = (t_b.unsqueeze(1) == c_idx).float()
        fg_sum = fg.sum(dim=0)
        errors = (1.0 - p_b) * fg + p_b * (1.0 - fg)
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = torch.gather(fg, 0, perm)
        grad = lovasz_grad(fg_sorted)
        per_c = (errors_sorted * grad).sum(dim=0)
        present = (fg_sum > 0).float()
        losses.append((per_c * present).sum() / present.sum().clamp(min=1.0))
    return torch.stack(losses).mean()


def lovasz_softmax_ref(probs, labels, valid):
    # Simple loop reference for self-test equivalence
    C = probs.shape[1]
    total = 0.0
    n = 0
    pf = probs[:, valid].transpose(0, 1).contiguous()  # (N, C)
    lf = labels[valid]
    for c in range(C):
        fg = (lf == c).float()
        if fg.sum().item() == 0:
            continue
        p_c = pf[:, c]
        errors = (1.0 - p_c) * fg + p_c * (1.0 - fg)
        es, perm = torch.sort(errors, descending=True)
        fg_s = fg[perm]
        gts = fg_s.sum()
        inter = gts - torch.cumsum(fg_s, 0)
        union = gts + torch.cumsum(1 - fg_s, 0)
        j = 1 - inter / union
        grad = j.clone()
        grad[1:] = j[1:] - j[:-1].clone()
        total += torch.dot(es, grad)
        n += 1
    return total / max(n, 1)


def soft_iou_band_loss(log_prob, target, band_mask, num_classes=19, eps=1e-6):
    # Direct differentiable per-class Jaccard/IoU inside GT boundary band; dense ops only (no boolean index/sort)
    probs = log_prob.exp()
    bm = band_mask.float().unsqueeze(1)
    t_clamp = target.clamp(min=0, max=num_classes - 1).unsqueeze(1)
    gt_c = (t_clamp == torch.arange(num_classes, device=target.device).view(1, num_classes, 1, 1)).float()
    valid = (target != 255).unsqueeze(1).float()
    w = bm * valid
    p_w = probs * w
    g_w = gt_c * w
    inter = (p_w * gt_c).sum(dim=(2, 3))
    union = p_w.sum(dim=(2, 3)) + g_w.sum(dim=(2, 3)) - inter
    present = (g_w.sum(dim=(2, 3)) > 0).float()
    iou = (inter + eps) / union.clamp(min=eps)
    per_img = (iou * present).sum(dim=1) / present.sum(dim=1).clamp(min=1.0)
    return 1.0 - per_img.mean()


def weighted_bce(bd_pre, target):
    # Identical to PIDNet utils.criterion.weighted_bce
    log_p = bd_pre.permute(0, 2, 3, 1).contiguous().view(1, -1)
    target_t = target.view(1, -1)
    pos_index = target_t == 1
    neg_index = target_t == 0
    weight = torch.zeros_like(log_p)
    pos_num = pos_index.sum().float()
    neg_num = neg_index.sum().float()
    sum_num = (pos_num + neg_num).clamp(min=1)
    weight[pos_index] = neg_num / sum_num
    weight[neg_index] = pos_num / sum_num
    return F.binary_cross_entropy_with_logits(log_p, target_t, weight, reduction="mean")


_LABEL_LUT = np.full(256, 255, dtype=np.uint8)
for _k, _v in LABEL_MAPPING.items():
    if _k >= 0:
        _LABEL_LUT[_k] = _v


class FastCityscapes(torch.utils.data.Dataset):
    # Pure PIL + numpy + LUT pipeline: thread-safe under in-process prefetch threads (no cv2.resize thread issues)
    CLASS_WEIGHTS = torch.FloatTensor([
        0.8373, 0.918, 0.866, 1.0345, 1.0166, 0.9969, 0.9754, 1.0489, 0.8786,
        1.0023, 0.9539, 0.9843, 1.1116, 0.9037, 1.0865, 1.0955, 1.0865, 1.1529, 1.0507,
    ])

    def __init__(self, stems_set, crop_size=(1024, 1024), multi_scale=True, flip=True, scale_min=0.5, scale_max=2.0):
        self.crop_size = crop_size
        self.multi_scale = multi_scale
        self.flip = flip
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.class_weights = self.CLASS_WEIGHTS.clone()
        self.pairs = []
        base = ROOT / "data"
        train_imgs = sorted((base / "leftImg8bit" / "train").glob("*/*_leftImg8bit.png"))
        for ip in train_imgs:
            stem = ip.stem.replace("_leftImg8bit", "")
            if stem in stems_set:
                lp = base / "gtFine_trainvaltest" / "gtFine" / "train" / ip.parent.name / f"{stem}_gtFine_labelIds.png"
                self.pairs.append((str(ip), str(lp)))
        self.pairs.sort(key=lambda p: p[0])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ip, lp = self.pairs[idx]
        bgr = cv2.imdecode(np.fromfile(ip, dtype=np.uint8), cv2.IMREAD_COLOR)
        raw = cv2.imdecode(np.fromfile(lp, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        ch, cw = self.crop_size
        s = random.uniform(self.scale_min, self.scale_max) if self.multi_scale else 1.0
        sh, sw = max(1, int(round(ch / s))), max(1, int(round(cw / s)))
        h0, w0 = raw.shape
        pad_h = max(0, sh - h0)
        pad_w = max(0, sw - w0)
        if pad_h or pad_w:
            bgr = cv2.copyMakeBorder(bgr, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            raw = cv2.copyMakeBorder(raw, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(255,))
        h, w = raw.shape
        y = random.randint(0, h - sh)
        x = random.randint(0, w - sw)
        bgr_w = bgr[y:y + sh, x:x + sw]
        raw_w = raw[y:y + sh, x:x + sw]
        if (sh, sw) != (ch, cw):
            bgr_w = cv2.resize(bgr_w, (cw, ch), interpolation=cv2.INTER_LINEAR)
            raw_w = cv2.resize(raw_w, (cw, ch), interpolation=cv2.INTER_NEAREST)
        label = _LABEL_LUT[raw_w]
        if self.flip and random.random() < 0.5:
            bgr_w = bgr_w[:, ::-1]
            label = label[:, ::-1]
        rgb = np.ascontiguousarray(bgr_w[:, :, ::-1], dtype=np.float32)
        rgb *= (1.0 / 255.0)
        rgb -= MEAN
        rgb /= STD
        image = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        return torch.from_numpy(image), torch.from_numpy(np.ascontiguousarray(label).astype(np.int64))


def _worker_init(_worker_id):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def make_dataset(stems_set, crop_size=(1024, 1024), multi_scale=True, flip=True, scale_min=0.5, scale_max=2.0):
    return FastCityscapes(stems_set, crop_size, multi_scale, flip, scale_min, scale_max)


def evaluate_labels(model, file_list, use_flip=False, use_bicubic=False):
    # file_list: list of (img_path, gt_path) strings. Reads and frees per image so no CPU/GT cache eats commit.
    model.eval()
    acc = MetricAccumulator(19, boundary_widths=(3, 1), bious=())
    with torch.inference_mode():
        for img_path, gt_path in file_list:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            rgb = bgr[:, :, ::-1].astype(np.float32)
            rgb *= (1.0 / 255.0)
            rgb -= MEAN
            rgb /= STD
            x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).cuda()
            main = model(x)[1]
            if use_flip:
                main = 0.5 * main + 0.5 * model(x.flip(-1))[1].flip(-1)
            mode = "bicubic" if use_bicubic else "bilinear"
            sem_up = F.interpolate(main, size=(1024, 2048), mode=mode, align_corners=True)[0]
            gt = torch.from_numpy(np.load(gt_path)).cuda()
            ctx = GTContext(gt, bws=(3, 1), bious=(), trimap_r=4)
            acc.update(sem_up.argmax(0), ctx)
            del ctx, gt, x, sem_up, main
    torch.cuda.empty_cache()
    return acc.summary()


def get_quick_dev_files(split, limit):
    gt_dir = ROOT / "cache" / "edge_gt" / split
    stems = sorted(p.stem for p in (ROOT / "cache" / "edge_logits" / split).glob("*.pt"))[:limit]
    out = []
    for stem in stems:
        city = stem.split("_")[0]
        img_path = ROOT / "data" / "leftImg8bit" / ("val" if split == "val" else "train") / city / f"{stem}_leftImg8bit.png"
        out.append((img_path, gt_dir / f"{stem}.npy"))
    return out


def load_eval_image_tensor(img_path):
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    rgb = bgr[:, :, ::-1].astype(np.float32)
    rgb *= (1.0 / 255.0)
    rgb -= MEAN
    rgb /= STD
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).cuda()
    return x, bgr


def ohem_ce_simple(logits, target, class_weights=None, thres=0.9, min_kept=131072):
    log_p = F.log_softmax(logits, dim=1)
    t_clamp = target.clone()
    t_clamp[target == 255] = 0
    p_t = log_p.exp().gather(1, t_clamp.unsqueeze(1)).squeeze(1).detach()
    nll = F.nll_loss(log_p, target, weight=class_weights, ignore_index=255, reduction="none")
    return ohem_from_nll(nll, target, p_t, thres, min_kept)


def main():
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", default=str(PIDNET_DIR / "pretrained_models" / "cityscapes" / "PIDNet_S_Cityscapes_val.pt"))
    ap.add_argument("--train-scope", default="heads_d",
                    choices=["final_only", "heads_d", "heads_d_dfm", "l5_fonly", "l5_heads", "l5_dfm_fonly"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--crop-h", type=int, default=1024)
    ap.add_argument("--crop-w", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--wd", type=float, default=0.0005)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lambda-band", type=float, default=2.0)
    ap.add_argument("--band-r", type=int, default=4)
    ap.add_argument("--thin-mult", type=float, default=1.0, help="Extra CE weight multiplier on thin classes inside GT band")
    ap.add_argument("--orig-sb", action="store_true", help="Include original predicted-boundary semantic loss")
    ap.add_argument("--lambda-b", type=float, default=1.0, help="Weight on original D-branch boundary BCE loss (20*weighted_bce)")
    ap.add_argument("--multi-scale", action="store_true", default=True)
    ap.add_argument("--no-multi-scale", dest="multi_scale", action="store_false")
    ap.add_argument("--scale-min", type=float, default=0.5)
    ap.add_argument("--scale-max", type=float, default=2.0)
    ap.add_argument("--l5-lr-mult", type=float, default=0.2)
    ap.add_argument("--dfm-lr-mult", type=float, default=1.0)
    ap.add_argument("--lambda-lov", type=float, default=0.0)
    ap.add_argument("--lambda-siou", type=float, default=0.0)
    ap.add_argument("--eval-limit", type=int, default=60)
    ap.add_argument("--exclude-dev2", action="store_true")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "edge" / "finetune"))
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True

    out_dir = Path(a.out_root) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")

    manifest = json.loads((ROOT / "results" / "edge" / "splits.json").read_text(encoding="utf-8"))
    train_stems = {Path(p).stem.replace("_leftImg8bit", "") for p in manifest["edge_train"]}
    if a.exclude_dev2:
        dev2_stems = {Path(p).stem.replace("_leftImg8bit", "") for p in manifest.get("edge_dev2", [])}
        train_stems -= dev2_stems
    ds = make_dataset(train_stems, crop_size=(a.crop_h, a.crop_w), multi_scale=a.multi_scale, flip=True,
                      scale_min=a.scale_min, scale_max=a.scale_max)
    print(f"[{a.name}] edge_train images in dataset: {len(ds.pairs)}", flush=True)
    assert len(ds.pairs) == len(train_stems), (len(ds.pairs), len(train_stems))
    train_stems_clean = len(ds.pairs)
    # Keep class_weights on CPU dataset object; move a copy to GPU for criterion only (Windows pickle safety)
    cw_base = ds.class_weights.cuda()

    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                        pin_memory=False, drop_last=True, persistent_workers=(a.workers > 0),
                        prefetch_factor=(2 if a.workers > 0 else None), worker_init_fn=_worker_init)

    model = build_model(a.weights)
    for p in model.parameters():
        p.requires_grad_(False)
    train_params = []
    for pname, module in [("final_layer", model.final_layer), ("seghead_d", model.seghead_d)]:
        if pname == "seghead_d" and a.train_scope in ("final_only", "l5_fonly", "l5_dfm_fonly"):
            continue
        for p in module.parameters():
            p.requires_grad_(True)
            train_params.append(p)
    dfm_params = []
    if a.train_scope in ("heads_d_dfm", "l5_dfm_fonly"):
        for p in model.dfm.parameters():
            p.requires_grad_(True)
            dfm_params.append(p)
    n_train = sum(p.numel() for p in train_params) + sum(p.numel() for p in dfm_params)
    l5_params = []
    if a.train_scope in ("l5_fonly", "l5_heads", "l5_dfm_fonly"):
        for p in model.layer5_.parameters():
            p.requires_grad_(True)
            l5_params.append(p)
    n_train += sum(p.numel() for p in l5_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {n_train:,} / {n_total:,} ({100.0*n_train/n_total:.3f}%)", flush=True)

    param_groups = [{"params": train_params, "lr": a.lr, "base_lr": a.lr}]
    if dfm_params:
        param_groups.append({"params": dfm_params, "lr": a.lr * a.dfm_lr_mult, "base_lr": a.lr * a.dfm_lr_mult})
    if l5_params:
        param_groups.append({"params": l5_params, "lr": a.lr * a.l5_lr_mult, "base_lr": a.lr * a.l5_lr_mult})
    optimizer = torch.optim.SGD(param_groups, lr=a.lr, momentum=0.9, weight_decay=a.wd, nesterov=True)
    ep_iters = len(loader)
    total_iters = a.epochs * ep_iters

    # Frozen BN stays in eval; head modules in train mode only if BN frozen inside them (already eval) -> call model.train() then re-force BN eval
    def set_modes():
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    quick_files = get_quick_dev_files("edge_dev", a.eval_limit)
    # Verify trunk_forward matches official forward exactly before training
    with torch.inference_mode():
        test_x, _ = load_eval_image_tensor(quick_files[0][0])
        ref_out = model(test_x)
        tp, xp5, xi, xd5, td = trunk_forward(model, test_x)
        s_ref = model.final_layer(model.dfm(xp5, xi, xd5))
        b_ref = model.seghead_d(td)
        assert torch.allclose(ref_out[1], s_ref, atol=1e-4) and torch.allclose(ref_out[2], b_ref, atol=1e-4), "trunk mismatch"
        del test_x, ref_out, s_ref, b_ref, tp, xp5, xi, xd5, td
    torch.cuda.empty_cache()

    ms0 = evaluate_labels(model, quick_files, use_flip=False, use_bicubic=False)
    print(f"[{a.name}] BASELINE on quick_dev({a.eval_limit}): mIoU={ms0['mIoU']:.2f} bIoU={ms0['bIoU_w3']:.2f} "
          f"thin_mIoU={ms0['thin_mIoU']:.2f} pole={ms0['pole_IoU']:.2f} trimap={ms0['trimap_acc']:.2f}", flush=True)
    metrics_log = [{"epoch": 0, "quick_dev": {k: round(ms0[k], 3) for k in ("mIoU", "bIoU_w3", "thin_mIoU", "pole_IoU", "trimap_acc")}}]

    it = 0
    t_start = time.time()
    for epoch in range(a.epochs):
        set_modes()
        losses_sum = torch.zeros(4, device="cuda")
        n_batches = 0
        for images, labels in loader:
            images = images.cuda(non_blocking=True)
            labels = labels.long().cuda(non_blocking=True)
            with torch.no_grad():
                bd_gts = gt_label_band(labels, 2).float()
            cur_lr = a.lr * ((1.0 - float(it) / max(total_iters, 1)) ** 0.9)
            for g in optimizer.param_groups:
                g["lr"] = g["base_lr"] * ((1.0 - float(it) / max(total_iters, 1)) ** 0.9)

            if a.train_scope in ("l5_fonly", "l5_heads", "l5_dfm_fonly"):
                x_relu, x_d_in, x_i, temp_d = trunk_prefix_until_l5(model, images)
                x_p5 = model.layer5_(x_relu)
                with torch.no_grad():
                    x_d5 = model.layer5_d(x_d_in)
            else:
                temp_p, x_p5, x_i, x_d5, temp_d = trunk_forward(model, images)
            feat_final = model.dfm(x_p5, x_i, x_d5)
            sem = model.final_layer(feat_final)
            bd = model.seghead_d(temp_d)
            h, w = labels.shape[-2], labels.shape[-1]
            sem_up = F.interpolate(sem, size=(h, w), mode="bilinear", align_corners=True)
            bd_up = F.interpolate(bd, size=(h, w), mode="bilinear", align_corners=True)

            # Thin class weights for boundary-band CE
            band_w = None
            if a.thin_mult != 1.0:
                cw = cw_base.clone()
                for c in (5, 6, 7):
                    cw[c] *= a.thin_mult
                band_w = cw

            log_prob = F.log_softmax(sem_up, dim=1)
            prob_t = log_prob.exp().gather(1, labels.clamp(min=0, max=18).unsqueeze(1)).squeeze(1).detach()
            nll_ohem = F.nll_loss(log_prob, labels, weight=cw_base, ignore_index=255, reduction="none")
            loss_ohem = ohem_from_nll(nll_ohem, labels, prob_t)

            band_mask = gt_label_band(labels, a.band_r)
            nll_band = F.nll_loss(log_prob, labels, weight=band_w, ignore_index=255, reduction="none")
            loss_band = (nll_band * band_mask.float()).sum() / band_mask.float().sum().clamp(min=1.0)
            loss_b = 20.0 * weighted_bce(bd_up, bd_gts) if a.lambda_b > 0 else torch.zeros((), device="cuda")

            loss = loss_ohem + a.lambda_band * loss_band + a.lambda_b * loss_b
            if a.lambda_siou > 0:
                loss_siou = soft_iou_band_loss(log_prob, labels, band_mask)
                loss = loss + a.lambda_siou * loss_siou
            loss_lov = torch.zeros((), device="cuda")
            if a.lambda_lov > 0:
                loss_lov = lovasz_softmax_band(log_prob, labels, band_mask)
                loss = loss + a.lambda_lov * loss_lov
            if a.orig_sb:
                with torch.no_grad():
                    bd_label = torch.where(torch.sigmoid(bd_up[:, 0]) > 0.8, labels, torch.full_like(labels, 255))
                loss_sb = ohem_ce_simple(sem_up, bd_label, class_weights=cw_base)
                loss = loss + loss_sb

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            it += 1
            losses_sum += torch.stack([loss.detach(), loss_ohem.detach(), loss_band.detach(), loss_b.detach()])
            n_batches += 1
            if n_batches % 150 == 0:
                print(f"  [{a.name}] ep{epoch+1} it{n_batches}/{ep_iters} loss={loss.item():.3f} elapsed={time.time()-t_start:.0f}s", flush=True)

        # Quick eval on fixed subset (single-scale bilinear align_corners=True)
        losses_avg = (losses_sum / max(n_batches, 1)).detach().cpu().numpy()
        ms = evaluate_labels(model, quick_files, use_flip=False, use_bicubic=False)
        rec = {"epoch": epoch + 1, "time_s": round(time.time() - t_start, 1),
               "loss": round(float(losses_avg[0]), 4),
               "l_ohem": round(float(losses_avg[1]), 4),
               "l_band": round(float(losses_avg[2]), 4),
               "l_b": round(float(losses_avg[3]), 4),
               "quick_dev": {k: round(ms[k], 3) for k in ("mIoU", "bIoU_w3", "thin_mIoU", "pole_IoU", "trimap_acc")}}
        metrics_log.append(rec)
        (out_dir / "history.json").write_text(json.dumps(metrics_log, indent=2), encoding="utf-8")
        torch.save(model.state_dict(), out_dir / f"epoch_{epoch+1}.pt")
        print(f"[{a.name}] epoch {epoch+1}/{a.epochs} ({rec['time_s']}s) loss={rec['loss']:.3f} "
              f"mIoU={ms['mIoU']:.2f} bIoU={ms['bIoU_w3']:.2f} thin_mIoU={ms['thin_mIoU']:.2f} "
              f"pole={ms['pole_IoU']:.2f} trimap={ms['trimap_acc']:.2f}", flush=True)

    print("DONE", a.name, flush=True)


if __name__ == "__main__":
    main()
