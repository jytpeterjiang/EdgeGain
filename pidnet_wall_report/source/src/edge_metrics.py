# GPU evaluation for segmentation quality and boundary/thin-structure metrics.
from pathlib import Path
import torch
import torch.nn.functional as F

CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
]
THIN_CLASSES = (5, 6, 7)  # pole, traffic light, traffic sign


def morph_band(labels, radius):
    # labels: (H, W) or (N, H, W); True where (2r+1)x(2r+1) window has >=2 labels
    r = int(radius)
    shape = labels.shape
    x = labels.float().reshape(-1, 1, shape[-2], shape[-1])
    xp = F.pad(x, (r, r, r, r), mode="replicate")
    mx = F.max_pool2d(xp, 2 * r + 1, stride=1, padding=0)
    mn = -F.max_pool2d(-xp, 2 * r + 1, stride=1, padding=0)
    out = (mx != mn).reshape(-1, shape[-2], shape[-1])
    return out[0] if len(shape) == 2 else out


def dilate_bool(mask, radius):
    if radius <= 0:
        return mask
    r = int(radius)
    shape = mask.shape
    x = F.pad(mask.float().reshape(-1, 1, shape[-2], shape[-1]), (r, r, r, r), mode="replicate")
    out = (F.max_pool2d(x, 2 * r + 1, stride=1, padding=0) > 0.5).reshape(-1, shape[-2], shape[-1])
    return out[0] if len(shape) == 2 else out


def erode_bool(mask, radius):
    if radius <= 0:
        return mask
    r = int(radius)
    shape = mask.shape
    x = F.pad(mask.float().reshape(-1, 1, shape[-2], shape[-1]), (r, r, r, r), mode="replicate")
    out = (-F.max_pool2d(-x, 2 * r + 1, stride=1, padding=0) > 0.5).reshape(-1, shape[-2], shape[-1])
    return out[0] if len(shape) == 2 else out


def boundary_region_binary(mask, d):
    # Region within distance d of the binary contour: dilate(mask, r) & ~erode(mask, r)
    r = max(1, int(round(d)))
    return dilate_bool(mask, r) & ~erode_bool(mask, r)


class GTContext:
    # Precomputed ground-truth tensors/masks for one image on GPU; reused across many candidate predictions
    def __init__(self, gt, bws=(3, 1), bious=(), trimap_r=4):
        gt_long = gt.long()
        valid = gt_long != 255
        self.gt = gt_long.to(torch.int16)
        self.valid = valid
        self.bws = bws
        self.safe = {}
        self.band = {}
        for w in bws:
            safe = ~dilate_bool(~valid, w)
            self.safe[w] = safe
            self.band[w] = morph_band(gt_long, w) & safe
        self.bious = tuple(bious)
        self.gt_c = []
        self.gb_c = []
        if self.bious:
            arange_c = torch.arange(19, device=gt_long.device).view(19, 1, 1)
            mc_all = (gt_long.unsqueeze(0) == arange_c) & valid.unsqueeze(0)
            for d in self.bious:
                self.gt_c.append(mc_all)
                self.gb_c.append(boundary_region_binary(mc_all, d) & valid.unsqueeze(0))
        self.trip_mask = (dilate_bool(morph_band(gt_long, 1), trimap_r) & valid) if trimap_r else None

    def to(self, device):
        self.gt = self.gt.to(device)
        self.valid = self.valid.to(device)
        self.safe = {k: v.to(device) for k, v in self.safe.items()}
        self.band = {k: v.to(device) for k, v in self.band.items()}
        self.gt_c = [t.to(device) for t in self.gt_c]
        self.gb_c = [t.to(device) for t in self.gb_c]
        self.trip_mask = self.trip_mask.to(device) if self.trip_mask is not None else None
        return self


class MetricAccumulator:
    def __init__(self, num_classes=19, boundary_widths=(3, 1), bious=(2, 5), device="cuda"):
        self.c = num_classes
        self.bw = tuple(boundary_widths)
        self.bious = tuple(bious)
        self.device = torch.device(device)
        self.reset()

    def reset(self):
        c = self.c
        self.conf = torch.zeros(c, c, dtype=torch.float64, device=self.device)
        self.b_inter = {w: torch.zeros(c, dtype=torch.float64, device=self.device) for w in self.bw}
        self.b_union = {w: torch.zeros(c, dtype=torch.float64, device=self.device) for w in self.bw}
        self.biou_inter = {d: torch.zeros(c, dtype=torch.float64, device=self.device) for d in self.bious}
        self.biou_union = {d: torch.zeros(c, dtype=torch.float64, device=self.device) for d in self.bious}
        self.trip_ok = 0
        self.trip_n = 0
        self.n_images = 0

    def update(self, pred, ctx):
        # pred: (H, W) int64 tensor on same device as ctx
        gt = ctx.gt.long()
        valid = ctx.valid
        p = pred[valid]
        g = gt[valid]
        self.conf += torch.bincount(g * self.c + p, minlength=self.c * self.c).view(self.c, self.c).double()
        for w in self.bw:
            pb = morph_band(pred, w) & ctx.safe[w]
            gb = ctx.band[w]
            inter_m = pb & gb & (pred == gt)
            self.b_inter[w] += torch.bincount(gt[inter_m], minlength=self.c).double()
            self.b_union[w] += (
                torch.bincount(pred[pb], minlength=self.c)
                + torch.bincount(gt[gb], minlength=self.c)
                - torch.bincount(gt[inter_m], minlength=self.c)
            ).double()
        arange_c = torch.arange(self.c, device=pred.device).view(self.c, 1, 1)
        pred_c_all = (pred.unsqueeze(0) == arange_c) & ctx.valid.unsqueeze(0)
        for idx, d in enumerate(self.bious):
            gt_c = ctx.gt_c[idx][:self.c]
            gb_c = ctx.gb_c[idx][:self.c]
            pb_c_all = boundary_region_binary(pred_c_all, d) & ctx.valid.unsqueeze(0)
            mp_gt = gt_c & gb_c
            mp_pred = pred_c_all & pb_c_all
            self.biou_inter[d] += (mp_gt & mp_pred).reshape(self.c, -1).sum(1).double()
            self.biou_union[d] += (mp_gt | mp_pred).reshape(self.c, -1).sum(1).double()
        if ctx.trip_mask is not None:
            self.trip_ok += int((pred[ctx.trip_mask] == gt[ctx.trip_mask]).sum().item())
            self.trip_n += int(ctx.trip_mask.sum().item())
        self.n_images += 1

    @staticmethod
    def _masked_mean(values, denom):
        ok = denom > 0
        return float(values[ok].mean()) * 100 if bool(ok.any()) else 0.0

    def summary(self):
        tp = self.conf.diag()
        u = self.conf.sum(1) + self.conf.sum(0) - tp
        iou = tp / u.clamp(min=1)
        gt_sum = self.conf.sum(1)
        out = {
            "mIoU": self._masked_mean(iou, u),
            "pixel_acc": float(tp.sum() / self.conf.sum().clamp(min=1)) * 100,
            "mean_acc": self._masked_mean(tp / gt_sum.clamp(min=1), gt_sum),
            "trimap_acc": 100.0 * self.trip_ok / max(1, self.trip_n),
        }
        if self.c > max(THIN_CLASSES):
            out.update({
                "thin_mIoU": self._masked_mean(iou[list(THIN_CLASSES)], u[list(THIN_CLASSES)]),
                "pole_IoU": float(iou[5]) * 100,
                "tl_IoU": float(iou[6]) * 100,
                "ts_IoU": float(iou[7]) * 100,
                "person_IoU": float(iou[11]) * 100,
                "rider_IoU": float(iou[12]) * 100,
            })
        for w in self.bw:
            z = self.b_union[w]
            out[f"bIoU_w{w}"] = self._masked_mean(self.b_inter[w] / z.clamp(min=1), z)
            if self.c > max(THIN_CLASSES):
                tz = z[list(THIN_CLASSES)]
                ti = self.b_inter[w][list(THIN_CLASSES)]
                out[f"thin_bIoU_w{w}"] = self._masked_mean(ti / tz.clamp(min=1), tz)
        for d in self.bious:
            z = self.biou_union[d]
            out[f"BIoU_d{d}"] = self._masked_mean(self.biou_inter[d] / z.clamp(min=1), z)
            if self.c > max(THIN_CLASSES):
                tz = z[list(THIN_CLASSES)]
                ti = self.biou_inter[d][list(THIN_CLASSES)]
                out[f"thin_BIoU_d{d}"] = self._masked_mean(ti / tz.clamp(min=1), tz)
        for i, name in enumerate(CLASS_NAMES[:self.c]):
            out[f"iou_{name.replace(' ', '_')}"] = float(iou[i]) * 100
        return out


def image_metric_counts(pred, ctx, bws=(3, 1), bious=(2,)):
    # Per-image integer statistics on GPU -> compact CPU dict for exact offline subset aggregation
    gt = ctx.gt.long()
    valid = ctx.valid
    c = 19
    p = pred[valid]
    g = gt[valid]
    out = {"conf": torch.bincount(g * c + p, minlength=c * c).cpu().numpy().reshape(c, c),
           "trip_ok": int((pred[ctx.trip_mask] == gt[ctx.trip_mask]).sum().item()) if ctx.trip_mask is not None else 0,
           "trip_n": int(ctx.trip_mask.sum().item()) if ctx.trip_mask is not None else 0}
    bi, bu = {}, {}
    for w in bws:
        pb = morph_band(pred, w) & ctx.safe[w]
        gb = ctx.band[w]
        im = pb & gb & (pred == gt)
        inter = torch.bincount(gt[im], minlength=c)
        union = torch.bincount(pred[pb], minlength=c) + torch.bincount(gt[gb], minlength=c) - inter
        bi[w] = inter.cpu().numpy()
        bu[w] = union.cpu().numpy()
    out["b_inter"] = bi
    out["b_union"] = bu
    bii, biu = {}, {}
    if bious:
        arange_c = torch.arange(c, device=pred.device).view(c, 1, 1)
        gt_c_all = (gt.unsqueeze(0) == arange_c) & valid.unsqueeze(0)
        pred_c_all = (pred.unsqueeze(0) == arange_c) & valid.unsqueeze(0)
        for d in bious:
            gb_c_all = boundary_region_binary(gt_c_all, d) & valid.unsqueeze(0)
            pb_c_all = boundary_region_binary(pred_c_all, d) & valid.unsqueeze(0)
            mp_gt = gt_c_all & gb_c_all
            mp_pred = pred_c_all & pb_c_all
            bii[d] = (mp_gt & mp_pred).reshape(c, -1).sum(1).cpu().numpy()
            biu[d] = (mp_gt | mp_pred).reshape(c, -1).sum(1).cpu().numpy()
    out["biou_inter"] = bii
    out["biou_union"] = biu
    return out


def summarize_counts(counts_list, bws=(3, 1), bious=(2,)):
    # Reconstruct a MetricAccumulator from summed per-image counts and reuse its exact summary()
    acc = MetricAccumulator(19, boundary_widths=bws, bious=bious, device="cpu")
    acc.conf.copy_(torch.from_numpy(sum(c["conf"] for c in counts_list)).double())
    acc.trip_ok = sum(c["trip_ok"] for c in counts_list)
    acc.trip_n = sum(c["trip_n"] for c in counts_list)
    for w in bws:
        acc.b_inter[w].copy_(torch.from_numpy(sum(c["b_inter"][w] for c in counts_list)).double())
        acc.b_union[w].copy_(torch.from_numpy(sum(c["b_union"][w] for c in counts_list)).double())
    for d in bious:
        acc.biou_inter[d].copy_(torch.from_numpy(sum(c["biou_inter"][d] for c in counts_list)).double())
        acc.biou_union[d].copy_(torch.from_numpy(sum(c["biou_union"][d] for c in counts_list)).double())
    acc.n_images = len(counts_list)
    return acc.summary()


def self_test():
    import numpy as np
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from boundary_selector import fixed_masks, stats, metrics
    rng = np.random.default_rng(0)
    for _ in range(5):
        gt = rng.integers(0, 19, size=(256, 512)).astype(np.int32)
        gt[rng.random(gt.shape) < 0.08] = 255
        pred = gt.copy()
        flip = rng.random(pred.shape) < 0.15
        pred[flip] = (pred[flip] + 1) % 19
        acc = MetricAccumulator(num_classes=19, boundary_widths=(3, 1), bious=(2,))
        ctx = GTContext(torch.from_numpy(gt).cuda(), (3, 1), (2,), trimap_r=4).to("cuda")
        acc.update(torch.from_numpy(pred).cuda(), ctx)
        s = acc.summary()
        for w in (3, 1):
            fixed = fixed_masks(gt, w, 19)
            sel = np.ones_like(gt, dtype=bool)
            arr = stats(pred, pred, gt, sel, 19, w, fixed)
            ref = metrics(arr)["boundary_mIoU"] * 100
            assert abs(s[f"bIoU_w{w}"] - ref) < 1e-4, (w, s[f"bIoU_w{w}"], ref)
    # Deterministic contour shift check
    gt = np.zeros((256, 512), dtype=np.int64)
    gt[:, 100:] = 1
    ctx = GTContext(torch.from_numpy(gt).cuda(), (3,), (2,), trimap_r=4).to("cuda")
    prev = None
    for dx in (0, 1, 2, 4, 8):
        pred = np.zeros_like(gt)
        pred[:, 100 + dx:] = 1
        acc = MetricAccumulator(num_classes=19, boundary_widths=(3,), bious=(2,))
        acc.update(torch.from_numpy(pred).cuda(), ctx)
        s = acc.summary()
        assert s["BIoU_d2"] <= (prev + 1e-6) if prev is not None else True, (dx, s["BIoU_d2"], prev)
        prev = s["BIoU_d2"]
        if dx == 0:
            assert s["BIoU_d2"] > 99.9 and s["trimap_acc"] > 99.9, s
        if dx == 8:
            assert s["BIoU_d2"] < 1.0, s
    print("edge_metrics self-test passed.")


if __name__ == "__main__":
    self_test()
