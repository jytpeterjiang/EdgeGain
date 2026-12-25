# Lightweight inference-time refinements on PIDNet stride-8 outputs.
# All functions operate on GPU tensors and compose without extra backbone passes.
import math
import torch
import torch.nn.functional as F


def up_sample(x, out_hw, mode="bilinear", align_corners=True, shift_x=0.0, shift_y=0.0):
    # x: (B, C, h, w) or (C, h, w) logits. shift_x/shift_y shift predicted labels in output pixels.
    squeeze = x.dim() == 3
    if squeeze:
        x = x.unsqueeze(0)
    h_in, w_in = x.shape[-2], x.shape[-1]
    h_out, w_out = out_hw
    if mode == "nearest":
        y = F.interpolate(x, size=out_hw, mode="nearest")
        if int(round(shift_x)) or int(round(shift_y)):
            sx, sy = int(round(shift_x)), int(round(shift_y))
            yp = F.pad(y, (8, 8, 8, 8), mode="replicate")
            y = yp[:, :, 8 - sy:8 - sy + h_out, 8 - sx:8 - sx + w_out]
    elif mode == "bicubic":
        y = F.interpolate(x, size=out_hw, mode="bicubic", align_corners=align_corners)
        if int(round(shift_x)) or int(round(shift_y)):
            sx, sy = int(round(shift_x)), int(round(shift_y))
            yp = F.pad(y, (8, 8, 8, 8), mode="replicate")
            y = yp[:, :, 8 - sy:8 - sy + h_out, 8 - sx:8 - sx + w_out]
    else:
        # Exact bilinear sampling on calibrated grid (supports subpixel shifts)
        ys = torch.arange(h_out, device=x.device, dtype=torch.float32)
        xs = torch.arange(w_out, device=x.device, dtype=torch.float32)
        if align_corners:
            ay, by = (h_in - 1) / max(h_out - 1, 1), 0.0
            ax, bx = (w_in - 1) / max(w_out - 1, 1), 0.0
        else:
            ay, by = h_in / h_out, 0.5 * h_in / h_out - 0.5
            ax, bx = w_in / w_out, 0.5 * w_in / w_out - 0.5
        src_y = ay * (ys - shift_y) + by
        src_x = ax * (xs - shift_x) + bx
        gx = (2.0 * src_x + 1.0) / w_in - 1.0
        gy = (2.0 * src_y + 1.0) / h_in - 1.0
        grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
        y = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return y[0] if squeeze else y


def gaussian_blur2d(x, sigma):
    # Depthwise separable Gaussian blur; x: (B, C, H, W) or (C, H, W)
    squeeze = x.dim() == 3
    if squeeze:
        x = x.unsqueeze(0)
    c = x.shape[1]
    rad = max(1, int(math.ceil(2.5 * sigma)))
    k = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
    g = torch.exp(-0.5 * (k / sigma) ** 2)
    g = (g / g.sum())
    gh = g.view(1, 1, -1, 1).expand(c, 1, -1, -1)
    gw = g.view(1, 1, 1, -1).expand(c, 1, -1, -1)
    xp = F.pad(x, (rad, rad, 0, 0), mode="replicate")
    y = F.conv2d(xp, gw, groups=c)
    yp = F.pad(y, (0, 0, rad, rad), mode="replicate")
    y = F.conv2d(yp, gh, groups=c)
    return y[0] if squeeze else y


def joint_bilateral_smooth(logits, guide, sigma_s=2.0, sigma_r=0.15, radius=4):
    # Edge-preserving smoothing of full-res logits (C,H,W) using scalar guide (H,W) in [0,1] (or normalized).
    # Excludes zero / negative weights cleanly; runs in O(radius^2) slice ops without big unfolds.
    acc = torch.zeros_like(logits)
    wsum = torch.zeros(logits.shape[-2:], device=logits.device, dtype=logits.dtype)
    # Pad with replicate to avoid wrap-around
    r = radius
    lp = F.pad(logits.unsqueeze(0), (r, r, r, r), mode="replicate")[0]
    gp = F.pad(guide.unsqueeze(0).unsqueeze(0), (r, r, r, r), mode="replicate")[0, 0]
    h, w = guide.shape
    inv_2sr2 = 1.0 / (2.0 * sigma_s * sigma_s)
    inv_2rr2 = 1.0 / (2.0 * sigma_r * sigma_r)
    center_g = gp[r:r + h, r:r + w]
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ws = math.exp(-(dx * dx + dy * dy) * inv_2sr2)
            if ws < 1e-4:
                continue
            ng = gp[r + dy:r + dy + h, r + dx:r + dx + w]
            wr = torch.exp(-(ng - center_g) ** 2 * inv_2rr2)
            wgt = (ws * wr).to(logits.dtype)
            wsum += wgt
            acc += wgt * lp[:, r + dy:r + dy + h, r + dx:r + dx + w]
    return acc / wsum.clamp(min=1e-6)


DEFAULT_CFG = dict(
    wf=0.0,            # horizontal flip weight for main and D heads (0 = no flip, 0.5 = equal ensemble)
    p_alpha=0.0,       # seghead_p auxiliary semantic head fusion weight
    up_mode="bilinear",
    align_corners=True,
    shift_x=0.0,
    shift_y=0.0,
    sharp_beta=0.0,    # logit unsharp-masking strength
    sharp_sigma=1.5,   # Gaussian sigma for unsharp mask (pixels)
    sharp_gate="all",  # 'all' or 'B' (modulated by D-branch boundary probability)
    jbf_sigma_b=0.0,   # if >0: joint bilateral smoothing guided by D-branch B with this range sigma
    jbf_sigma_s=2.0,   # spatial sigma for JBF (pixels)
    jbf_radius=3,      # window radius for JBF
    thin_bias=0.0,     # additive logit bias on thin classes (5,6,7)
    thin_bias_B=0.0,   # B-modulated additive logit bias on thin classes
)


def build_stride8_fused(p, m, d, pf=None, mf=None, df=None, cfg=None):
    # Fuse stride-8 logits before upsampling (linear upsampling commutes with weighted sums).
    c = dict(DEFAULT_CFG)
    if cfg:
        c.update(cfg)
    if c["wf"] > 0:
        assert pf is not None and mf is not None and df is not None, "wf>0 requires flip logits"
        m_eff = (1.0 - c["wf"]) * m + c["wf"] * mf
        d_eff = (1.0 - c["wf"]) * d + c["wf"] * df
        p_eff = (1.0 - c["wf"]) * p + c["wf"] * pf
    else:
        m_eff, d_eff, p_eff = m, d, p
    if c["p_alpha"] != 0:
        sem = (1.0 - c["p_alpha"]) * m_eff + c["p_alpha"] * p_eff
    else:
        sem = m_eff
    return sem, d_eff


def refine_logits(p, m, d, pf=None, mf=None, df=None, cfg=None, out_hw=(1024, 2048)):
    # Returns full-resolution semantic logits (19, H, W) on the same device as inputs.
    c = dict(DEFAULT_CFG)
    if cfg:
        c.update(cfg)
    sem, d_eff = build_stride8_fused(p, m, d, pf, mf, df, c)
    logits = up_sample(sem, out_hw, mode=c["up_mode"], align_corners=c["align_corners"],
                       shift_x=c["shift_x"], shift_y=c["shift_y"])
    need_b = (c["sharp_gate"] == "B" and c["sharp_beta"] != 0) or c["jbf_sigma_b"] > 0 or c["thin_bias_B"] != 0
    if need_b:
        b = torch.sigmoid(up_sample(d_eff, out_hw, mode="bilinear", align_corners=c["align_corners"]))[0]
    if c["sharp_beta"] != 0:
        blur = gaussian_blur2d(logits, c["sharp_sigma"])
        if c["sharp_gate"] == "B":
            logits = logits + c["sharp_beta"] * b.unsqueeze(0) * (logits - blur)
        else:
            logits = logits + c["sharp_beta"] * (logits - blur)
    if c["jbf_sigma_b"] > 0:
        logits = joint_bilateral_smooth(logits, b, sigma_s=c["jbf_sigma_s"],
                                        sigma_r=c["jbf_sigma_b"], radius=c["jbf_radius"])
    if c["thin_bias"] != 0:
        logits[[5, 6, 7]] += c["thin_bias"]
    if c["thin_bias_B"] != 0:
        logits[[5, 6, 7]] += c["thin_bias_B"] * b.unsqueeze(0)
    return logits
