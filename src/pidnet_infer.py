# Shared model loading, inference recipes, and latency measurement for PIDNet-S.
import sys
import time
from pathlib import Path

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

OFFICIAL_WEIGHTS = PIDNET_DIR / "pretrained_models" / "cityscapes" / "PIDNet_S_Cityscapes_val.pt"
DEFAULT_CFG = PIDNET_DIR / "configs" / "cityscapes" / "pidnet_small_cityscapes.yaml"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Inference recipes evaluated on dev and test:
# name -> dict(flip=bool, up_mode=str)
RECIPES = {
    "base_bilinear": dict(flip=False, up_mode="bilinear"),
    "base_bicubic": dict(flip=False, up_mode="bicubic"),
    "flip_bilinear": dict(flip=True, up_mode="bilinear"),
    "flip_bicubic": dict(flip=True, up_mode="bicubic"),
}


def build_model_base(weights_path=OFFICIAL_WEIGHTS):
    args = type("Args", (), {"cfg": str(DEFAULT_CFG), "opts": ["MODEL.PRETRAINED", str(weights_path), "GPUS", "(0,)"]})()
    update_config(config, args)
    model = models.pidnet.get_seg_model(config, imgnet_pretrained=False)
    raw = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw)
    sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
    model_sd = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in model_sd and model_sd[k].shape == v.shape}
    assert len(matched) == len(model_sd), f"Base weights mismatch: {len(matched)}/{len(model_sd)}"
    model.load_state_dict(matched, strict=True)
    model.eval().cuda()
    return model


def load_model(ckpt_path=None, base_weights=OFFICIAL_WEIGHTS):
    model = build_model_base(base_weights)
    if ckpt_path is not None:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        model_sd = model.state_dict()
        candidates = [
            sd,
            {k[6:] if k.startswith("module.") else k: v for k, v in sd.items()},
            {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()},
        ]
        best = None
        for cand in candidates:
            matched = {k: v for k, v in cand.items() if k in model_sd and model_sd[k].shape == v.shape}
            if best is None or len(matched) > len(best):
                best = matched
        assert len(best) == len(model_sd), f"Checkpoint {ckpt_path} matched {len(best)}/{len(model_sd)} keys"
        model.load_state_dict(best, strict=True)
    model.eval().cuda()
    return model


def preprocess_bgr(bgr):
    rgb = bgr.astype(np.float32)[:, :, ::-1] / 255.0
    x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).contiguous().float()
    return x


def load_input_tensor(img_path, device="cuda"):
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    return preprocess_bgr(bgr).to(device), bgr


@torch.inference_mode()
def predict_recipe(model, x, recipe):
    # x: (1, 3, H, W) GPU float tensor; returns (19, H, W) full-res logits and stride-8 boundary prob if needed
    m = model(x)[1]
    if recipe.get("flip", False):
        mf = model(x.flip(-1))[1].flip(-1)
        m = 0.5 * (m + mf)
    h, w = x.shape[-2], x.shape[-1]
    mode = recipe.get("up_mode", "bilinear")
    logits = F.interpolate(m, size=(h, w), mode=mode, align_corners=True)[0]
    return logits


@torch.inference_mode()
def predict_all_recipes(model, x, recipes):
    # Groups recipes by flip setting so trunk runs at most 2 times per image
    out = {}
    m_cache = {}
    for flip_flag in sorted({bool(r.get("flip", False)) for r in recipes.values()}):
        m = model(x)[1]
        if flip_flag:
            mf = model(x.flip(-1))[1].flip(-1)
            m = 0.5 * (m + mf)
        m_cache[flip_flag] = m
    h, w = x.shape[-2], x.shape[-1]
    for name, r in recipes.items():
        out[name] = F.interpolate(m_cache[bool(r.get("flip", False))], size=(h, w),
                                  mode=r.get("up_mode", "bilinear"), align_corners=True)[0]
    return out


def measure_latency_ms(model, x, recipe, warmup=10, runs=40):
    # GPU event timing around forward + upsampling + argmax, CUDA synchronized; also wall time with data on GPU
    for _ in range(warmup):
        logits = predict_recipe(model, x, recipe)
        _ = logits.argmax(0)
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        logits = predict_recipe(model, x, recipe)
        pred = logits.argmax(0)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times = sorted(times)
    return {
        "mean_ms": sum(times) / len(times),
        "median_ms": times[len(times) // 2],
        "p95_ms": times[int(len(times) * 0.95)],
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6,
    }
