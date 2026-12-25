# Export native stride-8 logits from frozen PIDNet-S for normal and h-flipped inputs.
# Splits: edge_dev (held-out train sequences), val (official 500 val images).
import argparse
import json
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
sys.path.insert(0, str(ROOT / "src"))

import _init_paths  # noqa: E402,F401
from configs import config, update_config  # noqa: E402
import models  # noqa: E402

from extract_cache import convert_label, sequence_key, MEAN, STD  # noqa: E402
from edge_metrics import MetricAccumulator  # noqa: E402


def sequence_split(img_root, dev_n):
    train_paths = sorted((img_root / "train").glob("*/*_leftImg8bit.png"))
    sequences = {}
    for p in train_paths:
        sequences.setdefault(sequence_key(p.stem), []).append(p)
    used_seqs = set()
    prev_fit = sorted((ROOT / "cache" / "fit").glob("*.npz"))
    prev_dev = sorted((ROOT / "cache" / "dev").glob("*.npz"))
    for f in list(prev_fit) + list(prev_dev):
        used_seqs.add(sequence_key(f.stem))
    # Only exclude sequences fully/partially used before; collect fresh whole sequences for edge_dev
    edge_dev, dev_seq_names = [], []
    for name in sorted(sequences):
        if name in used_seqs:
            continue
        if len(edge_dev) + len(sequences[name]) <= dev_n:
            edge_dev.extend(sequences[name])
            dev_seq_names.append(name)
    edge_dev_set = {str(p) for p in edge_dev}
    edge_train = [p for p in train_paths if str(p) not in edge_dev_set]
    val = sorted((img_root / "val").glob("*/*_leftImg8bit.png"))
    manifest = {
        "edge_dev": [str(p.relative_to(ROOT)) for p in edge_dev],
        "edge_train": [str(p.relative_to(ROOT)) for p in edge_train],
        "val": [str(p.relative_to(ROOT)) for p in val],
        "edge_dev_sequences": dev_seq_names,
        "n_edge_train_sequences": len({sequence_key(p.stem) for p in edge_train}),
    }
    assert not ({sequence_key(p.stem) for p in edge_dev} & {sequence_key(p.stem) for p in edge_train})
    assert not ({sequence_key(p.stem) for p in edge_dev} & used_seqs)
    return manifest


def build_model(cfg_path, weight_path):
    args = type("Args", (), {"cfg": str(cfg_path), "opts": ["MODEL.PRETRAINED", str(weight_path), "GPUS", "(0,)"]})()
    update_config(config, args)
    model = models.pidnet.get_seg_model(config, imgnet_pretrained=False)
    # Load weights explicitly with 'model.' prefix stripped; verify all keys matched
    raw = torch.load(weight_path, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw)
    sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
    model_sd = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in model_sd and model_sd[k].shape == v.shape}
    missing = [k for k in model_sd if k not in matched]
    print(f"Weights loaded: {len(matched)}/{len(model_sd)} keys, missing: {len(missing)}")
    assert not missing, f"Unmatched keys: {missing[:5]}"
    model.load_state_dict({k: v for k, v in sd.items() if k in model_sd}, strict=True)
    model.eval().cuda()
    return model


def load_input(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = bgr.astype(np.float32)[:, :, ::-1] / 255.0
    x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).float().cuda()
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=Path, default=PIDNET_DIR / "configs" / "cityscapes" / "pidnet_small_cityscapes.yaml")
    ap.add_argument("--weights", type=Path, default=PIDNET_DIR / "pretrained_models" / "cityscapes" / "PIDNet_S_Cityscapes_val.pt")
    ap.add_argument("--dev-n", type=int, default=150)
    ap.add_argument("--out", type=Path, default=ROOT / "cache" / "edge_logits")
    ap.add_argument("--gt-out", type=Path, default=ROOT / "cache" / "edge_gt")
    ap.add_argument("--splits-json", type=Path, default=ROOT / "results" / "edge" / "splits.json")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()

    manifest = sequence_split(ROOT / "data" / "leftImg8bit", a.dev_n)
    a.splits_json.parent.mkdir(parents=True, exist_ok=True)
    a.splits_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print({k: len(v) for k, v in manifest.items() if isinstance(v, list)})

    model = build_model(a.cfg, a.weights)
    gt_root = ROOT / "data" / "gtFine_trainvaltest" / "gtFine"
    t0 = time.time()
    for split in ("edge_dev", "val"):
        acc_true = MetricAccumulator(19, (3,), (2,))
        acc_false = MetricAccumulator(19, (3,), (2,))
        out_dir = a.out / split
        gt_dir = a.gt_out / split
        out_dir.mkdir(parents=True, exist_ok=True)
        gt_dir.mkdir(parents=True, exist_ok=True)
        paths = [ROOT / p for p in manifest[split]]
        for idx, path in enumerate(paths):
            stem = path.stem.replace("_leftImg8bit", "")
            gt_file = gt_dir / f"{stem}.npy"
            out_file = out_dir / f"{stem}.pt"
            lbl_path = gt_root / ("val" if split == "val" else "train") / path.parent.name / f"{stem}_gtFine_labelIds.png"
            gt = convert_label(cv2.imread(str(lbl_path), cv2.IMREAD_GRAYSCALE)).astype(np.uint8)
            np.save(gt_file, gt)
            gt_t = torch.from_numpy(gt.astype(np.int64)).cuda()

            need_fwd = not (a.skip_existing and out_file.exists())
            if need_fwd:
                x = load_input(path)
                with torch.inference_mode():
                    o = model(x)
                    of = model(x.flip(-1))
                pack = {
                    "p": o[0][0].half().cpu(),
                    "m": o[1][0].half().cpu(),
                    "d": o[2][0].half().cpu(),
                    "pf": of[0][0].flip(-1).half().cpu(),
                    "mf": of[1][0].flip(-1).half().cpu(),
                    "df": of[2][0].flip(-1).half().cpu(),
                }
                torch.save(pack, out_file)
            else:
                pack = torch.load(out_file, map_location="cuda", weights_only=False)

            pm_t = pack["m"].float().unsqueeze(0).cuda()
            up_t = F.interpolate(pm_t, size=(1024, 2048), mode="bilinear", align_corners=True)[0]
            up_f = F.interpolate(pm_t, size=(1024, 2048), mode="bilinear", align_corners=False)[0]
            ctx = MetricAccumulator.gt_context(gt_t, (3,), (2,))
            acc_true.update_from_pred(up_t.argmax(0), ctx)
            acc_false.update_from_pred(up_f.argmax(0), ctx)
            if (idx + 1) % 50 == 0 or idx + 1 == len(paths):
                print(f"[{split}] {idx+1}/{len(paths)}, elapsed {time.time()-t0:.1f}s", flush=True)
        st, sf = acc_true.summary(), acc_false.summary()
        print(f"[{split}] align_corners=True: mIoU={st['mIoU']:.2f} bIoU={st['bIoU_w3']:.2f} BF1@2={st['BF1@2px']:.2f}")
        print(f"[{split}] align_corners=False: mIoU={sf['mIoU']:.2f} bIoU={sf['bIoU_w3']:.2f} BF1@2={sf['BF1@2px']:.2f}", flush=True)



if __name__ == "__main__":
    main()
