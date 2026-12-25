# CODEBUDDY.md

This file provides guidance to CodeBuddy Code when working with code in this repository.

## Project Overview (Updated 2026-12-26)

DLCV final project (**scene segmentation**, CVPR-format report ~5 body pages excluding references + 10-slide presentation + 4–4.5 min video, deadline **2026-12-28 23:59** on iSpace; see `README.md` / `README_CN.md` for rubrics).

**Current active direction: surgical boundary-band head adaptation inside PIDNet-S (Cityscapes 19 classes, IDs 0–18, ignore 255).**
- We abandoned the earlier external selector-tree / local high-res tile replacement pipeline after measuring that discrete pixel swaps hurt boundary topology, local crops lose context, and CPU tree scoring dominated latency. The old report, slides, script, and figures are archived (read-only reference) under `report/paper/archive_local_tiles/` and `report/archive_local_tiles/`.
- In the active direction, we keep PIDNet-S's inference architecture 100% unchanged and fine-tune **only `final_layer`** (`150,419` parameters, **1.948%** of 7,720,935). Backbone, `dfm` fusion, auxiliary `seghead_p`/`seghead_d`, and all BatchNorm running statistics stay frozen (`no_grad` trunk forward + all BN in `eval()`).
- Primary loss: `L = L_OHEM + λ_band * L_band-CE` on ground-truth label-transition band `B_r(y)` (main model `λ_band = 2, r = 4`, 9×9 window, `λ_sIoU = 0`), computed on upsampled main logits (`align_corners=True`). Motivation: official `FullModel`'s `loss_sb` thresholds *predicted* `seghead_d` sigmoid > 0.8, leaving missed boundaries without boundary-focused semantic supervision.
- Key recipe finding: **native-scale (`scale_min=1.0, scale_max=1.0`) 1024×1024 crops** beat multi-scale (`0.5–2.0`) augmentation because multi-scale downscaling blurs thin poles and biases head weights toward low-resolution feature statistics.
- Recommended primary checkpoint: `results/edge/finetune/B2_native_scale_lb2/epoch_4.pt` (4 epochs, base LR 1e-3, SGD Nesterov momentum 0.9, WD 5e-4, poly^0.9, batch size 4).

Full Chinese handoff report with all measured tables, failure analyses, and reproduction steps is in `NEW_DIRECTION_REPORT_zh.md`.

## Environment & Hardware Constraints

- Python interpreter: **`D:\miniconda3\envs\torch\python.exe`** (Python 3.13, torch 2.13+cu126, sklearn, opencv-headless 5.1, scipy, yacs, pillow). Not the `mcm` env used for ML coursework.
- GPU: single **RTX 4060 Laptop GPU (8 GB VRAM, 8187 MiB)**. CPU: 24 logical cores. RAM: 32 GB, but **Windows pagefile on `D:\pagefile.sys` is fixed at 8192 MB**, giving a system commit limit of ~39 GB. Do not change system pagefile settings automatically.
- Install packages via Aliyun mirror (project convention):
  ```bash
  "D:/miniconda3/envs/torch/python.exe" -m pip install -i https://mirrors.aliyun.com/pypi/simple/ <pkg>
  ```
- Run `src/` scripts from the **project root** (`python src/<script>.py` puts `src/` on `sys.path`; sibling imports like `from edge_metrics import ...` rely on this). For interactive imports add `sys.path.insert(0, "src")`.
- No pytest/build system. Self-tests: `python src/edge_metrics.py` (verifies band mIoU matches `boundary_selector` within 1e-4 and checks boundary-region masks on shifted-contour toys). `python src/boundary_selector.py --self-test` tests legacy module.

## Critical Windows Training Pitfalls (Learned by Measurement)

1. **Windows WDDM charges GPU VRAM against system commit limit.** Allocating ~5.5 GB GPU memory + PyTorch CUDA DLLs (~7–8 GB private commit) + 2–3 GB CPU cached eval images/contexts can consume ~16–17 GB of private commit and trigger `MemoryError` on a 12 MB numpy array *even with 15 GB physical RAM still free*.
   - Working training configuration: `batch_size=4`, `num_workers=3`, `pin_memory=False`, `persistent_workers=True`, `prefetch_factor=2`, `worker_init_fn=_worker_init` (sets `cv2.setNumThreads(1)` and `torch.set_num_threads(1)` inside each worker), and **never pre-cache validation images/`GTContext` permanently in training memory** (`finetune_pidnet_heads.py` reads eval images per epoch and frees them). This keeps system free commit comfortably around ~6 GB and epoch time ~104–135 s.
   - Do **not** run OpenCV/PIL decode/resize or `torch.stack` inside Python `threading.Thread` prefetch workers while the main thread executes CUDA/ATen ops: we measured `cv2.resize` `SystemError` and Pillow `Segmentation fault` from concurrent C/OpenMP calls. Either use standard multiprocessing `DataLoader` with the settings above, or keep all image decoding in one process.
2. **Avoid GPU→CPU `.item()` syncs inside loss functions.** OHEM threshold selection and Soft-IoU losses are implemented sync-free with `clamp(min=1)` denominators and GPU scalar indexing (`ohem_from_nll`, `soft_iou_band_loss`). Accumulate `losses_sum` as GPU tensors and only `.item()` at heartbeat prints/epoch end.
3. **Lovász-Softmax on boundary pixels is extremely slow if implemented with boolean indexing + large `sort`** (~2.5 s/step in our first version due to boolean-mask host syncs and transpose gathers). Dense `soft_iou_band_loss` (Jaccard ratio per class on band weights) adds only **+12 ms/step** (124 → 136 ms on batch-4 1024×1024) and optimizes per-class IoU directly.

## Common Commands

All commands assume project root and Python `D:\miniconda3\envs\torch\python.exe` (written `"$PY"` or full path below):

```bash
PY="D:/miniconda3/envs/torch/python.exe"
# Metric self-test
"$PY" src/edge_metrics.py

# Train the primary recommended model (Band-CE, native scale, final_layer only)
"$PY" src/finetune_pidnet_heads.py --name B2_native_scale_lb2 --train-scope final_only \
  --batch-size 4 --workers 3 --epochs 4 --lambda-b 0 --lambda-lov 0 --lambda-siou 0 \
  --scale-min 1.0 --scale-max 1.0 --lr 0.001 --lambda-band 2 --band-r 4

# Evaluate the frozen pre-registered plan on official val (also saves per-image pred PNGs, val100 and odd/even splits)
"$PY" src/final_eval_edge.py --plan results/edge/plan_val_frozen.json --split val --out-dir results/edge/final_val

# Regenerate figures, LaTeX report, slides, and speaker script from measured JSONs
"$PY" src/draw_edge_method.py
"$PY" src/make_edge_paper_figs.py
"$PY" src/build_edge_report.py
"$PY" src/build_slides.py

# Compile paper and slides
cd report/paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cd ../slides && pdflatex slides.tex && pdflatex slides.tex
```

## Code Map (`src/`)

Active direction modules (clean, self-contained, use `#` comments, no docstring clutter):
- `edge_metrics.py`: GPU `morph_band`, `dilate_bool`, `erode_bool`, `boundary_region_binary`, `GTContext` (precomputed GT masks on GPU), `MetricAccumulator` (mIoU, pixel acc, `bIoU_w3`, `bIoU_w1`, `thin_bIoU_w3`, `BIoU_d2` Cheng et al., `thin_mIoU`, per-class IoU, `trimap_acc`), plus `image_metric_counts` / `summarize_counts` for exact offline subset aggregation. All pool operations use replicate padding to avoid border erosion artifacts, and class means average only over classes with union > 0. Self-test via `--self-test`/main.
- `pidnet_infer.py`: `load_model(ckpt_path)` (loads official base weights then strictly overlays fine-tuned checkpoint, asserting 479/479 keys matched), `predict_recipe`, `predict_all_recipes`, `measure_latency_ms`, `preprocess_bgr` (ImageNet mean/std, RGB). Stride-8 main output is `model(x)[1]`; boundary head is `model(x)[2]`.
- `finetune_pidnet_heads.py`: main fine-tuning entry. `build_model`, `trunk_forward` (exact frozen trunk under `no_grad`, verified by startup assertion `torch.allclose` against `model(x)`), `trunk_prefix_until_l5` (for optional `layer5_` unfreezing scopes), `gt_label_band`, sync-free `ohem_from_nll`, dense `soft_iou_band_loss` (`--lambda-siou`), `FastCityscapes` (LUT label mapping `_LABEL_LUT`, source-window crop-then-resize, PIL/PIL-free cv2 decode — decodes in worker processes), `_worker_init` (1 thread per worker), and per-epoch `history.json` + `epoch_k.pt` checkpoints (saved via `model.state_dict()`, keys without `model.` prefix).
- `final_eval_edge.py`: evaluates an explicit frozen JSON `plan` (`[{"tag", "ckpt" (null for official), "recipe": {"flip": bool, "up_mode": "bilinear"|"bicubic"}}]`) on a target split, groups recipes by checkpoint and flip so trunk passes are shared, saves `summary.json` (`full`, `odd`, `even`, and `val100` when on val), `summary.csv`, predicted label PNGs in `preds/<tag>/<stem>.png`, and interleaved latency measurements on a clean official model.
- `eval_ft_ckpts.py`: checkpoint screening on `edge_dev` (`--fast` uses GPU `MetricAccumulator` into `select_fast_results.json`; default detailed mode computes `BIoU_d2` via per-image counts into `select_results.json`; supports `--resume`, `--include-flip`).
- Figure/report builders: `draw_edge_method.py` (method diagram PDF/PNG), `make_edge_paper_figs.py` (ablation, qualitative, val-gain, and trade-off figures + 3-row slide qualitative figure), `build_edge_report.py` (writes `report/paper/main.tex` + `main.bib` with measured numbers from JSON), `build_slides.py` (writes `report/slides/slides.tex` and `report/VIDEO_SCRIPT.md` with auto-counted spoken word timings).
- `dump_edge_logits.py` / `edge_refine.py` / `edge_inference_lab.py` / `head_blend_dev.py`: inference-time zero-training experiments on cached stride-8 logits (`cache/edge_logits/{edge_dev,val}/*.pt` holding normal & h-flipped stride-8 `p/m/d` half tensors). Used to establish `bicubic` vs `bilinear`, flip ensembling, and negative D-branch post-filtering ablations.

Legacy (abandoned direction, still runnable for reference): `boundary_selector.py`, `extract_cache.py`, `tune_structure_weight.py`, `local_refine.py`, `measure_timing.py`, `make_figures.py`, `gpu_trees.py`, `compare_tree_backends.py`. Do not mix legacy low-res `cache/{fit,dev,val}` numbers (computed with `align_corners=False`) with active full-resolution evaluation numbers.

## Data Splits and Anti-Leakage Rules

- `data/leftImg8bit/` and `data/gtFine_trainvaltest/gtFine/` hold Cityscapes; Windows junctions map them into `reference/PIDNet/PIDNet-main/data/cityscapes/` so official `.lst` files work. Official `PIDNet_S_Cityscapes_val.pt` was trained on train only (verified 78.76% mIoU on val).
- `results/edge/splits.json`:
  - `edge_dev`: **150 train images from 55 sequences** disjoint from `edge_train` and from legacy `cache/fit` and `cache/dev` sequences. Used for all model, loss, scale, and recipe selection.
  - `edge_train`: **2,825 train images** = official train minus `edge_dev` images (their sequences are disjoint from `edge_dev`). Fine-tuning runs on `edge_train` (`--exclude-dev2` optionally removes `edge_dev2` too).
  - `edge_dev2`: 150 bremen images (150 sequences) created later for a planned second dev check — **WARNING: `edge_dev2` images are INSIDE `edge_train` of all existing runs (none used `--exclude-dev2`), so `edge_dev2` is contaminated and must never be reported as held-out for current checkpoints.** Either ignore it or only use it after retraining with `--exclude-dev2`.
  - `val`: official 500 Cityscapes validation images. Never fine-tune on it, never tune hyperparameters or blend weights on it. Evaluate only frozen plans (all current `val` numbers are in `results/edge/final_val/summary.json` and come from `plan_val_frozen.json` chosen purely on `edge_dev`).

## Measured Anchor Numbers (Do Not Invent or Alter Numbers)

On official Cityscapes `val` (500 images), `final_layer` stride-8 logits upsampled `align_corners=True`:
- Official `bilinear` single pass: mIoU **78.76%**, pixel acc **96.19%**, B-mIoU (`bIoU_w3`) **25.17%**, TB-mIoU **31.49%**, BIoU_d2 **23.39%**, Thin mIoU **71.98%**, median latency **19.2 ms**, peak tensor VRAM **232.4 MB**.
- Primary Ours Band-CE native `bilinear` (same latency 19.2 ms): mIoU **78.71%** (−0.05, driven by wall −1.85 and fence −1.12), B-mIoU **25.65%** (+0.48), TB-mIoU **32.31%** (+0.83), Thin mIoU **72.37%** (+0.39), BIoU_d2 **23.61%** (+0.23).
- Matched `flip bilinear` (both 36.9 ms): Official mIoU 79.38 / B-mIoU 25.87 vs. Ours Band-CE native **79.41 (+0.03) / 26.39 (+0.52)** with TB-mIoU +0.88 and Thin mIoU +0.53.
- Inference-time alignment trap: upsampling official stride-8 logits with `align_corners=False` gives mIoU **77.64%** and B-mIoU **21.00%** — always keep `align_corners=True` for full-res logit upsampling to match official `eval.py`.

## Vendored PIDNet Patches — Do Not Overwrite

`reference/PIDNet/PIDNet-main/` has local compatibility patches (never `git checkout` or replace from upstream):
- `np.int` → `int` in `datasets/base_dataset.py`, `utils/utils.py`, `tools/train.py`, `tools/eval.py`.
- `torch.load(..., weights_only=False)` in `models/pidnet.py`, `tools/train.py`, `tools/eval.py`.
- Empty-mask guard in `utils/criterion.py` `_ohem_forward`.
- `class_weights` kept on CPU inside `datasets/cityscapes.py` dataset objects and moved to `.cuda()` only at loss construction (on Windows `num_workers>0`, pickling CUDA tensors stored on a `Dataset` zeroes parent CUDA weights).
- Internal feature interpolations in `pidnet.py` use `algc = False` (`align_corners=False`), whereas final logit upsampling in evaluation uses `config.MODEL.ALIGN_CORNERS = True`. `trunk_forward` in `finetune_pidnet_heads.py` preserves internal `align_corners=False` and `temp_d` capture point (after `diff4` addition, before `layer5_d`), verified bit-exact at startup.

## Deliverables and Remaining Team Actions

- Updated deliverables: `report/paper/main.tex` + `main.pdf` (**exactly 5 body pages + 1 reference page**, 0 overfull boxes, verified visually), `report/slides/slides.tex` + `slides.pdf` (**10 slides**, 0 overfull), `report/VIDEO_SCRIPT.md` (**582 spoken words**, ~4:09 at 140 wpm, Speakers 1/2/3 word counts 189/203/190).
- Placeholders teammates MUST fill before submission (all listed in `report/VIDEO_SCRIPT.md`):
  - `[Third Member Name]` / `[Third Member]` and `[Third Member Email]` in `main.tex` and `slides.tex` (then recompile).
  - `Individual Contributions` section in `main.tex` still has explicit placeholders `[contribution to be confirmed by team]` for Devid and the third member — course rubric penalizes missing/false contribution sections, so teammates must write real contributions. (Existing `Individual Contributions` section itself is present.)
  - Record the 4–4.5 min three-person video (hard cap 5 min; every member presents) and submit report PDF, slides PDF, video, and code on iSpace before 2026-12-28 23:59.
  - Optional for Topic Data rubric: ~12 self-taken campus photos for qualitative generalization (not done autonomously).
- `AutoDL.txt` (SSH credentials) and `cache/` are in `.gitignore`; do not commit them. Large experiment outputs are under `results/edge/` (check sizes before committing if repo hosting has file limits).
