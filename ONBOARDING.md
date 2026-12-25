# PIDNet-S 语义边缘精修与局部高清推理：组员接入指南

> **重要方向更新（2026-12-26）**：项目已放弃本文后续章节的「外部树选点 + 局部高清块推理」路线，转向**原 PIDNet-S 内部的小而精边界带头部微调**（只微调 `final_layer` 150,419 个参数 / 1.95%，原生尺度训练，监督用真值边界带 CE 替代依赖预测阈值 >0.8 的 `loss_sb`）。当前正式产物（CVPR 报告 `report/paper/main.pdf`、幻灯片 `report/slides/slides.pdf`、讲稿 `report/VIDEO_SCRIPT.md`）均已按新方向更新；旧论文/幻灯片/讲稿归档在 `report/paper/archive_local_tiles/` 与 `report/archive_local_tiles/`。
> - **新方向完整实验数据、消融、复现命令与避坑指南**：请先读根目录 [`NEW_DIRECTION_REPORT_zh.md`](NEW_DIRECTION_REPORT_zh.md) 和 [`CODEBUDDY.md`](CODEBUDDY.md)。
> - 下文仍然有效的部分：Python 环境 `D:\miniconda3\envs\torch\python.exe`、阿里云 pip 源、Cityscapes 数据目录与目录联接、官方权重路径、第 7 节已打好的 PIDNet 兼容补丁（请勿覆盖）。下文算法实验部分仅供理解旧路线失败原因参考。

本文只解决「第一次加入项目，如何把环境、数据和已有脚本跑起来」。算法推导、公式、实验分组、四天排期与分工以 [《PIDNet-S 边缘精修与局部高清推理｜组员指南》](<docs/cgh/PIDNet-S 边缘精修与局部高清推理｜组员指南.md>) 为准；高清模型扩展与优先级见 [《PIDNet-S 局部高清精修三种扩展方案》](docs/oyc/PIDNet-S局部高清精修三种扩展方案.md)。两者冲突时以组员指南为准。

## 0. 我们的方向

我们**不重新训练 PIDNet-S 做整图分割**，而是固定它的官方 Cityscapes 权重，研究「先用低清整图看全场景，再把计算集中到可能分错的边缘位置」：

- 低清阶段把 1024 × 2048 原图缩到 512 × 1024 跑一次 PIDNet-S，将预测插值回原图尺寸，在预测轮廓两侧圈出候选带。
- 对每个候选点提取四个低清线索：不确定性 U、D 分支边界概率 B、轮廓距离 d、邻域分歧 a，训练一个小的选点器预测「换成高清能改对多少」。
- 我们的创新是把邻居关系改善写进收益标签（结构收益 = 替换前后四邻居关系错误数之差 ÷ 有效邻居数，联合收益 = 0.7 × 像素收益 + 0.3 × 结构收益），并研究正收益点的空间分布，让高清只跑必要的局部小块。
- 主实验基于 Cityscapes 19 类（训练 ID 0～18，忽略 255）。`data/ADEChallengeData2016/` 的 150 类数据已下载备用；若课程明确要求 ADE20K，需另做 150 类输出头与标注映射，并重新评估训练成本。

## 1. 环境与依赖

已验证环境为 `D:\miniconda3\envs\torch\python.exe`：Python 3.13.18，torch 2.13.0+cu126，torchvision 0.29.1+cu126，numpy 2.2.6，scipy 1.15.3，scikit-learn 1.6.1，threadpoolctl 3.8.0，opencv-python-headless 5.1.0.95，yacs 0.1.8，tqdm 4.70.2，tensorboardX 2.6.5；GPU 为 RTX 4060 Laptop（8.59 GB）。离线选点器所需依赖已全部就位。

新机器补装依赖时使用阿里云镜像（不要用清华源或官方 PyPI）：

```bash
"D:/miniconda3/envs/torch/python.exe" -m pip install -i https://mirrors.aliyun.com/pypi/simple/ opencv-python-headless yacs tqdm tensorboardX numpy scipy scikit-learn threadpoolctl
```

自检：

```bash
"D:/miniconda3/envs/torch/python.exe" -c "import torch, cv2, sklearn, scipy, yacs; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. 目录与数据

项目根目录为 `d:/BNBU/Y3/DLCV/DLCV_Project`：

- `docs/cgh/PIDNet-S 边缘精修与局部高清推理｜组员指南.md`：算法、实验设计与分工的权威文档，先读第 1～4 节。
- `docs/oyc/PIDNet-S局部高清精修三种扩展方案.md`：高清模型扩展 A / B / C 的讨论稿与四天优先级。
- `ONBOARDING.md`：本文，环境、数据与脚本入口。
- `src/`：本组全部项目代码统一放在这里：`boundary_selector.py`（离线选点与评估）、`extract_cache.py`（导出 PIDNet-S 缓存）、`tune_structure_weight.py`（dev 结构权重扫描）、`local_refine.py`（局部高清推理与评估）、`measure_timing.py`（端到端计时）、`make_figures.py`（论文图表生成）、`gpu_trees.py` 与 `compare_tree_backends.py`（用 PyTorch 在 GPU 遍历 sklearn 树的对照实现与测试）。所有命令均从**项目根目录**执行 `python src/<脚本名>.py`；若在自己的脚本里 `import boundary_selector`，请先 `sys.path.insert(0, "src")`（或设置环境变量 `PYTHONPATH=src`）。
- `README.md` / `README_CN.md`：课程要求全文与资料链接。
- `reference/PIDNet/PIDNet-main/`：PIDNet 官方代码（含本组已打好的兼容补丁）。
- `report/author-kit-CVPR2026/`：CVPR 论文模板。
- `reference/`：PIDNet、PointRend、Gated-SCNN、SegFormer、UPerNet、Mask2Former、SAM 等论文原文。

`data/` 下的数据：

- `data/leftImg8bit/` 与 `data/gtFine_trainvaltest/gtFine/`：Cityscapes 原图与 19 类精细标注（5,000 图、20,000 标注文件），主实验数据。已通过目录联接映射到 `reference/PIDNet/PIDNet-main/data/cityscapes/`，配合仓库自带的 `data/list/cityscapes/*.lst` 使用。新机器重建联接：
  ```powershell
  $base = "d:\BNBU\Y3\DLCV\DLCV_Project\reference\PIDNet\PIDNet-main\data\cityscapes"
  $src = "d:\BNBU\Y3\DLCV\DLCV_Project\data"
  New-Item -ItemType Junction -Path "$base\leftImg8bit" -Target "$src\leftImg8bit"
  New-Item -ItemType Junction -Path "$base\gtFine" -Target "$src\gtFine_trainvaltest\gtFine"
  ```
- `data/ADEChallengeData2016/`：ADE20K 150 类 SceneParse150 官方基准（20,210 train + 2,000 val，标签 1–150，0 忽略），备用。
- `data/ADE20K/`：HuggingFace Parquet 版 ADE20K 完整标注（3000+ 类），非 150 类语义标签，暂不用于训练。
- `data/CamVid/`：CamVid 数据（`train` / `val` / `test` 与对应 `*_labels`），来源 [Kaggle: carlolepelaars/camvid](https://www.kaggle.com/datasets/carlolepelaars/camvid)；可作额外数据或补充实验。
- `data/link.txt`：Cityscapes 与 CamVid 的带签名临时直链，会过期，不要作为长期来源。

**数据切分口径**（与组员指南第 8 节一致）：从 Cityscapes 训练集取 100 张拟合选点器、30 张调试（先跑前 10 张），按拍摄序列分组避免相邻帧跨组；最终在官方验证集 500 张上评估（若时间紧，在查看成绩前固定 100 张子集）；另拍约 12 张校园照片作无标注展示。缓存按 `cache/fit`、`cache/dev`、`cache/val`、`cache/extra` 分目录，每张图一个 `.npz`，字段 `low`、`high`、`u`、`b`、`gt` 均对齐到原图 1024 × 2048，`gt` 忽略值为 255（无标注图可省略）。

## 3. 权重与来源

官方统一权重目录（含 ImageNet / Cityscapes / CamVid 的 S/M/L 全部权重）：[PIDNet_Models（Google 云盘）](https://drive.google.com/drive/folders/0BySIOtxxULinfjlGdGFiT3NQVUdLVDBxWnhhTjB4VXNBRkFOa281WHlkektYY2VBcWVZb1k?resourcekey=0-w0JIXUekD-FCW-Rm1Z-HfQ&usp=sharing)；无法访问云盘时，ImageNet 预训练副本在 [Zenodo](https://zenodo.org/records/14606189/files/PIDNet_S_ImageNet.pth.tar?download=1)。

已下载并放到位：

- `reference/PIDNet/PIDNet-main/pretrained_models/cityscapes/PIDNet_S_Cityscapes_val.pt`：官方 Cityscapes 微调权重，**本组主实验固定使用的权重**（已验证 val mIoU 78.76% / Pixel Acc 96.19%）。
- `reference/PIDNet/PIDNet-main/pretrained_models/imagenet/PIDNet_S_ImageNet.pth.tar`：ImageNet backbone 初始化，仅在需要另训 150 类模型时使用。

扩展方案 A 需要第二个高清模型，可下载 [SegFormer-B0 的 Cityscapes 预训练权重](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024)（Hugging Face，尚未下载到本地）。

## 4. 第一步：验证 PIDNet-S 推理

在 `d:/BNBU/Y3/DLCV/DLCV_Project/reference/PIDNet/PIDNet-main` 下评估官方权重（约 2.7 分钟，应复现 78.76% mIoU）：

```bash
"D:/miniconda3/envs/torch/python.exe" tools/eval.py --cfg configs/cityscapes/pidnet_small_cityscapes.yaml TEST.MODEL_FILE pretrained_models/cityscapes/PIDNet_S_Cityscapes_val.pt
```

注意 `tools/eval.py` 只返回主分割输出。要导出缓存所需的 `u`、`b` 等特征，需要另写推理入口：低清预测把类别分数插值回原图尺寸再取 argmax，并读取 `models/pidnet.py` 中 `seghead_d` 辅助头输出经 Sigmoid 得到边界概率 B；先确认 `seghead_d` 的参数确实来自已训练权重；若拿不到有效边界分数，各组统一去掉 B 特征（脚本中用 `--proxy`），并在报告中留空对 D 分支贡献的结论。

## 5. 第二步：离线选点与结构收益

`boundary_selector.py` 位于 `src/` 目录（由队友原始版本移入并加入结构收益），从项目根目录运行 `src/boundary_selector.py` 即可；组员指南附录中的调用也已同步改为 `src/` 路径。它只依赖 numpy / scipy / scikit-learn / threadpoolctl，不含模型与权重，输入是第 2 节的 `.npz` 缓存，输出选点掩码与统计表；从根目录运行即可：

生成缓存时可直接调用脚本里的 `save_logits()`：模型输出按 `[辅助类别 logits, 主类别 logits, 边界 logits]` 顺序传入，低清输入为缩放到 512 × 1024 的整图，高清输入为原分辨率 1 × 3 × H × W，GT 为对齐到原图尺寸的 H × W 连续类别 ID（忽略值 255）；若只有语义输出则省略 `boundary_logit` 并全程加 `--proxy`。

```bash
cd "d:/BNBU/Y3/DLCV/DLCV_Project"
"D:/miniconda3/envs/torch/python.exe" -m pip install numpy scipy scikit-learn threadpoolctl
"D:/miniconda3/envs/torch/python.exe" src/boundary_selector.py --self-test
```

拟合与调试缓存就绪后，先导出前 10 张调试图的掩码以统计触发块数：

```bash
"D:/miniconda3/envs/torch/python.exe" src/boundary_selector.py --fit cache/fit --eval cache/dev --out results/dev --classes 19 --budgets 0.25 --examples 10
```

参数锁定后跑正式评估：

```bash
"D:/miniconda3/envs/torch/python.exe" src/boundary_selector.py --fit cache/fit --eval cache/val --extra cache/extra --out results/main --classes 19 --radius 5 --width 3 --budgets 0.25 --seed 42 --examples 5
```

与组员指南对齐的关键口径：

- 候选带：对齐后的低清类别图中，以每像素为中心的 11 × 11 窗口内出现至少两种预测类别。
- 特征：U（归一化信息熵）、B（D 分支边界分数）、d（到 3 × 3 细轮廓的距离）、a（5 × 5 邻域异类比例）。
- 预算：候选带内 25%，按候选数取整且至少有 1 个名额；`gain_tree` 固定取前 25%，`gain_positive` 只取预测收益 > 0 的点（可一个不取）。
- **G 组已实现**：`boundary_selector.py` 已加入 `structure_gain()` 与 `training_rows()` 的联合收益标签（`--structure-weight` 默认 0.3），模型 `structure_gain_tree` 与正收益方法 `structure_positive`，并导出对应掩码与 `structure_gain_score`；自检已覆盖组员指南 5.2 的手算例子。
- 读结果：`summary.csv` 看整体，`per_image.csv` 定位单图，`entropy_bins.csv` 与 `gain_ranks.csv` 用于解释；两个 mIoU 为 0～1 小数，写报告乘 100，`net_per_100` 已按每百点计算。

## 6. 已实现的真实实验、结果与复现命令

以下代码与真实实验均已跑通，输出在 `results/`、报告在 `report/paper/main.pdf`（正文约 5 页，参考文献另起）、幻灯片在 `report/slides/slides.pdf`（10 页），讲稿在 `report/VIDEO_SCRIPT.md`：

- `src/extract_cache.py`：加载官方 `PIDNet_S_Cityscapes_val.pt`（已验证全量 500 val mIoU 78.76%、Pixel Acc 96.19%），按拍摄序列划分 100 fit / 30 dev，导出 `low/high/u/b/gt` 到 `.npz`，并在 `results/alignment/` 生成对齐检查图。
- `src/boundary_selector.py`：已在 `cache/val100`（预注册的 100 张验证子集：按文件名排序每隔 5 张取 1 张，覆盖 frankfurt/lindau/munster）跑完带 D 分支特征（`results/offline_B/`）与 `--proxy`（`results/offline_P/`）两组对照。
- `src/tune_structure_weight.py`：仅在 dev 上扫描结构权重 $w$（`results/weight_sweep_dev.csv`）。
- `src/local_refine.py`：实现 256×256 核心块 + 32 像素留边（320×320 输入，边缘反射补齐）、批量局部推理、仅写回入选点，并在同一 100 张验证子集上评估局部策略与按块预算策略（`results/local/summary.csv`）；另用全部 32 块生成局部反事实标签拟合 `local_F_loc` 树。
- `src/measure_timing.py`：独立端到端计时（含 CPU 特征与树预测，预热 + CUDA 同步，`results/local/timing.csv` 与 `timing_stages.csv`）。
- `src/make_figures.py`：从实测 CSV 生成论文全部图表到 `report/paper/figs/`。

实测核心结论（均写入报告，禁止改成未测数字）：

1. 25% 预算离线替换中，`gain_tree`（F）的每百点净改对最高（28.99 vs 熵 22.89、风险树 26.50），且分数五分位单调对应真实净收益（29.74 → 6.35）；但边界 mIoU 只有 11.93%，低于随机（13.94%）和边界分数排序（13.33%），远低于整图高清（21.09%）。
2. 结构联合收益（G，`w=0.3`）未超过 F（边界 mIoU 11.91% vs 11.93%）；候选点平均结构收益为 −0.247，dev 扫描显示 $w$ 越大越差。`--proxy` 下 G 的边界 mIoU 为 12.44% 略高于 F 的 12.17%，结论写为“不一致、整体偏负”。
3. 局部推理受上下文丢失与分散选点双重影响：局部块预测与整图高清一致性为 93.72%，`gain_positive` 平均触发 25.4/32 块（跳过率 0%，输入面积 148.9%）；按块预算 $K=4/8$ 能把块数压回 4/8（面积 44.5%/64.1%），但局部边界 mIoU 仍在 10.65%–10.81%。
4. 真实端到端延迟显示瓶颈在 CPU 选点而非 GPU：$K=4$ 时 CPU 特征+树预测约 290.8 ms（均值），GPU 局部块推理仅 25.6 ms，整图高清单次前向中位延迟为 70.1 ms，因此局部方案在该实现下无法提速。报告把后续改进指向 GPU 小网络选点器与按线段/块学习结构收益。

**一键复现顺序**（项目根目录，Python 用 `D:\miniconda3\envs\torch\python.exe`；`cache/` 已被 `.gitignore` 忽略，不在仓库里）：

```bash
"D:/miniconda3/envs/torch/python.exe" src/boundary_selector.py --self-test
"D:/miniconda3/envs/torch/python.exe" extract_cache.py
# 建立 cache/val100 硬链接（100 张预注册验证子集）后：
"D:/miniconda3/envs/torch/python.exe" src/boundary_selector.py --fit cache/fit --eval cache/val100 --extra cache/extra --out results/offline_B --classes 19 --radius 5 --width 3 --budgets 0.25 --seed 42 --examples 20
"D:/miniconda3/envs/torch/python.exe" src/boundary_selector.py --fit cache/fit --eval cache/val100 --out results/offline_P --proxy --classes 19 --radius 5 --width 3 --budgets 0.25 --seed 42 --examples 5
"D:/miniconda3/envs/torch/python.exe" src/tune_structure_weight.py
"D:/miniconda3/envs/torch/python.exe" src/local_refine.py --val-n 100 --time-n 100
"D:/miniconda3/envs/torch/python.exe" src/measure_timing.py
"D:/miniconda3/envs/torch/python.exe" src/make_figures.py
cd report/paper && pdflatex main.tex && bibtex main && pdflatex main.tex
cd ../slides && pdflatex slides.tex
```

**仍必须由组员本人完成的事**：

- 校园自采照片（约 12 张）：当前 `cache/extra` 用的是 50 张 Cityscapes test 无标注图作占位；拍好后导出缓存并重跑 `--extra`，报告第 5 节与展示可补一张定性图。
- 报告与幻灯片中的 `[Third Member Name]` 占位（以及个人贡献分工核对）需换成真实姓名后重新 `pdflatex`。
- 录制 4–4.5 分钟三人讲解视频：按 `report/VIDEO_SCRIPT.md`（已按 ~140 词/分钟配平，总词数约 590 词）讲，不得超 5 分钟。

## 7. 已对 PIDNet 原版代码做的修复（请勿覆盖）

- `datasets/base_dataset.py`、`utils/utils.py`、`tools/train.py`、`tools/eval.py`：NumPy 2 已移除的 `np.int` 改为 `int`。
- `models/pidnet.py`、`tools/train.py`、`tools/eval.py`：`torch.load` 加 `weights_only=False` 以兼容 torch 2.13；权重缺失时允许从零训练。
- `utils/criterion.py`：`_ohem_forward` 增加空掩码保护，避免从零训练初期崩溃。
- `datasets/cityscapes.py` 与 `tools/train.py`：`class_weights` 留在 CPU 的 dataset 对象中，构造 loss 时才 `.cuda()`。Windows 下若把它放在 dataset 里，`num_workers>0` 生成子进程时 pickle 会清零主进程的 CUDA 权重，导致语义 loss 恒为 0。
- `reference/PIDNet/PIDNet-main/data/cityscapes/` 下的两个目录联接：映射到 `data/` 中的 Cityscapes 原文件，无需复制 12 GB。

## 8. 分工与验收

详细四天排期和 A / B / C 三人任务见组员指南第 8 节。A 负责数据与 PIDNet-S 推理缓存、局部裁剪与坐标回写；B 负责收益标签、选点器拟合与同预算对照；C 负责对齐检查、触发块统计、主表与可视化展示。

第一天收工前三人一起打开同一张图：A 指出低清哪里分错，B 解释选点器看哪些线索，C 用标注核对换成高清究竟改对还是改错。三人都解释清楚后再扩大实验。

## 9. 高清模型扩展方案（讨论稿）

按 [《PIDNet-S 局部高清精修三种扩展方案》](docs/oyc/PIDNet-S局部高清精修三种扩展方案.md)，先完成主线，再按证据决定是否扩展：

- **A · 固定区域比较两种模型（优先做）**：同一批低清选点与 320 × 320 高清裁剪，比较 `A0` 低清不精修、`A1` 高清 PIDNet-S、`A2` 高清 SegFormer-B0。先在 10 张调试图核对坐标和 Cityscapes 19 类映射，再扩到约 30 张；用同一套低清选点规则（如按熵排序），两组各自使用对应权重所需的归一化，避免预处理把小块缩放到不同尺寸。重点看低清分错时谁能修对、低清正确时谁会改错，以及按块统计的净改对数。
- **B · 按块选择模型（需 A 显示互补且主线稳定后再做）**：先利用标注事后为每块挑净改对数最高的模型，算理想上限；若几乎无提升就停在 A。有空间时再分别用两种模型的高清局部预测生成收益标签，只用低清特征训练两个回归模型，按块内预计收益之和选 PIDNet-S / SegFormer-B0 / 跳过，按相同预算 K = 2、4、8 与固定单模型比较，并比较相近实际耗时下的边缘质量。
- **C · 交叉注意力补回整图上下文（不列入本次必交）**：先确认「高清整图经常对、高清裁剪经常错」的现象，若扩大留边就能解决则保留简单方案；后续研究才考虑冻结基础模型、训练交叉注意力融合。

四天排期以主线为主，第 1 天有余力再接入 SegFormer-B0，第 2 天并行完成 A 的调试集互补性分析，第 3 天仅在 A 明显互补且主线稳定时做 B，第 4 天不再新增模型。

## 10. 常见坑

- Windows 下 `batch=1` 配 `1024 × 2048` 会在 DAPPM 的 1 × 1 BatchNorm 报错，batch 至少取 2。
- 不要把 CUDA 张量存进 `Dataset` 对象，否则 `num_workers>0` 时被清零。
- 低清预测、高清预测、标注必须先对齐到同一原图尺寸再计算候选带和收益。
- 不要把 OpenMMLab 格式的 PIDNet `.pth` 直接喂给本仓库的 `tools/eval.py`，键名不同。
- 依赖安装走阿里云镜像；`data/link.txt` 中的签名直链会过期，稳定来源见 `README.md` / `README_CN.md` 的「项目资源」一节。
