# 复现实验 · PIDNet-S 与 SegFormer-B0

[后续实验复现指南](rtx5090/README.md)

[实验报告与结论](../../results/oyc/README.md) · [100 张验证子集](../../results/oyc/val100/summary.csv) · [500 张分割头对照](../../results/oyc/heads/val.csv)

## 无需 GPU 即可核对结果

从仓库根目录执行。脚本仅需 Python 标准库，核对逐图计数、同位置对照、逐块理想选择及训练记录，生成或复核 `paired.json`。汇总 mIoU 使用累积交并计数，逐图分数的平均值无法复原该指标。

```bash
python src/oyc/verify.py results/oyc
```

## 新实例准备

```bash
git clone --branch oyc --single-branch https://github.com/jytpeterjiang/DLCV_Project.git
cd DLCV_Project/src/oyc
bash prepare.sh
```

本目录复用 [PIDNet 模型和样例](../../reference/PIDNet/PIDNet-main/)、[边缘选点模块](../boundary_selector.py)、[选点数据划分](../../results/splits.json)和[微调数据划分](../../results/edge/splits.json)。请保留整个仓库的目录结构。以下命令均从 `src/oyc` 运行。

推荐使用 5090 和支持 CUDA 12.8 的驱动。脚本用 Python 3.12 建独立环境，安装 torch 2.7.1+cu128。默认从 AutoDL 公共盘提取训练、验证图和 labelIds 标注。若没有公共盘，可在运行前设置 CITYSCAPES 为已解压的数据根目录，内含 leftImg8bit 和 gtFine。

`PYTHON` 可指定其他 Python 3.12 解释器，`CITY_ZIPS` 可指定 Cityscapes 的两个原始压缩包所在目录。公开结果不含原图、标注、缓存或模型权重。完整环境版本见 [environment.txt](../../results/oyc/environment.txt)。

若无法直接下载 Hugging Face 文件，可提前将配置和权重放到 weights/segformer-b0，或指定可用的 HF_ENDPOINT。脚本核对两个模型文件的 SHA-256，拒绝加载不匹配的版本。PIDNet-S 使用 [Qualcomm AI Hub 所列的验证集权重](https://github.com/qualcomm/ai-hub-models/blob/main/src/qai_hub_models/models/pidnet/model.py)，SegFormer 使用 [NVIDIA 的 Cityscapes B0](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024)。不同来源的配置或权重版本可能需要重新核验。

## 运行

每次选新输出目录，防止覆盖。完整流程会先跑 10 张调试、30 张调试和 100 张验证，再并行跑两个分割头的配对训练以及新旧插值设置下的收益树实验。关闭 SSH 窗口后可继续运行。

```bash
nohup bash run.sh runs_repeat > repeat.log 2>&1 </dev/null &
tail -f repeat.log
```

只复跑某一项时使用以下命令，按需选择。--split sample 只有网络通路测试，没有标注精度。

```bash
.venv/bin/python compare.py --split dev --n 10 --out repeat/small
.venv/bin/python compare.py --split val100 --out repeat/val100
.venv/bin/python compare.py --split val --out repeat/val500
.venv/bin/python trees.py --out repeat/trees
.venv/bin/python trees.py --legacy-align --out repeat/trees_oldalign
.venv/bin/python train_heads.py --workers 8 --val --out repeat/heads
```

## 如何读结果

- compare.py 先以 512×1024 低清 PIDNet 的归一化熵排序，取 11×11 候选带内前 25%，不读取 GT。low 是低清，full 是整图 PIDNet，pid32 与 seg32 用完全相同的 256 核心、32 像素留边和回填掩码，pid64 把单边留白增到 64。图像边界用 reflect101。两模型都用 RGB 和 ImageNet 归一化，禁用自动缩放。PIDNet 的最终上采样 align_corners=True，SegFormer 按其常用设置 False。
- summary.csv 的 mIoU 和边缘 mIoU 按整批交并累计，为 0～1 小数。thin 只平均杆、交通灯、标志三类。边缘 mIoU 由预测和标注各自生成 7×7 变化带，排除触及无效区域的窗口。net_per_100 的分母是有标注入选点数。逐图胜负和按类别聚合后的 mIoU 不能直接互推。
- per_image.csv 有分阶段时间。局部 ms 由共享低清、选点及各自独立的图块预处理、合批前向、传输和回填写入耗时相加。每图轮换顺序，GPU 同步，预热 3 张，排除磁盘读写、GT 和指标计算。low 含熵提取，full 不算熵。时间只在同一硬件和流程内比较。
- tiles.csv 按块记录净改对。oracle.json 的 forced_choice 是事后看 GT 每块强制二选一。routing_headroom 比最佳固定模型多改对多少点，with_skip 另允许跳过。均为诊断，不代表可部署的表现或 mIoU 上界。
- trees.py 使用 100 张拟合、30 张调试及 100 张验证，保留原有抽样、损失与预算。修正了 structure_gain 误把 255 邻居算作有效的问题。默认最终上采样为 True，--legacy-align 改回 False。两者都修复了 255。复核旧实验时与队友的 offline_B 区分，权重文件及运行平台可能不同。
- train_heads.py 在冻结的主干上共享每批特征，两份相同初始 final_layer 分别用 OHEM 和 OHEM + 2×边界交叉熵。两者 BN 均固定，学习率 0.001、batch 4、原生尺度随机裁 1024×1024、水平翻转、四轮、种子 42。边界掩码取有效标注的 9×9 极差。按 edge_splits.json 训练 2825 张、调试 150 张，可加 --val 评估 500 张。复跑后只保存头部参数，加载时先用 common.pidnet()，再 model.final_layer.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))。
- 10 张是 30 张的子集，val100 也是 val 的子集，不可相加。既有验证集已多次使用，新增比较属于复核和探索。只跑一次训练种子不支持统计显著性结论。
