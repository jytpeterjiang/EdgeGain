# 5090 · PIDNet-L 蒸馏与 E6-A2 正收益选点

工作根目录为 src/oyc/rtx5090。这里采用实验机的平铺目录结构。以下命令从该目录运行。所有新增 Python 文件通过 python -m e6.模块名 加载，复用上一级目录的 common.py、edge_residual.py、boundary_selector.py、train_heads.py、models/ 和 pilot_models.py。

| 组 | PIDNet-S 分类头 | 精修 |
|---|---|---|
| G1 | 原机 E1 | 直接输出 |
| G2 | 原机 E1 | 不确定性最高的 2048 点，原机 E2 |
| G3 | 原机 E1 | 8192 个候选中按 G3 预测收益从高到低取正值，最多 2048 点，再运行 E2 |
| G4 | L→S 蒸馏头 | 不确定性最高的 2048 点，原机 E2 |
| G5 | L→S 蒸馏头 | 按 G5 预测收益选点，规则同 G3，再运行 E2 |

## 文件和训练依据

- 官方 S、L 权重都在 weights/。L 来自 4090 的 inputs/PIDNet_L_Cityscapes_val.pt。L 只在训练学生头时读取。
- 原机 E1 为 runs/heads/native_2_ep4.pt。四个精修组均用 runs/res42/train100/epoch4.pt 的 E2 键，残差倍数 0.5。
- G4、G5 使用 runs/e6_gain_kl/student/epoch4.pt。仅保存学生 final_layer，需配合官方 S 主干。check_l/ 为两批次小样本检查。
- 蒸馏的教师使用独立 PIDNet-L 前向，学生冻结官方 S 主干、只更新分类头。沿用原机 E1 的 2825 张训练图、seed 42、8 workers、batch 4、原生尺度裁剪和翻转、SGD 和 4 轮设置。损失为原 objective(λ=2) 加 2 倍内部 KL，T=2。KL 对全部类别应用，要求标签有效、远离边缘、邻域无忽略像素、老师分类正确。训练配置及逐轮损失见 student/config.json 和 history.json。
- 两个回归器各用 500 张相同的 edge_train 图，排除训练 E2 的 100 张图所属序列。PIDNet 分类头训练用过这批图，跨图表现需在调试和验证集检验。训练标签为 E2 修正后是否正确减去修正前是否正确，忽略标签 255。九个特征见 gain.py，两个类别索引按离散特征处理。
- G3/gain.joblib 适用于 E1，G5/gain.joblib 适用于蒸馏学生。各自 config.json 存训练图名和基础权重哈希，labels.json 存训练标签计数。模型更换后应重新收集标签并拟合对应模型。
- e6/frozen_five.json 由 4090 同步，仅用于核对历史五图。dev30 调试名单取自原 runs/pilot42/split.json。完整 val 评估时 per_image.csv 的 five 字段标记这五图。

## 复用现有权重

```bash
cd src/oyc/rtx5090
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
.venv/bin/python -m e6.checks
.venv/bin/python -m e6.evaluate --split edge_dev --n 30 --out runs/e6_gain_kl/dev30
.venv/bin/python -m e6.verify_gain
```

evaluate 每次使用新目录。verify_gain 读取首次 dev30 的逐图交并计数，与原 E1/E2 比较。gain_ranks.csv 以图内有效候选的预测收益从高到低分为五组，actual 表示每个点平均带来的正确像素净增量。诊断需要离线计算全部候选，单独运行，计时不含该步骤。

完整 500 张验证命令如下。

```bash
.venv/bin/python -m e6.evaluate --split val --n 0 --out runs/e6_gain_kl/val500
```

每组独立推理，轮换计时，从输入张量转换到预测图回传。G3 和 G5 包含 CPU 特征与树模型开销。summary.csv 指标按 0 到 1 记录。G2、G3 的修正计数相对 E1，G4、G5 相对各自精修前的蒸馏学生。全图和边缘指标由逐图交并计数累加。dev30 用于流程复核。

## 新副本从头复现

在已有原始目录结构、权重和数据的新工作副本中，输出目录 runs/e6_gain_kl 下的训练子目录应为空缺。已有目录会触发保护。顺序执行以下命令，然后按上节评估。

```bash
mkdir -p runs/e6_gain_kl
bash e6/prepare_student.sh
bash e6/fit_one.sh G3
bash e6/fit_one.sh G5
```

check_ready.sh 用于本次队列调度，在学生第 4 轮就绪后拟合 G5 并检查 dev30，手动串行复现时无需运行。
