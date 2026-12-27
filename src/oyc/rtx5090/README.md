# RTX 5090 实验复现

[结果与配置](../../../results/oyc/rtx5090/README.md) · [蒸馏和收益选点细节](e6/README.md)

使用独立工作副本，从仓库根目录进入 src/oyc/rtx5090。沿用上一级的 Python 3.12、PyTorch 2.7.1+cu128 和依赖环境，将 .venv 链接到该环境。设置 CITYSCAPES 和 WEIGHTS 指向已授权的数据及官方 S、L 权重目录。模型、树权重、数据和案例图由组内本地保管。结果目录保留判定所需的配置、哈希和逐图统计。

在空的 runs 目录下准备原机 E1 与 E2–E5 权重及其配套配置。若需要重训，使用下列命令。重训权重可能与原机有差异，跨实验核验需使用同一套权重。

```bash
mkdir -p runs/pilot42 runs/res42
cp ../../../results/oyc/pilot42/split.json runs/pilot42/
.venv/bin/python train_heads.py --workers 8 --val --out runs/heads
.venv/bin/python edge_residual.py train --edge runs/heads/native_2_ep4.pt --n 100 --epochs 4 --out runs/res42/train100
```

按顺序运行，每次使用独立输出目录。原机脚本中的工作目录已改为相对路径，等待后台任务的步骤改为串行运行。

```bash
mkdir -p runs/e6_gain_kl
bash e6/prepare_student.sh
bash e6/fit_one.sh G3
bash e6/fit_one.sh G5
.venv/bin/python -m e6.evaluate --split edge_dev --n 30 --out runs/e6_gain_kl/dev30
bash e6/full.sh
bash e6/audit.sh
bash e6/analyze.sh
bash priority/run.sh
.venv/bin/python -m priority.analyze
.venv/bin/python -m priority.audit_steps
bash post/run.sh
bash post/analysis.sh
mkdir runs/context42
for name in expand500 expand500_dev diag repeat100 repeat100_dev; do
    ln -s "../priority42/$name" "runs/context42/$name"
done
bash priority/context.sh
```

案例图由 e6.cases_full 在本地生成。若使用原机权重复查 dev30，可复制上一级结果中的 res42/dev30/counts.json 到 runs/res42/dev30/，再运行 python -m e6.verify_gain。

## 边界引导与全量训练

在上面的历史实验完成后，使用同一套权重和配套结果运行以下命令。全量训练按图像序列划分五折，保留每一折的训练清单及留出图片清单。运行前确保新实验目录为空。重新训练会改变权重及计数，复核时使用本次重训生成的历史结果。

```bash
bash boundary_gain/run.sh train
bash boundary_gain/run.sh eval
.venv/bin/python -m boundary_gain.analyze
bash full_train/run.sh train
bash full_train/run.sh evaluate
bash full_train/run.sh analyze
bash full_train/run.sh exclude_five
```

[全量训练报告](../../../results/oyc/rtx5090/full2825.md) · [排除五张图的报告](../../../results/oyc/rtx5090/runs/full2825/val495/报告.md)

可以用仓库里的逐图计数单独复算 495 张子集。以下命令从 src/oyc/rtx5090 运行，输出到临时目录。使用上文的项目环境和 NumPy 1.26.4。

```bash
result_dir=$(mktemp -d)
.venv/bin/python -m full_train.exclude_five --runs ../../../results/oyc/rtx5090/runs --out "$result_dir/val495"
```
