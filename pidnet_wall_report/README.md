# PIDNet-S 墙类分割：交付包导航

**先读 [实验报告.md](实验报告.md)**。本包是 2026-12-26 单卡 RTX 4090 上完成的基线复现、失败图重建诊断、5 个内墙改进候选训练与锁定后最终验证的完整记录，并包含报告初版后用用户补充旧 `edge_primary` 权重做的五图复核。所有表格都由同目录 CSV/JSON 生成；原始日志、权重和源码一并打包。

**第二轮已补充：** 按用户批准，在全新 `edge_dev3` 上完成 3 seeds × {B0,U2,CB,TW} 的权重蒸馏复验（另 12 个 head）。三个候选均过门槛，预注册选择是均匀权重的 **U2**；它是受控的探索性候选，不改写第一轮 `native_2` 的锁定主模型结论。先读[第二轮_加权蒸馏实验报告.md](第二轮_加权蒸馏实验报告.md)，数据/代码在 `round2/`。

## 30 秒结论

1. **基线通过验收。** 官方权重重评 mIoU 78.7581%，与任务书 78.758 一致；本次从头训练 `native_0` 和 `native_2` 对任务书的最大绝对差分别为 0.0580 / 0.0463 个百分点（阈值 0.1 pp）。
2. **五图先由新基线事后重建，后由旧权重核实为同一集合。** 初版按 `native_2 - official` 内墙净错像素 Top-5（冻结于候选评估前）重建，五图净增 159,264，占全 val 净增 153,742 的 103.59%；五张均属 `large_wall`（其中 2 张也是 `dark_wall`），4 张 Lindau、1 张 Frankfurt。报告初版完成后，用户补充的旧 `edge_primary` 权重按同一规则重评，Top-5 **集合完全相同**（仅第 4/5 位互换，净增 167,138 / 99.7952%，见[补充核验](补充核验_旧权重与五图名单.md)）。这核实了名单身份，但五个样本仍是同一 val 的事后诊断，不是独立失败集。
3. **5 个改进候选在预注册的 edge_dev 三门槛上全部不合格。** `native_2` 保持主模型；`B_beta2_w2`（内墙教师蒸馏 β=2）仅为探索性对照。
4. **锁定后看 500 张 val，B2 相对 native_2：** 内墙错误 34.2076% → 32.7496%（−1.4581 pp），mIoU 78.7549% → 78.8542%（+0.0993 pp），boundary 25.8123% → 25.7138%（−0.0985 pp）。这三个 val 数值刚好都过线，**但 dev 上未过线且选择已锁定，不能把它改称“被选中的改进模型”或部署结论。** B2 相对 native_2 的改善集中于少数大墙图（201 张有内墙图中 56 张改善、80 张退化），且内墙错误仍比 official 高 1.2698 pp。它值得作为单 seed 假设进入多 seed/独立验证，目前不值得替换主模型。

## 文件怎么读

| 文件/目录 | 用途 |
| --- | --- |
| [实验报告.md](实验报告.md) | 完整中文报告：背景、口径、复现、五图诊断、候选、预注册选择、最终 val、反例、局限和运维 |
| [第二轮_加权蒸馏实验报告.md](第二轮_加权蒸馏实验报告.md) | Round2：干净 dev3、3-seed 权重蒸馏复验、预注册选择、锁定后 val 与局限 |
| [round2/](round2/) | Round2 的协议/split、12 个训练配置与日志、dev3+val CSV、图、选择 JSON、U2 三个 head |
| [summary.csv](summary.csv) | 锁定后 5 个权重的最终 val 主表（含 roles 和 `is_selected`） |
| [per_class.csv](per_class.csv) / [per_image.csv](per_image.csv) | 19 类 IoU 与 500×5 逐图统计 |
| [group_summary.csv](group_summary.csv) / [five_per_image.csv](five_per_image.csv) | 锁定分组统计 / 重建五图逐图统计 |
| [补充核验_旧权重与五图名单.md](补充核验_旧权重与五图名单.md) / [legacy_edge_primary_val/](legacy_edge_primary_val/) | 报告初版后用户补充旧 `edge_primary` 权重的全 val 重评与五图集合核实；不改选型 |
| [final_confusion.csv](final_confusion.csv) / [baseline_confusion.csv](baseline_confusion.csv) | 最终 val / 基线 val 的 19×19 混淆矩阵 |
| [dev_summary.csv](dev_summary.csv) / [selection.json](selection.json) | 仅用于选模的 8 头 edge_dev 结果与 17:48:03 锁定的门槛记录 |
| [val_groups.json](val_groups.json) / [dev_groups.json](dev_groups.json) | 以训练标签面积/亮度预定义的 large/dark/ordinary 分组 |
| [five_ids.json](five_ids.json) | 重建五张失败图的完整列表、阈值、排名规则与份额 |
| [final_metrics.json](final_metrics.json) | 报告写作使用的紧凑数值快照 |
| [figures/](figures/) | 5 张五图拼图、2 张反例、`final_metrics.png`、`group_inner_error_rate.png`、`five_net_new_wrong.png` 和 `five_crops.json` |
| [configs/](configs/) | 基线和 5 个候选的 config/history，四个正式评估的 run_info 与 summary，锁定证据 |
| [logs/](logs/) | 正式训练/评估、smoke/失败尝试与恢复日志（时间线原样保留，失败残件不用于终表） |
| [source/](source/) | 所有最终 Python 源码的存档（`source/src/oyc` 含原脚本和 7 个新增脚本）；**执行复跑时用服务器 `$WORK/repo`，不要用存档目录替代** |
| [weights/](weights/) | 本次训练的 7 个分类头 + 用户最初归档 native_2 的命名快照（官方全量 checkpoint 见 `$WORK/weights/PIDNet_S_Cityscapes_val.pt`，不重复打包；旧 edge_primary 补充评估见 `legacy_edge_primary_val/`） |
| [environment.txt](environment.txt) | 系统、GPU、Python/torch、数据路径、env.sh、权重 SHA-256、时间线 |
| [reproduce.sh](reproduce.sh) | 只读 `--check` 或干净 `--out` 重跑全流程 |
| [MANIFEST.sha256](MANIFEST.sha256) | 本包除自身外全部文件的 SHA-256；`reproduce.sh --check` 会核验 |

## 快速核验与复跑

在 AutoDL 服务器上：

```bash
source /root/autodl-tmp/pidnet_wall/env.sh
cd /root/autodl-tmp/pidnet_wall/pidnet_wall_report
bash reproduce.sh --check
# 真正重跑（新目录，约 1 小时；已存在会被拒绝）：
bash reproduce.sh --out /root/autodl-tmp/pidnet_wall/reproduced_$(date +%Y%m%d_%H%M%S)
```

`--check` 只做 SHA-256 核验、关键文件存在性检查和关键表打印，不训练、不写文件。`--out` 依次运行：自检 → 固定 dev/val 分组 → 原版 `train_heads.py` 基线（4 epoch，含 val）→ 基线 4 头重评 → 顺序训练 A/B05/B1/B2/C → edge_dev 8 头评估 → `selection.json` 锁定 → 只评估 `models_for_val` → 重建 CSV 和图。报告 Markdown 是**本次冻结运行的写本**，不是自动生成的新叙事；重跑应对比 `OUT/report/summary.csv` 与本包 `summary.csv`。

## 可复现边界（请和结论一起读）

- 这是单 seed、单次训练；B2 的 val 差异很小，且 val 已被用于锁定后最终评估，不能再当作独立 test 集。
- 初版五张失败图是**事后重建**；后续用户补充的旧 `edge_primary` 权重在同一规则下也得到同一集合（仅第4/5位互换），但仍是同一 val 的事后诊断，不是独立失败集。旧权重数值见[补充核验](补充核验_旧权重与五图名单.md)，不改变锁定模型。
- `B_beta2_w2` 未通过 edge_dev 预注册门槛；最终 val 的“刚好过线”不改变选择结果。
- 旧版归档 `provided_native_2` 只作独立核对，不和本次从零训练的 `native_2` 混成一个模型。
- `large_wall`/`dark_wall` 是**样本组**，不是独立同分布测试；`ordinary` 的定义包含无内墙图像，组内比例口径见报告 4.5。
