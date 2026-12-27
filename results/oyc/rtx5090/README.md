# PIDNet-S 边缘精修 · RTX 5090

| 实验 | 主要发现 | 数据 |
|---|---|---|
| [正收益选点与 PIDNet-L 蒸馏](e6_gain_kl.md) | 正收益选点比原 MLP 多净改对 21,119 个像素，边缘提升 0.00399 个百分点，配对区间跨零 | [500 张验证](runs/e6_gain_kl/val500/summary.csv) |
| [选点诊断与训练预算](priority42.md) | 边界引导的真实边缘命中率为 70.07%，实际精修仍有大量误改 | [150 张调试](runs/priority42/diag/summary.csv) |
| [MLP 后置收益判断](post_gate42.md) | 拦下 20,543 次边缘误改，同时拦下 20,309 次正确修正 | [500 张验证](runs/post_gate42/val500/paired.csv) |
| [局部邻域与交叉注意力](context42.md) | E6B 比邻域均值 E6A 高 0.00117 个百分点，和 E3 的差值区间跨零 | [500 张验证](runs/context42/paired_val.csv) |
| [边界引导与收益加权](boundary_gain42.md) | B 在原 MLP 上使用边界引导和三倍边缘收益 | [500 张验证](runs/boundary_gain42/val500/summary.csv) |
| [全量训练与五折交叉预测](full2825.md) | 2,825 张训练图，全量 B 边缘 mIoU 达 25.80033% | [20 个模型](runs/full2825/val500/all_models.csv) |
| [排除五张困难图](runs/full2825/val495/报告.md) | 全量 B 比 E0 的边缘 mIoU 高 0.63993 个百分点，全图差值区间跨零 | [495 张对照](runs/full2825/val495/all_models.csv) |
| [ASSD 与 Boundary F1](runs/contours42/README.md) | B_full 和 Protected42 的 BF1@3 分别为 62.0637% 和 62.0796% | [500 与 495 张对照](runs/contours42/summary.csv) |

500 张验证集为主要结果。495 张子集用于分析五张历史困难图的影响。两组均使用同一份模型权重。

E6-A2 指精修前正收益选点。E6A 和 E6B 分别指邻域均值和局部交叉注意力。五组实验与后置判断使用 100 张训练版 E2，局部邻域对照使用 500 张训练版 E2。CSV 中的 mIoU 为 0 到 1 的比例，带 pp 的差值以百分点计。

[运行指南与代码](../../../src/oyc/rtx5090/README.md) · [早期实验](../README.md)

小规模试跑记录包括 [蒸馏训练检查](runs/e6_gain_kl/check_l/history.json) 和 [邻域训练检查](runs/context42/smoke2/history.csv)。正式指标取自上表的调试集和验证集。
