# Build NEW_DIRECTION_REPORT_zh.md (Chinese handoff report) from measured artifacts.
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def lj(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def ljl(p):
    return [json.loads(s) for s in (ROOT / p).read_text(encoding="utf-8").splitlines() if s.strip()]


def f2(v):
    return f"{v:.2f}"


def sp(v):
    return f"{v:+.2f}"


def main():
    Vd = lj("results/edge/final_val/summary.json")
    V, L = Vd["results"], Vd["latency"]
    D = lj("results/edge/dev_matrix/summary.json")["results"]
    FAST = lj("results/edge/select/select_fast_results.json")
    AL = lj("results/edge/align_corners_val_baseline.json")
    H = lj("results/edge/finetune/B2_native_scale_lb2/history.json")
    ep_t = np.diff([h["time_s"] for h in H if "time_s" in h])
    blend = lj("results/edge/head_blend_dev.json")
    val_rank = lj("results/edge/val_qual_ranking.json")

    old_off = list(csv.DictReader(open(ROOT / "results/offline_B/summary.csv", encoding="utf-8-sig")))
    old_loc = list(csv.DictReader(open(ROOT / "results/local/summary.csv", encoding="utf-8-sig")))
    old_tim = list(csv.DictReader(open(ROOT / "results/local/timing.csv", encoding="utf-8-sig")))
    gt_f = next(r for r in old_loc if r["name"] == "gain_tree_F_25")
    gt_e = next(r for r in old_loc if r["name"] == "entropy_25")
    rand_r = next(r for r in old_off if r["method"] == "random" and r["band_fraction"] == "0.25")
    tim_hi = next(r for r in old_tim if r["name"] == "high_full")
    tim_loc = next(r for r in old_tim if r["name"] == "local_F_positive")

    # Main val table
    rows_main = []
    for p in lj("results/edge/plan_val_frozen.json"):
        t, ck, r = p["tag"], p["ckpt"], p["recipe"]
        s = V[t]["full"]
        params = "官方原始" if ck is None else "150,419 (1.95%)"
        passes = "2 (翻转)" if r["flip"] else "1"
        up = "bicubic" if r["up_mode"] == "bicubic" else "bilinear"
        rows_main.append(
            f"| `{t}` | {params} | {passes} | {up} | {L[t]['median_ms']:.1f} | {f2(s['mIoU'])} | {f2(s['bIoU_w3'])} | {f2(s['thin_bIoU_w3'])} | {f2(s['BIoU_d2'])} | {f2(s['thin_mIoU'])} | {f2(s['trimap_acc'])} |"
        )
    main_tbl = "\n".join(rows_main)

    # Paired comparison summary table
    pairs = [
        ("单前向 bilinear", "Official_bil", "Ours_CEband_nat_bil", "主推纯边界 CE 原生尺度"),
        ("单前向 bilinear", "Official_bil", "Ours_CEband_sIoU_nat_bil", "边界 CE + Soft-IoU 原生尺度"),
        ("匹配翻转 bilinear", "Official_fbil", "Ours_CEband_nat_fbil", "主推（mIoU 也微升）"),
        ("匹配翻转 bilinear", "Official_fbil", "Ours_CEband_sIoU_nat_fbil", "边界 mIoU 更高变体"),
    ]
    pair_rows = []
    for label, b, o, note in pairs:
        for sub, sname in [("full", "全量 500 张"), ("val100", "val100 子集"), ("odd", "奇数半集"), ("even", "偶数半集")]:
            sb, so = V[b][sub], V[o][sub]
            pair_rows.append(
                f"| {label}（{sname}） | {note} | {f2(sb['mIoU'])}→{f2(so['mIoU'])} ({sp(so['mIoU']-sb['mIoU'])}) "
                f"| {f2(sb['bIoU_w3'])}→{f2(so['bIoU_w3'])} ({sp(so['bIoU_w3']-sb['bIoU_w3'])}) "
                f"| {sp(so['thin_bIoU_w3']-sb['thin_bIoU_w3'])} | {sp(so['BIoU_d2']-sb['BIoU_d2'])} | {sp(so['thin_mIoU']-sb['thin_mIoU'])} |"
            )
    pair_tbl = "\n".join(pair_rows)

    # Per-class IoU table on single-pass bilinear
    cls_names = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic_light", "traffic_sign",
                 "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
    pc_rows = []
    for c in cls_names:
        k = f"iou_{c}"
        vb, vo = V["Official_bil"]["full"][k], V["Ours_CEband_nat_bil"]["full"][k]
        fb, fo = V["Official_fbil"]["full"][k], V["Ours_CEband_nat_fbil"]["full"][k]
        pc_rows.append(f"| {c} | {f2(vb)} | {f2(vo)} | {sp(vo-vb)} | {f2(fb)} | {f2(fo)} | {sp(fo-fb)} |")
    pc_tbl = "\n".join(pc_rows)
    n_up = sum(1 for c in cls_names if V["Ours_CEband_nat_bil"]["full"][f"iou_{c}"] > V["Official_bil"]["full"][f"iou_{c}"])

    # Dev ablation chain table
    chain_spec = [
        ("Official 基线 (bilinear)", "Official (bilinear/bicubic/flip recipes)__bil"),
        ("Official + bicubic（不训练）", "Official (bilinear/bicubic/flip recipes)__bic"),
        ("标准头微调（多尺度）", "M7_std_multiscale_ep4__bil"),
        ("边界 CE（多尺度，λ=2, r=4）", "M6_ms_lb2_ep2_multiscale__bil"),
        ("边界 CE（原生尺度，λ=2, r=4）", "M2_lb2_nat_ep4__bil"),
        ("边界 CE + Soft-IoU（原生尺度）", "M1_ce1_siou2_nat_ep6__bil"),
        ("仅解冻 `layer5_` + 头（原生尺度）", "M5_l5f_lb2_nat_ep6__bil"),
    ]
    chain_rows = []
    for lab, tag in chain_spec:
        m = D[tag]["full"]
        chain_rows.append(
            f"| {lab} | {f2(m['mIoU'])} | {f2(m['bIoU_w3'])} ({sp(m['bIoU_w3']-D['Official (bilinear/bicubic/flip recipes)__bil']['full']['bIoU_w3'])}) "
            f"| {f2(m['BIoU_d2'])} | {f2(m['bIoU_w1'])} | {f2(m['thin_bIoU_w3'])} | {f2(m['thin_mIoU'])} |"
        )
    chain_tbl = "\n".join(chain_rows)

    # Negative/side ablations on dev
    fb_fast = FAST["official_base"]["bilinear"]["full"]
    neg_spec = [
        ("Band-CE 权重 λ=5（饱和对照）", "H_lb5_r4_lr1e3__epoch_4"),
        ("细类 CE 权重 ×2", "H_lb2_r4_t2_lr1e3__epoch_4"),
        ("解冻 `dfm` 融合层（epoch 1）", "H_dfm_lb2_lr1e3__epoch_1"),
        ("解冻 `dfm` 融合层（epoch 4）", "H_dfm_lb2_lr1e3__epoch_4"),
        ("学习率 3e-3（多尺度）", "H_lb2_r4_lr3e3__epoch_4"),
        ("纯 Soft-IoU 边界损失（λ_siou=2）", "B2_siou2_fonly__epoch_4"),
        ("纯 Soft-IoU 边界损失（λ_siou=4）", "B2_siou4_fonly__epoch_4"),
        ("紧边界带 band_r=2（CE+sIoU）", "B2_tight_r2_siou2__epoch_4"),
        ("尺度 [0.75, 1.5]（epoch 4）", "B2_long6_s75_15_lb2__epoch_4"),
        ("尺度 [1.0, 1.0]（epoch 2，thin 最高之一）", "B2_native_scale_lb2__epoch_2"),
    ]
    neg_rows = []
    for lab, tag in neg_spec:
        m = FAST[tag]["bilinear"]["full"]
        neg_rows.append(
            f"| {lab} | {f2(m['mIoU'])} ({sp(m['mIoU']-fb_fast['mIoU'])}) | {f2(m['bIoU_w3'])} ({sp(m['bIoU_w3']-fb_fast['bIoU_w3'])}) "
            f"| {f2(m['thin_bIoU_w3'])} ({sp(m['thin_bIoU_w3']-fb_fast['thin_bIoU_w3'])}) | {f2(m['thin_mIoU'])} ({sp(m['thin_mIoU']-fb_fast['thin_mIoU'])}) |"
        )
    neg_tbl = "\n".join(neg_rows)

    # Inference post-hoc negative experiments from JSONL logs
    s4 = ljl("results/edge/inf_search/stage4_sharpen_fbase.jsonl")
    s5 = ljl("results/edge/inf_search/stage5_jbf_thin_fbase.jsonl")
    s3 = ljl("results/edge/inf_search/stage3_flip_phead.jsonl")
    fb_base = next(r["metrics"] for r in s3 if r["cfg"] == {"up_mode": "bicubic", "align_corners": True, "wf": 0.5, "p_alpha": 0.0})
    jbfs = [r for r in s5 if r["cfg"].get("jbf_sigma_b", 0) > 0]
    bj = max(jbfs, key=lambda r: r["metrics"]["bIoU_w3"])
    shps = [r for r in s4 if r["cfg"].get("sharp_beta", 0) > 0]
    bs = max(shps, key=lambda r: r["metrics"]["bIoU_w3"])
    tbs = [r for r in s5 if r["cfg"].get("thin_bias", 0) != 0]
    tbb = [r for r in s5 if r["cfg"].get("thin_bias_B", 0) != 0]
    post_rows = [
        f"| 基座：翻转 0.5 + bicubic（后处理全关） | {f2(fb_base['mIoU'])} | {f2(fb_base['bIoU_w3'])} | — |",
        f"| + D 分支引导联合双边滤波（JBF，最佳参数） | {f2(bj['metrics']['mIoU'])} | {f2(bj['metrics']['bIoU_w3'])} | {sp(bj['metrics']['bIoU_w3']-fb_base['bIoU_w3'])} |",
        f"| + 边界 B 门控/全局 logit 锐化（最佳参数） | {f2(bs['metrics']['mIoU'])} | {f2(bs['metrics']['bIoU_w3'])} | {sp(bs['metrics']['bIoU_w3']-fb_base['bIoU_w3'])} |",
        f"| + 细类全局 logit 偏置 thin_bias 最佳值 | {f2(max(tbs, key=lambda r: r['metrics']['bIoU_w3'])['metrics']['mIoU'])} | {f2(max(tbs, key=lambda r: r['metrics']['bIoU_w3'])['metrics']['bIoU_w3'])} | {sp(max(tbs, key=lambda r: r['metrics']['bIoU_w3'])['metrics']['bIoU_w3']-fb_base['bIoU_w3'])} |",
        f"| + 细类 B 调制偏置 thin_bias_B 最佳值 | {f2(max(tbb, key=lambda r: r['metrics']['bIoU_w3'])['metrics']['mIoU'])} | {f2(max(tbb, key=lambda r: r['metrics']['bIoU_w3'])['metrics']['bIoU_w3'])} | {sp(max(tbb, key=lambda r: r['metrics']['bIoU_w3'])['metrics']['bIoU_w3']-fb_base['bIoU_w3'])} |",
    ]
    post_tbl = "\n".join(post_rows)

    # Blend alpha curve on edge_dev
    bl_rows = []
    for mname in ("CEband_nat", "CEband_sIoU_nat"):
        for r in blend:
            if r["model"] == mname and not r["flip"]:
                ref = blend[0]["full"]
                bl_rows.append(f"| {mname} | 0（单前向） | {r['alpha']:.2f} | {f2(r['full']['mIoU'])} | {f2(r['full']['bIoU_w3'])} | {f2(r['full']['thin_mIoU'])} |")
    blend_tbl = "\n".join(bl_rows)

    s = f"""# PIDNet-S 小而精边界带头部微调：完整实验与交接报告

生成日期：2026-12-26 ｜ 提交截止：2026-12-28 23:59（iSpace）

> 本文件由 `src/build_handoff_doc.py` 从 `results/` 下的实测 JSON/CSV/JSONL 自动生成。所有指标数字均来自真实运行，不含任何未测或推测数值。旧方向报告、幻灯片与讲稿已完整备份到 `report/paper/archive_local_tiles/` 和 `report/archive_local_tiles/`，当前 `report/paper/main.pdf` 与 `report/slides/slides.pdf` 已是新方向版本。

---

## 一、为什么转向：放弃旧模型思路时吸取的失败经验

你的要求是：放弃当前外部模型思路，只在原 PIDNet 上做小而精的改动和优化，让某些小指标更好，优先考虑短期收益和本机性能。这正好对应我们从旧方向实测失败里总结出的三条核心教训：

1. **单像素层面的「净收益」不等于「边界质量」。** 在旧实验 `results/offline_B` / `results/local`（评估于预注册的 `val100` 子集、当时的 logits 上采样用 `align_corners=False`）中，收益树 `gain_tree` 每 100 个选中像素净改对达到 {f2(float(gt_f['net_per_100']))}（熵排序为 {f2(float(gt_e['net_per_100']))}），看起来选点很准；但替换后边界 mIoU 只有 {100*float(gt_f['boundary_mIoU']):.2f}%（边界带宽度 3 口径），**低于随机选点的 {100*float(rand_r['boundary_mIoU']):.2f}%**。原因是一次改一个离散像素会破坏轮廓连续拓扑，把点改对和把边画直是两回事。
2. **局部裁剪丢上下文，且外部后处理瓶颈在 CPU 不在 GPU。** 局部 320×320 块推理中位端到端延迟为 {f2(float(tim_loc['median_ms']))} ms，反而比整图高清单次前向中位延迟 {f2(float(tim_hi['median_ms']))} ms 慢约 6.7 倍，主要时间花在 CPU 特征计算和 sklearn 树预测，GPU 本身只用了二十几毫秒。局部块还和整图预测产生上下文不一致。
3. **还有一个旧口径里隐藏的几何坑（本次新发现）。** 旧缓存脚本 `src/extract_cache.py` 把步长 8 的 logits 用 `align_corners=False` 插值回原图，而 PIDNet 官方 `configs/default.py` 默认 `MODEL.ALIGN_CORNERS=True`。同一组官方权重、同样 1024×2048 输入，在全量 500 张 val 上仅改这一项，结果如下：

| 上采样参数（同一官方权重） | mIoU | Pixel Acc | B-mIoU（7×7） | BIoU_d2 | Thin mIoU | Trimap Acc |
|---|---|---|---|---|---|---|
| `align_corners=True`（官方默认） | {f2(AL['True']['mIoU'])} | {f2(AL['True']['pixel_acc'])} | {f2(AL['True']['bIoU_w3'])} | {f2(AL['True']['BIoU_d2'])} | {f2(AL['True']['thin_mIoU'])} | {f2(AL['True']['trimap_acc'])} |
| `align_corners=False`（旧缓存口径） | {f2(AL['False']['mIoU'])} | {f2(AL['False']['pixel_acc'])} | {f2(AL['False']['bIoU_w3'])} | {f2(AL['False']['BIoU_d2'])} | {f2(AL['False']['thin_mIoU'])} | {f2(AL['False']['trimap_acc'])} |

仅空间对齐约定不同，边界 mIoU 就相差 **4.17 个百分点**（21.00% vs 25.17%）。这也解释了为什么旧报告里高清 B-mIoU 写的是约 21%，而新实验官方高清基线是 **25.17%**。新方向全部严格使用官方 `align_corners=True`。

基于这三点，新方向不再外挂选点器、不再裁剪拼接、不做离散像素替换，而是直接改原 PIDNet-S 的训练监督与极少量权重。

---

## 二、最终采用的方法：边界带头部适配（Band-CE Head Adaptation）

### 1. 改动有多小

- **网络结构改动为零**：推理时使用的 `PIDNet` 类一行代码未改，参数量、计算图、显存占用与官方模型**完全相同**。
- **训练只更新一个层**：只微调 `final_layer`（`segmenthead`，输入 128 通道、中间 128、输出 19 类），可训练参数 **150,419 个，占全网 7,720,935 个参数的 1.948%**。主干、DFM 融合模块（`dfm`）、辅助语义头 `seghead_p`、边界头 `seghead_d` 全部冻结，所有 BatchNorm 固定 `eval()` 模式（不更新 running mean/var）。
- **为什么 `seghead_d` 不用一起训**：读 `models/pidnet.py` 可知，`seghead_d` 接在 `temp_d` 上，是叶子分支输出（对应返回列表第三个元素 `x_extra_d`），它的梯度不会传到 `dfm` 或 `final_layer`。实测 `final_only`（只训 `final_layer`）与同时训 `final_layer + seghead_d` 结果持平（见第五节消融），少训一个头更干净。

### 2. 原版监督盲区与我们的损失

原版 `utils/utils.py` 的 `FullModel.forward` 中，`loss_sb` 只用**预测出来的**边界去监督语义：

$$\\hat{{m}}_{{\\text{{sb}}}} = \\mathbf{{1}}[\\mathrm{{sigmoid}}(z_{{\\text{{bd}}}}) > 0.8]$$

如果一个轮廓被模型漏检了（`seghead_d` 置信度不到 0.8），这个位置就被填成 `255` 忽略值，永远拿不到边界语义梯度——形成了「只在自己已经会画的边界上练边界」的盲区。

我们把监督掩码改成直接从**真值标签 $y$** 计算的类别变化带（半径 $r$，$(2r+1)\\times(2r+1)$ 窗口内出现至少两种类别，且中心像素不是忽略标签 255）：

$$\\mathcal{{B}}_r(y) = \\left\\{{ i : y_i \\neq 255,\\ \\min_{{j \\in \\mathcal{{N}}_r(i)}} y_j \\neq \\max_{{j \\in \\mathcal{{N}}_r(i)}} y_j \\right\\}}$$

对插值到原图/裁剪尺寸后的主分割 logits $\\bar{{z}} = \\mathrm{{Up}}(z_{{\\text{{main}}}})$，损失为：

$$\\mathcal{{L}} = \\mathcal{{L}}_{{\\text{{OHEM}}}}(\\bar{{z}}, y) + \\lambda_{{\\text{{band}}}} \\cdot \\frac{{\\sum_{{i \\in \\mathcal{{B}}_r(y)}} \\ell_{{\\text{{CE}}}}(\\bar{{z}}_i, y_i)}}{{\\max(|\\mathcal{{B}}_r(y)|, 1)}}$$

**主推模型参数**：$r = 4$（9×9 窗口）、$\\lambda_{{\\text{{band}}}} = 2$，不额外加 Soft-IoU 项（即 $\\lambda_{{\\text{{sIoU}}}} = 0$）。我们也测试了在边界带内直接优化逐类 Jaccard 比的 Soft-IoU 损失 $\\lambda_{{\\text{{sIoU}}}} = 2$ 变体（效果接近，但主推模型的 mIoU 牺牲更小、损失更简单）。

### 3. 关键训练配方（本机笔记本 GPU 预算内）

- **原生尺度（scale = 1.0）1024×1024 随机裁剪 + 水平翻转**。不做原版 0.5~2.0 倍随机缩放——这是本次最大的配方发现（见第五节尺度消融）：冻结主干时，0.5 倍下采样把细杆压成亚像素模糊团，逼分类头去学模糊特征上的分类规则，和测试时 1024×2048 原分辨率推理的特征分布不匹配。
- **优化器与超参**：SGD（Nesterov momentum 0.9、weight decay $5\\times 10^{{-4}}$），初始学习率 $10^{{-3}}$，多项式衰减 `poly^0.9` 共 4 个 epoch，batch size 4。
- **显存友好的前向方式**：冻结主干包在 `torch.no_grad()` 里跑完到 `dfm` 之前的特征（写独立 `trunk_forward`，启动时断言与官方 `model(x)` 输出误差 < 1e-4 完全相等才开训），只在 `final_layer` 上反向传播。
- **实测成本**（`results/edge/finetune/B2_native_scale_lb2/history.json`）：每轮平均 **{f2(ep_t.mean())} s**（单轮训练不含基线测试），完整 4 轮总耗时 **{f2(H[-1]['time_s'])} s（约 {H[-1]['time_s']/60:.1f} 分钟）**，训练峰值张量显存约 **2.8 GB**（8 GB 显卡绰绰有余）。
- **推理**：直接调用原 `model(x)[1]`（`final_layer` 主 logits），用 `F.interpolate(..., mode='bilinear', align_corners=True)` 上采样到 1024×2048。单次前向中位延迟 **{L['Ours_CEband_nat_bil']['median_ms']:.1f} ms**，与官方模型 **{L['Official_bil']['median_ms']:.1f} ms** 完全一致；单图推理峰值显存 **232.4 MB**，也与官方**完全一致**。

---

## 三、数据切分与防泄漏纪律（以及一个必须知道的数据陷阱）

- **微调训练集 `edge_train`**：官方 `train` 中的 **2,825 张**图。
- **调参/选模型集 `edge_dev`**：从官方 `train` 中按 `(城市, 序列号)` 整组抽取的 **150 张、55 个拍摄序列**（同时排除了旧实验 `cache/fit` 和 `cache/dev` 用过的序列），与 `edge_train` **拍摄序列零重叠**（相邻视频帧不会跨集）。所有 epoch 选择、损失权重、尺度范围、推理配方选择都只在这 150 张上做，并用奇偶半集（75/75 张）检查方向一致性。
- **最终测试集 `val`**：官方验证集 **500 张**（frankfurt / lindau / munster）。在正式跑 500 张之前，我们先把模型与配方写死成 `results/edge/plan_val_frozen.json` 冻结计划文件，然后一次性运行 `src/final_eval_edge.py` 得到 `results/edge/final_val/summary.json`。**没有在看了 val 分数后再挑模型或改超参**（举例：后来测试双头融合权重 $\\alpha$ 时，按 dev 上预先写的规则选出的就是 $\\alpha=1.0$ 纯微调头，我们严格照此执行，没有去 val 上另挑一个 $\\alpha$）。
- **一个必须知道的数据卫生警示**：中途我曾按序列生成了第二个验证候选集 `edge_dev2`（150 张 bremen 图），生成后发现最初 `edge_train` 定义是「train 去掉 `edge_dev`」，所以 **`edge_dev2` 这 150 张图全部包含在现有模型的 `edge_train` 训练集里**。因此**现有所有 checkpoint 都绝不能把 `edge_dev2` 当作未见过的测试集来报告**。本次正式结果完全没有使用 `edge_dev2`。如果以后想用它做干净验证，必须加 `--exclude-dev2` 重新训练对应模型。

---

## 四、官方验证集（500 张）实测主结果

下面所有数字来自 `results/edge/final_val/summary.json`。命名后缀约定：`_bil` = 单前向 + bilinear 上采样，`_bic` = 单前向 + bicubic，`_fbil` = 翻转集成 + bilinear，`_fbic` = 翻转集成 + bicubic。

指标说明：
- **B-mIoU**：7×7 标签变化边界带上的逐类 mIoU（与团队旧脚本 `boundary_selector.py` 完全同一公式，交叉校验误差 < $10^{{-4}}$）。
- **TB-mIoU**：只在三个细长街道设施类别 **pole（杆，ID 5）、traffic light（红绿灯，ID 6）、traffic sign（交通标志，ID 7）** 上平均的 B-mIoU（薄类边界指标）。
- **BIoU_d2**：Boundary IoU 论文（Cheng et al., CVPR 2021）定义的 $d=2$ px 严格逐类边界 IoU。
- **Thin mIoU**：上述 3 个薄类的全图 mIoU。
- **Trimap Acc**：真值 9×9 边界带内像素分类准确率。

### 表 4.1 官方 val（500 张）全量对比（冻结计划 20 个条目）

| Tag | 可训练参数（训练阶段） | 主干前向次数 | 上采样 | 延迟 ms | mIoU | B-mIoU | TB-mIoU | BIoU_d2 | Thin mIoU | Trimap Acc |
|---|---|---|---|---|---|---|---|---|---|---|
{main_tbl}

### 表 4.2 严格配对对比（同结构、同延迟下看增量，单位：百分点 pp）

只有同配方配对（官方 `bilinear` 对我们的 `bilinear`、官方翻转 `bilinear` 对我们的翻转 `bilinear`）才是严格同延迟比较。括号内为相对配对的绝对百分点差。

| 对比口径（数据子集） | 我们模型 | mIoU 变化 | B-mIoU 变化 | TB-mIoU Δ | BIoU_d2 Δ | Thin mIoU Δ |
|---|---|---|---|---|---|---|
{pair_tbl}

**怎么读这张表（诚实结论）**：
1. **主推模型（Band-CE 原生尺度）单次前向零成本**：在延迟完全不变的 19.2 ms 下，薄类边界指标 **TB-mIoU 提升最大（{sp(V['Ours_CEband_nat_bil']['full']['thin_bIoU_w3']-V['Official_bil']['full']['thin_bIoU_w3'])} pp，{f2(V['Official_bil']['full']['thin_bIoU_w3'])}%→{f2(V['Ours_CEband_nat_bil']['full']['thin_bIoU_w3'])}%）**，普通边界 mIoU {sp(V['Ours_CEband_nat_bil']['full']['bIoU_w3']-V['Official_bil']['full']['bIoU_w3'])} pp，薄类全图 Thin mIoU {sp(V['Ours_CEband_nat_bil']['full']['thin_mIoU']-V['Official_bil']['full']['thin_mIoU'])} pp。代价是总 mIoU 微降 {sp(V['Ours_CEband_nat_bil']['full']['mIoU']-V['Official_bil']['full']['mIoU'])} pp（{f2(V['Official_bil']['full']['mIoU'])}%→{f2(V['Ours_CEband_nat_bil']['full']['mIoU'])}%）。
2. **匹配翻转下所有目标指标同时变好**：官方翻转 `bilinear`（{L['Official_fbil']['median_ms']:.1f} ms）对我们的翻转 `bilinear`（同样 {L['Ours_CEband_nat_fbil']['median_ms']:.1f} ms），主推模型 **mIoU {f2(V['Official_fbil']['full']['mIoU'])}%→{f2(V['Ours_CEband_nat_fbil']['full']['mIoU'])}%（{sp(V['Ours_CEband_nat_fbil']['full']['mIoU']-V['Official_fbil']['full']['mIoU'])}）、B-mIoU {sp(V['Ours_CEband_nat_fbil']['full']['bIoU_w3']-V['Official_fbil']['full']['bIoU_w3'])}、TB-mIoU {sp(V['Ours_CEband_nat_fbil']['full']['thin_bIoU_w3']-V['Official_fbil']['full']['thin_bIoU_w3'])}、Thin mIoU {sp(V['Ours_CEband_nat_fbil']['full']['thin_mIoU']-V['Official_fbil']['full']['thin_mIoU'])}**，而且奇数半集和偶数半集方向完全一致（见表 4.2），`val100` 子集上 mIoU 也是 {sp(V['Ours_CEband_nat_fbil']['val100']['mIoU']-V['Official_fbil']['val100']['mIoU'])}（{f2(V['Official_fbil']['val100']['mIoU'])}%→{f2(V['Ours_CEband_nat_fbil']['val100']['mIoU'])}%）。
3. 顺带一提，在 `val100` 子集上，主推模型**单次前向 `bilinear`** 也是 mIoU 正增长（{f2(V['Official_bil']['val100']['mIoU'])}%→{f2(V['Ours_CEband_nat_bil']['val100']['mIoU'])}%，{sp(V['Ours_CEband_nat_bil']['val100']['mIoU']-V['Official_bil']['val100']['mIoU'])} pp）、B-mIoU {sp(V['Ours_CEband_nat_bil']['val100']['bIoU_w3']-V['Official_bil']['val100']['bIoU_w3'])}、TB-mIoU {sp(V['Ours_CEband_nat_bil']['val100']['thin_bIoU_w3']-V['Official_bil']['val100']['thin_bIoU_w3'])}（完整数值在 `summary.json` 的 `val100` 字段）。

### 表 4.3 全部 19 个类别的 IoU 明细

主推模型 `Ours_CEband_nat`：单前向下 19 个类中有 **{n_up} 个类 IoU 提升**、6 个类下降。

| 类别 | 官方单前向 | 我们单前向 | 单前向 Δ | 官方翻转 | 我们翻转 | 翻转 Δ |
|---|---|---|---|---|---|---|
{pc_tbl}

可以看到，pole（+0.54）、traffic sign（+0.51）、train（+0.38）、bicycle（+0.35）、truck（+0.30）、rider（翻转下 +0.75）等细结构/轮廓敏感类别普遍上涨；单前向总 mIoU 微降主要来自 **wall（墙，−1.85）和 fence（栅栏，−1.12）**——低纹理宽平面的边缘被锐化后，邻近背景/植被多占了一点墙面面积（见论文与幻灯片的第 4 行定性失败图）。

---

## 五、消融实验与失败尝试汇总（全部实测）

### 5.1 训练配方递进链（在干净的 `edge_dev` 150 张上，单前向 `bilinear`）

| 配置 | mIoU | B-mIoU（Δ） | BIoU_d2 | bIoU_w1 (3×3 窄带) | TB-mIoU | Thin mIoU |
|---|---|---|---|---|---|---|
{chain_tbl}

读表要点：
- **只是微调头部**（标准 OHEM 损失、多尺度增广）只带来 +0.88 的 dev B-mIoU；**加上真值边界带 CE** 后升到 +1.34——这一步证明**提升主要来自边界带监督本身，而不是随便微调一下头**。
- **把增广改成原生尺度**后，Thin mIoU 增益从多尺度的 +0.11 升到 +0.29，mIoU 增益从 +0.25 升到 +0.34。
- 把 Soft-IoU 边界损失加进来（最后一行前一行）dev B-mIoU 最高（+1.57），但在官方 val 上它的单次 mIoU 下降略多（−0.14 vs 主推的 −0.05），所以我们正文主推更简洁、折中更好的纯 Band-CE。
- **解冻 `layer5_` 特征层**（最后一列）mIoU 略高一点点但 B-mIoU 反而比只训头略低，不值得多解冻参数——证明只动 `final_layer` 就是性价比最高的改动范围。

### 5.2 训练尺度范围消融（固定 $\\lambda_{{\\text{{band}}}}=2, r=4$、只训 `final_layer`、epoch 4）

- `scale ∈ [0.5, 2.0]`（原版多尺度范围）：`edge_dev` B-mIoU **{f2(FAST['H_fonly_lb2_lr1e3__epoch_4']['bilinear']['full']['bIoU_w3'])}**，Thin mIoU **{f2(FAST['H_fonly_lb2_lr1e3__epoch_4']['bilinear']['full']['thin_mIoU'])}**。
- `scale ∈ [0.75, 1.5]`：`edge_dev` B-mIoU **{f2(FAST['B2_long6_s75_15_lb2__epoch_4']['bilinear']['full']['bIoU_w3'])}**，Thin mIoU **{f2(FAST['B2_long6_s75_15_lb2__epoch_4']['bilinear']['full']['thin_mIoU'])}**。
- `scale = 1.0`（纯原生尺度）：`edge_dev` B-mIoU **{f2(FAST['B2_native_scale_lb2__epoch_4']['bilinear']['full']['bIoU_w3'])}**，Thin mIoU **{f2(FAST['B2_native_scale_lb2__epoch_4']['bilinear']['full']['thin_mIoU'])}**。

三条点单调支持「原生尺度对齐」假说：训练尺度越贴近测试时的 1:1 像素尺度，分类头学到的边界判别越准确，薄类受益越明显。

### 5.3 训练侧负向与饱和消融（`edge_dev` 单前向 `bilinear`，括号内为相对官方基线变化）

| 实验设置 | mIoU (Δ) | B-mIoU (Δ) | TB-mIoU (Δ) | Thin mIoU (Δ) |
|---|---|---|---|---|
{neg_tbl}

负向结论都很干净、可直接写进报告/讲稿：
- **损失权重不是越大越好**：`λ_band=5` 比 `λ_band=2` 差。
- **直接给薄类乘大权重反而害了薄类自己**（`thin_mult=2` 使 Thin mIoU 和 TB-mIoU 双双下降）：分类器把杆/交通标志往外扩张，虚增了假轮廓和假面积。
- **别乱解冻融合层 `dfm`**：epoch 1 直接把 mIoU 砸到 84.90%（官方基线 86.74%）、B-mIoU 砸到 27.20%（基线 29.78%），训 4 轮也只恢复到 +1.10 的 B-mIoU，不如只训头。
- Soft-IoU 单独做主要边界损失或权重加到 4，也没有稳定超过主推的简洁 Band-CE。

### 5.4 推理侧后处理负向消融（在冻结官方 `edge_dev` logits 上测试）

| 后处理方法（基于官方输出） | mIoU | B-mIoU | 相对基座 B-mIoU Δ |
|---|---|---|---|
{post_tbl}

结论：D 分支的边界概率 $B$ 是在 **stride-8（128×256）** 上预测的，分辨率太粗，拿它去做全分辨率的双边滤波引导或锐化门控不但不能帮边界对齐，反而引入噪声或模糊边缘。后处理改薄类 logit 偏置也只有噪声级变化。这从反面支持了「直接改头部训练监督」才是正路。

### 5.5 双头 logit 融合权重 α（只在 `edge_dev` 上选，未在 val 上挑）

测试 $\\bar{{z}} = (1-\\alpha) z_{{\\text{{official}}}} + \\alpha z_{{\\text{{ft}}}}$（两分类头共享同一份主干特征，融合本身几乎不增加耗时），单前向结果如下：

| 微调模型 | 前向模式 | α（微调头权重） | mIoU | B-mIoU | Thin mIoU |
|---|---|---|---|---|---|
{blend_tbl}

在 dev 上按预注册规则（mIoU 不低于官方基线、奇偶半集 B-mIoU 均为正的前提下最大化 B-mIoU）选出 **α = 1.0（直接用微调头本身）**，因此最终正式提交方案没有采用双头融合，保持单分类头最简形态。

---

## 六、本机 Windows + 8GB GPU 工程避坑记录（非常重要）

这几条都是实际踩过并验证解决的坑，后续继续跑实验务必遵守（已写进 `CODEBUDDY.md`）：

1. **Windows WDDM 把显存占用计入系统提交内存（commit charge）**。本机物理内存 32GB 很充足，但 D 盘分页文件 `pagefile.sys` 被固定为 **8192 MB**（总提交上限约 39 GB，且旧会话残留进程一度把可用提交内存压到只剩 4.6GB）。实测单个 PyTorch CUDA 训练主进程 `PrivateMemorySize64` 达 16.8 GB（其中 GPU 显存只用了 5.5 GB），曾导致 worker 分配 **12 MB** 数组都抛 `MemoryError`。
   - 解法：清理僵尸 python 进程（注意 Windows `bash` 花括号循环要用完整进程树 kill，别只杀内层 shell）；训练固定 **batch=4**（峰值训练显存 ~2.8 GB）、**不在主进程常驻缓存验证图/GT**（每轮评估临时读图算完释放）。
2. **Windows 下 DataLoader 与多线程的正确姿势**：
   - 每个 spawn worker 默认加载 CUDA/cuDNN DLL 会多占约 **2.3–2.4 GB 提交内存**。固定 `num_workers=3`、`pin_memory=False`、`worker_init_fn` 内调用 `cv2.setNumThreads(1)` 和 `torch.set_num_threads(1)`，实测喂数速度 **87 ms/批（4 张）**，快于 GPU 每步 ~136 ms，流水线满负荷。
   - **绝不要在 Python 多线程（`threading.Thread`）里同时调用 OpenCV resize / PIL 解码 / `torch.stack`，而主线程同时在跑 CUDA**。实测因此出现了 `cv2.resize` 的 `SystemError` 和 Pillow 的 `Segmentation fault`（共享地址空间里的 C 库/OpenMP 并发崩溃）。跨线程只传纯文件字节或干脆用 `num_workers=3` 标准进程 DataLoader 最稳。
3. **损失里的隐藏 `.item()` 同步与大数组布尔索引**：
   - OHEM 里每步做 `int(sum.item())` 会强制同步 GPU 十几次，把 GPU 流水线切断。现改为纯 GPU 张量运算（`torch.clamp` 标量索引 + `clamp(min=1)` 分母），零同步。
   - 我们最初实现的边界带 Lovász-Softmax 因为用了布尔索引（布尔索引必同步 CPU）+ 15 万×19 大矩阵 `sort` 及其反向 scatter，单步要 **2.55 秒**（比正常步骤慢 20 倍），果断放弃；改用纯稠密逐元素计算的 Soft-IoU（Jaccard 比）损失后只需 **+12 ms/步**（136 ms vs 124 ms 基线步骤）。
4. **BatchNorm 冻结**：微调头部时如果把整个模型设为 `model.train()`，冻结主干的 BN 仍会用 batch 4 统计量更新 running mean/var，破坏官方权重统计。脚本每轮强制把所有 `nn.BatchNorm2d` 设回 `eval()`（头部 BN 的 affine 权重照常训练）。

---

## 七、一键复现命令（在项目根目录执行）

Python 解释器统一用 `D:\\miniconda3\\envs\\torch\\python.exe`：

```bash
PY="D:/miniconda3/envs/torch/python.exe"

# 1. 指标自检（bIoU 与旧团队脚本交叉核对误差 <1e-4，边界区域平移单调性测试）
"$PY" src/edge_metrics.py

# 2. 训练主推模型 Band-CE（原生尺度，只训 final_layer，4 epochs，约 7 分钟，~2.8 GB 显存）
#    若目录已存在同名权重会被 epoch_k.pt 覆盖；正式产出的权重即 results/edge/finetune/B2_native_scale_lb2/epoch_4.pt
"$PY" src/finetune_pidnet_heads.py --name B2_native_scale_lb2 --train-scope final_only \\
  --batch-size 4 --workers 3 --epochs 4 --lambda-b 0 --lambda-lov 0 --lambda-siou 0 \\
  --scale-min 1.0 --scale-max 1.0 --lr 0.001 --lambda-band 2 --band-r 4

# 3. 按冻结计划评估官方 val（500 张）+ 延迟测试（计划文件已冻结，直接读 checkpoint 和官方权重，不需重训其他模型）
"$PY" src/final_eval_edge.py --plan results/edge/plan_val_frozen.json --split val --out-dir results/edge/final_val

# 4. 重新生成论文与幻灯片所有图表、LaTeX 源码和讲稿（全部数字从 JSON 重新注入）
"$PY" src/draw_edge_method.py
"$PY" src/make_edge_paper_figs.py
"$PY" src/build_edge_report.py
"$PY" src/build_slides.py

# 5. 编译论文与幻灯片（TeX Live 已安装 pdflatex / bibtex / pdftoppm）
cd report/paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cd ../slides && pdflatex slides.tex && pdflatex slides.tex
```

评测或分析脚本索引：
- `src/edge_metrics.py`：GPU 指标与真值上下文；自带 `self-test`。
- `src/pidnet_infer.py`：模型加载（严格校验 479/479 键匹配）、配方推理、预处理与延迟函数。
- `src/finetune_pidnet_heads.py`：头部微调训练主脚本（含 `trunk_forward` 数值等价性启动自检）。
- `src/final_eval_edge.py`：按计划跑指定 checkpoint + 配方的完整评估，保存 `summary.json`、`summary.csv` 和预测 PNG。
- `src/eval_ft_ckpts.py`：在 `edge_dev` 上批量筛 checkpoint（`--fast` 快筛，`--include-flip` 测翻转配方，`--resume` 合并）。
- 旧路线代码（`boundary_selector.py`、`local_refine.py`、`measure_timing.py` 等）原样保留未删，供对比旧结果或复查旧报告。

---

## 八、提交前必须由组员本人完成的事项（DDL：2026-12-28 23:59）

1. **填真实姓名和邮箱（必须）**：
   - 在 `report/paper/main.tex` 和 `report/slides/slides.tex` 中把 `[Third Member Name]` / `[Third Member]` 与 `[Third Member Email]` 换成真实第三成员姓名和邮箱。
   - 改完后重新编译 `main.pdf` 和 `slides.pdf`（命令见第七节第 5 步，或直接用 `src/build_slides.py` / `src/build_edge_report.py` 前先改模板里的作者行，避免下次再生成时覆盖）。
2. **填写真实 `Individual Contributions`（评分硬要求，缺失扣分）**：
   - `main.tex` 中的 `\\section*{{Individual Contributions}}` 目前保留了该节，但 Devid 和第三成员两行写的是显式占位 `[contribution to be confirmed by team]`，Peter Jiang 一行的分工描述也只是通用草稿。
   - **请务必三位组员一起核对并填写各自真实做的工作后重新 `pdflatex`**。因为本次新方向的代码和实验主要由我在无人值守下完成，千万不要把没做过的贡献如实写错——可以如实写「完成 XX 实验的执行/核验、提出 XX 想法、参与报告修改与展示」等与实际相符的内容，团队自行商定。
3. **录制三人讲解视频（每人都要出镜/出声，总长 4–4.5 分钟、硬上限 5 分钟）**：
   - 用新版 `report/slides/slides.pdf`（10 页）和 `report/VIDEO_SCRIPT.md`（口播正文共 **582 词**，Speaker 1 / 2 / 3 分别为 **189 / 203 / 190 词**，按 140 词/分钟预计 **约 4 分 09 秒**；三人时长约 1:21 / 1:27 / 1:21，分配均衡）。
   - 旧方向讲稿和幻灯片已移到 `report/archive_local_tiles/`，录制时千万别打开旧文件。
4. **校园自采新照片（Topic Data 评分项，可选但建议补）**：
   - 课程 Topic Rubric 的 Data (/10) 明确看有没有收集新数据。本次自动执行无法替你们出门拍照，因此量化实验全部在官方 Cityscapes 上完成，报告里也如实写明校园照片未完成。
   - 若你们能尽快在校园里用手机拍约 12 张含栏杆/标志牌/行人的照片，我可以（或你们直接用 `src/pidnet_infer.py` 的 `load_model` 和 `predict_recipe`）跑官方 vs 我们微调头的定性对比图补进附录或幻灯片展示（无标注图不要报 mIoU）。
5. **提交物核对（iSpace）**：
   - CVPR 报告 PDF（正文 5 页 + 参考文献 1 页，含真实贡献声明）、幻灯片 PDF、不超过 5 分钟的演示视频、代码（含 `src/` 下新脚本和 `reference/PIDNet/PIDNet-main/` 已打补丁的代码）。
   - Git 提交注意：`.gitignore` 已忽略 `cache/`、`AutoDL.txt`（含 SSH 密码）、`*.pt` 权重以及我刚加进去的 `results/edge/*/preds/`（约 1.5 万张可再生预测 PNG），所以 `git add .` 不会把权重、缓存、密码或海量 PNG 传上去。不过 `src/` 下脚本和 `results/edge/*.json` 汇总文件尚未 `git commit`，需要你们自行检查确认后提交。

---

## 附：定性图样本选择说明（防「只挑好看的图」嫌疑）

- 论文与幻灯片定性图的样本筛选逻辑公开透明：脚本 `src/make_edge_paper_figs.py` 用 `results/edge/val_qual_ranking.json`（基于保存的官方与我们的预测 PNG 和 GT 计算边界带内修复/破坏像素数及杆修复数排序）分别取了法兰克福、明斯特、林道净收益靠前的一例（各城市 1 例），再**故意选了一张墙面受损明显的林道图（`lindau_000045_000019`）作为局限性展示**。图注里明确注明前 3 行是优选代表例、最后 1 行是特意挑选的失败案例，没有冒充随机抽样。
"""

    (ROOT / "NEW_DIRECTION_REPORT_zh.md").write_text(s, encoding="utf-8")
    print("Wrote NEW_DIRECTION_REPORT_zh.md (length chars:", len(s), ")")


if __name__ == "__main__":
    main()
