# DLCV Final Project

DDL: 2026.12.28 23:59 [iSpace](https://ispace.bnbu.edu.cn/mod/assign/view.php?id=406995)

## oyc 分支 · Cityscapes 语义边缘精修实验

**[ASSD 与 Boundary F1 对照实验](results/oyc/rtx5090/runs/contours42/README.md)** · [逐类结果](results/oyc/rtx5090/runs/contours42/per_class.csv)

完整验证集上，B_full 与 D 分支保护平滑相对官方 PIDNet-S 的 BF1@3 分别提高 0.781 和 0.797 个百分点。两者的 ASSD 差值区间均跨零。

**[最后一轮实验建议 · 双种子、完整 500 张验证](results/oyc/last_semantics/README.md)** · [七组对照](results/oyc/last_semantics/val/summary.md)

本轮 Edge 加 D 分支保护平滑的边缘 mIoU 为 25.80195%，比本轮 Edge 提高 0.02528 个百分点。墙内错误率仍高于官方模型。

**[边界引导的残差式 Transformer 实验建议](results/oyc/res42/README.md)** · [E0–E5 验证结果](results/oyc/res42/val100/summary.csv)

完整方案比 Edge 高 0.00073 个边缘 mIoU 百分点，每图慢约 5 ms，建议保留 Edge。

**[三个 Transformer 方向首轮建议报告](results/oyc/pilot42/README.md)** · [12 组同图对照](results/oyc/pilot42/val100/summary.csv) · [复跑脚本](src/oyc/run_pilot.sh)

在同一批 100 张验证图上，高清边界微调的边缘 mIoU 最高，为 25.831%。自适应路由、点自注意力、交叉注意力均未超过各自对照。建议保留边界微调方案。

### 上轮实验

**[完整中文实验报告](results/oyc/README.md)** · [复现方法与代码](src/oyc/README.md) · [逐图统计](results/oyc/val100/per_image.csv) · [逐块统计](results/oyc/val100/tiles.csv)

本轮用 RTX 5090 分别比较了局部高清模型、边缘选点策略和分割头训练方法。下表数字均为边缘 mIoU。

| 实验 | 对照组 | 实验组 | 结果与代价 |
|---|---|---|---|
| [同位置局部精修 · 100 张](results/oyc/val100/summary.csv) | PIDNet-S 11.63% | SegFormer-B0 12.46% | 69 张改善。局部方案 135.61 ms，高清整图 PIDNet-S 57.37 ms、25.25% |
| [修正忽略标注后的离线选点 · 100 张](results/oyc/trees/val100/summary.csv) | 像素收益 13.92% | 联合收益 14.10% | 随机选点达 16.07%，仍需检查轮廓连续性 |
| [原生尺度分割头消融 · 500 张](results/oyc/heads/val.csv) | 普通微调 25.31% | 边界监督 25.77% | 全图 mIoU 下降 0.04 个百分点，推理结构不变 |

**结论**　就本次测试的局部模型而言，SegFormer-B0 改善了边缘精度，但没实现整图加速。若优先提高单次整图推理的边缘质量，建议保留边界监督微调。三组实验独立进行，没有训练双模型路由器。

---

## 1. Project Overview

Your project must investigate a scientific question. It is not enough to do a literature review, nor to directly reimplement a method without making any changes to it. A good project is one where you have scoped out a reasonable problem and demonstrated first experimental evidence that your proposal is viable.

## 2. Project Topic: Scene Segmentation

Scene segmentation, or pixel-wise dense labeling, is one of the key problems in computer vision. Specifically, one aims to give every pixel a label for images, which is more fine-grained than image-level recognition or object detection tasks. Existing dataset like ADE20K [1] has a large collection of carefully labeled natural scene images, with over 3000 classes. And there are also existing works on image segmentation tasks, one of the first is Fully Convolutional Neural Networks (FCN) [2]. In this project, we plan to take part of the annotations, say the most common 150 objects in the ADE20K dataset, to train our segmentation model. A good reference for state-of-the-art performance can be found on the Scene Parsing Challenge website, http://sceneparsing.csail.mit.edu/. We do not aim for the best performance, but we want the project to be exploratory where an original model can be proposed (e.g. instance segmentation, improving semantic edges, compress large models).

### References

- [1] B. Zhou, H. Zhao, X. Puig, S. Fidler, A. Barriuso, and A. Torralba, “Semantic understanding of scenes through the ade20k dataset,” arXiv preprint arXiv:1608.05442, 2016.
- [2] J. Long, E. Shelhamer, and T. Darrell, “Fully convolutional networks for semantic segmentation,” in Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2015, pp. 3431– 3440.

## 4. Project Report Requirements

The report should ideally be 5 pages in length (excluding references). We will deduct points for excessively and unnecessarily long reports (a well-written concise report is better than a long and wordy one!). Furthermore, you should write the report together but you must include a section that lists the individual contributions of each team member. We will apply a penalty if this section is missing. The report should be structured like a research paper, starting with an abstract, followed by sections for Introduction, Related Work, Methodology, Experimental Results, Discussion, Conclusion, and ending with references. Some of the sections can be combined if you want (specifically, Introduction/Motivation & Related Work as well as Results & Discussion). We recommend you write the report in the [CVPR format](https://github.com/cvpr-org/author-kit).

You should describe and evaluate what you did in your project, which may not necessarily be what you hoped to do originally. A small result described and evaluated well will earn more credit than an ambitious result where no aspect was done well. Be accurate in describing the problem you tried to solve. Explain in detail your approach, and specify any simplifications or assumptions you have made. Also demonstrate the limitations of your approach. When doesn’t it work? Why? What steps would you have taken had you continued working on it? Make sure to add references to all related work you reviewed or used.

## 5. Project Presentation Video

The presentation gives you a chance to provide us with a concise overview of the current state of your project and get us excited to read your report! The presentation should highlight the key contributions your project is making and the insights you've gained while tackling a new research problem. Due to time limits, you should aim for your presentation to last 4 - 4.5 min and it should not exceed 5 min. Each student in a team must present. You are expected to record your presentation with a video and submit it.

You will have to prepare your presentation slides and submit it.

Note: It is perfectly fine if you do not have all (or any) of your results ready. Make sure to describe the experiments you are planning on running and explain what you think your experiments will demonstrate.

## 6. New Data

You are expected to get extra image data from internet or take them by your own. These are treated as additional dataset to be processed, in addition to the existing dataset.

## 7. Project Grading Policy

The final project makes up 20% of the course grade.

### a) Report Grading Rubric (/100)

#### Abstract (/10)

- Provides a concise summary of the project and effectively highlights key insights/findings.

#### Introduction/Motivation & Related Work (/20)

- Is the problem described clearly? Why is the problem important (if you solved it, who would care)?
- How have people tackled this problem before and how is your project building upon and different from prior work?
- What is your goal: What are you going to check / test / validate / analyze / improve?

#### Methodology (/20)

- The hypothesis is stated clearly: what are you trying to show / investigate?
- The dataset is described clearly.
- The method is described clearly (preprocessing steps, the model etc.).
- Performance metrics are meaningful and clearly defined.

#### Experimental Results & Discussion (/25)

- Key findings and insights of the project are effectively demonstrated and discussed.
- Readers can understand the purpose of each experiment and how it relates to the research problem the project tackles.
- Discusses limitations of the proposed method and/or analysis.
- Discusses how the results and insights gained relate to and/or improve upon previous work.
- For 2-person teams, there are higher expectations for experimental results (i.e., baselines, ablations, etc.).

#### Figures (/5)

- If your project generated results that are visual or better to understand when plotted, you must have figures that show the results.
- If not, you must have at least one figure that illustrates the problem or the method that you are implementing to tackle the problem.
- Figures are clear.
- Captions are clear and tell the reader what to take away from the figure.

#### New Ideas & Contributions (/20)

- Does the project go beyond re-implementing an existing method and add something that has not been done before? This could involve a new analysis of the model, a change to the model, or a new application.
- The larger the team, the higher the expectation. For teams of 3, adding an ablation study / running a new analysis is sufficient. For teams of 4, we expect more, either analyzing the method along several different axes, or making & ablating a proposed change to the model.
- For model changes, we expect that changes to the model are clearly motivated with a hypothesis of what they will accomplish and an analyses that indicates whether the improvement materialized.

### b) Video Grading Rubric (/100)

Note: Since presentations are holistic, we won't assign percentages to the individual sub-points.

#### Clarity (/40)

- Was your video easy to follow? Was it clear to someone unfamiliar with the particulars of the project?
- Were your slides clear, concise, and well organized? Did they get the message across?
- Was your talk supported by meaningful visuals with a clear message? Were they easy to understand and legible?
- Did you articulate your thoughts effectively? Did you speak clearly and at a good pace to ensure others can follow your talk?
- Was the delivery of video well organized? Did you cover all your slides within the time limit without rushing through them?
- Was the coordination between joint speakers handled smoothly? Was the presentation divided up effectively and the presentation time well balanced between joint speakers?

#### Content (/60)

- Intro/Motivation & Related work: What are you trying to do? How is it done, and what are the limits of current practice?
- Methodology: What is your approach, how is it different from previous work, and why is it better?
- Results & Discussion: How did you evaluate your approach or conduct your analysis? Which experiments did you run to support your claims? What other experiments will you run and why? What are the limitations of your approach or analysis? (As mentioned above, not having your results ready for the presentation is perfectly fine. In that case, please make sure to discuss the experiments you will run and what you think they will demonstrate.)

### c) Topic Grading Rubric (/100)

#### Novelty (/40)

- Is it a novel question?
- Have you proposed a good solution?

#### Data (/10)

- Have you collected any new data?
- Have you did special data processing?

#### Complexity (/50)

- How complex is your network structure?
- Is the problem being solved difficult?

### d) Code Grading Rubric (/100)

#### Algorithm (/70)

- The algorithm is excellent for the problem to solve.
- The algorithm is described clearly.
- Algorithms are reproducible.
- Algorithms are innovative

#### Executable (/10)

- This program is executable.

#### Code Style (/10)

- A clear coding style should consistently be applied, greatly enhancing program readability

#### Comments (/10)

- Comments are appropriately added and explain the program very well.

## Project Resources

- Official PIDNet pretrained weights (ImageNet / Cityscapes / CamVid): [PIDNet_Models (Google Drive)](https://drive.google.com/drive/folders/0BySIOtxxULinfjlGdGFiT3NQVUdLVDBxWnhhTjB4VXNBRkFOa281WHlkektYY2VBcWVZb1k?resourcekey=0-w0JIXUekD-FCW-Rm1Z-HfQ&usp=sharing)
- Downloaded locally: `reference/PIDNet/PIDNet-main/pretrained_models/imagenet/PIDNet_S_ImageNet.pth.tar`, `reference/PIDNet/PIDNet-main/pretrained_models/cityscapes/PIDNet_S_Cityscapes_val.pt`
- CamVid dataset: [CamVid (Cambridge-Driving Labeled Video Database) on Kaggle](https://www.kaggle.com/datasets/carlolepelaars/camvid)
- Team docs: [Group Guide (PIDNet-S Semantic Edge Refinement & Local High-Res Inference)](<docs/cgh/PIDNet-S 边缘精修与局部高清推理｜组员指南.md>), [Three Extension Plans (A/B/C)](docs/oyc/PIDNet-S局部高清精修三种扩展方案.md), [Onboarding Guide](ONBOARDING.md)
- SegFormer-B0 Cityscapes weights (for extension A): [nvidia/segformer-b0-finetuned-cityscapes-1024-1024](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024)
- Paper draft & slides (current direction, boundary-band head adaptation inside PIDNet-S): [CVPR report PDF](report/paper/main.pdf) (5 body pages + 1 reference page, LaTeX source in `report/paper/`), [Slides PDF](report/slides/slides.pdf) (10 slides), [Speaker script](report/VIDEO_SCRIPT.md), [Full Chinese experiment & handoff report](NEW_DIRECTION_REPORT_zh.md)
- Previous direction (external expected-gain selector and local high-res tile refinement, archived): [old report](report/paper/archive_local_tiles/main.pdf), archived sources under `report/paper/archive_local_tiles/` and `report/archive_local_tiles/`
