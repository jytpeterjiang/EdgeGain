# EdgeGain
## Which Pixels Are Worth Refining?

**Group 8 · Deep Learning for Computer Vision**

[Final paper](report/EdgeGain.pdf) · [Slides](demo/group8_demo_ppt.pptx) · [Validation results](output/val500/summary.csv) · [Data sources](data/README.md)

EdgeGain estimates when a second classification will fix a segmentation error. We first adapt the final PIDNet-S classifier with extra supervision on annotated boundaries. For each image, we rank pixels by uncertainty multiplied by one plus the predicted boundary probability. A regression tree ensemble scores the best 8,192 candidates. A shared residual MLP updates up to 2,048 pixels with positive predicted gain.

On 500 Cityscapes validation images, EdgeGain made **16,737 net boundary corrections**, compared with 3,266 for uncertainty sampling. Most of the boundary mIoU gain came from adapting the head. Point refinement added 0.034 percentage points over the adapted head and increased median runtime by about 92 ms per image.

### Repository access

The [EdgeGain repository](https://github.com/jytpeterjiang/EdgeGain) will become public at **00:00 on December 29, 2026 (Beijing time, UTC+8)**.

The [`main`](https://github.com/jytpeterjiang/EdgeGain/tree/main) and [`submission`](https://github.com/jytpeterjiang/EdgeGain/tree/submission) branches contain identical copies of the current submission. For the full experiment history, see the [`oyc`](https://github.com/jytpeterjiang/EdgeGain/tree/oyc) branch.

### Reading the results

| Paper method | CSV row | Full mIoU (%) | Boundary mIoU (%) | Median ms |
| --- | --- | ---: | ---: | ---: |
| Official PIDNet-S | E0 | 78.758 | 25.169 | 66.55 |
| Adapted head | E1 | 78.711 | 25.766 | 65.48 |
| Uncertainty | E2_full | 78.712 | 25.772 | 68.81 |
| Gain only | G3_full | 78.716 | 25.777 | 156.48 |
| EdgeGain | B_full | 78.726 | 25.800 | 157.94 |

The three selectors share the final MLP. The archived rows E2, G3 and B refer to earlier experiments with smaller training sets. The published timing measurements used an RTX 5090.

| Directory | Contents |
| --- | --- |
| [report](report) | Six-page paper and editable [LaTeX source](report/latex/main.tex) with four figures |
| [demo](demo) | Presentation slides. The video is included in the submission ZIP only. |
| [data](data/README.md) | Cityscapes setup and [17 BNBU photo links](data/README.md#bnbu-campus-photographs) |
| [model_weights](model_weights/README.md) | Official network, adapted head, point classifier and two gain regressors |
| [src](src) | Training, inference, evaluation, analysis and split lists |
| [output](output/README.md) | Original tables, image-level counts and training records |

### Verify the archived results

Run this command from the submission root with Python 3.10 or later. It uses only the standard library and needs no GPU, network connection or dataset download.

```bash
python verify_results.py
```

The [verification script](verify_results.py) checks the five weight files and the sequence-disjoint training folds. It recomputes the main scores in Tables 1 and 2, the net boundary corrections in Figure 1 and the [campus results](output/campus.csv) in Section 5.3. Latency comes from the recorded image timings. The script reads saved counts and performs no inference.

A successful run ends with `PASS  Archived metrics agree with the summary tables.`

### Reproducing the experiments

The original setup used Linux, Python 3.12 and PyTorch 2.7.1 with CUDA 12.8. Run the commands below from the submission root on a CUDA machine.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the [validation images and labels](data/README.md) from the Cityscapes website or use `csDownload` from [cityscapesScripts](https://github.com/mcordts/cityscapesScripts). The default data root is `data/cityscapes`. To use an existing installation, set `CITYSCAPES` to its absolute path. The supplied weights are ready for the five Table 1 methods.

```bash
python src/evaluate.py
python src/analyze.py
python src/contours.py
```

Evaluation writes to `output/reproduced/val500`. Analysis pools class counts and uses 2,000 paired image resamples. The separate contour command writes `output/reproduced/contours.csv`. It uses the archived mask of shared image-class pairs for ASSD so the smoothing control need not be retrained. Set `EDGEGAIN_OUTPUT` to a fresh directory for each new evaluation.

### Training from the official checkpoint

Install both Cityscapes splits first. The following commands keep newly trained models separate from the supplied models. The official PIDNet-S checkpoint stays fixed. The first command trains matched OHEM and boundary-supervised heads. The second stage trains the temporary MLPs on four folds each, produces targets on their held-out sequences, fits both regressors and trains the final MLP on all 2,825 images.

```bash
export EDGEGAIN_OUTPUT="$PWD/output/reproduced/retrain"
export PID_WEIGHTS="$PWD/model_weights/PIDNet_S_Cityscapes_val.pt"
export WEIGHTS="$EDGEGAIN_OUTPUT/heads"
python src/train_heads.py --workers 8 --val --out "$WEIGHTS"
python src/train_points.py
export POINT_WEIGHTS="$EDGEGAIN_OUTPUT/training"
python src/evaluate.py
python src/analyze.py
```

Training uses seed 42. Checkpoints and latency may vary across hardware and software versions. The team retains the full experiment environment and intermediate files for follow-up requests.

### Additional experiments

The evaluation command covers the five Table 1 methods. The following comparisons use separate runs. The CSV files are included in the submission. The historical notes and code link to the experiment revision on GitHub.

| Paper section | Comparison | Results and code |
| --- | --- | --- |
| 4.2 | OHEM alone vs. OHEM with boundary supervision | [Matched heads](output/ablations/heads.csv) and [training code](src/train_heads.py) |
| 4.2 | Boundary weighting with the candidate pool held fixed | [Results](output/ablations/boundary_gain42_summary.csv) and [experiment notes](https://github.com/jytpeterjiang/EdgeGain/blob/5fb156707ae3122fea97f9091c49a53cc2856f6a/results/oyc/rtx5090/boundary_gain42.md) |
| 5.2 | Pointwise MLP, local self-attention and neighborhood aggregation | [Results](https://github.com/jytpeterjiang/EdgeGain/blob/5fb156707ae3122fea97f9091c49a53cc2856f6a/results/oyc/rtx5090/context42.md) and [context code](https://github.com/jytpeterjiang/EdgeGain/blob/5fb156707ae3122fea97f9091c49a53cc2856f6a/src/oyc/rtx5090/priority/local_context.py) |
| 5.2 | Boundary loss weights, PAPPM unfreezing and protected smoothing | [Two-seed results](https://github.com/jytpeterjiang/EdgeGain/blob/5fb156707ae3122fea97f9091c49a53cc2856f6a/results/oyc/last_semantics/README.md) and [experiment code](https://github.com/jytpeterjiang/EdgeGain/blob/5fb156707ae3122fea97f9091c49a53cc2856f6a/src/oyc/pid_final_check.py) |

The fixed-pool comparison isolates the effect of weighting boundary edits. The Gain only and EdgeGain rows of Table 1 differ in both the candidate pool and the target weights.

### Paper and acknowledgments

To rebuild the paper, use XeLaTeX in [report/latex](report/latex) and run `xelatex main.tex` until cross-references settle. The bibliography is inline. The supplied PDF is the team's final version.

The PIDNet implementation is adapted from [PIDNet](https://github.com/XuJiacong/PIDNet) under the [MIT license](src/models/LICENSE). The original paper lists the authors, contributions and scientific references.
