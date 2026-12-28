# EdgeGain
## Which Pixels Are Worth Refining?

**Group 8 · Deep Learning for Computer Vision**

[Final paper](report/EdgeGain.pdf) · [Slides](demo/group8_demo_ppt.pptx) · [Validation results](output/val500/summary.csv) · [Data sources](data/README.md)

### Repository access

The [EdgeGain repository](https://github.com/jytpeterjiang/DLCV_Project) will become public at **00:00 on December 29, 2026 (Beijing time, UTC+8)**.

The [`main`](https://github.com/jytpeterjiang/DLCV_Project/tree/main) and [`submission`](https://github.com/jytpeterjiang/DLCV_Project/tree/submission) branches contain identical copies of the current submission. For the full experiment history, see the [`oyc`](https://github.com/jytpeterjiang/DLCV_Project/tree/oyc) branch.

EdgeGain estimates when a second classification will fix a segmentation error. We first adapt the final PIDNet-S classifier with extra supervision on annotated boundaries. For each image, we rank pixels by uncertainty multiplied by one plus the predicted boundary probability. A regression tree ensemble scores the best 8,192 candidates. A shared residual MLP updates up to 2,048 pixels with positive predicted gain.

On 500 Cityscapes validation images, EdgeGain made **16,737 net boundary corrections**, compared with 3,266 for uncertainty sampling. Most of the boundary mIoU gain came from adapting the head. Point refinement added 0.034 percentage points over the adapted head and increased median runtime by about 92 ms per image.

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
| [data](data/README.md) | Cityscapes setup, label format and the [BNBU campus gallery](https://www.bnbu.edu.cn/campus_life/campus_photos.htm) |
| [model_weights](model_weights/README.md) | Official network, adapted head, point classifier and two gain regressors |
| [src](src) | Training, inference, evaluation, analysis and split lists |
| [output](output/README.md) | Original tables, image-level counts and training records |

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

### Paper and acknowledgments

To rebuild the paper, use XeLaTeX in [report/latex](report/latex) and run `xelatex main.tex` until cross-references settle. The bibliography is inline. The supplied PDF is the team's final version.

The PIDNet implementation is adapted from [PIDNet](https://github.com/XuJiacong/PIDNet) under the [MIT license](src/models/LICENSE). The original paper lists the authors, contributions and scientific references.
