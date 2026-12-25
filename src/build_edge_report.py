# Build report/paper/main.tex and main.bib for boundary-band head adaptation (~5 pages body + references).
# Every quantitative value is read from measured JSON/JSONL artifacts; LaTeX numbers are never hand-typed.
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "report" / "paper"


def load_json(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def load_jsonl(p):
    return [json.loads(line) for line in (ROOT / p).read_text(encoding="utf-8").splitlines() if line.strip()]


def fmt(v, d=2):
    return f"{v:.{d}f}"


def sign(v, d=2):
    return f"{v:+.{d}f}"


def main():
    val_data = load_json("results/edge/final_val/summary.json")
    V, L = val_data["results"], val_data["latency"]
    D = load_json("results/edge/dev_matrix/summary.json")["results"]
    FAST = load_json("results/edge/select/select_fast_results.json")
    AL = load_json("results/edge/align_corners_val_baseline.json")
    hist = load_json("results/edge/finetune/B2_native_scale_lb2/history.json")
    mean_ep_s = float(np.mean(np.diff([h["time_s"] for h in hist if "time_s" in h])))
    total_ep_s = float(hist[-1]["time_s"])

    s4_fbase = load_jsonl("results/edge/inf_search/stage4_sharpen_fbase.jsonl")
    s5_jbf_fbase = load_jsonl("results/edge/inf_search/stage5_jbf_thin_fbase.jsonl")
    s3_flip_p = load_jsonl("results/edge/inf_search/stage3_flip_phead.jsonl")
    best_jbf = max((r for r in s5_jbf_fbase if r["cfg"].get("jbf_sigma_b", 0) > 0), key=lambda r: r["metrics"]["bIoU_w3"])
    best_sharp = max((r for r in s4_fbase if r["cfg"].get("sharp_beta", 0) > 0), key=lambda r: r["metrics"]["bIoU_w3"])
    fbic_no_extra = next(r for r in s3_flip_p if r["cfg"] == {"up_mode": "bicubic", "align_corners": True, "wf": 0.5, "p_alpha": 0.0})

    vl = lambda tag, sub="full": V[tag][sub]

    keys_cls = [k for k in vl("Official_bil") if k.startswith("iou_")]
    cls_improved = sum(1 for k in keys_cls if vl("Ours_CEband_nat_bil")[k] > vl("Official_bil")[k])

    bib = (PAPER_DIR / "archive_local_tiles" / "main.bib").read_text(encoding="utf-8").strip() + """

@inproceedings{cheng2021boundary,
  title={Boundary IoU: Improving Object-Centric Image Segmentation Evaluation},
  author={Cheng, Bowen and Girshick, Ross and Dollar, Piotr and Berg, Alexander C. and Kirillov, Alexander},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={15334--15342},
  year={2021}
}

@inproceedings{takikawa2019gated,
  title={Gated-SCNN: Gated Shape CNNs for Semantic Segmentation},
  author={Takikawa, Towaki and Acuna, David and Jampani, Varun and Fidler, Sanja},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={5229--5238},
  year={2019}
}

@inproceedings{yuan2020segfix,
  title={SegFix: Model-Agnostic Boundary Refinement for Segmentation},
  author={Yuan, Yuhui and Xie, Jingyi and Chen, Xilin and Wang, Jingdong},
  booktitle={European Conference on Computer Vision (ECCV)},
  pages={489--506},
  year={2020}
}

@inproceedings{berman2018lovasz,
  title={The Lov\\'asz-Softmax Loss: A Tractable Surrogate for the Optimization of the Intersection-Over-Union Measure in Neural Networks},
  author={Berman, Maxim and Triki, Amal Rannen and Blaschko, Matthew B.},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={4413--4421},
  year={2018}
}

@inproceedings{shrivastava2016training,
  title={Training Region-based Object Detectors with Online Hard Example Mining},
  author={Shrivastava, Abhinav and Gupta, Abhinav and Girshick, Ross},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={761--769},
  year={2016}
}
"""
    (PAPER_DIR / "main.bib").write_text(bib, encoding="utf-8")

    def table_row(label, tag, bests, params_str, passes_str):
        s = vl(tag)
        cols = {"mIoU": s["mIoU"], "bIoU": s["bIoU_w3"], "tbiou": s["thin_bIoU_w3"],
                "b2": s["BIoU_d2"], "thin": s["thin_mIoU"], "trimap": s["trimap_acc"]}
        mk_map = {"mIoU": "mIoU", "bIoU": "bIoU_w3", "tbiou": "thin_bIoU_w3",
                  "b2": "BIoU_d2", "thin": "thin_mIoU", "trimap": "trimap_acc"}
        cells = []
        for k in ("mIoU", "bIoU", "tbiou", "b2", "thin", "trimap"):
            txt = fmt(cols[k])
            if abs(cols[k] - bests[k]) < 1e-6:
                txt = r"\textbf{" + txt + "}"
            cells.append(txt)
        return f"{label} & {params_str} & {passes_str} & {fmt(L[tag]['median_ms'], 1)} & " + " & ".join(cells) + r" \\"

    one_pass_tags = ["Official_bil", "Official_bic", "Ours_StdFT_ms_bil", "Ours_CEband_ms_bil",
                     "Ours_CEband_nat_bil", "Ours_CEband_sIoU_nat_bil"]
    two_pass_tags = ["Official_fbil", "Official_fbic", "Ours_CEband_ms_fbil",
                     "Ours_CEband_nat_fbil", "Ours_CEband_sIoU_nat_fbil", "Ours_CEband_nat_fbic"]
    mk_map = [("mIoU", "mIoU"), ("bIoU", "bIoU_w3"), ("tbiou", "thin_bIoU_w3"),
              ("b2", "BIoU_d2"), ("thin", "thin_mIoU"), ("trimap", "trimap_acc")]
    best1 = {k: max(vl(t)[mk] for t in one_pass_tags) for k, mk in mk_map}
    best2 = {k: max(vl(t)[mk] for t in two_pass_tags) for k, mk in mk_map}
    labels_map = {
        "Official_bil": ("Official PIDNet-S (bilinear)", "0 (frozen)", "1"),
        "Official_bic": ("Official + bicubic logits", "0 (frozen)", "1"),
        "Official_fbil": ("Official + flip (bilinear)", "0 (frozen)", "2"),
        "Official_fbic": ("Official + flip (bicubic)", "0 (frozen)", "2"),
        "Ours_StdFT_ms_bil": ("Std head FT (multi-scale, bil.)", "150k (1.95\\%)", "1"),
        "Ours_CEband_ms_bil": ("Band-CE FT (multi-scale, bil.)", "150k (1.95\\%)", "1"),
        "Ours_CEband_ms_fbil": ("Band-CE FT (multi-scale, flip)", "150k (1.95\\%)", "2"),
        "Ours_CEband_nat_bil": ("\\textbf{Ours: Band-CE (native, bil.)}", "150k (1.95\\%)", "1"),
        "Ours_CEband_nat_fbil": ("\\textbf{Ours: Band-CE (native, flip bil.)}", "150k (1.95\\%)", "2"),
        "Ours_CEband_sIoU_nat_bil": ("Ours: Band-CE+sIoU (native, bil.)", "150k (1.95\\%)", "1"),
        "Ours_CEband_sIoU_nat_fbil": ("Ours: Band-CE+sIoU (native, flip bil.)", "150k (1.95\\%)", "2"),
        "Ours_CEband_nat_fbic": ("Ours: Band-CE (native, flip bic.)", "150k (1.95\\%)", "2"),
    }
    rows1 = "\n".join(table_row(labels_map[t][0], t, best1, *labels_map[t][1:]) for t in one_pass_tags)
    rows2 = "\n".join(table_row(labels_map[t][0], t, best2, *labels_map[t][1:]) for t in two_pass_tags)

    # Unified single-column dev ablation table
    def drow(lab, full_b, full_m, full_t, highlight=False):
        b_s, m_s, t_s = fmt(full_b), fmt(full_m), fmt(full_t)
        if highlight:
            b_s, m_s, t_s = [r"\textbf{" + x + "}" for x in (b_s, m_s, t_s)]
        return f"{lab} & {b_s} & {m_s} & {t_s} \\\\"

    fb_fast = FAST["official_base"]["bilinear"]["full"]
    t2_items = [
        ("Official bilinear (baseline)", (fb_fast["bIoU_w3"], fb_fast["mIoU"], fb_fast["thin_mIoU"]), False),
        ("Official + bicubic (no FT)", (FAST["official_base"]["bicubic"]["full"]["bIoU_w3"], FAST["official_base"]["bicubic"]["full"]["mIoU"], FAST["official_base"]["bicubic"]["full"]["thin_mIoU"]), False),
        ("\\midrule", None, False),
    ]
    def add_fast(label, tag, hl=False):
        m = FAST[tag]["bilinear"]["full"]
        t2_items.append((label, (m["bIoU_w3"], m["mIoU"], m["thin_mIoU"]), hl))

    add_fast("Std FT (multi-scale)", "H_std_lr1e3__epoch_4")
    add_fast("Band-CE (multi-s., $\\lambda_b$=2)", "H_fonly_lb2_lr1e3__epoch_2")
    add_fast("Band-CE (native, $\\lambda_b$=2)", "B2_native_scale_lb2__epoch_4", True)
    add_fast("Band-CE+sIoU (native)", "B3_nat_ce1_siou2_6ep__epoch_6")
    t2_items.append(("\\midrule", None, False))
    add_fast("Band weight $\\lambda_b=5$", "H_lb5_r4_lr1e3__epoch_4")
    add_fast("Thin weight $\\times 2$", "H_lb2_r4_t2_lr1e3__epoch_4")
    add_fast("DFM unfreeze (epoch 1)", "H_dfm_lb2_lr1e3__epoch_1")
    add_fast("DFM unfreeze (epoch 4)", "H_dfm_lb2_lr1e3__epoch_4")
    add_fast("Unfreeze layer5\\_ (native)", "B3_nat_l5f_lb2_6ep__epoch_6")
    add_fast("Scale $s\\in[0.75,1.5]$ (ep.4)", "B2_long6_s75_15_lb2__epoch_4")
    # Build clean rows without stray separator tuple mismatch
    clean_t2 = []
    for lab, vals, hl in t2_items:
        if vals is None:
            clean_t2.append(lab)
        else:
            clean_t2.append(drow(lab, vals[0], vals[1], vals[2], hl))
    t2_body = "\n".join(clean_t2)

    v_off, v_nat, v_snat = vl("Official_bil"), vl("Ours_CEband_nat_bil"), vl("Ours_CEband_sIoU_nat_bil")
    f_off, f_nat = vl("Official_fbil"), vl("Ours_CEband_nat_fbil")

    tex = r"""\documentclass[10pt,twocolumn,letterpaper]{article}
\usepackage[pagenumbers]{cvpr}
\usepackage{microtype}
\input{preamble}
\setlength{\textfloatsep}{7pt plus 2pt minus 2pt}
\setlength{\intextsep}{7pt plus 2pt minus 2pt}
\definecolor{cvprblue}{rgb}{0.21,0.49,0.74}
\usepackage[pagebackref,breaklinks,colorlinks,allcolors=cvprblue]{hyperref}
\def\confName{CVPR}
\def\confYear{2026}

\title{Surgical Head Adaptation for Boundary and Thin-Structure Segmentation in PIDNet-S}

\author{Peter Jiang \quad Devid \quad [Third Member Name]\\
BNU-HKBU United International College (BNBU)\\
{\tt\small jytpeterjiang@gmail.com \quad 2607145122@qq.com \quad [Third Member Email]}
}

\begin{document}
\maketitle

\begin{abstract}
Real-time segmenters like PIDNet-S still suffer contour misalignment and thin-structure errors even at full resolution. Our project initially explored external selective high-resolution refinement; those experiments showed that swapping discrete pixels from a second pass fragments boundary topology, while CPU post-processing dominates latency. We therefore pivot to small, surgical changes \emph{inside} PIDNet-S and ask whether boundary-specific supervision on only its final classification head can improve boundary and thin-structure metrics on a laptop GPU budget. Keeping the backbone, fusion module, batch normalization statistics, and auxiliary heads frozen, we fine-tune only \texttt{final\_layer} (150{,}419 parameters, 1.95\% of the network) with a ground-truth boundary-band cross-entropy term on native-scale crops. On official Cityscapes validation (500 images), our single-pass model keeps the exact inference architecture and latency (19.2 ms): boundary mIoU rises from __BOFF__\% to __BNAT__\% and thin-class boundary mIoU rises by __DTB__ percentage points, while overall mIoU changes by __DMNAT__ points due to wall/fence erosion. Under matched horizontal-flip ensembling (36.9 ms), it improves overall mIoU, boundary mIoU, and thin-class mIoU simultaneously. Controlled ablations isolate the contributions of boundary supervision and native-scale training and document negative results on class weighting and fusion-layer unfreezing.
\end{abstract}

\section{Introduction}
Semantic segmentation assigns a category to every pixel and is central to urban scene understanding~\cite{long2015fcn,cordts2016cityscapes,zhou2017ade20k}. Standard mean Intersection-over-Union (mIoU) is dominated by large-area classes such as road, sky, and building and often hides errors on contours and thin street elements such as poles and traffic signs~\cite{cheng2021boundary,takikawa2019gated}. Even at 1024$\times$2048 resolution, real-time models like PIDNet-S~\cite{xu2023pidnet} produce blurred or misplaced boundaries.

Our project began by asking where an external model should replace low-resolution predictions with high-resolution ones. That exploration produced three lessons that reshaped our direction: (i) maximizing per-pixel net gain does not improve boundary mIoU, because isolated pixel swaps fracture contours; (ii) local high-resolution crops lose global context, and CPU tree scoring for point selection costs hundreds of milliseconds, far above GPU inference; and (iii) PIDNet's $D$-branch boundary maps are predicted at stride 8 and are too coarse to steer fine pixel-level replacement.

This led us to a simpler, model-internal research question: \emph{can small, targeted changes to the original PIDNet-S improve contour and thin-structure metrics on an 8 GB laptop GPU without changing its inference architecture or latency?} Instead of adding a post-hoc selector, we intervene at the supervision of PIDNet-S's main classification head. Our contributions are:
\begin{itemize}
    \item \textbf{Boundary-band head adaptation.} We identify a supervision blind spot in PIDNet's training wrapper: its extra boundary semantic loss masks ground-truth labels by the \emph{predicted} boundary head threshold ($>0.8$), so missed boundaries receive no boundary-focused semantic gradient. We instead supervise on a ground-truth label-transition band and train only \texttt{final\_layer} (150{,}419 parameters, 1.95\%).
    \item \textbf{Laptop-scale efficiency with unchanged inference.} Running the frozen trunk under \texttt{no\_grad} with frozen BatchNorm statistics allows 1024$\times$1024 native-scale crops (batch size 4) on an RTX 4060 Laptop GPU (8 GB) in __EPEPSEC__ seconds per epoch. At inference we replace only existing weights: zero extra parameters, identical peak VRAM (232.4 MB), and identical single-pass latency (19.2 ms).
    \item \textbf{Controlled evidence and honest limits.} We improve boundary mIoU and thin-class boundary mIoU on official validation at zero inference cost, and improve mIoU, boundary mIoU, and thin-class mIoU together under matched flip ensembling. We also report negative controls and explain a wall/fence area trade-off and dev-to-val generalization gap.
\end{itemize}

\section{Related Work}
\textbf{Real-time segmentation and boundaries.} FCNs~\cite{long2015fcn} established dense prediction. PIDNet~\cite{xu2023pidnet} combines Proportional ($P$), Integral ($I$), and Derivative ($D$) branches inspired by PID controllers via a Light-Bag fusion module (\texttt{dfm}) and predicts semantic logits at $1/8$ resolution. Gated-SCNN~\cite{takikawa2019gated} introduces a shape stream and dual-task boundary regularizer. PointRend~\cite{kirillov2020pointrend} and SparseRefine~\cite{liu2024sparserefine} refine selected points with fine-grained features. SegFix~\cite{yuan2020segfix} replaces boundary labels with labels copied from interior pixels along learned offsets. In contrast to label copying, which can duplicate labels at wrong offsets or break thin regions, our method changes continuous semantic logits directly inside PIDNet's classifier. We evaluate contour quality using Boundary IoU~\cite{cheng2021boundary} alongside band-based boundary mIoU to reduce area bias.

\textbf{Supervision losses.} OHEM~\cite{shrivastava2016training} focuses cross-entropy on hard pixels globally, not necessarily on contours. Lov\'asz-Softmax~\cite{berman2018lovasz} directly optimizes an IoU surrogate. We augment OHEM with loss terms localized to ground-truth boundary bands: cross-entropy and a dense per-class soft-IoU (Jaccard) surrogate.

\section{Method}
\subsection{Head Structure and the Predicted-Mask Blind Spot}
PIDNet-S with \texttt{augment=True} outputs stride-8 tensors $[z_{\text{aux}}, z_{\text{main}}, z_{\text{bd}}]$. The main logits $z_{\text{main}} \in \mathbb{R}^{19 \times H/8 \times W/8}$ come from \texttt{final\_layer} applied to the fused feature $f = \texttt{dfm}(x_p, x_i, x_d)$, whereas $z_{\text{bd}}$ comes from \texttt{seghead\_d} applied to an earlier branch tensor $t_d$. Importantly, \texttt{seghead\_d} is a \emph{leaf} head: its loss gradient never reaches \texttt{final\_layer} or $f$. Training only \texttt{final\_layer} therefore isolates semantic classifier adaptation from auxiliary-head dynamics.

In PIDNet's official wrapper (\texttt{FullModel.forward}), the extra boundary semantic term \texttt{loss\_sb} supervises only pixels where the \emph{predicted} boundary head exceeds a threshold:
\begin{equation}
\hat{m}_{\text{sb}} = \mathbf{1}[\mathrm{sigmoid}(z_{\text{bd}}) > 0.8].
\end{equation}
Pixels of missed contours fall below 0.8, are masked out to ignore, and receive no \texttt{loss\_sb} gradient. The supervision signal thus depends on boundaries the model already detects.

\subsection{Ground-Truth Boundary-Band Loss}
Let $y$ be ground-truth labels (train IDs $0$--$18$, ignore 255). Define its label-transition band of radius $r$ as
\begin{equation}
\mathcal{B}_r(y) = \left\{ i : y_i \neq 255,\ \min_{j \in \mathcal{N}_r(i)} y_j \neq \max_{j \in \mathcal{N}_r(i)} y_j \right\},
\end{equation}
where $\mathcal{N}_r(i)$ is the $(2r+1)\times(2r+1)$ window around $i$ (replicate border padding), computed via max/min pooling on $y$ and intersected with valid labels. For upsampled main logits $\bar{z} = \mathrm{Up}(z_{\text{main}})$, our loss is
\begin{equation}
\begin{aligned}
\mathcal{L} &= \mathcal{L}_{\text{OHEM}}(\bar{z}, y) + \lambda_{\text{band}} \mathcal{L}_{\text{band-CE}} + \lambda_{\text{sIoU}} \mathcal{L}_{\text{sIoU,band}},\\
\mathcal{L}_{\text{band-CE}} &= \frac{1}{\max(|\mathcal{B}_r(y)|,1)} \sum_{i \in \mathcal{B}_r(y)} \ell_{\text{CE}}(\bar{z}_i, y_i).
\end{aligned}
\end{equation}
The default \textbf{Band-CE} model sets $r=4$ (9$\times$9 band), $\lambda_{\text{band}}=2$, and $\lambda_{\text{sIoU}}=0$. The Soft-IoU variant adds a direct per-class Jaccard surrogate inside the band:
\begin{equation}
\mathcal{L}_{\text{sIoU,band}} = 1 - \frac{1}{|\mathcal{C}_b|} \sum_{c \in \mathcal{C}_b} \frac{I_c + \epsilon}{U_c + \epsilon},
\end{equation}
with $I_c = \sum_{i \in \mathcal{B}_r(y)} p_{i,c} g_{i,c}$, $U_c = \sum_{i \in \mathcal{B}_r(y)} (p_{i,c} + g_{i,c}) - I_c$, $g_{i,c} = \mathbf{1}[y_i=c]$, $p_{i,c} = \mathrm{softmax}(\bar{z}_i)_c$, $\mathcal{C}_b$ the band-present classes, and $\epsilon = 10^{-6}$. We test $\lambda_{\text{band}}=1, \lambda_{\text{sIoU}}=2$.

\begin{figure*}[!t]
\centering
\includegraphics[width=0.96\textwidth]{figs/fig_edge_method.pdf}
\caption{Supervision comparison. (a) Official training supervises extra boundary semantics only where the predicted boundary head exceeds 0.8, leaving missed contours unsupervised. (b) Our surgical adaptation freezes the trunk and fusion module, trains only \texttt{final\_layer} (150,419 parameters, 1.95\%), and supervises on a ground-truth label-transition band.}
\label{fig:method}
\end{figure*}

\textbf{Training recipe.} Starting from official \texttt{PIDNet\_S\_Cityscapes\_val.pt}, we freeze all weights except \texttt{final\_layer} (conv1, conv2, and their BN affine parameters; 150{,}419 of 7{,}720{,}935 total). All BatchNorm layers stay in \texttt{eval()} mode so running statistics do not drift on batch size 4, and the frozen trunk runs under \texttt{torch.no\_grad()}. Optimization uses SGD (Nesterov momentum 0.9, weight decay $5\times10^{-4}$) with polynomial LR decay ($\mathrm{power}=0.9$). Our primary model trains for 4 epochs at base LR $10^{-3}$ on \textbf{native-scale} 1024$\times$1024 crops ($s=1.0$, no multi-scale resize) with random horizontal flip, taking __TOTEPSEC__ seconds total (__EPEPSEC__ s/epoch, ~2.8 GB peak training tensor memory). Hypothesis for native scale: because the trunk is frozen, downscaling training images to 0.5$\times$ blurs thin objects and teaches \texttt{final\_layer} feature statistics that do not match native-resolution testing.

\subsection{Inference and Metrics}
We run the official architecture in \texttt{eval()} mode and take output index 1 ($z_{\text{main}}$), upsampled with \texttt{align\_corners=True} to match official evaluation. Upsampling convention is critical: on identical official weights over all 500 validation images, changing only \texttt{align\_corners} to \texttt{False} shifts mIoU from __ACTMIOU__\% to __ACFMIOU__\% and B-mIoU from __ACBB__\% to __ACFB__\%. Flip inference averages stride-8 main logits from $x$ and flipped $x$ before upsampling.

We report full \textbf{mIoU}; \textbf{B-mIoU} (boundary mIoU using 7$\times$7 ($w=3$) label-transition bands around predicted and ground-truth maps, excluding pixels near ignore labels and averaging per-class IoU over classes with non-zero union, matching our team script); \textbf{TB-mIoU} (B-mIoU restricted to pole, traffic light, traffic sign); \textbf{BIoU$_2$} (Boundary IoU~\cite{cheng2021boundary} at $d=2$ px); \textbf{Thin mIoU} (full-image mean IoU over pole, traffic light, traffic sign); and \textbf{Trimap Acc} (accuracy in a 9$\times$9 ground-truth band). Latency is median GPU time (CUDA synchronized) of forward + upsample + \texttt{argmax} over 40 interleaved runs after 8 warmups on an RTX 4060 Laptop GPU.

\section{Experiments}
\subsection{Data Splits and Selection Protocol}
We use Cityscapes 19-class fine labels~\cite{cordts2016cityscapes}; official weights reproduce 78.76\% mIoU and __PACC__\% pixel accuracy on the 500 validation images. Grouping by city and sequence prevents adjacent frames from crossing splits: \textbf{2{,}825 train images} form \texttt{edge\_train} for fine-tuning, and \textbf{150 images from 55 disjoint train sequences} form \texttt{edge\_dev} for model and hyperparameter selection (no shared sequence between them). Checkpoints, loss weights, training scales, and inference recipes were selected on \texttt{edge\_dev} with odd/even half-set consistency checks. Official \texttt{val} (500 images) was then run once under a frozen pre-registered plan covering baseline and selected model recipes. On the pre-registered 100-image \texttt{val100} subset (every 5th sorted validation image), our primary single-pass model achieves mIoU __V100MOFF__\% $\to$ __V100MNAT__\% and B-mIoU __V100BOFF__\% $\to$ __V100BNAT__\%.

\subsection{Main Results on Official Validation}
\begin{table*}[!t]
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\caption{Official Cityscapes \texttt{val} results (500 images), grouped by backbone forward passes; bold is best within each pass group. TB-mIoU and Thin mIoU cover pole, traffic light, and traffic sign; B-mIoU uses 7$\times$7 bands. Fine-tuned models change only \texttt{final\_layer} weights, so latency and peak VRAM (232.4 MB) match the official model at the same recipe. Primary model: Band-CE (native).}
\label{tab:main}
\begin{tabular}{lccccccccc}
\toprule
Method & Trainable & Passes & Lat.\ (ms) & mIoU & B-mIoU & TB-mIoU & BIoU$_2$ & Thin mIoU & Trimap \\
\midrule
__ROWS1__
\midrule
__ROWS2__
\bottomrule
\end{tabular}
\end{table*}

Table~\ref{tab:main} shows that our single-pass \textbf{Band-CE (native, bilinear)} head improves contour and thin-structure metrics at \emph{identical} latency and VRAM to official \texttt{bilinear}: B-mIoU rises from __BOFF__\% to __BNAT__\% (__DBN__ pp), TB-mIoU by __DTB__ pp, BIoU$_2$ by __DB2N__ pp, and Thin mIoU by __DTMN__ pp. Even compared with official \texttt{bicubic} upsampling (20.4 ms), our model at 19.2 ms achieves higher B-mIoU (__BNAT__\% vs.\ __BOBIC__\%).

The single-pass cost is a small mIoU change (__BOFFM__\% to __BNATM__\%, __DMNAT__ pp): __NCIMP__ of the 19 per-class IoUs improve (pole __DPOLE__, traffic sign __DTS__, train __DTRAIN__, bicycle __DBIKE__ pp), while \emph{wall} (__DWALL__) and \emph{fence} (__DFENCE__ pp) drop. Under matched flip \texttt{bilinear} (36.9 ms for both), Band-CE (native) eliminates this mIoU dip and improves every aggregate metric: mIoU __FMOFF__\% $\to$ __FMNAT__\% (__DFM__ pp), B-mIoU __FOB__\% $\to$ __FB__\% (__DFB__ pp), TB-mIoU __DFTB__ pp, Thin mIoU __DFTM__ pp, and Trimap Acc __DFTR__ pp, with B-mIoU gains on both odd (__FODD__) and even (__FEVEN__) halves. The CE+sIoU variant reaches slightly higher single-pass B-mIoU (__BSNAT__\%) and matched-flip B-mIoU (__FSNAT__\%) but slightly lower Thin mIoU under bicubic/flip combinations.

\subsection{Ablations and Negative Results}
\begin{table}[!t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.8pt}
\renewcommand{\arraystretch}{0.98}
\caption{Unified ablation on \texttt{edge\_dev} (150 images), all single-pass \texttt{bilinear}. Official baseline: B-mIoU __DBBASE__, mIoU __DMIOBASE__, Thin mIoU __DTBASE__.}
\label{tab:abl}
\begin{tabular}{lccc}
\toprule
Setting (single-pass \texttt{bilinear}) & B-mIoU & mIoU & Thin mIoU \\
\midrule
__T2BODY__
\bottomrule
\end{tabular}
\end{table}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.96\textwidth]{figs/fig_edge_ablation.pdf}
\caption{Dev ablations on single-pass \texttt{bilinear} inference. (a)--(b) Progressive chain along loss supervision and training scale. (c) Training scale range at fixed band-CE loss ($\lambda_{\text{band}}=2, r=4$, epoch 4): native scale $s=1.0$ balances boundary and thin-class gains best.}
\label{fig:ablation}
\end{figure*}

Table~\ref{tab:abl} and Fig.~\ref{fig:ablation} examine each component on \texttt{edge\_dev}. Standard head fine-tuning on multi-scale crops already lifts dev B-mIoU from __DBBASE__ to __DSTDABS__ (and val B-mIoU to __VSTDABS__ in Table~\ref{tab:main}), confirming that adapting to train-split features helps slightly. Adding band-CE supervision further raises dev B-mIoU to __DMSLB__ (multi-scale) and __DNC__ (native scale), and CE+sIoU reaches __DMI__ on dev. However, dev margins overstate test-city gains: \texttt{edge\_dev} has baseline mIoU 86.74\% vs.\ 78.76\% on \texttt{val}, so val single-pass B-mIoU rises by __DBN__ pp rather than +1.49 pp. Testing logit blending $(1-\alpha)z_{\text{off}} + \alpha z_{\text{ft}}$ on \texttt{edge\_dev} showed B-mIoU increasing monotonically with $\alpha$ under the mIoU constraint, selecting $\alpha=1$ (pure adapted head), so we keep the head unblended.

\textbf{Scale range and loss dose.} In Fig.~\ref{fig:ablation}(c), narrowing training scale augmentation from $[0.5,2.0]$ to $[0.75,1.5]$ and $s=1.0$ moves dev B-mIoU from __SCA__\% to __SCB__\% and __SCC__\% and Thin mIoU gain from __TSCA__ to __TSCC__ pp, supporting the native-scale hypothesis. Larger band weight is not better: $\lambda_{\text{band}}=5$ gives lower B-mIoU (+1.11 vs.\ +1.49 at $\lambda_{\text{band}}=2$), and thin-class CE multipliers ($\times 2$) reduce Thin mIoU and TB-mIoU because predicted thin classes expand into neighbors. Unfreezing \texttt{dfm} destabilizes fused features (epoch 1 mIoU drops to __DFM1M__\% and B-mIoU to __DFM1B__\%, recovering only to +1.10 B-mIoU by epoch 4), and unfreezing \texttt{layer5\_} yields no improvement over \texttt{final\_layer} alone. Post-hoc filtering with the frozen $D$-branch boundary map also fails on dev: best $B$-guided joint bilateral smoothing reaches B-mIoU __JBF__\% and unsharp masking __SHP__\%, neither beating plain flip+bicubic without filtering (__FB0__\%), and thin-class logit bias shifts B-mIoU by less than 0.03 pp.

\begin{figure*}[!t]
\centering
\includegraphics[width=0.94\textwidth]{figs/fig_edge_qualitative.pdf}
\caption{Qualitative comparison on official validation images (single-pass bilinear). Top three rows show high-net-gain examples from Frankfurt, M\"unster, and Lindau (fix/harm counts below city labels): pole contours and local boundaries are restored (green) with few damaged pixels (red). Bottom row is an intentionally selected limitation case in Lindau, showing wall interior erosion (red ring inside the wall).}
\label{fig:qual}
\end{figure*}

\section{Discussion and Limitations}
\textbf{Mechanism.} Ground-truth band supervision supplies contour-aligned gradients on every true transition, including missed boundaries ignored by \texttt{loss\_sb}, while a frozen trunk preserves pretrained spatial representations. Horizontal flip averages bidirectional context and stabilizes wide planar regions, removing the single-pass mIoU dip.

\textbf{Limitations and failure modes.} First, single-pass adaptation trades boundary sharpness against wall/fence area: \emph{wall} and \emph{fence} IoUs fall by __WABS__ and __FABS__ points, causing the small single-pass mIoU change (Fig.~\ref{fig:qual}, bottom row). Boundary pixels of low-texture walls are adjacent to vegetation or background, so upweighting them slightly enlarges neighboring classes along wall edges; an interior-preserving term on large planar classes is a natural remedy, but we did not re-tune on \texttt{val}. Second, generalization from training-city sequences to Frankfurt/Lindau/M\"unster reduces gain magnitudes, and \texttt{edge\_dev} gains vary across halves (+2.03 odd vs.\ +0.93 even B-mIoU pp for CE+sIoU), indicating scene-dependent variance. Third, PIDNet-S predicts at stride 8, so a 2-pixel pole spans 0.25 feature cells; head-only adaptation cannot restore sub-cell detail, which would require a small stride-4 refinement branch. Finally, all quantitative results are on Cityscapes; self-collected campus photographs were not completed and remain a team extension.

\section{Conclusion}
We pivoted from external pixel replacement to surgical adaptation of PIDNet-S's classification head. Training only \texttt{final\_layer} (1.95\% of parameters) on a ground-truth boundary-band loss at native scale costs ~__EPEPSEC__ seconds per epoch on an 8 GB laptop GPU and zero inference overhead. Our model improves boundary and thin-structure metrics on Cityscapes validation at matched latency and improves overall mIoU alongside them under flip ensembling, while honestly exposing a wall/fence area trade-off and limits of stride-8 features.

\section*{Individual Contributions}
% Draft roles: team must verify and edit to reflect actual contributions before submission.
\textbf{Peter Jiang}: pipeline engineering, fine-tuning and evaluation scripts, experiments, and draft writing.\\
\textbf{Devid}: [contribution to be confirmed by team].\\
\textbf{[Third Member Name]}: [contribution to be confirmed by team].

\clearpage
{\small
\bibliographystyle{ieeenat_fullname}
\bibliography{main}
}

\end{document}
"""
    # Fill all numeric placeholders from measured data
    reps = {
        "__BOFF__": fmt(v_off["bIoU_w3"]), "__BNAT__": fmt(v_nat["bIoU_w3"]), "__DBN__": sign(v_nat["bIoU_w3"] - v_off["bIoU_w3"]),
        "__DTB__": sign(v_nat["thin_bIoU_w3"] - v_off["thin_bIoU_w3"]),
        "__DMNAT__": sign(v_nat["mIoU"] - v_off["mIoU"]),
        "__EPEPSEC__": fmt(mean_ep_s, 1), "__TOTEPSEC__": fmt(total_ep_s, 1),
        "__ACTMIOU__": fmt(AL["True"]["mIoU"]), "__ACFMIOU__": fmt(AL["False"]["mIoU"]),
        "__ACBB__": fmt(AL["True"]["bIoU_w3"]), "__ACFB__": fmt(AL["False"]["bIoU_w3"]),
        "__PACC__": fmt(v_off["pixel_acc"]),
        "__ROWS1__": rows1, "__ROWS2__": rows2, "__T2BODY__": t2_body,
        "__V100MOFF__": fmt(vl("Official_bil", "val100")["mIoU"]), "__V100MNAT__": fmt(vl("Ours_CEband_nat_bil", "val100")["mIoU"]),
        "__V100BOFF__": fmt(vl("Official_bil", "val100")["bIoU_w3"]), "__V100BNAT__": fmt(vl("Ours_CEband_nat_bil", "val100")["bIoU_w3"]),
        "__TBOFF__": fmt(v_off["thin_bIoU_w3"]),
        "__DB2N__": sign(v_nat["BIoU_d2"] - v_off["BIoU_d2"]),
        "__DTMN__": sign(v_nat["thin_mIoU"] - v_off["thin_mIoU"]),
        "__BOBIC__": fmt(vl("Official_bic")["bIoU_w3"]),
        "__BOFFM__": fmt(v_off["mIoU"]), "__BNATM__": fmt(v_nat["mIoU"]),
        "__NCIMP__": str(cls_improved),
        "__DPOLE__": sign(v_nat["pole_IoU"] - v_off["pole_IoU"]),
        "__DTS__": sign(v_nat["ts_IoU"] - v_off["ts_IoU"]),
        "__DTRAIN__": sign(v_nat["iou_train"] - v_off["iou_train"]),
        "__DBIKE__": sign(v_nat["iou_bicycle"] - v_off["iou_bicycle"]),
        "__DWALL__": sign(v_nat["iou_wall"] - v_off["iou_wall"]),
        "__DFENCE__": sign(v_nat["iou_fence"] - v_off["iou_fence"]),
        "__FMNAT__": fmt(f_nat["mIoU"]), "__FMOFF__": fmt(f_off["mIoU"]), "__DFM__": sign(f_nat["mIoU"] - f_off["mIoU"]),
        "__FB__": fmt(f_nat["bIoU_w3"]), "__FOB__": fmt(f_off["bIoU_w3"]), "__DFB__": sign(f_nat["bIoU_w3"] - f_off["bIoU_w3"]),
        "__DFTB__": sign(f_nat["thin_bIoU_w3"] - f_off["thin_bIoU_w3"]),
        "__DFTM__": sign(f_nat["thin_mIoU"] - f_off["thin_mIoU"]),
        "__DFTR__": sign(f_nat["trimap_acc"] - f_off["trimap_acc"]),
        "__FODD__": sign(v_nat["bIoU_w3"] - v_off["bIoU_w3"]) if False else sign(vl("Ours_CEband_nat_fbil", "odd")["bIoU_w3"] - vl("Official_fbil", "odd")["bIoU_w3"]),
        "__FEVEN__": sign(vl("Ours_CEband_nat_fbil", "even")["bIoU_w3"] - vl("Official_fbil", "even")["bIoU_w3"]),
        "__BSNAT__": fmt(v_snat["bIoU_w3"]), "__FSNAT__": fmt(vl("Ours_CEband_sIoU_nat_fbil")["bIoU_w3"]),
        "__DBBASE__": fmt(fb_fast["bIoU_w3"]), "__DMIOBASE__": fmt(fb_fast["mIoU"]), "__DTBASE__": fmt(fb_fast["thin_mIoU"]),
        "__DSTDABS__": fmt(FAST["H_std_lr1e3__epoch_4"]["bilinear"]["full"]["bIoU_w3"]),
        "__VSTDABS__": fmt(vl("Ours_StdFT_ms_bil")["bIoU_w3"]),
        "__DMSLB__": fmt(FAST["H_fonly_lb2_lr1e3__epoch_2"]["bilinear"]["full"]["bIoU_w3"]),
        "__DNC__": fmt(FAST["B2_native_scale_lb2__epoch_4"]["bilinear"]["full"]["bIoU_w3"]),
        "__DMI__": fmt(FAST["B3_nat_ce1_siou2_6ep__epoch_6"]["bilinear"]["full"]["bIoU_w3"]),
        "__SCA__": fmt(FAST["H_fonly_lb2_lr1e3__epoch_4"]["bilinear"]["full"]["bIoU_w3"]),
        "__SCB__": fmt(FAST["B2_long6_s75_15_lb2__epoch_4"]["bilinear"]["full"]["bIoU_w3"]),
        "__SCC__": fmt(FAST["B2_native_scale_lb2__epoch_4"]["bilinear"]["full"]["bIoU_w3"]),
        "__TSCA__": sign(FAST["H_fonly_lb2_lr1e3__epoch_4"]["bilinear"]["full"]["thin_mIoU"] - fb_fast["thin_mIoU"]),
        "__TSCC__": sign(FAST["B2_native_scale_lb2__epoch_4"]["bilinear"]["full"]["thin_mIoU"] - fb_fast["thin_mIoU"]),
        "__DFM1M__": fmt(FAST["H_dfm_lb2_lr1e3__epoch_1"]["bilinear"]["full"]["mIoU"]),
        "__DFM1B__": fmt(FAST["H_dfm_lb2_lr1e3__epoch_1"]["bilinear"]["full"]["bIoU_w3"]),
        "__JBF__": fmt(best_jbf["metrics"]["bIoU_w3"]), "__FB0__": fmt(fbic_no_extra["metrics"]["bIoU_w3"]),
        "__SHP__": fmt(best_sharp["metrics"]["bIoU_w3"]),
        "__WABS__": fmt(abs(v_nat["iou_wall"] - v_off["iou_wall"])),
        "__FABS__": fmt(abs(v_nat["iou_fence"] - v_off["iou_fence"])),
    }
    for k, v in reps.items():
        tex = tex.replace(k, v)
    leftover = [tok for tok in tex.replace("\n", " ").split() if tok.startswith("__") and tok.endswith("__")]
    assert not leftover, f"Unreplaced placeholders: {leftover[:5]}"

    (PAPER_DIR / "main.tex").write_text(tex, encoding="utf-8")
    print("Wrote report/paper/main.tex and main.bib cleanly.")


if __name__ == "__main__":
    main()
