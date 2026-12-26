# Generate updated slides.tex and VIDEO_SCRIPT.md for boundary-band head adaptation (numbers from measured JSONs).
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SLIDES_DIR = ROOT / "report" / "slides"


def main():
    val = json.loads((ROOT / "results/edge/final_val/summary.json").read_text(encoding="utf-8"))
    V, L = val["results"], val["latency"]
    al = json.loads((ROOT / "results/edge/align_corners_val_baseline.json").read_text(encoding="utf-8"))
    hist = json.loads((ROOT / "results/edge/finetune/B2_native_scale_lb2/history.json").read_text(encoding="utf-8"))
    mean_ep = float(np.mean(np.diff([h["time_s"] for h in hist if "time_s" in h])))
    total_s = float(hist[-1]["time_s"])

    def s(tag, k):
        return f"{V[tag]['full'][k]:.2f}"

    def lat(tag):
        return f"{L[tag]['median_ms']:.1f}"

    rows6_spec = [
        ("Official (bilinear)", "Official_bil"),
        ("Official + bicubic", "Official_bic"),
        (r"\textbf{Ours Band-CE (bilinear)}", "Ours_CEband_nat_bil"),
        ("Ours CE+sIoU (bilinear)", "Ours_CEband_sIoU_nat_bil"),
    ]
    rows6_flip = [
        ("Official + flip (bilinear)", "Official_fbil"),
        ("Official + flip (bicubic)", "Official_fbic"),
        (r"\textbf{Ours Band-CE + flip (bilinear)}", "Ours_CEband_nat_fbil"),
        ("Ours CE+sIoU + flip (bilinear)", "Ours_CEband_sIoU_nat_fbil"),
    ]

    def mk6(items):
        out = []
        for lab, tag in items:
            out.append(f"{lab} & {lat(tag)} & {s(tag, 'mIoU')} & {s(tag, 'bIoU_w3')} & {s(tag, 'thin_bIoU_w3')} & {s(tag, 'thin_mIoU')} \\\\")
        return "\n".join(out)

    slides_tex = r"""\documentclass[aspectratio=169,10pt]{beamer}
\usetheme{Boadilla}
\usecolortheme{default}
\setbeamercolor{structure}{fg=blue!60!black}
\setbeamertemplate{navigation symbols}{}
\setbeamertemplate{footline}[frame number]
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}

\title[PIDNet-S Boundary Head Adaptation]{Sharp Edges with a Small Change}
\subtitle{Surgical Boundary-Band Head Adaptation in PIDNet-S}
\author[BNBU DLCV Team]{Peter Jiang \quad Devid \quad [Third Member]}
\institute{DLCV Final Project \,\textbar\, Scene Segmentation}
\date{}

\begin{document}

\begin{frame}
  \titlepage
  \begin{center}
    \small Frozen trunk $\cdot$ Only \texttt{final\_layer} fine-tuned (1.95\% of parameters) $\cdot$ Cityscapes
  \end{center}
\end{frame}

\begin{frame}{Motivation: From Pixel Swapping to Model Surgery}
\begin{columns}
\column{0.57\textwidth}
\begin{itemize}
  \item Even at $1024\times2048$, PIDNet-S misplaces object contours and thin poles, yet full mIoU is dominated by large classes (road, sky, building).
  \item Our initial idea was external selective refinement: predict where a high-res second pass helps, then swap pixels or local tiles.
  \item \textbf{What we learned from that attempt:}
  \begin{itemize}
    \item Per-pixel gain $\neq$ boundary mIoU: discrete swaps fragment contours.
    \item Local crops lose context; CPU tree scoring ($\sim$290 ms) dwarfed GPU inference.
  \end{itemize}
\end{itemize}
\column{0.41\textwidth}
\centering
\small
Even on \textbf{identical official weights}, upsampling stride-8 logits differently changes boundary metrics sharply:
\vspace{0.3cm}

\begin{tabular}{lcc}
\toprule
Upsampling & mIoU & B-mIoU \\
\midrule
align\_corners=True & __ALT__ & __ABT__ \\
align\_corners=False & __ALF__ & __ABF__ \\
\bottomrule
\end{tabular}
\vspace{0.4cm}

\footnotesize Full Cityscapes validation (500 images); B-mIoU uses $7\times7$ bands.
\end{columns}
\vspace{0.35cm}
\colorbox{blue!8}{\parbox{0.95\textwidth}{\small\textbf{New question:} can we modify only the original PIDNet itself for better boundary and thin-structure accuracy, at zero inference overhead on a laptop GPU?}}
\end{frame}

\begin{frame}{Diagnosis: A Blind Spot in Boundary Supervision}
\centering
\includegraphics[width=0.94\textwidth]{figs/fig_edge_method.png}
\vspace{-0.15cm}

\small Official \texttt{loss\_sb} supervises semantics only where \texttt{seghead\_d} $>0.8$; \textbf{missed boundaries receive no boundary-focused semantic gradient.}
\end{frame}

\begin{frame}{Method: Ground-Truth Boundary-Band Head Adaptation}
\begin{columns}
\column{0.50\textwidth}
\textbf{Loss on upsampled logits $\bar{z}$:}
\[
\mathcal{L} = \mathcal{L}_{\text{OHEM}} + \lambda_{\text{band}}\,\mathcal{L}_{\text{band-CE}}
\]
Main model: $\lambda_{\text{band}}=2$, $r=4$ ($9\times9$ window).
\vspace{0.2cm}

\begin{itemize}
  \item $\mathcal{B}_r(y)$ = pixels whose $(2r+1)\times(2r+1)$ window has $\ge 2$ ground-truth labels, intersected with valid labels ($y\neq255$).
  \item Band comes from \textbf{ground truth only}, independent of predicted boundary confidence.
  \item Also tested adding a boundary-band Soft-IoU (Jaccard) term (ablation).
\end{itemize}
\column{0.48\textwidth}
\textbf{Minimal, laptop-scale training recipe:}
\begin{itemize}
  \item Train \textbf{only \texttt{final\_layer}}: 150{,}419 of 7{,}720{,}935 parameters (1.95\%).
  \item Backbone and \texttt{dfm} fusion frozen under \texttt{no\_grad}; all BatchNorm kept in \texttt{eval()} mode.
  \item \texttt{seghead\_d} is a leaf head: its training gradient never touches \texttt{final\_layer}.
  \item \textbf{Native-scale crops} ($s=1.0$, no multi-scale blur) at $1024\times1024$, batch 4, horizontal flip.
  \item SGD (momentum 0.9), base LR $10^{-3}$, poly$^{0.9}$ decay, 4 epochs.
\end{itemize}
\end{columns}
\end{frame}

\begin{frame}{Laptop-Friendly Cost and Strict Split Protocol}
\centering
\footnotesize
\begin{tabular}{lrlr}
\toprule
Resource & Value & Resource & Value \\
\midrule
Trainable params & 150{,}419 (1.95\%) & Peak train mem.\ & $\approx$2.8 GB / 8 GB \\
Epoch time & __EPSEC__ s & Extra inf.\ params & \textbf{0} \\
4-epoch training time & __TOTSEC__ s ($\approx$6.9 min) & Inf.\ peak mem.\ & 232.4 MB (same as official) \\
Single-pass latency (\texttt{bilinear}) & __LBASE__ ms & vs.\ official latency & __LBASE__ ms (identical) \\
\bottomrule
\end{tabular}
\vspace{0.35cm}

\small
\begin{tabular}{lll}
\toprule
Split & Size and composition & Role \\
\midrule
\texttt{edge\_train} & 2{,}825 train images & Fine-tune head only \\
\texttt{edge\_dev} & 150 images, 55 train sequences & Tune and select only \\
Official \texttt{val} & 500 validation images & Evaluate once, frozen plan \\
\bottomrule
\end{tabular}
\vspace{0.35cm}

\colorbox{green!8}{\parbox{0.95\textwidth}{\small Sequence-grouped splits (no adjacent frames crossing sets); all choices made on \texttt{edge\_dev}; \texttt{val} never used for tuning.}}
\end{frame}

\begin{frame}{Main Results on Official Cityscapes Validation (500 Images)}
\centering
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lccccc}
\toprule
Model and recipe & Lat. (ms) & mIoU & B-mIoU & TB-mIoU & Thin mIoU \\
\midrule
__ROWS6A__
\midrule
__ROWS6B__
\bottomrule
\end{tabular}
\vspace{0.2cm}

\scriptsize TB-mIoU: boundary mIoU on pole, traffic light, traffic sign. Thin mIoU: full-image IoU on those three classes. Fine-tuned and official models share identical topology and latency per recipe.
\vspace{0.15cm}

\begin{itemize}
  \item \textbf{Zero-cost single pass} (19.2 ms): B-mIoU __BOFF__ $\to$ __BNAT__, TB-mIoU +__DTB__ pp, Thin mIoU __TOFF__ $\to$ __TNAT__.
  \item \textbf{Matched flip} (36.9 ms): mIoU, B-mIoU, and Thin mIoU all rise together (__MFF__ vs.\ __FMF__ mIoU, +__DFB__ B-mIoU).
\end{itemize}
\end{frame}

\begin{frame}{Same Latency, Better Contours}
\centering
\includegraphics[width=0.98\textwidth]{figs/fig_edge_val_gains.png}
\vspace{-0.1cm}

\footnotesize Paired change vs.\ the official head under the \emph{exact same} inference recipe. Single-pass mIoU change is driven by wall/fence area and disappears under matched flip.
\end{frame}

\begin{frame}{Ablations: Supervision and Scale Matter; Extras Do Not}
\centering
\includegraphics[width=0.98\textwidth]{figs/fig_edge_ablation.png}
\vspace{0.05cm}

\footnotesize On \texttt{edge\_dev} (single pass): GT band supervision beats standard fine-tuning; native scale beats multi-scale training. Negative results: $\lambda_{\text{band}}=5$, thin-class weight $\times2$, unfreezing \texttt{dfm}, and $D$-branch post-filtering all fail to improve.
\end{frame}

\begin{frame}{What Improves --- and a Real Limitation}
\centering
\includegraphics[height=0.69\textheight,width=\textwidth,keepaspectratio]{figs/fig_edge_qual_slides.png}
\vspace{0.15cm}

\scriptsize Single-pass \emph{wall} IoU drops 1.85 pp and \emph{fence} by 1.12 pp (matched flip removes the overall mIoU dip). Stride-8 logits also cap 2-pixel pole detail.
\end{frame}

\begin{frame}{Takeaways and Next Steps}
\textbf{What worked:}
\begin{itemize}
  \item A single change to PIDNet's training supervision --- GT boundary-band CE on \texttt{final\_layer} only --- improves boundary and thin-object metrics on an 8 GB laptop GPU.
  \item Inference architecture, parameter count, and single-pass latency stay exactly the same as official PIDNet-S.
  \item Matching training scale to test scale matters more than adding larger loss weights or extra branches.
\end{itemize}
\vspace{0.25cm}

\textbf{Next steps:}
\begin{itemize}
  \item Add an interior-preserving term on large planar classes to protect wall and fence area.
  \item Tap a slightly higher-resolution feature map with a tiny residual branch for sub-cell thin poles.
  \item Test generalization on self-collected campus photos (external data extension).
\end{itemize}
\end{frame}

\end{document}
"""

    reps = {
        "__ALT__": f"{al['True']['mIoU']:.2f}", "__ABT__": f"{al['True']['bIoU_w3']:.2f}",
        "__ALF__": f"{al['False']['mIoU']:.2f}", "__ABF__": f"{al['False']['bIoU_w3']:.2f}",
        "__EPSEC__": f"{mean_ep:.1f}", "__TOTSEC__": f"{total_s:.1f}",
        "__LBASE__": lat("Official_bil"),
        "__ROWS6A__": mk6(rows6_spec), "__ROWS6B__": mk6(rows6_flip),
        "__BOFF__": s("Official_bil", "bIoU_w3"), "__BNAT__": s("Ours_CEband_nat_bil", "bIoU_w3"),
        "__DTB__": f"{V['Ours_CEband_nat_bil']['full']['thin_bIoU_w3'] - V['Official_bil']['full']['thin_bIoU_w3']:.2f}",
        "__TOFF__": s("Official_bil", "thin_mIoU"), "__TNAT__": s("Ours_CEband_nat_bil", "thin_mIoU"),
        "__MFF__": s("Ours_CEband_nat_fbil", "mIoU"), "__FMF__": s("Official_fbil", "mIoU"),
        "__DFB__": f"{V['Ours_CEband_nat_fbil']['full']['bIoU_w3'] - V['Official_fbil']['full']['bIoU_w3']:.2f}",
    }
    for k, v in reps.items():
        slides_tex = slides_tex.replace(k, v)
    leftover = [tok for tok in slides_tex.replace("\n", " ").split() if tok.startswith("__") and tok.endswith("__")]
    assert not leftover, f"Unreplaced slide placeholders: {leftover}"
    (SLIDES_DIR / "slides.tex").write_text(slides_tex, encoding="utf-8")
    print("Wrote report/slides/slides.tex")

    header = r"""# 4–4.5 Minute Presentation Script (English)

This script matches the updated `report/slides/slides.pdf` (10 slides) for the new project direction: **boundary-band head adaptation inside PIDNet-S**. Spoken word count is **__TOTW__ words** (Speaker 1: __W1__, Speaker 2: __W2__, Speaker 3: __W3__), which at ~140 words per minute takes about **__ESTMIN__** (target 4.0–4.5 min, hard cap 5 min).

**Before recording (must do):**
1. In both `report/slides/slides.tex` and `report/paper/main.tex`, replace `[Third Member]` / `[Third Member Name]` and `[Third Member Email]` with the real name/email.
2. Edit the `Individual Contributions` section in `report/paper/main.tex` so it matches what each teammate actually did (currently the Devid and third-member lines are explicit placeholders `[contribution to be confirmed by team]`).
3. Recompile:
   ```bash
   cd report/slides && pdflatex slides.tex && pdflatex slides.tex
   cd ../paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
   ```
4. Record slides full-screen (OBS, Zoom, or PowerPoint recording) with smooth handoffs between speakers. Keep total duration between 4:00 and 4:40, and never exceed 5:00.
5. The old local-tile slides/script/report are backed up under `report/archive_local_tiles/` and `report/paper/archive_local_tiles/` — do not present from those old files.

---
"""

    body1 = r"""

## Speaker 1 — Slides 1–3 (approx. __T1__, __W1__ words)

**(Slide 1 — Title, ~15s)**
Hi everyone. Our project improves semantic segmentation contours in PIDNet-S through very small, surgical changes to the model itself, rather than a complicated external pipeline. We focus on thin structures and boundaries that standard metrics often overlook.

**(Slide 2 — Motivation and pivot, ~40s)**
Real-time segmenters misplace boundaries and thin poles even at full resolution, while standard mIoU mostly tracks large areas like roads and sky. Yet poles and traffic signs are exactly the classes where small contour errors matter for driving scenes. We first tried predicting which pixels or local crops deserved a second high-resolution pass. That did not raise boundary mIoU, because swapping isolated pixels breaks contour continuity, and CPU tree scoring took hundreds of milliseconds. Even stride-8 logit alignment mattered: on identical official weights, align-corners True versus False changed boundary mIoU from 25.17 down to 21.00 percent. So we decided to improve PIDNet directly.

**(Slide 3 — Blind spot diagnosis, ~28s)**
We found a clear blind spot in PIDNet's official training code. It supervises extra boundary semantics only where the predicted D-branch boundary map exceeds 0.8. Missed edges get masked out and receive no boundary-focused gradient. Our fix supervises on ground-truth boundaries directly and trains only the final classification layer.
"""

    body2 = r"""

---

## Speaker 2 — Slides 4–7 (approx. __T2__, __W2__ words)

**(Slide 4 — Method, ~36s)**
We compute a ground-truth boundary band: pixels whose neighborhood contains at least two true classes, excluding ignore labels. Our loss adds cross-entropy inside this band, weighted two, to standard hard-example cross-entropy. Because it uses ground truth only, missed edges get supervised. Only final_layer is trained: 150 thousand parameters, just 1.95 percent of the network. The trunk runs without gradients, batch norm stays frozen, and the D-branch head is decoupled. We train on native-scale crops so thin features stay sharp.

**(Slide 5 — Laptop cost and splits, ~25s)**
On our 8-gigabyte laptop GPU, one epoch takes 102 seconds and four epochs take under seven minutes. At inference nothing changes: zero extra parameters and the same 19.2 millisecond latency. We split training images by city and sequence so nearby video frames never leak between sets, tuned only on 150 held-out images, and ran official validation once.

**(Slide 6 — Main validation results, ~30s)**
At the same 19.2 milliseconds, boundary mIoU rises from 25.17 to 25.65, thin-class boundary mIoU by 0.83 points, and thin-class mIoU from 71.98 to 72.37. Full mIoU dips just 0.05 from wall erosion. Under matched flip at 36.9 milliseconds, overall mIoU, boundary mIoU, and thin mIoU all rise together.

**(Slide 7 — Paired gains, ~8s)**
With recipes held fixed, boundary and thin gains stay consistent while the mIoU dip vanishes under flip.
"""

    body3 = r"""

---

## Speaker 3 — Slides 8–10 (approx. __T3__, __W3__ words)

**(Slide 8 — Ablations, ~35s)**
Ablations on our held-out dev split explain why this works. Standard head fine-tuning gives a boundary gain of 0.88 points; adding ground-truth band supervision raises it to 1.34, and native-scale training pushes it to 1.49 with stronger thin-class gains. Narrower scale augmentation beats half-scale augmentation. We also tested clean negative controls: higher boundary weight, doubling thin-class weights, unfreezing the fusion module, and D-branch post-filtering all failed to help. That is why we kept the simplest recipe that actually moves the boundary metrics.

**(Slide 9 — Qualitative and limitations, ~28s)**
Green marks fixed pixels and red marks newly broken ones. The top rows show restored contours and local boundaries. The bottom row is a real failure mode: interior wall pixels erode into neighboring classes, explaining the wall and fence drop in single-pass inference. Also, stride-8 features give a two-pixel pole only a quarter of a feature cell, limiting very thin detail.

**(Slide 10 — Conclusion, ~24s)**
To conclude, a small supervision change inside PIDNet improves boundary and thin metrics at zero inference cost, and matched flip improves overall, boundary, and thin metrics together. Next steps are an interior-preserving wall loss, a higher-resolution branch for thin poles, and campus photo tests. Thank you.
"""

    def count_spoken(seg):
        ws = 0
        for p in seg.split("\n\n"):
            ls = [l for l in p.splitlines() if l.strip() and not l.strip().startswith("**") and not l.strip().startswith("##")]
            if ls:
                ws += len(" ".join(ls).split())
        return ws

    def mmss(sec):
        s = int(round(sec))
        return f"{s // 60}:{s % 60:02d}"

    w1, w2, w3 = count_spoken(body1), count_spoken(body2), count_spoken(body3)
    tot = w1 + w2 + w3
    t1, t2, t3 = mmss(w1 / 140 * 60), mmss(w2 / 140 * 60), mmss(w3 / 140 * 60)
    tot_s = tot / 140 * 60
    est_min = f"{int(tot_s // 60)} min {int(round(tot_s % 60)):02d} sec ({tot_s/60:.2f} min)"
    script = header + body1 + body2 + body3
    for k, v in [("__W1__", str(w1)), ("__W2__", str(w2)), ("__W3__", str(w3)), ("__TOTW__", str(tot)),
                 ("__T1__", t1), ("__T2__", t2), ("__T3__", t3), ("__ESTMIN__", est_min)]:
        script = script.replace(k, v)
    (ROOT / "report" / "VIDEO_SCRIPT.md").write_text(script, encoding="utf-8")
    print(f"Script spoken words: S1={w1}, S2={w2}, S3={w3}, total={tot}; est={est_min}")


if __name__ == "__main__":
    main()
