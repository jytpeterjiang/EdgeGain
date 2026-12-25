# 4–4.5 Minute Presentation Script (English)

This script matches the updated `report/slides/slides.pdf` (10 slides) for the new project direction: **boundary-band head adaptation inside PIDNet-S**. Spoken word count is **582 words** (Speaker 1: 189, Speaker 2: 203, Speaker 3: 190), which at ~140 words per minute takes about **4 min 09 sec (4.16 min)** (target 4.0–4.5 min, hard cap 5 min).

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


## Speaker 1 — Slides 1–3 (approx. 1:21, 189 words)

**(Slide 1 — Title, ~15s)**
Hi everyone. Our project improves semantic segmentation contours in PIDNet-S through very small, surgical changes to the model itself, rather than a complicated external pipeline. We focus on thin structures and boundaries that standard metrics often overlook.

**(Slide 2 — Motivation and pivot, ~40s)**
Real-time segmenters misplace boundaries and thin poles even at full resolution, while standard mIoU mostly tracks large areas like roads and sky. Yet poles and traffic signs are exactly the classes where small contour errors matter for driving scenes. We first tried predicting which pixels or local crops deserved a second high-resolution pass. That did not raise boundary mIoU, because swapping isolated pixels breaks contour continuity, and CPU tree scoring took hundreds of milliseconds. Even stride-8 logit alignment mattered: on identical official weights, align-corners True versus False changed boundary mIoU from 25.17 down to 21.00 percent. So we decided to improve PIDNet directly.

**(Slide 3 — Blind spot diagnosis, ~28s)**
We found a clear blind spot in PIDNet's official training code. It supervises extra boundary semantics only where the predicted D-branch boundary map exceeds 0.8. Missed edges get masked out and receive no boundary-focused gradient. Our fix supervises on ground-truth boundaries directly and trains only the final classification layer.


---

## Speaker 2 — Slides 4–7 (approx. 1:27, 203 words)

**(Slide 4 — Method, ~36s)**
We compute a ground-truth boundary band: pixels whose neighborhood contains at least two true classes, excluding ignore labels. Our loss adds cross-entropy inside this band, weighted two, to standard hard-example cross-entropy. Because it uses ground truth only, missed edges get supervised. Only final_layer is trained: 150 thousand parameters, just 1.95 percent of the network. The trunk runs without gradients, batch norm stays frozen, and the D-branch head is decoupled. We train on native-scale crops so thin features stay sharp.

**(Slide 5 — Laptop cost and splits, ~25s)**
On our 8-gigabyte laptop GPU, one epoch takes 102 seconds and four epochs take under seven minutes. At inference nothing changes: zero extra parameters and the same 19.2 millisecond latency. We split training images by city and sequence so nearby video frames never leak between sets, tuned only on 150 held-out images, and ran official validation once.

**(Slide 6 — Main validation results, ~30s)**
At the same 19.2 milliseconds, boundary mIoU rises from 25.17 to 25.65, thin-class boundary mIoU by 0.83 points, and thin-class mIoU from 71.98 to 72.37. Full mIoU dips just 0.05 from wall erosion. Under matched flip at 36.9 milliseconds, overall mIoU, boundary mIoU, and thin mIoU all rise together.

**(Slide 7 — Paired gains, ~8s)**
With recipes held fixed, boundary and thin gains stay consistent while the mIoU dip vanishes under flip.


---

## Speaker 3 — Slides 8–10 (approx. 1:21, 190 words)

**(Slide 8 — Ablations, ~35s)**
Ablations on our held-out dev split explain why this works. Standard head fine-tuning gives a boundary gain of 0.88 points; adding ground-truth band supervision raises it to 1.34, and native-scale training pushes it to 1.49 with stronger thin-class gains. Narrower scale augmentation beats half-scale augmentation. We also tested clean negative controls: higher boundary weight, doubling thin-class weights, unfreezing the fusion module, and D-branch post-filtering all failed to help. That is why we kept the simplest recipe that actually moves the boundary metrics.

**(Slide 9 — Qualitative and limitations, ~28s)**
Green marks fixed pixels and red marks newly broken ones. The top rows show restored contours and local boundaries. The bottom row is a real failure mode: interior wall pixels erode into neighboring classes, explaining the wall and fence drop in single-pass inference. Also, stride-8 features give a two-pixel pole only a quarter of a feature cell, limiting very thin detail.

**(Slide 10 — Conclusion, ~24s)**
To conclude, a small supervision change inside PIDNet improves boundary and thin metrics at zero inference cost, and matched flip improves overall, boundary, and thin metrics together. Next steps are an interior-preserving wall loss, a higher-resolution branch for thin poles, and campus photo tests. Thank you.
