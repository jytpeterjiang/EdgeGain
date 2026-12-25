# 4–4.5 Minute Presentation Script (English)

This script matches `report/slides/slides.pdf` (10 slides) and targets **4.2–4.5 minutes** at a relaxed pace of about **135–145 English words per minute**. Each member presents their assigned slides with roughly equal speaking time (~1.4 minutes each).

**Before recording:**
- Replace `[Third Member]` in `slides.tex` and `main.tex` with the real name, then re-run `pdflatex` on both files.
- Export slides to PDF (`slides.pdf` is already compiled) and record the screen showing slides full-screen.
- Record all three speakers into one continuous video (OBS, Zoom, or PowerPoint recording), or stitch clips with a small cross-fade at slide transitions. Total duration must be 4–4.5 minutes (hard cap 5 minutes).
- If a teammate later photographs ~12 campus images, place them in an unlabeled folder, run PIDNet-S to export `.npz` files into `cache/extra_campus`, and add one qualitative slide if desired.

---

## Speaker 1 — Slides 1–4 (approx. 1:25–1:35, ~200 words)

**(Slide 1 — Title, ~15s)**
Hi everyone. Our project asks a simple question in semantic segmentation: where is high resolution actually worth its cost? We study this with a frozen PIDNet-S on Cityscapes.

**(Slide 2 — Motivation, ~30s)**
When we shrink a street image from 1024 by 2048 down to 512 by 1024, inference gets faster, but thin poles and object boundaries suffer. On our validation subset, boundary mIoU drops from 21.1 percent down to 9.3 percent. Yet running high resolution everywhere wastes computation on interior pixels that are already correct.

**(Slide 3 — Pipeline, ~25s)**
So we run PIDNet-S once at low resolution, find a candidate band around predicted edges, and compute four low-resolution signals: entropy, boundary probability from the D-branch head, distance to contours, and local disagreement. We also checked that the D-branch boundary head is genuinely informative: its mean score is 0.88 on ground-truth boundaries versus 0.23 elsewhere. A small selector then decides which locations to refine with local high-resolution crops.

**(Slide 4 — Learning targets, ~25s)**
Our selector is a gradient-boosted tree that predicts pixel gain: plus one if high resolution fixes an error, minus one if it breaks a correct pixel. We also test a joint label that adds neighbor-relation structure, hoping to penalize isolated pixel swaps that create new contour breaks. At test time, the selector only sees low-resolution features.

---

## Speaker 2 — Slides 5–7 (approx. 1:25–1:35, ~200 words)

**(Slide 5 — Setup, ~30s)**
All PIDNet-S weights stay frozen using the official Cityscapes checkpoint. We split training images by city and sequence so nearby video frames never leak across sets: 100 images to fit the trees and 30 for tuning. For final comparison, to keep all local timing runs feasible, we use a fixed, pre-registered 100-image subset of the official validation set, covering all three validation cities.

**(Slide 6 — Offline results, ~35s)**
Under an equal 25 percent budget, our pixel-gain model F achieves the best net pixel correction: 29 points per 100 selected pixels, beating entropy and error-risk baselines. However, boundary mIoU tells a different story. F reaches only 11.9 percent, below random selection at 13.9 percent and simple boundary-score ranking at 13.3 percent. Improving isolated pixels is not the same as repairing contour geometry.

**(Slide 7 — Structure gain and ranking, ~30s)**
Adding neighbor-relation structure did not help. The average structure gain is negative, minus 0.25, because replacing a single pixel breaks agreement with its unchanged low-res neighbors. We swept its weight on dev, and larger values steadily lowered boundary mIoU. On the positive side, F's scores are well ranked: the top quintile yields nearly five times more net gain per point than the bottom quintile.

---

## Speaker 3 — Slides 8–10 (approx. 1:25–1:35, ~200 words)

**(Slide 8 — Tile triggering, ~30s)**
We then ran actual local high-resolution tiles of 320 by 320 pixels, each containing a 256 by 256 core block plus a 32-pixel context margin. We also retrained the selector on labels from real tile outputs, which gave a small accuracy gain but did not reduce block counts. Cropping loses context: tile predictions agree with full-image high-res predictions on only 94 percent of pixels. Worse, the positive-gain rule fires 25.4 out of 32 tiles per image, covering 149 percent of the full image area.

**(Slide 9 — Latency, ~35s)**
Latency measurements explain why local tiles do not speed anything up here. For 4-block inference, GPU tile inference takes only 26 milliseconds and low-resolution inference 63 milliseconds, but CPU feature extraction and tree scoring take 291 milliseconds. That is four times longer than simply running the full high-resolution network, which takes 70 milliseconds. Block-budget selection limits the tile count, but boundary mIoU stays around 10.8 percent.

**(Slide 10 — Conclusions, ~25s)**
In short, pixel gain can be predicted, but pointwise gains do not automatically improve contours or save wall time. Next steps are replacing CPU trees with a tiny GPU model and learning gains over contiguous segments rather than single pixels. Thank you for listening.

---

### Timing & recording notes
- Do not read every bullet off the slides; follow the spoken paragraphs above.
- Keep pauses short (~0.3 s) at slide switches so the video stays under 4.5 minutes. If total playback exceeds 4:30, tighten Slide 5 or Slide 9 by 10 seconds.
- Course rule: 4–4.5 minutes required, never exceed 5 minutes, and every team member must present.
