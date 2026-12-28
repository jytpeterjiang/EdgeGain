# Experiment tables

| Paper section | Files | Interpretation |
| --- | --- | --- |
| Table 1 and Figure 1 | [Summary](val500/summary.csv), [per image](val500/per_image.csv), [per class](val500/per_class.csv) | Read E0, E1, E2_full, G3_full and B_full. Subtract edge_damaged from edge_fixed for net boundary corrections. |
| Section 4.2 | [Paired comparisons](val500/paired.csv), [all models](val500/all_models.csv) | Differences and interval bounds are in percentage points. Rows labeled archive come from earlier runs. |
| Table 2 | [Contours](contours/summary.csv), [paired comparisons](contours/paired.csv), [per class](contours/per_class.csv) | Use group 500. BF1_3 uses a three-pixel tolerance. ASSD is measured in pixels. |
| Section 5.1 | [Wall errors](val500/wall.csv), [495-image subset](val495/all_models.csv) | The subset excludes five previously identified difficult images and describes sensitivity only. |
| Section 5.3 | [Per-photo results](campus.csv), [original photographs](../data/README.md#bnbu-campus-photographs) | On 17 center crops, EdgeGain selected 34,724 points and changed 13,187 labels relative to E1. The median was 807 changes per crop. |
| Training | [Folds](training/folds.json), [final history](training/final/history.csv) | Sequence groups stay intact across the five folds. |

In the validation summary, mIoU and hit rates are fractions. Multiply them by 100 to obtain percentages. Contour precision, recall and F1 are already percentages.

Each row in `val500/counts.json` contains five edit counts followed by four 19-class vectors for full intersections, full unions, boundary intersections and boundary unions. Pool the vectors before dividing. [Contour counts](contours/per_image_class.csv) include the shared support flag used for ASSD.

## Campus results

Each row of [campus.csv](campus.csv) represents one center crop. `B_full_selected` counts points sent to the MLP, including points whose predicted class stayed the same. `B_full_changes_vs_E1` measures the effect of refinement alone. `B_full_changes_vs_E0` also includes the effect of head adaptation. The photos have no pixel labels, so a change cannot be counted as a correction.

The SHA-256 values refer to the original JPEGs before cropping. The offline verifier reads the saved counts without fetching the photos.
