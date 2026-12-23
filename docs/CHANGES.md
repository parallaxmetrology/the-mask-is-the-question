# What changed from the notebook

The starting point is `VTL_Parallax_Masks_updated_5_21.ipynb`, a Google Colab notebook with 19 separate cells. It is not included here. `tools/make_reference.py` ran its cells unedited, apart from the upload step, on three pictures. `tests/test_notebook.py` checks that the package gives the same answers, to 1% or 0.002.

At full detail, every mask field matched the notebook to within 0.00000002 on a scale of 0 to 1 (23 December 2026, macOS on Apple silicon). For masks 12 and 17 the tests compare their centers and numbers instead of a field, and for mask 8 the share of the picture in each zone.

## Problems found and fixed

**Edge direction gave the wrong name (mask 11).** The notebook called a vertical line "diagonal NW-SE", a horizontal line "diagonal NE-SW", a line rising to the right "vertical" and one falling to the right "horizontal". It named the direction across an edge, not along it, and lines that ran straight up or across fell on the border between two bins. The package reports an angle: 0 is horizontal, 45 rises to the right, 90 is vertical. The four lines above now read 0, 45, 90 and 135 to within one degree. The mask and the alignment number are unchanged.

**The noise check blurred edges it was meant to keep (mask 19).** Perona-Malik smoothing keeps any step well above a contrast setting. The notebook set that to 30 on a scale where lightness runs from 0 to 1, so nothing counted as an edge and the result was an ordinary blur. A sharp step of 0.8 shrank to 0.24. The package uses 30/255, the same setting on the right scale, and the step stays at 0.80. Pass `contrast=30` to `noise` for the notebook's numbers.

**One label could never change (mask 18).** The notebook marked the top 10% of pixels as hot, then judged how focused the picture was from the share of hot pixels. That share is always about 10%, so the answer was always "focused". The label is removed.

## Removed or reworded

- **Verdict labels**, such as "strong hierarchy", "center dominant" and "spiky". Their cut-offs were set by hand and never tested. The numbers behind them remain.
- **Statements about AI-generated images.** The notebook described what several masks typically show in them. No data for those statements came with it.
- **"Where would a human look first?"** (mask 14). The method does not establish that. It is also by Xiaodi Hou and Liqing Zhang ([CVPR 2007](https://doi.org/10.1109/CVPR.2007.383267)), not "Li et al." as the notebook says.
- **"Orthogonal" and "attention"** for the four numbers and their heatmap (masks 17 and 18). Neither was shown.

## Handled differently

- `combined` (mask 18) is left out unless you ask for it by name. In 101 of 112 museum pictures its center was within 2% of the exact middle, so it says almost nothing about the picture.
- A blank picture has no center. Most notebook cells reported one at the top left corner.
- Pictures are set to 1024 pixels on the long side unless you ask otherwise. The notebook used them as they came.
- Transparent areas are shown as white.

## Known limits, kept as they were

- The color masks subtract only 65% of each point's surroundings, so plain areas still count. They show how much of a color is present, not only where it changes.
- `combined` leaves the last few pixels at the right and bottom out of one of its four fields. Its overall scale also depends on a few extreme pixels: the oldest supported libraries shift the field by about 0.02, and its center by less than 0.001.
- `red_green` and `yellow_blue` look one way only. Green and blue score zero on the first, and blue scores zero on the second.

## Names

| Notebook | Here |
|---|---|
| 1. VTL Sobel / LAB-L | `edges` |
| 2. L−M Red-Green | `red_green` |
| 3. L+M−2S Yellow-Blue | `yellow_blue` |
| 4. VTL × L−M Confirmed Edges | `confirmed_edges` |
| 5. Cone Max Biological Ceiling | `any_cone` |
| 6. L−M in VTL Void Blind Spot | `hidden_color` |
| 7. S Cone 419nm | `blue_cone` |
| 8. Zone System Tonal Distribution | `zones` |
| 9. Local Contrast Ratio | `local_contrast` |
| 10. Canny Gap | `soft_edges` |
| 11. Orientation Field | `edge_direction` |
| 12. Beer-Lambert Warm/Cool | `warm_cool` |
| 13. DoG Blob Detector | `blobs` |
| 14. Spectral Residual Saliency | `saliency` |
| 15. Tonal Hierarchy (τ) | `light` |
| 16. Structural Mass Grid | `edge_grid` |
| 17. G1–G4 Compositional Fingerprint | `fingerprint` |
| 18. Weighted Attention Heatmap | `combined` |
| 19. Perona-Malik Noise Diagnostic | `noise` |
