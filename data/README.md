# Data sources

## Cityscapes

Use your registered Cityscapes account to download the data in either of two ways.

- **Browser** – Visit the [Cityscapes download page](https://www.cityscapes-dataset.com/downloads/).
- **Command line** – Install [cityscapesScripts](https://github.com/mcordts/cityscapesScripts) with `python -m pip install cityscapesscripts` and use `csDownload`. Run `csDownload --help` for options.

Download **leftImg8bit_trainvaltest.zip** for the left camera images and **gtFine_trainvaltest.zip** for the fine annotations. Extract both archives under the same root.

```text
data/cityscapes/
  leftImg8bit/{train,val}/<city>/<city>_<sequence>_<frame>_leftImg8bit.png
  gtFine/{train,val}/<city>/<city>_<sequence>_<frame>_gtFine_labelIds.png
```

Alternatively, set `CITYSCAPES` to the folder containing `leftImg8bit` and `gtFine`. Keep the original label IDs. The loader maps them to 19 training classes and assigns void pixels to 255. Evaluation needs only the 500 validation pairs. Training uses 2,825 pairs and reserves 150 for development. The file lists are under [src/splits](../src/splits).

## BNBU campus photographs

The [BNBU campus gallery](https://www.bnbu.edu.cn/campus_life/campus_photos.htm) provided the 17 unlabeled images used in Section 5.3. [The photo manifest](../output/campus.csv) gives each filename, gallery page, source SHA-256 and edit counts. The team preserved aspect ratios and cropped the center to 2,048 × 1,024 pixels. The separate full football-field image in Figure 4 used padding and trimming. Counts describe prediction changes only.

The submission includes source links and split metadata. Download the images separately from their providers.
