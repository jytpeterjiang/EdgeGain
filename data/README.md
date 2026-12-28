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

The 17 unlabeled photographs in Section 5.3 come from the [BNBU campus gallery](https://www.bnbu.edu.cn/campus_life/campus_photos.htm).
