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

We selected 17 unlabeled photographs from the [BNBU campus gallery](https://www.bnbu.edu.cn/campus_life/campus_photos.htm). Each link below opens the original JPEG. The [per-photo results](../output/campus.csv) use the same IDs and include the original filenames, source hashes and edit counts.

For Section 5.3, we preserved each image's aspect ratio and took a 2,048 × 1,024 center crop. Figure 4 shows the football match (P17, top) and the main entrance (P12, bottom). The separate full-frame football example uses a different image size. Its 896 label changes are excluded from the crop totals.

| ID | Original photograph | Figure 4 |
| --- | --- | --- |
| P01 | [Phase II campus from above](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5o7CCYMzV7oRCanQzN8n7rVUmQVL8lqYMml8MmnVLlUPoRv0gihFp2hmCIa0MShRoShVnSyZLRrkMmvDM7nfo7rRol7bnmUiLRGsLlWfoRQFUNr7Ll-bU4AFMzAkMzA7LSb/v2veo4Oe6ITmCDZ0qIbtpYyxLYyxLYbw62p8c&oid=1678407622&e=.jpg) |  |
| P02 | [Phase II courtyard](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5MR-CsoRWVLRlioQR7DU4N4MRrfLN7q8M8rRLmrfU4l8MNC0gihFp2hmCIa0LSyZUSyZUYy4oRQ7LR7bMmGPUz6RL7lsozG8o7-Zo7l8M4rFUmTRozGYn7VFUlVVM4AVgtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P03 | [Phase II walkway](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5L4CCDoRUanln2oQzW7nRMfnRLPL4rqkoznkL4AfLNrfL7U0gihFp2hmCIa0n1hkokyPokysUln2oRAfoR67L7M7LNnfUNn7MR7YoRWRMRnFnNV2MRGDLzVFUNnknzC8gtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P04 | [Teaching building balconies](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5o7rCkozLaL4-bMQlUPLNQRL8C8Umvq8o7-YUm-iozMfMl-0gihFp2hmCIa0MSh7LkysL1ybMm-aoz6RnzMRMlLaLlCiMRUanzQkUNVfM7QFnll4L7-PM4rFoRT7MmfRgtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P05 | [Pedestrian bridge](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5U8rCVn7UbLm9bLQ7rfLz7anz7bnlnqfnzrVUz-4ozlYLll0gihFp2hmCIa0U1yYMYhkoSybM4-4nmG8LNCiMlV7LlCsnz-ZnzlioRCPnRQFMRNbU4GDnlQFolMVLNLJqjfjo4OeosrXCDMJgDTJQty0gzL0gzLJqdpnx&oid=1678407622&e=.jpg) |  |
| P06 | [Pedestrians and streetlights](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5nRvCDM4f2Uz62oQ7M2Um6VMR62L4-qPMzCiL8laUl-iMm-0gihFp2hmCIa0MYhVMSyPn1h7Lm78n7L4olL4MmNPUlVVLl-PMRl8UlUZLznFnmV7U4N4UNnFM4T2MRV2gtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P07 | [Sports hall](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5UmTC2Mm9ZLmNDLQzWkLzCPnlUDU4UqbMRfRLl74L8-ZM7-0gihFp2hmCIa0LYyZUYyPUYhkUmUPLmNsUmGsU4Q7Um6VU4GDnRUaoRWVUlMFLzQkM4Gio7nFUm94U4v4gtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P08 | [Library signs](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5o7CC4oz94MNnkMQzMRLmQ2M4WVnm6qVMNU8n7-DUN78Mz90gihFp2hmCIa0LShRMkyZU1hRUmNio7LYLR-8MlMRnm78L8CaLRLaoz78UmfFU8n2M7-8oRMFM4vio7rfgtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P09 | [Student and faculty activity center](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5MR6C7nlUPnm7PMQz6fnRC8ozfVUlVqVMlQVMlrkUNUDMm70gihFp2hmCIa0U1hRUYy8U1ysMNn7nN-boRWfL8Lso7-Zozn7LRTRU4Tko7QFollPnR-sozMFUmrVUmffgtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P10 | [Sports field](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5U8MCfLlVfoRG4oQRlPnNl8M4AkM7UqYLm9bM4WkLmWRnmU0gihFp2hmCIa0n1h2n1y4n1ybL7-ZUm-8nm7PM7l4nRviM7UPoz94nRTRL7MFL4nfLRf7MR6FMzGiMRCJqjfjo4OeosrXCDMJgDTJQty0gzL0gzLJqdpnx&oid=1678407622&e=.jpg) |  |
| P11 | [Campus plaza](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5M4vCbUmCDLRLaMQ47iM4-bUm9snRNq8MR9bL7lZnlWfnlL0gihFp2hmCIa0U1yYL1y8okh2MRVRU8VkLzTVMmM2Mll8LmnRL8Q7UzTVLNMFozUZoRQ7ozVFMRn7LR7Jqjfjo4OeosrXCDMJgDTJQty0gzL0gzLJqdpnx&oid=1678407622&e=.jpg) |  |
| P12 | [Main entrance](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5UlVCRnNn2nmAfUQN-8MRlsnlLYU4TqRLlCiUllbMzlYM4l0gihFp2hmCIa0nSybLSyaMkyDU4LbLRGaUmAfozfVUNWVMR-PLzV7n7LsMmTFMzLsLR7sL4fFM8QkMz9agtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) | Bottom |
| P13 | [Field sports](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5U4TCfnmNPUz-4UQmN4L7MVUmM2ozTq2Lm62nlLZnmlYo7L0gihFp2hmCIa0U1y8okyiLkyDL4QfUzTfo7nfLRAkL87sL47ZM4T2MR6VM7MFnm7aMRMfMmWFM8r7M4lZgtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P14 | [Road between buildings](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5M8CCsM4WRL4n2nQNCsoll4Uz7PLRUqYol7YM7U8M8W2nRL0gihFp2hmCIa0UShVnkyDMYyZLmnVLNrRL7liU8lZMz74ozVfL4UDn7lPUNrFM7LiMmv8MlVFU4T2L7-igtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P15 | [Bus stop](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5LNLCZLRT7nNlZMQNCsnzV2L77sollq8MmW2M49Do7VVolU0gihFp2hmCIa0n1y8UShfn1hfMlMkLR7ZnNMfnNLDolQfLRfkLRN8nN-DMzAFUzCYnmNZnmfFMmCPnmvJqjfjo4OeosrXCDMJgDTJQty0gzL0gzLJqdpnx&oid=1678407622&e=.jpg) |  |
| P16 | [Street signs](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5olLCaMRNanRrRoQR9YMlCPMzGZo7CqbLzMRnzG4nmU4nz-0gihFp2hmCIa0oSh7n1hkLkh2M8rVoRlDM4A7LRNYn7CsMmG8o7nfL7-DMNQFnzM7UlnfLlrFLm7iLlUigtXaQ4Oeo4xiqIMmp1hXptQ0gY84gY84gtA8pUpcc&oid=1678407622&e=.jpg) |  |
| P17 | [Football match](https://www.bnbu.edu.cn/virtual_attach_file.vsb?afc=5LNMC7nzl8L4lanQNVVUmVVnmVVnR-q4nznfnzT7M4WRU4C0gihFp2hmCIa0MSybnSyioSy8LzVfolnVMRv4UzN4M8nVnm9DnNVknmAkoR6FLNrkUlrVnNVFM4W7M8-Jqjfjo4OeosrXCDMJgDTJQty0gzL0gzLJqdpnx&oid=1678407622&e=.jpg) | Top |
