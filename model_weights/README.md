# Model files

| File | Role |
| --- | --- |
| `PIDNet_S_Cityscapes_val.pt` | Official PIDNet-S weights for E0 and the frozen features used by all methods |
| `native_2_ep4.pt` | E1 segmentation head after four epochs with boundary weight 2 |
| `final/epoch4.pt` | Shared 53?128?128?19 residual MLP trained on 2,825 images |
| `G3/gain.joblib` | Gain-only regressor on uncertainty candidates |
| `B/gain.joblib` | EdgeGain regressor on boundary-guided candidates with triple boundary weights |

The two regressors use scikit-learn 1.6.1. Load only trusted joblib files. Intermediate fold heads supply training targets and are unnecessary for inference.

[Official PIDNet model collection](https://drive.google.com/drive/folders/0BySIOtxxULinfjlGdGFiT3NQVUdLVDBxWnhhTjB4VXNBRkFOa281WHlkektYY2VBcWVZb1k?resourcekey=0-w0JIXUekD-FCW-Rm1Z-HfQ&usp=sharing)
