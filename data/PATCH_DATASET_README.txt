HMI-LUSC Patch Dataset (patient-wise split)
=============================================

Files:
- X_train.npy, y_train.npy  -> Patients P1-P7 (51,700 patches)
- X_val.npy,   y_val.npy    -> Patient P8      (3,000 patches)
- X_test.npy,  y_test.npy   -> Patients P9-P10 (7,000 patches)

Shape: X = (N, 25, 25, 30)  -> N patches, 25x25 spatial size, 30 PCA-reduced spectral bands
       y = (N,)             -> labels: 0=Non-Cell, 1=Non-Tumor Cell, 2=Tumor Cell, 3=Background

How to load:
    import numpy as np
    X_train = np.load("X_train.npy")
    y_train = np.load("y_train.npy")

IMPORTANT: 
- Do NOT mix patients across splits — this is already patient-wise separated 
  (no patient appears in more than one split) to avoid data leakage.
- Use these exact train/val/test sets for all 6 models so results are comparable.
- Same settings used: patch_size=25, pca_components=30, patch_stride=10.