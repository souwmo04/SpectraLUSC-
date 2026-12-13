# Data

Dataset: **HMI-LUSC** (62 hyperspectral microscopic images, 10 patients, 61 bands, 450–750 nm),
figshare article 30188080. Preprocessing code: https://github.com/Intelligent-Imaging-Center/HMI-LUSC
(our changes to it are in `../upstream_changes/preprocess.diff`).

The patch files (`X_/y_{train,val,test}.npy`, 25×25×30, about 4.6 GB) are not stored in this repo.
See `PATCH_DATASET_README.txt` for how they were made.

## Patient IDs for cross-validation

`make_patient_ids.py` recovers which patient and image each patch came from, so the existing
patch files can be used for patient-level cross-validation:

```
python make_patient_ids.py "<path to patch_dataset>"
```

It writes `pid_{split}.npy` (patient 1–10) and `img_{split}.npy` (image index) next to the patches.

| Patient | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Images | 5 | 3 | 14 | 3 | 13 | 8 | 6 | 3 | 4 | 3 |
| Patches | 5000 | 3000 | 14000 | 2700 | 13000 | 8000 | 6000 | 3000 | 4000 | 3000 |
