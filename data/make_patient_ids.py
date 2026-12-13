"""Recover patient and image IDs for the existing HMI-LUSC patch files.

The patch files (X_/y_{train,val,test}.npy) were built by concatenating images in
sorted file order (P1_..., P2_..., ...). Each image contributes patches in a fixed
class order: Tumor Cell (2), Non-Tumor Cell (1), Non-Cell (0), Background (3)
(see generateIndexPair in HMI-LUSC/SampleTraining/utils.py). A drop in that order
marks the start of a new image. Images per patient come from the figshare
release (article 30188080): P1 5, P2 3, P3 14, P4 3, P5 13, P6 8, P7 6, P8 3,
P9 4, P10 3 (62 images).

Writes pid_{split}.npy (patient number 1..10) and img_{split}.npy (global image
index) next to the patch files.

Usage: python make_patient_ids.py "<path to patch_dataset>"
"""
import sys
from pathlib import Path

import numpy as np

IMAGES_PER_PATIENT = {1: 5, 2: 3, 3: 14, 4: 3, 5: 13, 6: 8, 7: 6, 8: 3, 9: 4, 10: 3}
SPLITS = {"train": [1, 2, 3, 4, 5, 6, 7], "val": [8], "test": [9, 10]}
CLASS_ORDER = {2: 0, 1: 1, 0: 2, 3: 3}


def image_starts(y):
    rank = np.vectorize(CLASS_ORDER.get)(y)
    return np.r_[0, np.flatnonzero(np.diff(rank) < 0) + 1]


def main(root):
    root = Path(root)
    img_offset = 0
    for split, patients in SPLITS.items():
        y = np.load(root / f"y_{split}.npy")
        starts = image_starts(y)
        expected = sum(IMAGES_PER_PATIENT[p] for p in patients)
        if len(starts) != expected:
            raise SystemExit(f"{split}: found {len(starts)} images, expected {expected}")
        ends = np.r_[starts[1:], len(y)]
        img_patient = np.repeat(patients, [IMAGES_PER_PATIENT[p] for p in patients])
        pid = np.empty(len(y), dtype=np.int8)
        img = np.empty(len(y), dtype=np.int16)
        for k, (s, e) in enumerate(zip(starts, ends)):
            pid[s:e] = img_patient[k]
            img[s:e] = img_offset + k
        img_offset += len(starts)
        np.save(root / f"pid_{split}.npy", pid)
        np.save(root / f"img_{split}.npy", img)
        counts = {int(p): int((pid == p).sum()) for p in patients}
        print(f"{split}: {len(y)} patches, {len(starts)} images, per patient {counts}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
