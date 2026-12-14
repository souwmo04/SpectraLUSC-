"""Row-normalised confusion matrix of one CV config, pooled over all folds and seeds."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

import spectralusc as S

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/select_macro_f1")
ap.add_argument("--config", default="swa_sam_tta_lora")
ap.add_argument("--out", default=None)
args = ap.parse_args()

files = sorted(Path(args.run).glob(f"fold*_seed*_{args.config}.npz"))
cm = np.zeros((S.NUM_CLASSES, S.NUM_CLASSES))
for p in files:
    d = np.load(p)
    cm += confusion_matrix(d["test_y"], d["test_proba"].argmax(1), labels=range(S.NUM_CLASSES))
cmn = cm / cm.sum(1, keepdims=True)
print(f"{len(files)} files")
print(np.round(cmn, 3))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.4, 2.9))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(S.NUM_CLASSES):
    for j in range(S.NUM_CLASSES):
        ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                color="white" if cmn[i, j] > 0.6 else "black", fontsize=8)
names = ["Non-Cell", "Non-Tumor\nCell", "Tumor\nCell", "Background"]
ax.set_xticks(range(4), names, fontsize=7)
ax.set_yticks(range(4), names, fontsize=7)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.ax.tick_params(labelsize=7)
fig.tight_layout(pad=0.3)
out = Path(args.out or Path(args.run) / f"cm_{args.config}.png")
fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved", out)
