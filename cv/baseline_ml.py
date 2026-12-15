"""Classical spectral baselines (random forest, linear SVM) in the same patient-level CV.

Features per patch: the 30 PCA values of the centre pixel plus the 30 values averaged over the
25 x 25 patch (60 features), standardised on the training patients of each fold. The folds,
validation patients and seeds are those of run_cv.py, and the outputs use the same .npz format,
so compare_tags.py can compare them with the deep models:
  runs/<tag>/fold<f>_seed<s>_<rf|svm>.npz

Usage: python baseline_ml.py --data "E:/project/lung/cse465/pretrain model/patch_dataset"
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import spectralusc as S
from run_cv import FOLDS


def features(root):
    root = Path(root)
    fs, ys, pids, imgs = [], [], [], []
    for split in ["train", "val", "test"]:
        X = np.load(root / f"X_{split}.npy", mmap_mode="r")
        c = X.shape[1] // 2
        parts = []
        for i in range(0, len(X), 4096):
            xb = np.asarray(X[i:i + 4096], dtype=np.float32)
            parts.append(np.concatenate([xb[:, c, c, :], xb.mean((1, 2))], 1))
        fs.append(np.concatenate(parts))
        ys.append(np.load(root / f"y_{split}.npy").astype(np.int64))
        pids.append(np.load(root / f"pid_{split}.npy"))
        imgs.append(np.load(root / f"img_{split}.npy"))
    return np.concatenate(fs), np.concatenate(ys), np.concatenate(pids), np.concatenate(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../cse465/pretrain model/patch_dataset")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tag", default="ml_baselines")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)

    F, y, pid, img = features(args.data)
    print(f"features {F.shape}", flush=True)
    for f, (test_p, val_p) in enumerate(FOLDS):
        te = np.flatnonzero(np.isin(pid, test_p))
        va = np.flatnonzero(pid == val_p)
        tr = np.flatnonzero(~np.isin(pid, test_p + [val_p]))
        sc = StandardScaler().fit(F[tr])
        Ftr, Fva, Fte = sc.transform(F[tr]), sc.transform(F[va]), sc.transform(F[te])
        for seed in args.seeds:
            models = {
                "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                             n_jobs=-1, random_state=seed),
                "svm": LinearSVC(C=1.0, class_weight="balanced", random_state=seed, max_iter=5000),
            }
            for name, m in models.items():
                t0 = time.time()
                m.fit(Ftr, y[tr])
                if name == "rf":
                    pva, pte = m.predict_proba(Fva), m.predict_proba(Fte)
                else:
                    pva, pte = softmax(m.decision_function(Fva), 1), softmax(m.decision_function(Fte), 1)
                np.savez_compressed(out / f"fold{f}_seed{seed}_{name}.npz",
                                    val_proba=pva.astype(np.float32), val_y=y[va], val_pid=pid[va],
                                    test_proba=pte.astype(np.float32), test_y=y[te], test_pid=pid[te],
                                    test_img=img[te])
                mt = S.metrics(y[te], pte)
                print(f"fold {f} seed {seed} {name}: acc {mt['acc']:.4f} mF1 {mt['macro_f1']:.4f} "
                      f"tF1 {mt['tumor_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
