"""Patient-level 5-fold cross-validation for SpectraLUSC.

Every patient is in the test set exactly once. Each fold has its own validation patient,
taken from the training patients and used only for early stopping and model selection.
Fold 0 is the original paper split (test P9+P10, validation P8).

Trainings per (fold, seed):
  baseline   SpectralFormer, weighted cross-entropy
  swa        + stochastic weight averaging
  sam        + SAM loss
  swa_sam    + SWA + SAM loss            (also evaluated with TTA -> config swa_sam_tta)
  lora       LoRA fine-tune of swa_sam   (evaluated with TTA -> config swa_sam_tta_lora)
  ft         control for lora: the same extra training of swa_sam, but full fine-tuning of all
             weights instead of LoRA (evaluated with TTA -> config swa_sam_tta_ft)

For every run the script saves softmax probabilities for the validation and test patients
(with and without TTA) in runs/<tag>/fold<f>_seed<s>_<config>.npz, plus one JSON line of
metrics in runs/<tag>/results.jsonl. Finished runs are skipped, so the script can be
stopped and restarted at any time.

Usage (from this folder):
  python run_cv.py --data "E:/project/lung/cse465/pretrain model/patch_dataset"
  python run_cv.py --select acc --tag select_acc          # accuracy-based selection, for comparison
  python run_cv.py --quick                                # 2-minute smoke test
  python run_cv.py --sign-canon --tag canon               # per-image PCA sign canonicalisation
  python run_cv.py --spec-aug sign --tag signaug          # random component sign flips in training
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

import spectralusc as S

# test patients, validation patient
FOLDS = [
    ([9, 10], 8),   # original paper split
    ([3, 4], 9),
    ([2, 5], 10),
    ([1, 6], 2),
    ([7, 8], 4),
]
TRAININGS = ["baseline", "swa", "sam", "swa_sam", "lora", "ft"]


def load_patches(root, log):
    """Load all splits into one float16 tensor (N, 25, 25, 30) plus labels and patient IDs."""
    root = Path(root)
    xs, ys, pids, imgs = [], [], [], []
    for split in ["train", "val", "test"]:
        pid_file = root / f"pid_{split}.npy"
        if not pid_file.exists():
            raise SystemExit(f"{pid_file} missing: run data/make_patient_ids.py first")
        Xm = np.load(root / f"X_{split}.npy", mmap_mode="r")
        X = torch.empty(Xm.shape, dtype=torch.float16)
        for i in range(0, len(Xm), 4096):
            X[i:i + 4096] = torch.from_numpy(np.ascontiguousarray(Xm[i:i + 4096])).half()
        xs.append(X)
        ys.append(np.load(root / f"y_{split}.npy").astype(np.int64))
        pids.append(np.load(pid_file))
        imgs.append(np.load(root / f"img_{split}.npy"))
        log(f"loaded {split}: {tuple(Xm.shape)}")
    return torch.cat(xs), np.concatenate(ys), np.concatenate(pids), np.concatenate(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../cse465/pretrain model/patch_dataset")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tag", default="select_macro_f1")
    ap.add_argument("--select", default="macro_f1", choices=["acc", "macro_f1", "tumor_f1"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(len(FOLDS))))
    ap.add_argument("--trainings", nargs="+", default=TRAININGS, choices=TRAININGS)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-aug", action="store_true", help="random flips/rotations during training")
    ap.add_argument("--sign-canon", action="store_true",
                    help="fix per-image PCA component signs (positive skewness) before training")
    ap.add_argument("--spec-aug", choices=["sign", "scale"], default=None,
                    help="spectral augmentation of the PCA components during training")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test: 60 patches/image, 2 epochs")
    args = ap.parse_args()

    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"=== start {time.strftime('%Y-%m-%d %H:%M:%S')} args={vars(args)}")
    X, y, pid, img = load_patches(args.data, log)

    if args.quick:
        keep = np.concatenate([np.flatnonzero(img == i)[::17] for i in np.unique(img)])
        X, y, pid, img = X[keep], y[keep], pid[keep], img[keep]
        args.epochs, args.patience, args.seeds = 2, 2, args.seeds[:1]
        log(f"quick mode: {len(y)} patches")

    if args.sign_canon:
        log(f"sign canonicalisation: flipped {S.canonicalize_signs(X, img)} of "
            f"{len(np.unique(img)) * X.shape[-1]} (image, component) pairs")

    device = torch.device(args.device)
    if device.type == "cuda":
        free = torch.cuda.mem_get_info()[0]
        if free > X.numel() * 2 + 1.5 * 2**30:
            X = X.to(device)
            log(f"patches cached on GPU ({X.numel() * 2 / 2**30:.2f} GiB)")
        else:
            log(f"GPU has {free / 2**30:.2f} GiB free: patches stay in CPU RAM")
    y_t = torch.from_numpy(y).to(X.device)

    for f in args.folds:
        test_p, val_p = FOLDS[f]
        te = np.flatnonzero(np.isin(pid, test_p))
        va = np.flatnonzero(pid == val_p)
        tr = np.flatnonzero(~np.isin(pid, test_p + [val_p]))
        counts = np.bincount(y[tr], minlength=S.NUM_CLASSES)
        cw = torch.tensor(counts.sum() / (S.NUM_CLASSES * counts), dtype=torch.float32, device=device)
        log(f"--- fold {f}: test {test_p} val P{val_p} | train {len(tr)} val {len(va)} test {len(te)}")

        for seed in args.seeds:
            def loader(idx, shuffle):
                return S.PatchBatches(X, y_t, idx, args.batch_size, shuffle, device, seed=seed,
                                      augment=args.train_aug and shuffle,
                                      spec_aug=args.spec_aug if shuffle else None)

            val_ld, test_ld = loader(va, False), loader(te, False)
            trained = {}

            for name in args.trainings:
                outputs = ["swa_sam", "swa_sam_tta"] if name == "swa_sam" else \
                          ["swa_sam_tta_lora"] if name == "lora" else \
                          ["swa_sam_tta_ft"] if name == "ft" else [name]
                files = [out / f"fold{f}_seed{seed}_{c}.npz" for c in outputs]
                if all(p.exists() for p in files) and name != "swa_sam":
                    log(f"skip fold {f} seed {seed} {name} (done)")
                    continue

                S.seed_all(seed)
                if name in ("lora", "ft"):
                    base = trained.get("swa_sam")
                    if base is None:
                        ck = out / f"fold{f}_seed{seed}_swa_sam.pt"
                        if not ck.exists():
                            log(f"{name} needs swa_sam weights for fold {f} seed {seed}; skipped")
                            continue
                        base = S.SpectralFormer().to(device)
                        base.load_state_dict(torch.load(ck, map_location=device))
                    model = copy.deepcopy(base)
                    model = (S.add_lora(model) if name == "lora" else model).to(device)
                else:
                    if all(p.exists() for p in files):
                        base = S.SpectralFormer().to(device)
                        base.load_state_dict(torch.load(out / f"fold{f}_seed{seed}_swa_sam.pt",
                                                        map_location=device))
                        trained["swa_sam"] = base
                        log(f"skip fold {f} seed {seed} swa_sam (done, weights reloaded for lora)")
                        continue
                    model = S.SpectralFormer().to(device)

                use_swa = name in ("swa", "swa_sam", "lora", "ft")
                use_sam = name in ("sam", "swa_sam", "lora", "ft")
                total, trainable = S.count_params(model)
                tag = f"f{f} s{seed} {name}"
                model, info = S.train(model, loader(tr, True), val_ld, y[va], cw, select=args.select,
                                      epochs=args.epochs, patience=args.patience, lr=args.lr,
                                      use_swa=use_swa, use_sam=use_sam, log=log, tag=tag)
                if name == "swa_sam":
                    trained["swa_sam"] = model
                    torch.save(model.state_dict(), out / f"fold{f}_seed{seed}_swa_sam.pt")

                for cfg in outputs:
                    tta = "tta" in cfg
                    p_val = S.predict_proba(model, val_ld, tta=tta)
                    p_test = S.predict_proba(model, test_ld, tta=tta)
                    np.savez_compressed(out / f"fold{f}_seed{seed}_{cfg}.npz",
                                        val_proba=p_val.astype(np.float32), val_y=y[va], val_pid=pid[va],
                                        test_proba=p_test.astype(np.float32), test_y=y[te],
                                        test_pid=pid[te], test_img=img[te])
                    row = {"fold": f, "seed": seed, "config": cfg, "select": args.select,
                           "test_patients": test_p, "val_patient": val_p, "tta": tta,
                           "params_total": total, "params_trainable": trainable,
                           "val": S.metrics(y[va], p_val), "test": S.metrics(y[te], p_test),
                           **{k: v for k, v in info.items() if k != "history"}}
                    with open(out / "results.jsonl", "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row) + "\n")
                    log(f"[{tag}] {cfg}: TEST acc {row['test']['acc']:.4f} mF1 {row['test']['macro_f1']:.4f} "
                        f"tF1 {row['test']['tumor_f1']:.4f} ({info['train_seconds']:.0f}s)")
                with open(out / f"fold{f}_seed{seed}_{name}_history.json", "w") as fh:
                    json.dump(info["history"], fh)

    log(f"=== done {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
