"""Compare configs across CV run folders (tags), e.g. the original runs vs sign canonicalisation.

For every (tag, config) it prints pooled accuracy / macro-F1 / Tumor Cell F1 (mean ± std over
seeds; within a seed all five test folds are pooled, so every patient counts once), and a paired
Wilcoxon test over the 10 patients (seed-averaged per-patient macro-F1 and Tumor F1) against a
reference (tag, config).

Usage:
  python compare_tags.py --ref select_macro_f1:baseline \
      --runs select_macro_f1:swa_sam_tta_lora canon:baseline canon:swa_sam_tta_lora
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import spectralusc as S


def load(run_dir, cfg):
    """-> {seed: (y, pred, pid)} with the five test folds pooled."""
    pat = re.compile(rf"fold(\d+)_seed(\d+)_{re.escape(cfg)}\.npz$")
    by_seed = defaultdict(list)
    for p in sorted(run_dir.glob(f"fold*_seed*_{cfg}.npz")):
        m = pat.search(p.name)
        if m:
            by_seed[int(m.group(2))].append(dict(np.load(p)))
    out = {}
    for s, ds in by_seed.items():
        if len(ds) != 5:
            continue
        out[s] = (np.concatenate([d["test_y"] for d in ds]),
                  np.concatenate([d["test_proba"] for d in ds]).argmax(1),
                  np.concatenate([d["test_pid"] for d in ds]))
    return out


def summarise(runs):
    pooled = {k: [S.metrics(y, pr)[k] for y, pr, _ in runs.values()] for k in ("acc", "macro_f1", "tumor_f1")}
    pats = np.unique(next(iter(runs.values()))[2])
    pp = {k: np.array([np.mean([S.metrics(y[pid == p], pr[pid == p])[k] for y, pr, pid in runs.values()])
                       for p in pats]) for k in ("macro_f1", "tumor_f1")}
    return pooled, pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs")
    ap.add_argument("--ref", default="select_macro_f1:baseline")
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()

    def get(spec):
        tag, cfg = spec.split(":")
        runs = load(Path(args.out) / tag, cfg)
        if not runs:
            raise SystemExit(f"no complete runs for {spec}")
        return summarise(runs) + (len(runs),)

    _, ref_pp, _ = get(args.ref)
    print(f"reference for Wilcoxon: {args.ref}")
    print(f"{'run':42s} {'n':>2s} {'acc':>13s} {'macro-F1':>13s} {'tumor-F1':>13s} {'p(mF1)':>7s} {'p(tF1)':>7s}")
    for spec in args.runs:
        pooled, pp, n = get(spec)
        cells = [f"{100 * np.mean(pooled[k]):5.1f} ± {100 * np.std(pooled[k]):4.1f}" for k in ("acc", "macro_f1", "tumor_f1")]
        ps = []
        for k in ("macro_f1", "tumor_f1"):
            d = pp[k] - ref_pp[k]
            ps.append(f"{wilcoxon(d).pvalue:7.3f}" if spec != args.ref and np.any(d != 0) else f"{'-':>7s}")
        print(f"{spec:42s} {n:2d} {cells[0]:>13s} {cells[1]:>13s} {cells[2]:>13s} {ps[0]} {ps[1]}")


if __name__ == "__main__":
    main()
