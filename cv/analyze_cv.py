"""Summarise patient-level CV runs: mean ± std, 95% CIs, Wilcoxon tests, logit adjustment.

Reads runs/<tag>/fold*_seed*_<config>.npz written by run_cv.py and writes, in runs/<tag>/:
  summary.csv          one row per config: pooled metrics (mean ± std over seeds), fold mean ± std,
                       patient-bootstrap 95% CI, Wilcoxon p-value vs baseline (paired over patients)
  per_patient.csv      macro-F1 / Tumor F1 / accuracy for every config x test patient (seed-averaged)
  summary.md           the same tables as Markdown, ready to paste into the paper notes

Pooled metrics: within a seed, predictions of all 5 test folds are pooled (every patient once)
and scored together; the reported value is the mean ± std of that over seeds.

Logit adjustment (config suffix "+adj"): a bias b is added to the Tumor Cell log-probability.
b is chosen on each fold's validation patient (grid -1..3) to maximise validation macro-F1,
then applied unchanged to that fold's test patients. No test labels are used to choose b.

Usage: python analyze_cv.py --tag select_macro_f1 [--boot 2000]
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import spectralusc as S

ORDER = ["baseline", "swa", "sam", "swa_sam", "swa_sam_tta", "swa_sam_tta_lora"]
BIAS_GRID = np.round(np.arange(-1.0, 3.01, 0.1), 2)


def adjust(proba, b):
    logp = np.log(np.clip(proba, 1e-9, 1))
    logp[:, S.TUMOR] += b
    return logp


def best_bias(proba, y):
    scores = [S.metrics(y, adjust(proba, b))["macro_f1"] for b in BIAS_GRID]
    return float(BIAS_GRID[int(np.argmax(scores))])


def load(run_dir):
    """-> runs[config][seed] = list of dicts (one per fold)."""
    runs = defaultdict(lambda: defaultdict(list))
    pat = re.compile(r"fold(\d+)_seed(\d+)_(.+)\.npz$")
    for p in sorted(run_dir.glob("fold*_seed*_*.npz")):
        m = pat.search(p.name)
        f, s, cfg = int(m.group(1)), int(m.group(2)), m.group(3)
        d = dict(np.load(p))
        d["fold"] = f
        runs[cfg][s].append(d)
        b = best_bias(d["val_proba"], d["val_y"])
        runs[cfg + "+adj"][s].append({**d, "test_proba": adjust(d["test_proba"], b), "bias": b})

    # Seed ensemble ("+ens"): average the softmax outputs of all seeds per fold, scored as one run.
    for cfg in [c for c in list(runs) if not c.endswith("+adj")]:
        seeds = sorted(runs[cfg])
        if len(seeds) < 2:
            continue
        by_fold = defaultdict(list)
        for s in seeds:
            for d in runs[cfg][s]:
                by_fold[d["fold"]].append(d)
        for f, ds in sorted(by_fold.items()):
            if len(ds) != len(seeds):
                continue
            e = {**ds[0], "val_proba": np.mean([d["val_proba"] for d in ds], 0),
                 "test_proba": np.mean([d["test_proba"] for d in ds], 0)}
            runs[cfg + "+ens"][0].append(e)
            b = best_bias(e["val_proba"], e["val_y"])
            runs[cfg + "+ens+adj"][0].append({**e, "test_proba": adjust(e["test_proba"], b), "bias": b})
    return runs


def pooled(folds):
    y = np.concatenate([d["test_y"] for d in folds])
    pr = np.concatenate([d["test_proba"] for d in folds]).argmax(1)
    pid = np.concatenate([d["test_pid"] for d in folds])
    return y, pr, pid


def per_patient(y, pr, pid):
    return {int(p): S.metrics(y[pid == p], pr[pid == p]) for p in np.unique(pid)}


def bootstrap_ci(y, pr, pid, n_boot, rng):
    """95% CI by resampling patients with replacement (patients are the independent units)."""
    pats = np.unique(pid)
    groups = {p: np.flatnonzero(pid == p) for p in pats}
    out = defaultdict(list)
    for _ in range(n_boot):
        idx = np.concatenate([groups[p] for p in rng.choice(pats, len(pats), replace=True)])
        m = S.metrics(y[idx], pr[idx])
        for k in ("acc", "macro_f1", "tumor_f1"):
            out[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tag", default="select_macro_f1")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    run_dir = Path(args.out) / args.tag
    runs = load(run_dir)
    if not runs:
        raise SystemExit(f"no runs in {run_dir}")
    rng = np.random.default_rng(0)

    configs = [c for base in ORDER for c in (base, base + "+adj", base + "+ens", base + "+ens+adj") if c in runs]
    configs += sorted(set(runs) - set(configs))
    summary, patient_rows, patient_scores = [], [], {}

    for cfg in configs:
        n_folds = max(len(v) for v in runs[cfg].values())
        seeds = sorted(s for s in runs[cfg] if len(runs[cfg][s]) == n_folds)
        skipped = sorted(set(runs[cfg]) - set(seeds))
        if skipped:
            print(f"[{cfg}] seeds {skipped} not finished for all {n_folds} folds: left out")
        pooled_m, fold_m, pp_by_seed = defaultdict(list), defaultdict(list), []
        for s in seeds:
            y, pr, pid = pooled(runs[cfg][s])
            for k, v in S.metrics(y, pr).items():
                if k != "f1_per_class":
                    pooled_m[k].append(v)
            for d in runs[cfg][s]:
                for k, v in S.metrics(d["test_y"], d["test_proba"]).items():
                    if k != "f1_per_class":
                        fold_m[k].append(v)
            pp_by_seed.append(per_patient(y, pr, pid))

        # seed-averaged per-patient scores
        pats = sorted(pp_by_seed[0])
        pp = {p: {k: float(np.mean([d[p][k] for d in pp_by_seed])) for k in ("acc", "macro_f1", "tumor_f1")}
              for p in pats}
        patient_scores[cfg] = pp
        for p in pats:
            patient_rows.append({"config": cfg, "patient": f"P{p}", **pp[p]})

        # 95% CI: stack all seeds' pooled predictions, resample patients with replacement
        # (a drawn patient brings its predictions from every seed).
        ys, prs, pids = zip(*[pooled(runs[cfg][s]) for s in seeds])
        ci = bootstrap_ci(np.concatenate(ys), np.concatenate(prs), np.concatenate(pids), args.boot, rng)

        row = {"config": cfg, "seeds": len(seeds), "folds": n_folds}
        for k in ("acc", "macro_f1", "tumor_f1"):
            row[f"{k}_mean"] = np.mean(pooled_m[k])
            row[f"{k}_std_seeds"] = np.std(pooled_m[k])
            row[f"{k}_fold_mean"] = np.mean(fold_m[k])
            row[f"{k}_fold_std"] = np.std(fold_m[k])
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = ci[k]
        if cfg.endswith("+adj"):
            row["tumor_bias_mean"] = float(np.mean([d["bias"] for s in seeds for d in runs[cfg][s]]))
        summary.append(row)

    # Wilcoxon signed-rank vs baseline, paired over test patients (seed-averaged scores)
    base = patient_scores.get("baseline")
    for row in summary:
        cfg = row["config"]
        if base is None or cfg == "baseline":
            continue
        pats = sorted(set(base) & set(patient_scores[cfg]))
        for k in ("macro_f1", "tumor_f1"):
            a = [patient_scores[cfg][p][k] for p in pats]
            b = [base[p][k] for p in pats]
            diff = np.subtract(a, b)
            row[f"{k}_wilcoxon_p"] = float(wilcoxon(a, b).pvalue) if np.any(diff != 0) else 1.0
            row[f"{k}_patients_improved"] = f"{int((diff > 0).sum())}/{len(pats)}"

    df = pd.DataFrame(summary)
    df.to_csv(run_dir / "summary.csv", index=False)
    pdf = pd.DataFrame(patient_rows)
    pdf.to_csv(run_dir / "per_patient.csv", index=False)

    def fmt(r, k):
        return (f"{100 * r[f'{k}_mean']:.2f} ± {100 * r[f'{k}_std_seeds']:.2f} "
                f"[{100 * r[f'{k}_ci_low']:.1f}, {100 * r[f'{k}_ci_high']:.1f}]")

    lines = [f"# CV summary ({args.tag})", "",
             "Pooled over the 5 test folds (each patient tested once); mean ± std over seeds; "
             "[95% patient-bootstrap CI]. p = Wilcoxon signed-rank vs baseline over 10 patients.", "",
             "| Config | Accuracy (%) | Macro-F1 (%) | Tumor F1 (%) | p (macro-F1) | p (Tumor F1) | Tumor F1 better |",
             "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        pm = r.get("macro_f1_wilcoxon_p", np.nan)
        pt = r.get("tumor_f1_wilcoxon_p", np.nan)
        lines.append(f"| {r['config']} | {fmt(r, 'acc')} | {fmt(r, 'macro_f1')} | {fmt(r, 'tumor_f1')} | "
                     f"{'' if pd.isna(pm) else f'{pm:.3f}'} | {'' if pd.isna(pt) else f'{pt:.3f}'} | "
                     f"{r.get('tumor_f1_patients_improved', '') if isinstance(r.get('tumor_f1_patients_improved'), str) else ''} |")
    lines += ["", "## Fold-level mean ± std (5 folds x seeds)", "",
              "| Config | Accuracy (%) | Macro-F1 (%) | Tumor F1 (%) |", "|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['config']} | " + " | ".join(
            f"{100 * r[f'{k}_fold_mean']:.2f} ± {100 * r[f'{k}_fold_std']:.2f}"
            for k in ("acc", "macro_f1", "tumor_f1")) + " |")
    lines += ["", "## Per-patient macro-F1 (%), seed-averaged", ""]
    wide = pdf.pivot(index="patient", columns="config", values="macro_f1") * 100
    wide = wide.reindex(sorted(wide.index, key=lambda s: int(s[1:])))
    lines.append(wide.round(1).to_markdown())
    lines += ["", "## Per-patient Tumor F1 (%), seed-averaged", ""]
    wide = pdf.pivot(index="patient", columns="config", values="tumor_f1") * 100
    wide = wide.reindex(sorted(wide.index, key=lambda s: int(s[1:])))
    lines.append(wide.round(1).to_markdown())
    (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6 + len(df)]))
    print(f"\nWrote {run_dir / 'summary.csv'}, per_patient.csv, summary.md")


if __name__ == "__main__":
    main()
