"""Cross-validated explainability analysis for the final SpectraLUSC pipeline.

The original paper explained one model on single patches (attention rollout, gradient
saliency, 50 Tumor Cell patches). This script extends that analysis to all five
cross-validation folds, so every one of the ten patients is explained by a model that
never saw them:

1. The final model of each fold (seed 0) is rebuilt: the saved SWA+SAM weights are
   loaded and LoRA is fine-tuned exactly as in run_cv.py (same seed, data order and
   settings). Agreement with the saved CV test predictions is reported.
2. Integrated Gradients (zero baseline = the image's mean spectrum, because the PCA is
   whitened per image) of the Tumor-vs-Non-Tumor logit margin, for four groups of test
   patches: correct Tumor (TP), Tumor missed as Non-Tumor (FN), Non-Tumor called Tumor
   (FP) and correct Non-Tumor (TN).
3. Component importance per group with patient-bootstrap 95% CIs, and the stability of
   the component ranking across the five independently trained fold models (Spearman).
4. Faithfulness (deletion test): components are ranked by IG on each fold's VALIDATION
   patient, then the top-k are set to the baseline on the TEST patients and the drop in
   macro-F1 and Tumor Cell F1 (with TTA) is compared with deleting k random components
   and the k least important ones.
5. Spatial attribution: share of |IG| as a function of distance from the patch centre.

Usage (after run_cv.py has finished):
  python xai_cv.py --data "E:/project/lung/cse465/pretrain model/patch_dataset"
Outputs go to runs/<tag>/xai/: xai_summary.json, xai_summary.md, fig_xai_cv.png/.pdf
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

import spectralusc as S
from run_cv import FOLDS, load_patches

NT, T = 1, 2  # Non-Tumor Cell, Tumor Cell
GROUPS = ["TP", "FN", "FP", "TN"]
GROUP_LABEL = {"TP": "Tumor, correct", "FN": "Tumor missed (as Non-Tumor)",
               "FP": "Non-Tumor called Tumor", "TN": "Non-Tumor, correct"}


def margin(model, x):
    z = model(x)
    return z[:, T] - z[:, NT]


def integrated_gradients(model, x, steps=32, chunk=16):
    """IG of the Tumor-vs-Non-Tumor margin w.r.t. x (B,H,W,C), zero baseline.
    Returns attributions (B,H,W,C) and the completeness error |sum IG - (f(x)-f(0))|."""
    model.eval()
    alphas = (torch.arange(steps, device=x.device, dtype=torch.float32) + 0.5) / steps
    attrs = []
    for i in range(0, len(x), chunk):
        xb = x[i:i + chunk]
        grad_sum = torch.zeros_like(xb)
        for a in alphas:
            xi = (a * xb).requires_grad_(True)
            g, = torch.autograd.grad(margin(model, xi).sum(), xi)
            grad_sum += g
        attrs.append(xb * grad_sum / steps)
    attr = torch.cat(attrs)
    with torch.no_grad():
        delta = margin(model, x) - margin(model, torch.zeros_like(x))
    err = (attr.flatten(1).sum(1) - delta).abs() / (delta.abs() + 1e-6)
    return attr, err


@torch.no_grad()
def proba_tta(model, X, idx, device, drop=None, bs=512):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        xb = X[torch.as_tensor(idx[i:i + bs]).to(X.device)].to(device).float()
        if drop is not None and len(drop):
            xb[..., list(drop)] = 0.0
        out.append(torch.stack([torch.softmax(model(v), 1) for v in S.tta_views(xb)]).mean(0).cpu())
    return torch.cat(out).numpy()


def patient_bootstrap(per_patient, n_boot=2000, seed=0):
    """per_patient: (P, D) means -> mean (D,), lo (D,), hi (D,) over patient resamples."""
    rng = np.random.default_rng(seed)
    P = len(per_patient)
    boots = np.stack([per_patient[rng.integers(0, P, P)].mean(0) for _ in range(n_boot)])
    return per_patient.mean(0), np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)


def plot_figure(summary, out):
    """Draw fig_xai_cv.png/.pdf from the summary dict (as saved in xai_summary.json)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.9), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    groups, dele = summary["groups"], summary["deletion"]
    ks = sorted(int(k) for k in dele["top"]["tumor_f1"])
    ring_share = np.array(summary["spatial"]["ring_share"])
    ring_area = np.array(summary["spatial"]["ring_area"])
    nshow = 10
    xs = np.arange(1, nshow + 1)
    colors = {"TP": "#b2182b", "FN": "#ef8a62", "FP": "#67a9cf", "TN": "#2166ac"}
    w = 0.2
    for i, g in enumerate(["TP", "FN", "FP", "TN"]):
        if g not in groups:
            continue
        d = groups[g]
        m = 100 * np.array(d["share_mean"][:nshow])
        e = 100 * np.stack([m / 100 - np.array(d["share_lo"][:nshow]), np.array(d["share_hi"][:nshow]) - m / 100])
        ax[0].bar(xs + (i - 1.5) * w, m, w, yerr=e, capsize=1, error_kw={"lw": 0.5}, color=colors[g],
                  label={"TP": "Tumor (correct)", "FN": "Tumor missed", "FP": "false Tumor",
                         "TN": "Non-Tumor (correct)"}[g])
    ax[0].set_xticks(xs)
    ax[0].set_xlabel("PCA component")
    ax[0].set_ylabel("share of |IG| (%)")
    ax[0].set_title("(a) Component importance, all folds", fontsize=7)
    ax[0].set_ylim(0, 1.4 * ax[0].get_ylim()[1])
    ax[0].legend(frameon=False, fontsize=6, ncol=2, loc="upper right")
    for kind, st, lab in (("top", "-o", "most important (val.)"), ("random", "--s", "random"),
                          ("bottom", ":^", "least important (val.)")):
        ax[1].plot(ks, [100 * dele[kind]["tumor_f1"][str(k)]["mean_drop"] if str(k) in dele[kind]["tumor_f1"] else dele[kind]["tumor_f1"][k]["mean_drop"] for k in ks], st, ms=2.5, lw=0.8, label=lab)
    ax[1].set_xlabel("components removed (k)")
    ax[1].set_ylabel("Tumor Cell F1 drop (pp)")
    ax[1].set_title("(b) Deletion test", fontsize=7)
    ax[1].legend(frameon=False, fontsize=5.5)
    rings = np.arange(len(ring_share))
    ax[2].bar(rings, 100 * ring_share / ring_area / 100, color="#555555", width=0.8)
    ax[2].axhline(1.0, color="k", lw=0.5, ls="--")
    ax[2].set_xlabel("ring distance from centre (px)")
    ax[2].set_ylabel("|IG| density / uniform")
    ax[2].set_title("(c) Spatial attribution", fontsize=7)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_xai_cv.png", dpi=300)
    fig.savefig(out / "fig_xai_cv.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../cse465/pretrain model/patch_dataset")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="select_macro_f1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-group", type=int, default=250, help="test patches per group and fold")
    ap.add_argument("--val-n", type=int, default=300, help="validation patches for the ranking")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--random-draws", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="output folder (default runs/<tag>/xai)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--replot", action="store_true", help="only redraw the figure from xai_summary.json")
    args = ap.parse_args()

    run_dir = Path(args.runs) / args.tag
    out = Path(args.out) if args.out else run_dir / "xai"
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        with open(out / "xai_summary.json") as fh:
            plot_figure(json.load(fh), out)
        print(f"redrew {out / 'fig_xai_cv.pdf'}")
        return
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
        args.per_group, args.val_n, args.steps, args.random_draws = 20, 40, 8, 2
    device = torch.device(args.device)
    if device.type == "cuda" and torch.cuda.mem_get_info()[0] > X.numel() * 2 + 1.5 * 2**30:
        X = X.to(device)
    y_t = torch.from_numpy(y).to(X.device)
    C = X.shape[-1]
    H = X.shape[1]
    rng = np.random.default_rng(args.seed)
    folds = [0] if args.quick else list(range(len(FOLDS)))
    ks = [1, 2, 3, 5, 10]

    comp = {g: [] for g in GROUPS}          # per patch signed component attribution (C,)
    comp_abs = {g: [] for g in GROUPS}      # per patch |attribution| share per component
    comp_pid = {g: [] for g in GROUPS}
    spatial = []                             # per patch |IG| summed over components (H,W), normalised
    fold_rank, ig_err, agreement, deletion = {}, [], {}, {}

    for f in folds:
        test_p, val_p = FOLDS[f]
        te = np.flatnonzero(np.isin(pid, test_p))
        va = np.flatnonzero(pid == val_p)
        tr = np.flatnonzero(~np.isin(pid, test_p + [val_p]))
        counts = np.bincount(y[tr], minlength=S.NUM_CLASSES)
        cw = torch.tensor(counts.sum() / (S.NUM_CLASSES * counts), dtype=torch.float32, device=device)

        def loader(idx, shuffle):
            return S.PatchBatches(X, y_t, idx, 256, shuffle, device, seed=args.seed, augment=False)

        # ---- rebuild the final model of this fold (same procedure as run_cv.py)
        ck = out / f"fold{f}_seed{args.seed}_lora.pt"
        base = S.SpectralFormer().to(device)
        base.load_state_dict(torch.load(run_dir / f"fold{f}_seed{args.seed}_swa_sam.pt",
                                        map_location=device))
        S.seed_all(args.seed)
        model = S.add_lora(copy.deepcopy(base)).to(device)
        if ck.exists():
            model.load_state_dict(torch.load(ck, map_location=device))
            log(f"fold {f}: LoRA weights loaded")
        else:
            model, _ = S.train(model, loader(tr, True), loader(va, False), y[va], cw,
                               select="macro_f1" if "macro" in args.tag else "acc",
                               use_swa=True, use_sam=True, log=lambda m: None, tag=f"xai f{f}")
            torch.save(model.state_dict(), ck)
        model.eval()
        p_test = proba_tta(model, X, te, device)
        pred = p_test.argmax(1)
        saved = run_dir / f"fold{f}_seed{args.seed}_swa_sam_tta_lora.npz"
        if saved.exists() and len(np.load(saved)["test_y"]) == len(pred):
            ref = np.load(saved)["test_proba"].argmax(1)
            agreement[f] = float((ref == pred).mean())
        m0 = S.metrics(y[te], p_test)
        log(f"fold {f}: test acc {m0['acc']:.4f} mF1 {m0['macro_f1']:.4f} tF1 {m0['tumor_f1']:.4f}"
            f" | agreement with CV predictions {agreement.get(f, float('nan')):.4f}")

        # ---- IG on test groups
        yt = y[te]
        masks = {"TP": (yt == T) & (pred == T), "FN": (yt == T) & (pred == NT),
                 "FP": (yt == NT) & (pred == T), "TN": (yt == NT) & (pred == NT)}
        fold_abs = []
        for g in GROUPS:
            cand = np.flatnonzero(masks[g])
            if len(cand) == 0:
                continue
            sel = rng.choice(cand, min(args.per_group, len(cand)), replace=False)
            idx = te[sel]
            xb = X[torch.as_tensor(idx).to(X.device)].to(device).float()
            attr, err = integrated_gradients(model, xb, steps=args.steps)
            ig_err.append(err.cpu().numpy())
            a = attr.detach()
            c_signed = a.sum((1, 2)).cpu().numpy()                     # (n, C)
            c_abs = a.abs().sum((1, 2))
            c_share = (c_abs / c_abs.sum(1, keepdim=True)).cpu().numpy()
            sp = a.abs().sum(3)
            sp = (sp / sp.flatten(1).sum(1)[:, None, None]).cpu().numpy()
            comp[g].append(c_signed)
            comp_abs[g].append(c_share)
            comp_pid[g].append(pid[idx])
            spatial.append(sp)
            if g in ("TP", "TN"):
                fold_abs.append(c_share)
            log(f"fold {f}: IG {g} n={len(idx)} completeness err median {np.median(err.cpu().numpy()):.3f}")
        fold_rank[f] = np.concatenate(fold_abs).mean(0)

        # ---- deletion test: ranking from the validation patient only
        yv = y[va]
        vcand = np.flatnonzero(np.isin(yv, [T, NT]))
        vsel = va[rng.choice(vcand, min(args.val_n, len(vcand)), replace=False)]
        xv = X[torch.as_tensor(vsel).to(X.device)].to(device).float()
        va_attr, _ = integrated_gradients(model, xv, steps=args.steps)
        v_abs = va_attr.detach().abs().sum((1, 2))
        v_rank = np.argsort(-(v_abs / v_abs.sum(1, keepdim=True)).mean(0).cpu().numpy())
        res = {"none": m0, "top": {}, "bottom": {}, "random": {}, "val_rank": v_rank.tolist()}
        for k in ks:
            res["top"][k] = S.metrics(yt, proba_tta(model, X, te, device, drop=v_rank[:k]))
            res["bottom"][k] = S.metrics(yt, proba_tta(model, X, te, device, drop=v_rank[-k:]))
            draws = [S.metrics(yt, proba_tta(model, X, te, device, drop=rng.choice(C, k, replace=False)))
                     for _ in range(args.random_draws)]
            res["random"][k] = {m: float(np.mean([d[m] for d in draws])) for m in ("acc", "macro_f1", "tumor_f1")}
            log(f"fold {f}: delete {k:2d} | top mF1 {res['top'][k]['macro_f1']:.3f} "
                f"tF1 {res['top'][k]['tumor_f1']:.3f} | random mF1 {res['random'][k]['macro_f1']:.3f} "
                f"tF1 {res['random'][k]['tumor_f1']:.3f} | bottom mF1 {res['bottom'][k]['macro_f1']:.3f} "
                f"tF1 {res['bottom'][k]['tumor_f1']:.3f}")
        deletion[f] = res

    # ------------------------------------------------------------------ aggregate
    summary = {"folds": folds, "seed": args.seed, "steps": args.steps, "agreement": agreement,
               "ig_completeness_err_median": float(np.median(np.concatenate(ig_err)))}
    groups = {}
    for g in GROUPS:
        if not comp_abs[g]:
            continue
        share = np.concatenate(comp_abs[g])
        signed = np.concatenate(comp[g])
        pids = np.concatenate(comp_pid[g])
        pp = np.unique(pids)
        per_p = np.stack([share[pids == p].mean(0) for p in pp])
        mean, lo, hi = patient_bootstrap(per_p)
        per_p_s = np.stack([signed[pids == p].mean(0) for p in pp])
        smean, slo, shi = patient_bootstrap(per_p_s)
        groups[g] = {"n": int(len(share)), "patients": pp.tolist(),
                     "share_mean": mean.tolist(), "share_lo": lo.tolist(), "share_hi": hi.tolist(),
                     "signed_mean": smean.tolist(), "signed_lo": slo.tolist(), "signed_hi": shi.tolist(),
                     "top3_share": float(np.sort(mean)[::-1][:3].sum()),
                     "pc123_share": float(mean[:3].sum())}
    summary["groups"] = groups

    R = np.stack([fold_rank[f] for f in folds])
    if len(folds) > 1:
        rhos = [spearmanr(R[i], R[j])[0] for i in range(len(folds)) for j in range(i + 1, len(folds))]
        tops = [set(np.argsort(-r)[:3]) for r in R]
        summary["rank_stability"] = {"spearman_mean": float(np.mean(rhos)), "spearman_min": float(np.min(rhos)),
                                     "top3_per_fold": [sorted(int(c) + 1 for c in t) for t in tops]}

    sp = np.concatenate(spatial).mean(0)
    yy, xx = np.mgrid[:H, :H]
    c = (H - 1) / 2
    cheb = np.maximum(np.abs(yy - c), np.abs(xx - c)).astype(int)    # ring index 0..12
    ring_share = np.array([sp[cheb == r].sum() for r in range(int(cheb.max()) + 1)])
    ring_area = np.array([(cheb == r).sum() for r in range(int(cheb.max()) + 1)]) / H**2
    summary["spatial"] = {"ring_share": ring_share.tolist(), "ring_area": ring_area.tolist(),
                          "center5_share": float(sp[cheb <= 2].sum()), "center5_area": float((cheb <= 2).mean()),
                          "center9_share": float(sp[cheb <= 4].sum()), "center9_area": float((cheb <= 4).mean()),
                          "center13_share": float(sp[cheb <= 6].sum()), "center13_area": float((cheb <= 6).mean())}

    dele = {}
    for kind in ("top", "random", "bottom"):
        dele[kind] = {}
        for k in ks:
            for m in ("macro_f1", "tumor_f1", "acc"):
                drops = [deletion[f]["none"][m] - deletion[f][kind][k][m] for f in folds]
                dele[kind].setdefault(m, {})[k] = {"mean_drop": float(np.mean(drops)),
                                                   "std_drop": float(np.std(drops))}
    summary["deletion"] = dele
    summary["deletion_per_fold"] = {str(f): deletion[f] for f in folds}
    summary["no_deletion"] = {m: float(np.mean([deletion[f]["none"][m] for f in folds]))
                              for m in ("acc", "macro_f1", "tumor_f1")}
    with open(out / "xai_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=float)

    # ------------------------------------------------------------------ markdown
    L = [f"# XAI over CV folds ({args.tag}, seed {args.seed})", "",
         f"Agreement of rebuilt models with saved CV predictions: "
         + ", ".join(f"f{f} {a:.4f}" for f, a in agreement.items()),
         f"IG completeness error (median, relative): {summary['ig_completeness_err_median']:.4f}", "",
         "## Component share of |IG| (patient-bootstrap 95% CI)", ""]
    for g, d in groups.items():
        top = np.argsort(-np.array(d["share_mean"]))[:5]
        L.append(f"- {g} ({GROUP_LABEL[g]}, n={d['n']}, {len(d['patients'])} patients): PC1-3 share "
                 f"{100 * d['pc123_share']:.1f}% | top: " + ", ".join(
                     f"PC{c + 1} {100 * d['share_mean'][c]:.1f}% [{100 * d['share_lo'][c]:.1f}, "
                     f"{100 * d['share_hi'][c]:.1f}]" for c in top))
        L.append("  signed (towards Tumor > 0): " + ", ".join(
            f"PC{c + 1} {d['signed_mean'][c]:+.3f}" for c in range(5)))
    if "rank_stability" in summary:
        rs = summary["rank_stability"]
        L += ["", f"Rank stability across folds: Spearman mean {rs['spearman_mean']:.3f}, min {rs['spearman_min']:.3f}; "
              f"top-3 per fold {rs['top3_per_fold']}"]
    s = summary["spatial"]
    L += ["", f"Spatial: centre 5x5 holds {100 * s['center5_share']:.1f}% of |IG| ({100 * s['center5_area']:.1f}% of area); "
          f"9x9 {100 * s['center9_share']:.1f}% ({100 * s['center9_area']:.1f}%); "
          f"13x13 {100 * s['center13_share']:.1f}% ({100 * s['center13_area']:.1f}%)", "",
          "## Deletion (mean drop over folds, percentage points; ranking from validation patient)", "",
          "| k | top mF1 | random mF1 | bottom mF1 | top tF1 | random tF1 | bottom tF1 |", "|---|---|---|---|---|---|---|"]
    for k in ks:
        L.append(f"| {k} | " + " | ".join(f"{100 * dele[kind][m][k]['mean_drop']:.1f}"
                                         for m in ("macro_f1", "tumor_f1") for kind in ("top", "random", "bottom")) + " |")
    L.append(f"\nNo deletion: acc {100 * summary['no_deletion']['acc']:.2f} mF1 {100 * summary['no_deletion']['macro_f1']:.2f} "
             f"tF1 {100 * summary['no_deletion']['tumor_f1']:.2f}")
    (out / "xai_summary.md").write_text("\n".join(L), encoding="utf-8")
    log("\n".join(L))

    # ------------------------------------------------------------------ figure
    plot_figure(json.loads(json.dumps(summary, default=float)), out)
    log(f"=== done {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
