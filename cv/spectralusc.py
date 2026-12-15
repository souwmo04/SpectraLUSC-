"""SpectraLUSC model, losses and training loop.

Ported from proposed/notebooks/cumulative_ablation_pipeline_LOCAL.ipynb (the notebook that
produced the cumulative ablation in the paper), with three changes for the revision:

1. Model selection (early stopping and the SWA-vs-best decision) uses a configurable
   validation metric, macro-F1 by default, instead of accuracy only.
2. Data stays in (N, H, W, B) layout as float16 and is cast to float32 per batch, so all
   61,700 patches fit in memory at once (about 2.3 GB instead of 4.6 GB).
3. Everything is seeded per run and returns softmax probabilities, so results can be
   analysed after training (confidence intervals, per-patient metrics, logit adjustment).
"""
import copy
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

# nn.TransformerEncoderLayer's inference fast path reads linear1/linear2.weight directly
# and breaks on LoRA-wrapped layers.
torch.backends.mha.set_fastpath_enabled(False)

NUM_CLASSES = 4
CLASS_NAMES = ["Non-Cell", "Non-Tumor Cell", "Tumor Cell", "Background"]
TUMOR = 2


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- model
class SpectralFormer(nn.Module):
    """Band-as-token transformer (same architecture and sizes as the paper, 109,444 params)."""

    def __init__(self, num_classes=NUM_CLASSES, num_bands=30, patch_size=25,
                 dim=64, depth=2, heads=4, mlp_dim=128, dropout=0.1):
        super().__init__()
        self.patch_to_embedding = nn.Linear(patch_size * patch_size, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, num_bands + 1, dim))
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim,
                                           dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def features(self, x):
        """x: (B, H, W, bands) -> CLS feature (B, dim)."""
        b, h, w, bands = x.shape
        tok = self.patch_to_embedding(x.permute(0, 3, 1, 2).reshape(b, bands, h * w))
        tok = torch.cat((self.cls_token.expand(b, -1, -1), tok), dim=1) + self.pos_embedding
        return self.transformer(self.dropout(tok))[:, 0]

    def forward(self, x, return_features=False):
        f = self.features(x)
        logits = self.mlp_head(f)
        return (logits, f) if return_features else logits


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.randn(base.in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, base.out_features))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A @ self.lora_B) * self.scale


def add_lora(model, rank=8, alpha=16):
    """Freeze the model, wrap the feed-forward layers with LoRA, keep the head trainable."""
    for p in model.parameters():
        p.requires_grad = False
    for m in model.transformer.modules():
        if isinstance(m, nn.TransformerEncoderLayer):
            m.linear1 = LoRALinear(m.linear1, rank, alpha)
            m.linear2 = LoRALinear(m.linear2, rank, alpha)
    for p in model.mlp_head.parameters():
        p.requires_grad = True
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# --------------------------------------------------------------------------- losses
def sam_loss(features, labels, eps=1e-7):
    """Spectral Angle Mapper loss: mean angle between each feature and its class centroid.

    The centroid of class c is the mean of the L2-normalised features of the class-c samples
    in the current mini-batch (classes with fewer than 2 samples in the batch are skipped).
    """
    f = F.normalize(features, dim=1)
    losses = []
    for c in labels.unique():
        fc = f[labels == c]
        if len(fc) < 2:
            continue
        centroid = F.normalize(fc.mean(0, keepdim=True), dim=1)
        losses.append(torch.acos((fc * centroid).sum(1).clamp(-1 + eps, 1 - eps)).mean())
    return torch.stack(losses).mean() if losses else features.sum() * 0.0


# --------------------------------------------------------------------------- data
class PatchBatches:
    """Mini-batches from an index set of a float16 patch tensor (CPU or GPU)."""

    def __init__(self, X, y, idx, batch_size, shuffle, device, seed=0, augment=False,
                 spec_aug=None):
        self.X, self.y, self.idx = X, y, torch.as_tensor(idx)
        self.bs, self.shuffle, self.device, self.augment = batch_size, shuffle, device, augment
        self.spec_aug = spec_aug
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self):
        return (len(self.idx) + self.bs - 1) // self.bs

    def __iter__(self):
        order = self.idx[torch.randperm(len(self.idx), generator=self.gen)] if self.shuffle else self.idx
        for i in range(0, len(order), self.bs):
            k = order[i:i + self.bs]
            kx = k.to(self.X.device)
            xb = self.X[kx].to(self.device, non_blocking=True).float()
            yb = self.y[kx].to(self.device, non_blocking=True)
            if self.augment:
                xb = random_flip_rotate(xb, self.gen)
            if self.spec_aug:
                xb = spectral_augment(xb, self.spec_aug, self.gen)
            yield xb, yb


def random_flip_rotate(x, gen):
    """Training augmentation: random horizontal/vertical flip and 90-degree rotation (spatial)."""
    if torch.rand(1, generator=gen).item() < 0.5:
        x = torch.flip(x, dims=[1])
    if torch.rand(1, generator=gen).item() < 0.5:
        x = torch.flip(x, dims=[2])
    k = int(torch.randint(0, 4, (1,), generator=gen))
    return torch.rot90(x, k, dims=[1, 2]) if k else x


def canonicalize_signs(X, img):
    """Fix the arbitrary sign of every per-image PCA component, in place.

    The patches were reduced with a PCA fitted separately on each image, so the sign of a
    component is arbitrary and differs between images. For each image and component the
    sign is chosen so that the component's skewness over the patch-centre pixels of that
    image is positive. No labels are used; it is a per-image operation like the PCA itself.
    Returns the number of (image, component) pairs that were flipped.
    """
    c = X.shape[1] // 2
    flipped = 0
    for i in np.unique(img):
        k = torch.as_tensor(np.flatnonzero(img == i), device=X.device)
        v = X[k, c, c, :].float()
        v = v - v.mean(0)
        skew = (v ** 3).mean(0)
        sign = torch.where(skew < 0, -1.0, 1.0).to(X.dtype)
        flipped += int((sign < 0).sum())
        for j in range(0, len(k), 4096):
            kk = k[j:j + 4096]
            X[kk] = X[kk] * sign
    return flipped


def spectral_augment(x, mode, gen):
    """Training augmentation on the PCA components of (B, H, W, bands).

    mode "sign":  flip the sign of each component independently with p = 0.5 (per sample),
                  so the model cannot rely on the arbitrary per-image PCA signs.
    mode "scale": multiply each component by a random factor N(1, 0.1) and zero it with
                  p = 0.1 (per sample), so the model does not rely on exact component scales.
    """
    b, nb = x.shape[0], x.shape[-1]
    if mode == "sign":
        f = torch.where(torch.rand(b, nb, generator=gen) < 0.5, -1.0, 1.0)
    elif mode == "scale":
        f = 1 + 0.1 * torch.randn(b, nb, generator=gen)
        f = f * (torch.rand(b, nb, generator=gen) >= 0.1).float()
    else:
        raise ValueError(mode)
    return x * f.to(x.device)[:, None, None, :]


def tta_views(x):
    """Four test-time views of (B, H, W, bands): identity, h-flip, v-flip, 90-degree rotation."""
    return [x, torch.flip(x, dims=[2]), torch.flip(x, dims=[1]), torch.rot90(x, 1, dims=[1, 2])]


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict_proba(model, loader, tta=False):
    model.eval()
    out = []
    for xb, _ in loader:
        if tta:
            p = torch.stack([F.softmax(model(v), 1) for v in tta_views(xb)]).mean(0)
        else:
            p = F.softmax(model(xb), 1)
        out.append(p.cpu())
    return torch.cat(out).numpy()


def metrics(y_true, proba_or_pred):
    pred = proba_or_pred.argmax(1) if proba_or_pred.ndim == 2 else proba_or_pred
    per_class = f1_score(y_true, pred, labels=range(NUM_CLASSES), average=None, zero_division=0)
    return {"acc": float(accuracy_score(y_true, pred)),
            "macro_f1": float(per_class.mean()),
            "tumor_f1": float(per_class[TUMOR]),
            "f1_per_class": [float(v) for v in per_class]}


# --------------------------------------------------------------------------- training
def train(model, train_loader, val_loader, y_val, class_weights, *, select="macro_f1",
          epochs=50, patience=10, lr=1e-3, use_swa=False, swa_frac=0.25,
          use_sam=False, sam_weight=0.1, log=print, tag=""):
    """Train with early stopping on the validation metric `select` (acc, macro_f1 or tumor_f1).

    SWA: a CPU copy of the weights is kept after every epoch; after training the last
    `swa_frac` of the epochs actually run (at least 2) are averaged, and the averaged
    weights replace the best checkpoint only if they score at least as well on validation.
    Returns the trained model and a small history dict.
    """
    device = next(model.parameters()).device
    ce = nn.CrossEntropyLoss(weight=class_weights)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_score, best_state, best_ep, wait = -1.0, copy.deepcopy(model.state_dict()), 0, 0
    snapshots, hist, t0 = [], [], time.time()

    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for xb, yb in train_loader:
            opt.zero_grad(set_to_none=True)
            logits, feats = model(xb, return_features=True)
            loss = ce(logits, yb)
            if use_sam:
                loss = loss + sam_weight * sam_loss(feats, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
            n += len(yb)
        val = metrics(y_val, predict_proba(model, val_loader))
        score = val[select]
        improved = score > best_score + 1e-4
        if improved:
            best_score, best_state, best_ep, wait = score, copy.deepcopy(model.state_dict()), ep, 0
        else:
            wait += 1
        if use_swa:
            snapshots.append({k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
        hist.append({"epoch": ep + 1, "train_loss": tot / n, **{f"val_{k}": v for k, v in val.items()
                                                                 if k != "f1_per_class"}})
        log(f"[{tag}] ep {ep + 1:2d} loss {tot / n:.4f} | val acc {val['acc']:.4f} "
            f"mF1 {val['macro_f1']:.4f} tF1 {val['tumor_f1']:.4f}"
            + (" *" if improved else f" ({wait}/{patience})") + f" [{time.time() - t0:.0f}s]")
        if wait >= patience:
            break

    model.load_state_dict(best_state)
    info = {"epochs_run": len(hist), "best_epoch": best_ep + 1, "best_val": best_score,
            "used_swa_weights": False, "history": hist}

    if use_swa and len(snapshots) >= 2:
        k = min(len(snapshots), max(2, math.ceil(swa_frac * len(snapshots))))
        tail = snapshots[-k:]
        avg = {key: (torch.stack([s[key] for s in tail]).mean(0) if tail[0][key].is_floating_point()
                     else tail[-1][key]) for key in tail[0]}
        swa_model = copy.deepcopy(model)
        swa_model.load_state_dict({key: v.to(device) for key, v in avg.items()})
        swa_score = metrics(y_val, predict_proba(swa_model, val_loader))[select]
        if swa_score >= best_score:
            model.load_state_dict(swa_model.state_dict())
            info.update(used_swa_weights=True, best_val=swa_score)
        log(f"[{tag}] SWA over last {k}/{len(snapshots)} epochs: val {select} {swa_score:.4f} "
            f"vs best {best_score:.4f} -> {'SWA' if info['used_swa_weights'] else 'best checkpoint'}")

    info["train_seconds"] = time.time() - t0
    return model, info
