"""
Run from a terminal (NOT Jupyter):

    conda activate hmilusc
    cd e:\cse465\ProposedModel\notebooks
    python debug_full_loop.py

attention_rollout alone (single call) already proved fine. This script
reproduces the FULL Cell 7 loop -- all 3 examples, both attention_rollout
AND gradient_saliency, AND the matplotlib plotting/saving -- to find
exactly which part crashes, or whether it only crashes on repetition.
"""
import os, random, copy, sys, json
import numpy as np
import torch
torch.backends.mha.set_fastpath_enabled(False)
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from einops import repeat
import matplotlib
matplotlib.use("Agg")  # non-interactive backend -- rules out GUI backend crashes
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, flush=True)

NUM_CLASSES = 4
CLASS_NAMES = ["Non-Cell", "Non-Tumor", "Tumor", "Background"]
NUM_BANDS = 30
PATCH_SIZE = 25

DATA_DIR = r"E:\cse465\pretrain model\patch_dataset"
CHECKPOINT_PATH = r"E:\cse465\ProposedModel\results\row5_lora_trained.pth"
OUT_DIR = r"E:\cse465\ProposedModel\results"
os.makedirs(OUT_DIR, exist_ok=True)


class HSIPatchDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


class SpectralFormer(nn.Module):
    def __init__(self, num_classes=4, num_bands=NUM_BANDS, patch_size=PATCH_SIZE,
                 dim=64, depth=2, heads=4, mlp_dim=128, dropout=0.1):
        super().__init__()
        self.patch_to_embedding = nn.Linear(patch_size * patch_size, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, num_bands + 1, dim))
        self.dropout = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim,
                                                dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def embed(self, x):
        b, h, w, bands = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, bands, h * w)
        tok = self.patch_to_embedding(x)
        cls = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
        tok = torch.cat((cls, tok), dim=1) + self.pos_embedding
        return self.dropout(tok)

    def forward(self, x):
        x = x.squeeze(1).permute(0, 2, 3, 1) if x.dim() == 5 else x
        tok = self.embed(x)
        out = self.transformer(tok)
        return self.mlp_head(out[:, 0])


class LoRALinear(nn.Module):
    def __init__(self, original_linear, rank=8, alpha=16):
        super().__init__()
        self.original_linear = original_linear
        self.original_linear.weight.requires_grad = False
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False
        in_f, out_f = original_linear.in_features, original_linear.out_features
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.randn(in_f, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_f))

    def forward(self, x):
        return self.original_linear(x) + (x @ self.lora_A @ self.lora_B) * self.scale


def inject_lora_into_feedforward(model, rank=8, alpha=16):
    for module in model.transformer.modules():
        if isinstance(module, nn.TransformerEncoderLayer):
            module.linear1 = LoRALinear(module.linear1, rank=rank, alpha=alpha)
            module.linear2 = LoRALinear(module.linear2, rank=rank, alpha=alpha)
    return model


def attention_rollout(model, x):
    model_cpu = copy.deepcopy(model).to("cpu")
    x_cpu = x.detach().to("cpu")
    with torch.no_grad():
        tok = model_cpu.embed(x_cpu)
        attn_maps = []
        h = tok
        for layer in model_cpu.transformer.layers:
            attn_out, attn_weights = layer.self_attn(h, h, h, need_weights=True, average_attn_weights=True)
            attn_maps.append(attn_weights)
            h = layer.norm1(h + layer.dropout1(attn_out))
            ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(h))))
            h = layer.norm2(h + layer.dropout2(ff))
        logits = model_cpu.mlp_head(h[:, 0])
    seq_len = attn_maps[0].shape[-1]
    identity = torch.eye(seq_len)
    rollout = None
    for attn in attn_maps:
        attn_res = 0.5 * attn + 0.5 * identity
        attn_res = attn_res / attn_res.sum(dim=-1, keepdim=True)
        rollout = attn_res if rollout is None else torch.bmm(attn_res, rollout)
    band_importance = rollout[:, 0, 1:]
    return band_importance.numpy(), logits


def gradient_saliency(model, x, target_class=None):
    model.eval()
    x = x.clone().detach().requires_grad_(True)
    logits = model(x)
    if target_class is None:
        target_class = logits.argmax(dim=1)
    selected = logits.gather(1, target_class.view(-1, 1)).sum()
    model.zero_grad()
    selected.backward()
    grad = x.grad.detach()
    spectral_importance = grad.abs().mean(dim=(1, 2)).cpu().numpy()
    spatial_importance = grad.abs().mean(dim=3).cpu().numpy()
    probs = torch.softmax(logits.detach(), dim=1).cpu().numpy()
    return spectral_importance, spatial_importance, target_class.cpu().numpy(), probs


print("Building + loading model...", flush=True)
model = SpectralFormer().to(device)
model = inject_lora_into_feedforward(model, rank=8, alpha=16)
model = model.to(device)
state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model.eval()
print("Model loaded OK.", flush=True)

print("Loading test set + running full inference pass (mirrors notebook Cell 6)...", flush=True)
X_test = np.load(f"{DATA_DIR}/X_test.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")
test_loader = DataLoader(HSIPatchDataset(X_test, y_test), batch_size=256, shuffle=False)

all_X, all_y = [], []
for xb, yb in test_loader:
    all_X.append(xb); all_y.append(yb)
all_X = torch.cat(all_X); all_y = torch.cat(all_y)

with torch.no_grad():
    batch_size = 256
    all_preds = []
    for i in range(0, len(all_X), batch_size):
        xb = all_X[i:i + batch_size].to(device)
        preds = model(xb).argmax(dim=1).cpu()
        all_preds.append(preds)
    all_preds = torch.cat(all_preds)

correct = (all_preds == all_y)
tumor_correct_idx = ((all_y == 2) & correct).nonzero(as_tuple=True)[0]
nontumor_correct_idx = ((all_y == 1) & correct).nonzero(as_tuple=True)[0]
tumor_wrong_idx = ((all_y == 2) & ~correct).nonzero(as_tuple=True)[0]

examples = {}
if len(tumor_correct_idx) > 0:
    examples["Correct Tumor Cell"] = tumor_correct_idx[0].item()
if len(nontumor_correct_idx) > 0:
    examples["Correct Non-Tumor Cell"] = nontumor_correct_idx[0].item()
if len(tumor_wrong_idx) > 0:
    examples["Misclassified Tumor Cell"] = tumor_wrong_idx[0].item()
print("Examples selected:", examples, flush=True)

print("\n=== Starting full Cell-7-equivalent loop ===", flush=True)
for name, idx in examples.items():
    print(f"\n[{name}] idx={idx} -- start", flush=True)
    x = all_X[idx:idx + 1].to(device)
    true_label = CLASS_NAMES[all_y[idx].item()]
    pred_label = CLASS_NAMES[all_preds[idx].item()]

    print(f"[{name}] calling attention_rollout...", flush=True)
    band_importance_attn, logits = attention_rollout(model, x)
    print(f"[{name}] attention_rollout OK", flush=True)

    print(f"[{name}] calling gradient_saliency...", flush=True)
    spectral_grad, spatial_grad, target_used, probs = gradient_saliency(model, x)
    print(f"[{name}] gradient_saliency OK", flush=True)

    band_importance_attn = band_importance_attn[0]
    spectral_grad = spectral_grad[0]
    spatial_grad = spatial_grad[0]

    print(f"[{name}] plotting...", flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle(f"{name} | True: {true_label} | Predicted: {pred_label} | Confidence: {probs[0][all_preds[idx]]:.2f}")
    axes[0].bar(range(NUM_BANDS), band_importance_attn, color="#1D348A")
    axes[1].bar(range(NUM_BANDS), spectral_grad, color="#1C7A3E")
    im = axes[2].imshow(spatial_grad, cmap="hot")
    plt.colorbar(im, ax=axes[2], fraction=0.046)
    plt.tight_layout()
    safe_name = name.replace(" ", "_").lower()
    plt.savefig(os.path.join(OUT_DIR, f"debug_xai_{safe_name}.png"), dpi=150)
    plt.close(fig)
    print(f"[{name}] plot saved + closed OK", flush=True)

    torch.cuda.empty_cache()
    print(f"[{name}] empty_cache OK -- example fully done", flush=True)

print("\n=== ALL EXAMPLES COMPLETED SUCCESSFULLY ===", flush=True)
