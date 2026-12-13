"""
Standalone debug script — run this from a terminal (NOT inside Jupyter):

    conda activate hmilusc
    cd e:\cse465\ProposedModel\notebooks
    python debug_attention_rollout.py

Jupyter/VS Code shows only "Kernel crashed" with no details when the
crash is a native-level error (segfault, CUDA illegal memory access,
driver crash, etc.) rather than a normal Python exception. Running the
exact same code from a plain terminal will print the real OS/CUDA error
message instead of swallowing it -- that message is what we need to see
to actually fix this.

This script reproduces just the minimal path that crashes:
load model -> pick one example -> call attention_rollout once.
"""
import os, random, copy, sys
import numpy as np
import torch
torch.backends.mha.set_fastpath_enabled(False)  # required for LoRA, see notebook Cell 1
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from einops import repeat

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, flush=True)
print("torch:", torch.__version__, "cuda:", torch.version.cuda, flush=True)

NUM_CLASSES = 4
NUM_BANDS = 30
PATCH_SIZE = 25

DATA_DIR = r"E:\cse465\pretrain model\patch_dataset"
CHECKPOINT_PATH = r"E:\cse465\ProposedModel\results\row5_lora_trained.pth"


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


print("Building model...", flush=True)
model = SpectralFormer().to(device)
model = inject_lora_into_feedforward(model, rank=8, alpha=16)
model = model.to(device)

print("Loading checkpoint...", flush=True)
state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model.eval()
print("Model loaded OK.", flush=True)

print("Loading one test patch...", flush=True)
X_test = np.load(f"{DATA_DIR}/X_test.npy")
x = torch.from_numpy(X_test[0:1]).float().to(device)
print("Patch shape:", x.shape, flush=True)


def attention_rollout(model, x):
    print("  -> entered attention_rollout", flush=True)
    model_cpu = copy.deepcopy(model).to("cpu")
    print("  -> deepcopy + .to(cpu) done", flush=True)
    x_cpu = x.detach().to("cpu")

    with torch.no_grad():
        tok = model_cpu.embed(x_cpu)
        print("  -> embed() done", flush=True)
        attn_maps = []

        h = tok
        for i, layer in enumerate(model_cpu.transformer.layers):
            print(f"  -> layer {i}: calling self_attn(need_weights=True)...", flush=True)
            attn_out, attn_weights = layer.self_attn(h, h, h, need_weights=True, average_attn_weights=True)
            print(f"  -> layer {i}: self_attn done", flush=True)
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


print("Calling attention_rollout...", flush=True)
band_importance, logits = attention_rollout(model, x)
print("SUCCESS. band_importance shape:", band_importance.shape, flush=True)
