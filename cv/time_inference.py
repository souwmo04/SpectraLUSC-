"""Inference time per patch of the SpectralFormer pipeline (GPU and CPU), with and without TTA.

Uses random 25 x 25 x 30 inputs (timing does not depend on the values), batch size 256,
20 warm-up and 100 timed batches. The LoRA model is timed as trained (adapters not merged).

Usage: python time_inference.py
"""
import time

import torch

import spectralusc as S


@torch.no_grad()
def per_patch_ms(model, device, tta, batches=100, bs=256, threads=None):
    if threads:
        torch.set_num_threads(threads)
    x = torch.randn(bs, 25, 25, 30, device=device)
    run = (lambda: torch.stack([torch.softmax(model(v), 1) for v in S.tta_views(x)]).mean(0)) if tta \
        else (lambda: torch.softmax(model(x), 1))
    for _ in range(20):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(batches):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (batches * bs) * 1e3


def main():
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        device = torch.device(dev)
        base = S.SpectralFormer().to(device).eval()
        lora = S.add_lora(S.SpectralFormer()).to(device).eval()
        n = 100 if dev == "cuda" else 10
        print(f"{dev}: base {per_patch_ms(base, device, False, n):.4f} ms/patch | "
              f"base+TTA {per_patch_ms(base, device, True, n):.4f} | "
              f"LoRA+TTA (final) {per_patch_ms(lora, device, True, n):.4f}", flush=True)
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
