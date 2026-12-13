# Patient-level cross-validation

| File | Purpose |
|---|---|
| `spectralusc.py` | SpectralFormer, SAM loss, LoRA, SWA, TTA and the training loop (ported from `proposed/notebooks/cumulative_ablation_pipeline_LOCAL.ipynb`) |
| `run_cv.py` | 5-fold patient-level CV, several seeds, saves probabilities and metrics |
| `analyze_cv.py` | Pooled metrics, per-patient tables, 95% patient-bootstrap CIs, Wilcoxon tests, Tumor-class logit adjustment |

## Folds

Every patient is tested exactly once. The validation patient (early stopping, model selection,
logit-adjustment bias) is always a training-side patient, never a test patient.

| Fold | Test patients | Validation patient | Training patients |
|---|---|---|---|
| 0 | P9, P10 (original split) | P8 | P1–P7 |
| 1 | P3, P4 | P9 | P1, P2, P5–P8, P10 |
| 2 | P2, P5 | P10 | P1, P3, P4, P6–P9 |
| 3 | P1, P6 | P2 | P3–P5, P7–P10 |
| 4 | P7, P8 | P4 | P1–P3, P5, P6, P9, P10 |

## Configurations

| Config | Training |
|---|---|
| `baseline` | SpectralFormer, class-weighted cross-entropy |
| `swa` | + stochastic weight averaging |
| `sam` | + SAM loss (weight 0.1) |
| `swa_sam` | + SWA + SAM loss |
| `swa_sam_tta` | same weights as `swa_sam`, 4-view TTA at inference |
| `swa_sam_tta_lora` | LoRA (rank 8) fine-tune of `swa_sam`, TTA at inference |
| `<config>+adj` | (analysis only) Tumor-class logit bias tuned on the validation patient |

## Run

```
python ../data/make_patient_ids.py "<patch_dataset folder>"      # once
python run_cv.py --data "<patch_dataset folder>"                 # main run: selection by macro-F1
python run_cv.py --data "<patch_dataset folder>" --select acc --tag select_acc   # comparison: selection by accuracy
python analyze_cv.py --tag select_macro_f1
python analyze_cv.py --tag select_acc
```

`run_cv.py` skips runs that are already saved, so it can be stopped and restarted.
`--quick --device cpu` runs a tiny smoke test in about a minute.

## Notes

- Patches are held as float16 (2.3 GB) and cast to float32 per batch. They are cached on the GPU when
  there is room, otherwise kept in CPU RAM.
- PCA in the existing patches was fitted per image without labels, so no information passes
  between patients. PC indices are not aligned across images.
- The LoRA model has 6,532 trainable parameters out of 115,588 (5.65%); relative to the
  109,444-parameter base model this is 5.97%.
- SAM-loss features come from the same forward pass as the logits (the notebook ran a second pass).
