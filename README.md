# SpectraLUSC

Pixel-level classification of lung squamous cell carcinoma in hyperspectral microscopy
(HMI-LUSC dataset): Non-Cell, Non-Tumor Cell, Tumor Cell, Background.

SpectralFormer backbone with stochastic weight averaging (SWA), Spectral Angle Mapper (SAM) loss,
LoRA fine-tuning and test-time augmentation, compared against CNN2D, CNN3D, HybridSN, SSFTT,
ViT, ResNet-18 and FactoFormer, with attention-rollout and gradient-saliency explanations.

## Layout

| Folder | Contents |
|---|---|
| `cv/` | Patient-level 5-fold cross-validation, statistics and logit adjustment (see `cv/README.md`) |
| `data/` | Data notes and `make_patient_ids.py` (patient IDs for patient-level CV) |
| `baselines/` | Baseline model notebooks (CNN2D, SpectralFormer, SSFTT) and their results |
| `proposed/notebooks/` | Technique screening, cumulative ablation, LoRA, SSL and XAI notebooks |
| `proposed/results/` | Result JSON/CSV files, figures and trained weights |
| `proposed/checkpoints/` | Baseline SpectralFormer weights |
| `upstream_changes/` | Our changes to the HMI-LUSC preprocessing code |

## Setup

1. Clone https://github.com/Intelligent-Imaging-Center/HMI-LUSC (preprocessing, `utils.py`, models) and apply
   `upstream_changes/preprocess.diff`.
2. Download HMI-LUSC from figshare (article 30188080) and build the patch files (see `data/`).
3. Run `data/make_patient_ids.py`, then `cv/run_cv.py` and `cv/analyze_cv.py` (see `cv/README.md`).

## Status

Patient-level cross-validation, statistical tests and extended explainability are in progress.
