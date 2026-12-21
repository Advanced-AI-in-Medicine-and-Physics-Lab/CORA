# CORA: COronary Representation learning via Abnormality synthesis for CAD analysis

**Paper:** *CORA: Generalizable coronary artery disease assessment and risk stratification from coronary CT angiography using pathology-centric representation learning*
Jinkui Hao, Gorkem Durak, Halil Ertugrul Aktas, Ulas Bagci, Bradley D. Allen, Nilay S. Shah, Bo Zhou.
[arXiv:2603.24847](https://arxiv.org/abs/2603.24847)

CORA is a self-supervised framework for coronary CT angiography (CCTA). A 3D
Residual U-Net is pretrained to segment **synthetically inserted coronary
lesions** within anatomically constrained vessel regions, biasing
representations toward clinically relevant vascular pathology. The pretrained
encoder is then fine-tuned for four downstream tasks.

This repository contains the code for pretraining and the downstream tasks.

![CORA framework](assets/framework.png)

---

## Updates

**December 20, 2026**

- **CORA Analyzer**: a desktop application for automatic coronary plaque
  analysis of CCTA with the CORA models (coronary artery segmentation, plaque
  detection, stenosis grading, curved MPR review and report) for Windows,
  macOS and Linux. Download page:
  [advanced-ai-in-medicine-and-physics-lab.github.io/CORA-Analyzer](https://advanced-ai-in-medicine-and-physics-lab.github.io/CORA-Analyzer/)


**December 1, 2026**

- **Synthesis engine**: lesions built from Gaussian blobs are replaced by a
  vessel-aware engine with wall-anchored placement, type-specific morphology
  and attenuation, and image simulation (blurring, artifacts, noise).
- **Pretraining**: two output channels, one for calcified and one for
  non-calcified plaque.
- **Stenosis detection**: separate outputs for calcified and non-calcified
  plaque, initialized from the full pretrained U-Net, with lesion-level
  evaluation per plaque type.
- **Weights**: pretrained model and fine-tuned checkpoints for plaque
  characterization, stenosis detection and coronary artery segmentation are
  available for download.

**June 1, 2026**

- Initial release: pretraining and the four downstream tasks.

---

## Method overview

- **Synthesis engine** (`pretrain/synthesis.py`): inserts calcified,
  non-calcified and mixed plaques along the coronary artery wall. Lesions are
  built in vessel coordinates (eccentric or concentric, with positive or
  stenotic remodeling; calcified spots, nodules, bands, rings and clusters),
  take their attenuation from CCTA plaque classes, and pass through an image
  formation model: partial volume, scanner PSF with calcium blooming,
  noise-preserving insertion, beam hardening, motion and reduced lumen contrast
  distal to a stenosis.
- **Multi-window input**: each volume is converted to a 4-channel input
  (fat, soft tissue, angiographic, calcification windows).
- **3D Residual U-Net** (`models/model.py`): 4-stage encoder-decoder,
  pretrained to segment the synthetic lesions in two
  channels (calcified, non-calcified), with downstream heads for
  classification, dense segmentation, and multimodal fusion.

Hyperparameters are defined in
[`configs/cora_config.yaml`](configs/cora_config.yaml).

---

## Repository structure

```
configs/
  cora_config.yaml              # hyperparameters
preprocessing/
  preprocess_save_npz.py        # resample to 0.5^3 mm, package CTA_HU + CA into NPZ
pretrain/
  synthesis.py                  # plaque synthesis engine
  dataset.py                    # artery-centric patches + synthesis + noise + multi-window input
  losses.py                     # per-channel Tversky + Focal segmentation loss
  pretrain_cora.py              # pretraining w/ validation loop + early stopping + logging
models/
  model.py                      # backbone + downstream heads (shared by all tasks)
downstream/
  plaque_characterization/      # volume-level multi-label classification
  stenosis_detection/           # calcified / non-calcified plaque detection, lesion-level eval
  coronary_segmentation/        # ImageCAS; Dice / clDice / MSD
  mace_prediction/              # multimodal: image + frozen Qwen text + clinical MLP
baselines/
  README.md                     # MAE / VolumeFusion / VoCo (via nnssl) + from-scratch
label_extraction/
  plaque_stenosis_extraction_prompt.txt   # two-LLM (GPT-4o + Claude Sonnet 4.5) prompt
  plaque_label_schema.json                # structured-output JSON schema
checkpoints/
  README.md                     # released weights + load example
```

---

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies: PyTorch ≥ 2.0, MONAI, SimpleITK, `transformers`,
`dynamic-network-architectures`, scikit-image, scikit-learn.

---

## Data preparation

Each CCTA volume is preprocessed into a per-subject NPZ containing:
- `CTA_HU`: raw CCTA volume in Hounsfield Units `(D, H, W)`.
- `CA`: binary coronary artery mask `(D, H, W)` (e.g., nnU-Net trained on ImageCAS).

All volumes are resampled to an **isotropic `0.5 × 0.5 × 0.5 mm³`** grid.
See [`preprocessing/README.md`](preprocessing/README.md). A patient index file
(Excel) listing subject identifiers is required.

> **Pretraining cohort:** list only pretraining patients in the pretraining
> index; leave out all internal and external test patients.

---

## Pretraining

```bash
cd pretrain
python pretrain_cora.py \
    --config ../configs/cora_config.yaml \
    --excel_file data/CTA_all_list.xlsx \
    --npz_root /path/to/preprocessed/npz \
    --checkpoint_dir checkpoints/cora_pretrain
```

The pretraining script holds out a validation split, evaluates the
self-supervised objective each epoch, applies **early stopping** on the
validation loss, keeps the **best-by-validation checkpoint**
(`cora_pretrained_best.pth`), and logs per-epoch train/val loss to
`training_log.csv`.

### Key hyperparameters (from `configs/cora_config.yaml`)

| Parameter | Value |
|-----------|-------|
| Voxel spacing | `0.5 × 0.5 × 0.5 mm³` |
| Patch size | `96 × 96 × 96` |
| Lesions per patch | 1–3; calcified / non-calcified / mixed `0.45 / 0.35 / 0.20` |
| Calcified peak HU | log-normal, median `1000`, range `350–1900` |
| Non-calcified HU | low-attenuation `-30–30`, fibrofatty `31–130`, fibrous `131–200` |
| Scanner PSF (FWHM) | in-plane `0.5–0.7 mm`, z `0.6–1.0 mm` |
| Noise (`I0`, `L`, `σ_e`) | `2e4–1e5`, `200.0 mm`, `2–8 HU` |
| Output channels | 2 (calcified, non-calcified) |
| Loss | per channel: Tversky (`α=0.1, β=0.9`) + Focal (`γ=4.0`) |
| Optimizer | AdamW, LR `1e-4`, warmup 3 ep, cosine decay |

---

## Downstream tasks

Each downstream module has its own `train.py`, `eval.py`, `dataset.py`, and
`README.md`. All load the pretrained encoder via `--pretrained`
(default `checkpoints/cora_pretrained_best.pth`).

| Task | Folder | Formulation | Metrics |
|------|--------|-------------|---------|
| Plaque characterization | `downstream/plaque_characterization/` | volume-level multi-label classification | AUROC / AUPRC / F1 |
| Stenosis detection | `downstream/stenosis_detection/` | two-channel segmentation (calcified / non-calcified) + lesion-level matching | lesion sensitivity / precision / F1 per plaque type |
| Coronary artery segmentation | `downstream/coronary_segmentation/` | ImageCAS dense segmentation (Dice loss) | Dice / clDice / MSD |
| MACE prediction | `downstream/mace_prediction/` | multimodal (image + frozen Qwen + clinical) | AUROC |

Example (plaque characterization):

```bash
cd downstream/plaque_characterization
python train.py --npz_root /path/to/npz --train_index data/train.xlsx \
                --val_index data/val.xlsx --pretrained ../../checkpoints/cora_pretrained_best.pth
python eval.py  --npz_root /path/to/npz --test_index data/test.xlsx \
                --checkpoint outputs/plaque_best.pth
```

To train a **from-scratch baseline**, omit `--pretrained` (random encoder init).

---

## Pretrained weights

Pretrained CORA weights and fine-tuned checkpoints for plaque characterization,
stenosis detection and coronary artery segmentation are attached to the
[GitHub release](https://github.com/Advanced-AI-in-Medicine-and-Physics-Lab/CORA/releases/tag/v1.0);
see [`checkpoints/README.md`](checkpoints/README.md) for the files and a minimal load-and-run example.

## Citation

If you use CORA in your research, please cite:

```bibtex
@article{hao2026cora,
  title   = {CORA: Generalizable coronary artery disease assessment and risk stratification from coronary CT angiography using pathology-centric representation learning},
  author  = {Hao, Jinkui and Durak, Gorkem and Aktas, Halil Ertugrul and Bagci, Ulas and Allen, Bradley D. and Shah, Nilay S. and Zhou, Bo},
  journal = {arXiv preprint arXiv:2603.24847},
  year    = {2026}
}
```
