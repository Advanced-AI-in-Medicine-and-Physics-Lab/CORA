# Self-supervised pretraining baselines

The self-supervised pretraining baselines compared against CORA are:

- **MAE** (Masked Autoencoding)
- **VolumeFusion**
- **VoCo** (Volume Contrast)

All three were trained using the implementations in the **nnssl** framework:

> https://github.com/MIC-DKFZ/nnssl/tree/openneuro

These baselines are not re-distributed here; see the nnssl repository for
their implementations. To train them, use the nnssl framework on the same
preprocessed CCTA cohort
(see [`../preprocessing/`](../preprocessing/README.md)) and the same 4-channel
multi-window input and 3D Residual U-Net backbone described in
[`../configs/cora_config.yaml`](../configs/cora_config.yaml), then fine-tune on
the downstream tasks with the scripts in [`../downstream/`](../downstream/).

## Training-from-scratch baseline

The fully-supervised "from scratch" baseline uses the **same 3D Residual U-Net**
(random initialization, no pretraining). Run any downstream
`train.py` **without** the `--pretrained` argument (the encoder is then randomly
initialized).
