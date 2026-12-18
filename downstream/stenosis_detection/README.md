# Stenosis / Plaque Detection

Voxel-level detection of calcified and non-calcified coronary plaque, evaluated
at the lesion level. The model is the full CORA U-Net (`CORASegmentationModel`)
with two output channels (0 = calcified, 1 = non-calcified), initialised from
the pretraining weights (encoder, decoder and output layer).

## Data

One NPZ per case, resampled to 0.5 mm isotropic, arrays in `(z, y, x)`:

| Key | Content |
| --- | --- |
| `image` | CCTA in HU |
| `vessel` | coronary artery mask |
| `label_pixel` | 0 background, 1 non-calcified, 2 calcified, 3 unknown type |
| `boxes` | `(N, 8)`: class (1 / 2 / 3), z0, y0, x0, z1, y1, x1 (inclusive), instance id |
| `calc_only` | `True` when only calcified plaque was annotated in the case |

A CSV with the columns `case` and `split` (`train` / `val` / `test`) assigns
`<data_dir>/<case>.npz` to the splits.

## Inference and evaluation

```bash
python eval.py --data_dir /path/to/npz --split_csv split.csv --split test \
               --checkpoint ../../checkpoints/cora_stenosis.pth --output_dir results
```

Sliding-window inference (160^3 patches, 50% overlap) over the whole volume,
then per plaque type:

- Ground-truth lesions are the annotation boxes, grown by 2 mm.
- Predicted lesions are the 26-connected components of probability > threshold.
- A predicted lesion is a true positive if it touches a grown box of its type,
  a false positive otherwise (lesions touching only boxes of unknown type are
  not counted).
- A ground-truth lesion is detected if any predicted voxel of its type lies in
  its grown box.
- The non-calcified channel is not scored on `calc_only` cases.

`summary.csv` holds precision, recall, F1 (and voxel Dice at 0.5) per type and
threshold; `per_case.csv` holds the counts per case.

## Training

```bash
python train.py --data_dir /path/to/npz --split_csv split.csv \
                --pretrained ../../checkpoints/cora_pretrained_best.pth --output_dir outputs/stenosis
```

Coronary-guided patch sampling (plaque / coronary without plaque / background),
per-channel Tversky + Focal loss, AdamW with warmup and cosine decay. The
checkpoint with the best validation mean F1 at probability 0.5 is saved as
`stenosis_best.pth`. Hyperparameters: `downstream.stenosis_detection` in
[`configs/cora_config.yaml`](../../configs/cora_config.yaml).
