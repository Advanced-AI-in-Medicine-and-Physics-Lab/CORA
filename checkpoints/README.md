# Checkpoints

Download the files into this directory.

| File | Description | Model class |
|------|-------------|-------------|
| [`cora_pretrained_best.pth`](https://github.com/Advanced-AI-in-Medicine-and-Physics-Lab/CORA/releases/download/v1.0/cora_pretrained_best.pth) | CORA self-supervised encoder-decoder (two output channels: calcified, non-calcified) | `CORAPretrainModel(4, 2)` |
| [`cora_plaque.pth`](https://github.com/Advanced-AI-in-Medicine-and-Physics-Lab/CORA/releases/download/v1.0/cora_plaque.pth) | Plaque characterization (calcified / non-calcified plaque present) | `CORAClassifier(4)` |
| [`cora_stenosis.pth`](https://github.com/Advanced-AI-in-Medicine-and-Physics-Lab/CORA/releases/download/v1.0/cora_stenosis.pth) | Stenosis / plaque detection (two output channels: calcified, non-calcified) | `CORASegmentationModel(4, num_classes=2)` |
| [`cora_coronary.pth`](https://github.com/Advanced-AI-in-Medicine-and-Physics-Lab/CORA/releases/download/v1.0/cora_coronary.pth) | Coronary artery segmentation | `CORASegmentationModel(4, num_classes=1)` |

All files are plain `state_dict`s. Inference:

```bash
cd downstream/plaque_characterization
python eval.py --npz_root /path/to/npz --test_index data/plaque_test.xlsx

cd downstream/stenosis_detection
python eval.py --data_dir /path/to/npz --split_csv split.csv --split test

cd downstream/coronary_segmentation
python eval.py --val_index /path/to/npz
```

## Minimal load-and-run example

```python
import torch
from models.model import CORAClassifier

model = CORAClassifier(num_input_channels=4)
model.load_state_dict(torch.load("checkpoints/cora_plaque.pth", map_location="cpu", weights_only=True))
model.eval()

# 4-channel multi-window volume (B, C, D, H, W)
x = torch.rand(1, 4, 224, 304, 304)
with torch.no_grad():
    _, logits = model(x)
print(torch.sigmoid(logits))   # P(calcified plaque), P(non-calcified plaque)
```

To fine-tune from the pretrained weights, pass `cora_pretrained_best.pth` via
`--pretrained` to any downstream `train.py`.
