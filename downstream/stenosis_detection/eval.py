"""
Inference and lesion-level evaluation for stenosis / plaque detection.

Whole-volume sliding-window inference gives a probability map per plaque type
(channel 0 = calcified, 1 = non-calcified). Per type:

    * Ground-truth lesions are the annotation boxes, grown by `box_margin_mm`.
    * Predicted lesions are the 26-connected components of probability > threshold.
    * A predicted lesion is a true positive if it touches a grown box of its
      type and a false positive otherwise; lesions touching only boxes of
      unknown type are not counted.
    * A ground-truth lesion is detected if any predicted voxel of its type
      lies in its grown box.
    * The non-calcified channel is not scored on cases where only calcified
      plaque was annotated.

Reports precision, recall (lesion sensitivity) and F1 per type and threshold,
and the voxel Dice at threshold 0.5.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from monai.inferers import sliding_window_inference
from scipy import ndimage

from dataset import CHANNELS, CLASS_OF_CHANNEL, STRUCTURE, VOXEL_MM, list_cases, load_case, multi_window

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from models.model import CORASegmentationModel


@torch.no_grad()
def predict(model, image_hu, patch, device, sw_batch_size=4):
    """HU volume (D, H, W) -> probabilities (2, D, H, W)."""
    x = multi_window(torch.from_numpy(image_hu).float().to(device))[None]
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        logits = sliding_window_inference(x, patch, sw_batch_size, model, overlap=0.5)
    return torch.sigmoid(logits.float())[0].cpu().numpy()


def score_case(prob, d, thresholds, margin_mm):
    """Returns {(threshold, type): [tp, fp, detected, total]} and Dice parts per type at 0.5."""
    counts, dice = {}, {}
    shape = prob.shape[1:]
    m = int(round(margin_mm / VOXEL_MM))
    grow = lambda b: tuple(slice(max(0, b[1 + a] - m), min(shape[a], b[4 + a] + m + 1)) for a in range(3))
    unknown_region = np.zeros(shape, bool)
    for b in d["boxes"]:
        if b[0] == 3:
            unknown_region[grow(b)] = True
    for c, name in enumerate(CHANNELS):
        if c == 1 and bool(d["calc_only"]):
            continue
        own = [b for b in d["boxes"] if b[0] == CLASS_OF_CHANNEL[c]]
        own_region = np.zeros(shape, bool)
        for b in own:
            own_region[grow(b)] = True
        gt = d["label_pixel"] == CLASS_OF_CHANNEL[c]
        for t in thresholds:
            pred = prob[c] > t
            lab, n = ndimage.label(pred, structure=STRUCTURE)
            hit = set(np.unique(lab[own_region & (lab > 0)]).tolist())
            unknown = set(np.unique(lab[unknown_region & (lab > 0)]).tolist()) - hit
            detected = sum(int(pred[grow(b)].any()) for b in own)
            counts[(t, name)] = np.array([len(hit), n - len(hit) - len(unknown), detected, len(own)], float)
            if t == 0.5:
                dice[name] = np.array([(pred & gt).sum(), pred.sum() + gt.sum()], float)
    return counts, dice


def evaluate(model, files, patch, thresholds, margin_mm, device):
    """Aggregated metrics (one row per threshold and type) and per-case counts."""
    model.eval()
    counts, dice, per_case = {}, {}, []
    for f in files:
        d = load_case(f, keys=("image", "label_pixel", "boxes", "calc_only"))
        c, dc = score_case(predict(model, d["image"], patch, device), d, thresholds, margin_mm)
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
            per_case.append({"case": os.path.basename(f)[:-4], "threshold": k[0], "type": k[1], "tp": int(v[0]),
                             "fp": int(v[1]), "detected": int(v[2]), "total": int(v[3])})
        for k, v in dc.items():
            dice[k] = dice.get(k, 0) + v
    rows = []
    for (t, name), (tp, fp, det, tot) in sorted(counts.items()):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = det / tot if tot else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        dsc = 2 * dice[name][0] / dice[name][1] if (t == 0.5 and dice[name][1]) else np.nan
        rows.append({"threshold": t, "type": name, "tp": int(tp), "fp": int(fp), "detected": int(det),
                     "total": int(tot), "precision": p, "recall": r, "f1": f1, "dice": dsc})
    return pd.DataFrame(rows), pd.DataFrame(per_case)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../../configs/cora_config.yaml")
    ap.add_argument("--data_dir", required=True, help="Folder with one NPZ per case.")
    ap.add_argument("--split_csv", required=True, help="CSV with the columns case and split.")
    ap.add_argument("--split", default="test")
    ap.add_argument("--checkpoint", default="../../checkpoints/cora_stenosis.pth")
    ap.add_argument("--output_dir", default="results")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    sc = cfg["downstream"]["stenosis_detection"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CORASegmentationModel(cfg["model"]["num_input_channels"], num_classes=2).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))

    files = list_cases(args.data_dir, args.split_csv, args.split)
    summary, per_case = evaluate(model, files, tuple(sc["patch_shape"]), sc["thresholds"], sc["box_margin_mm"], device)

    os.makedirs(args.output_dir, exist_ok=True)
    summary.to_csv(os.path.join(args.output_dir, "summary.csv"), index=False)
    per_case.to_csv(os.path.join(args.output_dir, "per_case.csv"), index=False)
    print(f"{args.split}: {len(files)} cases")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
