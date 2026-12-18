"""
Fine-tune CORA for stenosis / plaque detection.

The full U-Net (encoder, decoder and the two-channel output layer) is
initialised from the CORA pretraining weights and trained on voxel
annotations with a per-channel Tversky + Focal loss. Voxels of unknown plaque
type are ignored; the non-calcified channel is ignored in cases where only
calcified plaque was annotated.

Every epoch the validation set is evaluated at the lesion level (eval.py);
the checkpoint with the best mean F1 of the two plaque types at probability
0.5 is kept.
"""

import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from dataset import StenosisTrainSet, collate, list_cases
from eval import evaluate

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from models.model import CORASegmentationModel


class MaskedTverskyFocal(torch.nn.Module):
    """Per channel: batch-level Tversky (alpha = 1 - beta) + Focal, both over non-ignored voxels."""

    def __init__(self, channel_cfg):
        super().__init__()
        self.channel_cfg = channel_cfg

    def forward(self, logits, target, ignore):
        keep = 1.0 - ignore
        prob = torch.sigmoid(logits.float())
        losses = []
        for c, cfg in enumerate(self.channel_cfg):
            m, y, p, l = keep[:, c], target[:, c], prob[:, c], logits[:, c].float()
            if m.sum() == 0:
                continue
            tp = (p * y * m).sum()
            fp = (p * (1 - y) * m).sum()
            fn = ((1 - p) * y * m).sum()
            tversky = 1 - (tp + 1e-5) / (tp + (1 - cfg["tversky_beta"]) * fp + cfg["tversky_beta"] * fn + 1e-5)
            bce = F.binary_cross_entropy_with_logits(l, y, reduction="none")
            pt = torch.where(y > 0, p, 1 - p)
            at = torch.where(y > 0, torch.full_like(y, cfg["focal_alpha"]), torch.full_like(y, 1 - cfg["focal_alpha"]))
            focal = (at * (1 - pt) ** cfg["focal_gamma"] * bce * m).sum() / m.sum()
            losses.append(tversky + focal)
        return torch.stack(losses).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../../configs/cora_config.yaml")
    ap.add_argument("--data_dir", required=True, help="Folder with one NPZ per case.")
    ap.add_argument("--split_csv", required=True, help="CSV with the columns case and split.")
    ap.add_argument("--pretrained", default="../../checkpoints/cora_pretrained_best.pth",
                    help="CORA pretraining weights; pass an empty string to train from scratch.")
    ap.add_argument("--output_dir", default="outputs/stenosis")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    sc = cfg["downstream"]["stenosis_detection"]
    patch = tuple(sc["patch_shape"])
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda")

    files = {s: list_cases(args.data_dir, args.split_csv, s) for s in ("train", "val")}
    print({s: len(v) for s, v in files.items()}, flush=True)
    loader = DataLoader(StenosisTrainSet(files["train"], patch, sc["samples_per_case"], probs=sc["sample_probs"]),
                        batch_size=sc["cases_per_batch"], shuffle=True, num_workers=args.num_workers,
                        collate_fn=collate, drop_last=True, persistent_workers=True, pin_memory=True)

    model = CORASegmentationModel(cfg["model"]["num_input_channels"], num_classes=2,
                                  pretrained_path=args.pretrained or None, load_decoder=True).to(device)
    loss_fn = MaskedTverskyFocal([sc["loss"]["calcified"], sc["loss"]["noncalcified"]])
    opt = torch.optim.AdamW(model.parameters(), lr=float(sc["learning_rate"]), weight_decay=float(sc["weight_decay"]))
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, 0.01, 1.0, total_iters=sc["warmup_epochs"]),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sc["epochs"] - sc["warmup_epochs"], eta_min=1e-6)],
        milestones=[sc["warmup_epochs"]])
    scaler = torch.amp.GradScaler("cuda")

    best = -1.0
    log_path = os.path.join(args.output_dir, "val_metrics.csv")
    for epoch in range(sc["epochs"]):
        model.train()
        total, n = 0.0, 0
        for img, tgt, ign in loader:
            img, tgt, ign = img.to(device, non_blocking=True), tgt.to(device), ign.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(img)
            loss = loss_fn(logits, tgt, ign)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            total += loss.item(); n += 1
        sched.step()

        summary, _ = evaluate(model, files["val"], patch, sc["thresholds"], sc["box_margin_mm"], device)
        summary.insert(0, "epoch", epoch + 1)
        summary.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
        score = float(summary[summary.threshold == 0.5].f1.mean())
        print(f"Epoch {epoch + 1} | loss {total / max(n, 1):.4f} | val mean F1 {score:.4f}", flush=True)
        torch.save(model.state_dict(), os.path.join(args.output_dir, "stenosis_latest.pth"))
        if score > best:
            best = score
            torch.save(model.state_dict(), os.path.join(args.output_dir, "stenosis_best.pth"))
    print(f"Done. Best val mean F1 {best:.4f}")


if __name__ == "__main__":
    main()
