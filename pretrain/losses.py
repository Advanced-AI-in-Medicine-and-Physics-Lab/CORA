"""
Loss for synthesis-driven pretraining with two output channels
(0 = calcified, 1 = non-calcified).

L = mean over channels of Tversky(alpha=0.1, beta=0.9) + Focal(gamma=4.0)

Tversky is computed per channel over the whole batch: most patches hold one
lesion type only, and a per-sample Tversky on an empty channel would push that
channel to predict nothing. Focal is voxel-wise on both channels.
"""

import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """Focal loss to down-weight easy background voxels."""

    def __init__(self, alpha=0.25, gamma=4.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        pt = torch.exp(-bce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * bce_loss).mean()


class LesionSegmentationLoss(nn.Module):
    """Per-channel batch-level Tversky + voxel-wise Focal."""

    def __init__(self, tversky_alpha=0.1, tversky_beta=0.9, focal_gamma=4.0, smooth=1e-5):
        super().__init__()
        self.alpha, self.beta, self.smooth = tversky_alpha, tversky_beta, smooth
        self.focal = FocalLoss(gamma=focal_gamma)

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits.float())
        targets = targets.float()
        dims = (0, 2, 3, 4)
        tp = (probs * targets).sum(dims)
        fp = (probs * (1 - targets)).sum(dims)
        fn = ((1 - probs) * targets).sum(dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return (1 - tversky).mean() + self.focal(logits, targets)
