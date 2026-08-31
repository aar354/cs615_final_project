from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MulticlassDiceLoss(nn.Module):
    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.num_classes, self.ignore_index, self.smooth = num_classes, ignore_index, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore_index
        safe_target = target.masked_fill(~valid, 0)
        one_hot = F.one_hot(safe_target, self.num_classes).permute(0, 3, 1, 2).float()
        valid = valid.unsqueeze(1)
        probabilities = logits.softmax(1) * valid
        one_hot = one_hot * valid
        intersection = (probabilities * one_hot).sum((0, 2, 3))
        denominator = probabilities.sum((0, 2, 3)) + one_hot.sum((0, 2, 3))
        present = one_hot.sum((0, 2, 3)) > 0
        if not present.any():
            return logits.sum() * 0.0
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice[present].mean()


class CombinedSegmentationLoss(nn.Module):
    def __init__(self, num_classes: int, class_weights: torch.Tensor | None = None,
                 ignore_index: int = 255, ce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = MulticlassDiceLoss(num_classes, ignore_index)
        self.ce_weight, self.dice_weight = ce_weight, dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.cross_entropy(logits, target) + self.dice_weight * self.dice(logits, target)

