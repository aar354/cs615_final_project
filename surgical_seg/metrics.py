from __future__ import annotations

import math
import torch


class SegmentationMetrics:
    """Dataset-level confusion matrix with absent classes reported as NaN."""
    def __init__(self, num_classes: int = 13, ignore_index: int = 255):
        self.num_classes, self.ignore_index = num_classes, ignore_index
        self.confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    @torch.no_grad()
    def update(self, logits_or_predictions: torch.Tensor, target: torch.Tensor) -> None:
        prediction = logits_or_predictions.argmax(1) if logits_or_predictions.ndim == 4 else logits_or_predictions
        prediction, target = prediction.detach().cpu().reshape(-1), target.detach().cpu().reshape(-1)
        valid = target != self.ignore_index
        prediction, target = prediction[valid], target[valid]
        if ((target < 0) | (target >= self.num_classes)).any():
            raise ValueError("Target contains an out-of-range class")
        encoded = target * self.num_classes + prediction
        self.confusion += torch.bincount(encoded, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict:
        matrix = self.confusion.double()
        true_positive = matrix.diag()
        target_count = matrix.sum(1)
        prediction_count = matrix.sum(0)
        union = target_count + prediction_count - true_positive
        dice_denominator = target_count + prediction_count
        iou = torch.where(union > 0, true_positive / union, torch.nan)
        dice = torch.where(dice_denominator > 0, 2 * true_positive / dice_denominator, torch.nan)
        accuracy = (true_positive.sum() / matrix.sum()).item() if matrix.sum() else math.nan
        foreground_dice = torch.nanmean(dice[1:]).item()
        foreground_iou = torch.nanmean(iou[1:]).item()
        return {
            "pixel_accuracy": accuracy,
            "macro_foreground_dice": foreground_dice,
            "macro_foreground_iou": foreground_iou,
            "background_dice": dice[0].item(),
            "background_iou": iou[0].item(),
            "per_class_dice": dice.tolist(),
            "per_class_iou": iou.tolist(),
            "confusion_matrix": self.confusion.tolist(),
        }
