#!/usr/bin/env python3

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from surgical_seg.data import CLASS_NAMES, DISPLAY_COLORS, make_loaders
from surgical_seg.losses import CombinedSegmentationLoss
from surgical_seg.metrics import SegmentationMetrics
from surgical_seg.model import build_model, parameter_count


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def colorize(mask):
    colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in enumerate(DISPLAY_COLORS):
        colored[mask == class_id] = color
    colored[mask == 255] = (255, 255, 255)
    return colored


def save_prediction(image, target, prediction, path, mean, std, title):
    image = image.numpy().transpose(1, 2, 0)
    image = np.clip(image * np.asarray(std) + np.asarray(mean), 0, 1)
    target, prediction = target.numpy(), prediction.numpy()
    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(image); axes[0].set_title("Image")
    axes[1].imshow(colorize(target)); axes[1].set_title("Ground truth")
    axes[2].imshow(colorize(prediction)); axes[2].set_title("Prediction")
    axes[3].imshow(image)
    axes[3].imshow(colorize(prediction), alpha=0.45)
    axes[3].set_title("Prediction overlay")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def foreground_dice(prediction, target, number_of_classes=13):
    scores = []
    for class_id in range(1, number_of_classes):
        predicted_class = prediction == class_id
        true_class = target == class_id
        denominator = predicted_class.sum() + true_class.sum()
        if denominator:
            intersection = (predicted_class & true_class).sum().float()
            scores.append((2 * intersection / denominator).item())
    return sum(scores) / len(scores) if scores else float("nan")


def validate_comparison_samples(requested, samples):
    """Return unique VIDEO/FRAME identifiers and reject ambiguous frame-only IDs."""
    selected = []
    for identifier in requested:
        video, separator, frame = identifier.partition("/")
        if not separator or not video or not frame or "/" in frame:
            raise ValueError(
                f"Comparison sample {identifier!r} must use the form VIDEO/FRAME"
            )
        normalized = f"{video}/{frame}"
        if normalized not in selected:
            selected.append(normalized)

    available = {f"{sample.video}/{sample.frame}" for sample in samples}
    missing = [identifier for identifier in selected if identifier not in available]
    if missing:
        raise ValueError(f"Comparison samples are not in the test split: {missing}")
    return selected


def main():
    parser = argparse.ArgumentParser(description="Evaluate one segmentation checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument(
        "--comparison-samples",
        nargs="+",
        default=(),
        metavar="VIDEO/FRAME",
        help="Also render these exact test samples for matched model comparisons",
    )
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    seed_everything(config["seed"])
    device = choose_device()
    loaders, metadata = make_loaders(config, include_test=True)
    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    weights = torch.tensor(metadata["class_weights"], dtype=torch.float32, device=device)
    criterion = CombinedSegmentationLoss(config["num_classes"], weights, config["ignore_index"])
    metrics = SegmentationMetrics(config["num_classes"], config["ignore_index"])
    total_loss, total_samples, elapsed = 0.0, 0, 0.0
    examples = []
    test_samples = loaders["test"].dataset.samples
    comparison_samples = validate_comparison_samples(args.comparison_samples, test_samples)
    sample_offset = 0

    with torch.inference_mode():
        for images, targets, frame_ids in loaders["test"]:
            images, targets = images.to(device), targets.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.autocast(device_type="cuda", enabled=config["amp"] and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - started

            predictions = logits.argmax(1)
            metrics.update(predictions, targets)
            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)
            for index, frame_id in enumerate(frame_ids):
                sample = test_samples[sample_offset + index]
                if frame_id != sample.frame:
                    raise RuntimeError("Test loader order no longer matches its sample metadata")
                sample_id = f"{sample.video}/{frame_id}"
                score = foreground_dice(predictions[index], targets[index], config["num_classes"])
                examples.append((score, sample_id, images[index].cpu(),
                                 targets[index].cpu(), predictions[index].cpu()))
            sample_offset += len(frame_ids)

    result = metrics.compute()
    result.update({
        "test_loss": total_loss / total_samples,
        "samples": total_samples,
        "inference_seconds": elapsed,
        "images_per_second": total_samples / elapsed,
        "parameters": parameter_count(model),
        "checkpoint": str(Path(args.checkpoint).resolve()),
    })
    output = Path(args.results_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")

    with (output / "per_class_metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("class_id", "class_name", "dice", "iou"))
        for class_id, class_name in enumerate(CLASS_NAMES):
            writer.writerow((class_id, class_name, result["per_class_dice"][class_id],
                             result["per_class_iou"][class_id]))

    examples.sort(key=lambda item: item[0])
    selected = examples[:args.examples] + examples[-args.examples:]
    for rank, (score, sample_id, image, target, prediction) in enumerate(selected):
        category = "worst" if rank < args.examples else "best"
        safe_sample_id = sample_id.replace("/", "_")
        save_prediction(
            image, target, prediction,
            output / "predictions" / f"{category}_{safe_sample_id}.png",
            metadata["normalization"]["mean"], metadata["normalization"]["std"],
            f"{sample_id} foreground Dice={score:.3f}",
        )

    examples_by_id = {example[1]: example for example in examples}
    for sample_id in comparison_samples:
        score, _, image, target, prediction = examples_by_id[sample_id]
        safe_sample_id = sample_id.replace("/", "_")
        save_prediction(
            image, target, prediction,
            output / "predictions" / f"comparison_{safe_sample_id}.png",
            metadata["normalization"]["mean"], metadata["normalization"]["std"],
            f"{sample_id} foreground Dice={score:.3f}",
        )

    print(f"test Dice={result['macro_foreground_dice']:.4f}")
    print(f"test IoU={result['macro_foreground_iou']:.4f}")
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
