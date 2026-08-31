from __future__ import annotations

import csv
import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset


CLASS_NAMES = (
    "background", "abdominal_wall", "liver", "gastrointestinal_tract",
    "fat", "grasper", "connective_tissue", "blood", "cystic_duct",
    "l_hook_electrocautery", "gallbladder", "hepatic_vein", "liver_ligament",
)

WATERSHED_RGB_TO_CLASS = {
    (50, 50, 50): 0, (11, 11, 11): 1, (21, 21, 21): 2,
    (13, 13, 13): 3, (12, 12, 12): 4, (31, 31, 31): 5,
    (23, 23, 23): 6, (24, 24, 24): 7, (25, 25, 25): 8,
    (32, 32, 32): 9, (22, 22, 22): 10, (33, 33, 33): 11,
    (5, 5, 5): 12,
}

DISPLAY_COLORS = (
    (80, 80, 80), (230, 159, 0), (86, 180, 233), (0, 158, 115),
    (240, 228, 66), (0, 114, 178), (213, 94, 0), (204, 121, 167),
    (128, 64, 255), (255, 128, 64), (64, 200, 128), (240, 80, 120),
    (120, 120, 255),
)


@dataclass(frozen=True)
class Sample:
    image: str
    mask: str
    video: str
    frame: str


def discover_samples(root: str | Path) -> list[Sample]:
    """Find raw frames and pair them with watershed masks.

    CholecSeg8k contains raw, annotation, color, and watershed PNGs. Only a
    filename ending exactly in ``_endo.png`` is an input image.
    """
    root = Path(root).expanduser().resolve()
    samples: list[Sample] = []
    for image in sorted(root.rglob("*_endo.png")):
        if any(tag in image.name for tag in ("_mask", "_color", "_watershed")):
            continue
        mask = image.with_name(image.stem + "_watershed_mask.png")
        if not mask.is_file():
            raise FileNotFoundError(f"Missing watershed mask for {image}: {mask}")
        video_parts = [part for part in image.parts if part.startswith("video") and "_" not in part]
        if not video_parts:
            raise ValueError(f"Cannot infer source video from {image}")
        samples.append(Sample(str(image), str(mask), video_parts[-1], image.stem))
    if not samples:
        raise FileNotFoundError(f"No CholecSeg8k '*_endo.png' frames found under {root}")
    return samples


def write_manifest(samples: Iterable[Sample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("image", "mask", "video", "frame"))
        writer.writeheader()
        writer.writerows(sample.__dict__ for sample in samples)


def read_manifest(path: str | Path) -> list[Sample]:
    with Path(path).open(newline="") as f:
        return [Sample(**row) for row in csv.DictReader(f)]


def decode_watershed_mask(mask: Image.Image, ignore_index: int = 255) -> np.ndarray:
    """Map the verified watershed palette to class IDs.

    Black missing annotations and the white border are documented void values
    and are ignored. Every other unknown color raises, preventing an incorrect
    palette from training.
    """
    rgb = np.asarray(mask.convert("RGB"), dtype=np.uint8)
    packed = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2]
    output = np.full(rgb.shape[:2], ignore_index, dtype=np.uint8)
    known = np.zeros(rgb.shape[:2], dtype=bool)
    for color, class_id in WATERSHED_RGB_TO_CLASS.items():
        key = (color[0] << 16) | (color[1] << 8) | color[2]
        matches = packed == key
        output[matches] = class_id
        known |= matches
    void = (packed == 0) | (packed == 0xFFFFFF)
    unknown = ~(known | void)
    if unknown.any():
        colors = np.unique(rgb[unknown].reshape(-1, 3), axis=0)[:10].tolist()
        raise ValueError(f"Unknown watershed colors (first 10): {colors}")
    return output


def validate_samples(samples: Iterable[Sample], num_classes: int = 13, ignore_index: int = 255) -> dict:
    samples = list(samples)
    counts = np.zeros(num_classes, dtype=np.int64)
    video_classes: dict[str, set[int]] = {}
    video_class_counts: dict[str, np.ndarray] = {}
    image_sizes: set[tuple[int, int]] = set()
    total = 0
    ignored = 0
    for sample in samples:
        with Image.open(sample.image) as image, Image.open(sample.mask) as mask_image:
            if image.size != mask_image.size:
                raise ValueError(f"Size mismatch: {sample.image} {image.size} vs {mask_image.size}")
            image_sizes.add(image.size)
            mask = decode_watershed_mask(mask_image, ignore_index)
        values, value_counts = np.unique(mask, return_counts=True)
        present = set()
        video_counts = video_class_counts.setdefault(sample.video, np.zeros(num_classes, dtype=np.int64))
        for value, count in zip(values.tolist(), value_counts.tolist()):
            if value == ignore_index:
                ignored += count
            elif 0 <= value < num_classes:
                counts[value] += count
                video_counts[value] += count
                present.add(value)
            else:
                raise ValueError(f"Label {value} out of range in {sample.mask}")
        video_classes.setdefault(sample.video, set()).update(present)
        total += mask.size
    return {
        "num_samples": len(samples),
        "videos": sorted(video_classes),
        "image_sizes": sorted([list(x) for x in image_sizes]),
        "class_pixel_counts": counts.tolist(),
        "video_classes": {k: sorted(v) for k, v in sorted(video_classes.items())},
        "video_class_pixel_counts": {
            k: v.tolist() for k, v in sorted(video_class_counts.items())
        },
        "ignored_pixels": ignored,
        "total_pixels": total,
    }


def make_group_split(samples: list[Sample], seed: int = 615,
                     video_classes: dict[str, list[int]] | None = None,
                     video_class_pixel_counts: dict[str, list[int]] | None = None,
                     sizes: tuple[int, int, int] = (11, 3, 3),
                     required_in_all_splits: tuple[int, ...] = ()) -> dict[str, list[str]]:
    """Create a deterministic, class-stratified split of whole videos.

    Candidate splits are ranked by foreground-class coverage first. Ties are
    resolved by choosing the split whose class pixel proportions most closely
    match the complete dataset. Frames from a video are never separated.
    """
    videos = sorted({s.video for s in samples})
    train_size, val_size, test_size = sizes
    if train_size + val_size + test_size != len(videos):
        raise ValueError(f"Split sizes {sizes} do not match {len(videos)} videos")
    rng = random.Random(seed)
    if video_classes is None:
        rng.shuffle(videos)
        return {
            "train": sorted(videos[:train_size]),
            "val": sorted(videos[train_size:train_size + val_size]),
            "test": sorted(videos[-test_size:]),
        }

    class_sets = {video: set(video_classes[video]) for video in videos}
    all_classes = set().union(*class_sets.values())
    foreground_classes = all_classes - {0}

    pixel_counts = None
    total_pixels = None
    if video_class_pixel_counts is not None:
        pixel_counts = {
            video: np.asarray(video_class_pixel_counts[video], dtype=np.float64)
            for video in videos
        }
        total_pixels = sum(pixel_counts.values())

    best_score = None
    best_splits = []
    held_out_size = val_size + test_size
    for held_out in itertools.combinations(videos, held_out_size):
        train = [video for video in videos if video not in held_out]
        if set().union(*(class_sets[v] for v in train)) != all_classes:
            continue
        for val in itertools.combinations(held_out, val_size):
            test = tuple(v for v in held_out if v not in val)
            groups = (train, val, test)
            if any(
                not any(class_id in class_sets[video] for video in group)
                for class_id in required_in_all_splits
                for group in groups
            ):
                continue
            val_present = set().union(*(class_sets[v] for v in val)) & foreground_classes
            test_present = set().union(*(class_sets[v] for v in test)) & foreground_classes

            # A smaller error means each split has a class distribution closer
            # to the full dataset. Coverage remains the more important goal.
            distribution_error = 0.0
            if pixel_counts is not None and total_pixels is not None:
                expected = {
                    "train": train_size / len(videos),
                    "val": val_size / len(videos),
                    "test": test_size / len(videos),
                }
                for name, group in (("train", train), ("val", val), ("test", test)):
                    group_counts = sum(pixel_counts[v] for v in group)
                    class_fractions = np.divide(
                        group_counts[1:], total_pixels[1:],
                        out=np.zeros_like(group_counts[1:]), where=total_pixels[1:] > 0,
                    )
                    distribution_error += float(np.abs(class_fractions - expected[name]).mean())

            score = (
                min(len(val_present), len(test_present)),
                len(val_present) + len(test_present),
                -distribution_error,
            )
            split = (tuple(sorted(train)), tuple(sorted(val)), tuple(sorted(test)))
            if best_score is None or score > best_score:
                best_score, best_splits = score, [split]
            elif score == best_score:
                best_splits.append(split)

    if not best_splits:
        raise ValueError(f"No {train_size}/{val_size}/{test_size} split keeps every observed class in training")
    train, val, test = rng.choice(best_splits)
    return {"train": list(train), "val": list(val), "test": list(test)}


def save_split(split: dict[str, list[str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2) + "\n")


def load_split(path: str | Path) -> dict[str, list[str]]:
    split = json.loads(Path(path).read_text())
    groups = [set(split[key]) for key in ("train", "val", "test")]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("A video occurs in more than one split")
    return split


class SegmentationTransform:
    def __init__(self, size: int, mean: list[float], std: list[float], training: bool = False):
        self.size, self.mean, self.std, self.training = size, mean, std, training

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        image = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.convert("RGB").resize((self.size, self.size), Image.Resampling.NEAREST)
        if self.training and random.random() < 0.5:
            image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.training:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.9, 1.1))
            image = ImageEnhance.Color(image).enhance(random.uniform(0.9, 1.1))
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - np.asarray(self.mean)) / np.asarray(self.std)
        image_tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).float()
        mask_tensor = torch.from_numpy(decode_watershed_mask(mask).astype(np.int64))
        return image_tensor, mask_tensor


class CholecSegDataset(Dataset):
    def __init__(self, samples: list[Sample], videos: Iterable[str], transform: SegmentationTransform):
        allowed = set(videos)
        self.samples = [s for s in samples if s.video in allowed]
        self.transform = transform
        if not self.samples:
            raise ValueError("Dataset split contains no samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.image) as image, Image.open(sample.mask) as mask:
            image_tensor, mask_tensor = self.transform(image, mask)
        return image_tensor, mask_tensor, sample.frame


def calculate_normalization(samples: list[Sample], videos: Iterable[str], size: int = 256) -> tuple[list[float], list[float]]:
    allowed = set(videos)
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq = np.zeros(3, dtype=np.float64)
    pixels = 0
    for sample in samples:
        if sample.video not in allowed:
            continue
        with Image.open(sample.image) as image:
            array = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
        flat = array.reshape(-1, 3)
        channel_sum += flat.sum(0)
        channel_sq += np.square(flat).sum(0)
        pixels += len(flat)
    mean = channel_sum / pixels
    std = np.sqrt(np.maximum(channel_sq / pixels - np.square(mean), 1e-12))
    return mean.tolist(), std.tolist()


def calculate_class_weights(samples: list[Sample], videos: Iterable[str], num_classes: int = 13) -> list[float]:
    allowed = set(videos)
    counts = np.zeros(num_classes, dtype=np.float64)
    for sample in samples:
        if sample.video not in allowed:
            continue
        with Image.open(sample.mask) as mask_image:
            mask = decode_watershed_mask(mask_image)
        values, n = np.unique(mask, return_counts=True)
        for value, count in zip(values, n):
            if value < num_classes:
                counts[value] += count
    if np.any(counts == 0):
        raise ValueError(f"Training split has absent classes: {np.flatnonzero(counts == 0).tolist()}")
    # Median-frequency weighting, normalized to mean one and clipped for stability.
    weights = np.median(counts) / counts
    weights = np.clip(weights, 0.1, 10.0)
    weights /= weights.mean()
    return weights.tolist()


def load_prepared_data(output_dir: str | Path):
    """Load the manifest, fixed video split, and training-only statistics."""
    output = Path(output_dir)
    samples = read_manifest(output / "manifest.csv")
    split = load_split(output / "split.json")
    metadata = json.loads((output / "dataset_report.json").read_text())
    return samples, split, metadata


def make_loaders(config: dict, include_test: bool = False):
    """Create reproducible train/validation loaders from prepared metadata."""
    samples, split, metadata = load_prepared_data(config["output_dir"])
    mean = metadata["normalization"]["mean"]
    std = metadata["normalization"]["std"]
    train_transform = SegmentationTransform(config["image_size"], mean, std, training=True)
    eval_transform = SegmentationTransform(config["image_size"], mean, std, training=False)
    options = {
        "batch_size": config["batch_size"],
        "num_workers": config["workers"],
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": config["workers"] > 0,
    }
    loaders = {
        "train": DataLoader(CholecSegDataset(samples, split["train"], train_transform), shuffle=True, **options),
        "val": DataLoader(CholecSegDataset(samples, split["val"], eval_transform), shuffle=False, **options),
    }
    if include_test:
        loaders["test"] = DataLoader(
            CholecSegDataset(samples, split["test"], eval_transform), shuffle=False, **options
        )
    return loaders, metadata
