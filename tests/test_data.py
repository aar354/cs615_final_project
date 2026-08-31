from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from surgical_seg.data import (Sample, SegmentationTransform, decode_watershed_mask,
                               discover_samples, make_group_split)


def test_palette_decode_and_unknown_failure():
    pixels = np.array([[[50, 50, 50], [11, 11, 11], [0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    decoded = decode_watershed_mask(Image.fromarray(pixels))
    assert decoded.tolist() == [[0, 1, 255, 255]]
    with pytest.raises(ValueError, match="Unknown watershed colors"):
        decode_watershed_mask(Image.fromarray(np.array([[[1, 2, 3]]], dtype=np.uint8)))


def test_discovery_and_aligned_flip(tmp_path: Path, monkeypatch):
    folder = tmp_path / "video01" / "video01_00080"
    folder.mkdir(parents=True)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :2] = 255
    mask = np.full((4, 4, 3), 50, dtype=np.uint8)
    mask[:, :2] = 11
    Image.fromarray(image).save(folder / "frame_80_endo.png")
    Image.fromarray(mask).save(folder / "frame_80_endo_watershed_mask.png")
    samples = discover_samples(tmp_path)
    assert len(samples) == 1 and samples[0].video == "video01"
    monkeypatch.setattr("random.random", lambda: 0.0)
    monkeypatch.setattr("random.uniform", lambda a, b: 1.0)
    transform = SegmentationTransform(4, [0, 0, 0], [1, 1, 1], training=True)
    image_tensor, mask_tensor = transform(Image.fromarray(image), Image.fromarray(mask))
    assert image_tensor[:, :, :2].sum() == 0
    assert (mask_tensor[:, :2] == 0).all()


def test_stratified_split_keeps_videos_separate_and_uses_11_3_3():
    videos = [f"video{i:02d}" for i in range(17)]
    samples = [Sample("image", "mask", video, f"frame_{i}") for i, video in enumerate(videos)]
    # Common classes occur everywhere; rare classes are distributed across
    # several videos so the search can place them in validation and test.
    video_classes = {video: [0, 1, 2, 3 + (i % 3)] for i, video in enumerate(videos)}
    video_counts = {
        video: [100, 50, 40] + [10 if j == i % 3 else 0 for j in range(3)]
        for i, video in enumerate(videos)
    }

    split = make_group_split(samples, 615, video_classes, video_counts,
                             required_in_all_splits=(5,))
    assert {name: len(group) for name, group in split.items()} == {"train": 11, "val": 3, "test": 3}
    assert not (set(split["train"]) & set(split["val"]))
    assert not (set(split["train"]) & set(split["test"]))
    assert not (set(split["val"]) & set(split["test"]))
    assert all(any(5 in video_classes[v] for v in split[name]) for name in split)
    assert split == make_group_split(samples, 615, video_classes, video_counts,
                                     required_in_all_splits=(5,))
