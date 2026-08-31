#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch

from surgical_seg.data import (calculate_class_weights, calculate_normalization,
                               discover_samples, make_group_split, save_split,
                               validate_samples, write_manifest)


def main():
    parser = argparse.ArgumentParser(description="Validate CholecSeg8k and create a video-level split")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=615)
    parser.add_argument("--skip-full-validation", action="store_true",
                        help="Only discover pairs; not recommended before training")
    args = parser.parse_args()
    output = Path(args.output_dir)
    samples = discover_samples(args.data_root)
    write_manifest(samples, output / "manifest.csv")
    if args.skip_full_validation:
        split = make_group_split(samples, args.seed)
        report = {"num_samples": len(samples), "videos": sorted({s.video for s in samples})}
    else:
        report = validate_samples(samples)
        split = make_group_split(
            samples,
            args.seed,
            report["video_classes"],
            report["video_class_pixel_counts"],
        )
    save_split(split, output / "split.json")
    mean, std = calculate_normalization(samples, split["train"])
    weights = calculate_class_weights(samples, split["train"])
    report.update({
        "split": split,
        "normalization": {"mean": mean, "std": std},
        "class_weights": weights,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()},
    })
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Validated {len(samples)} pairs from {len(report['videos'])} videos")
    print(f"Split: {split}")
    if "video_classes" in report:
        for name in ("train", "val", "test"):
            present = sorted(set().union(*(set(report["video_classes"][v]) for v in split[name])))
            missing = [i for i in range(len(report["class_pixel_counts"])) if i not in present]
            print(f"{name}: {len(split[name])} videos, classes={present}, missing={missing}")
    print(f"Artifacts: {output.resolve()}")


if __name__ == "__main__":
    main()
