#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from surgical_seg.data import (CholecSegDataset, SegmentationTransform,
                               load_prepared_data, make_loaders)
from surgical_seg.losses import CombinedSegmentationLoss
from surgical_seg.metrics import SegmentationMetrics
from surgical_seg.model import build_model, parameter_count


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CholecSeg8k segmentation model")
    parser.add_argument(
        "--model", choices=("unet", "class_interaction_unet"), default="unet"
    )
    parser.add_argument("--data-root", required=True, help="Saved in the configuration for reproducibility")
    parser.add_argument("--output-dir", default="outputs", help="Prepared manifest and dataset report directory")
    parser.add_argument(
        "--run-dir",
        help="Checkpoint directory; defaults to OUTPUT_DIR/checkpoints/MODEL",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0,
                        help="Data-loading processes; use 0 on macOS and 2 on Colab")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--seed", type=int, default=615)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", help="Resume a specific checkpoint")
    parser.add_argument("--overfit-samples", type=int, default=0,
                        help="Memorize this many fixed training examples instead of full training")
    parser.add_argument("--overfit-steps", type=int, default=300)
    return parser.parse_args()


def make_config(args) -> dict:
    config = {
        "model_name": args.model,
        "data_root": args.data_root,
        "output_dir": args.output_dir,
        "image_size": 256,
        "num_classes": 13,
        "ignore_index": 255,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": 1e-4,
        "patience": args.patience,
        "seed": args.seed,
        "gradient_accumulation": args.accumulation,
        "amp": not args.no_amp,
    }
    if args.model == "class_interaction_unet":
        config["relation_dim"] = 32
    return config


def validate_resume_config(previous: dict, current: dict) -> None:

    previous_model = previous.get("model_name", "unet")
    current_model = current.get("model_name", "unet")
    if previous_model != current_model:
        raise ValueError("Cannot resume after changing 'model_name'")

    fixed = (
        "num_classes", "image_size", "ignore_index", "seed", "learning_rate",
        "weight_decay", "epochs", "patience",
    )
    for key in fixed:
        if previous.get(key) != current.get(key):
            raise ValueError(f"Cannot resume after changing '{key}'")

    if previous_model == "class_interaction_unet":
        if previous.get("relation_dim", 32) != current.get("relation_dim", 32):
            raise ValueError("Cannot resume after changing 'relation_dim'")

    previous_batch = previous["batch_size"] * previous["gradient_accumulation"]
    current_batch = current["batch_size"] * current["gradient_accumulation"]
    if previous_batch != current_batch:
        raise ValueError("Cannot resume after changing the effective batch size")


def stale_epochs_from_history(history: list[dict]) -> int:

    best = -float("inf")
    stale = 0
    for entry in history:
        score = entry["val"]["macro_foreground_dice"]
        if score > best:
            best, stale = score, 0
        else:
            stale += 1
    return stale


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_json(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")


def save_checkpoint(state: dict, path: str | Path) -> None:

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def autocast_context(device: torch.device, enabled: bool):
    if not enabled or device.type not in ("cuda", "cpu"):
        return nullcontext()
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def run_epoch(model, loader, criterion, device, config, optimizer=None, scaler=None):

    training = optimizer is not None
    model.train(training)
    metrics = SegmentationMetrics(config["num_classes"], config["ignore_index"])
    loss_sum = 0.0
    samples_seen = 0
    accumulation = config["gradient_accumulation"] if training else 1
    if training:
        optimizer.zero_grad(set_to_none=True)

    gradient_context = torch.enable_grad if training else torch.no_grad
    with gradient_context():
        for step, (images, targets, _) in enumerate(tqdm(loader, leave=False)):
            images, targets = images.to(device), targets.to(device)
            with autocast_context(device, config["amp"]):
                logits = model(images)
                raw_loss = criterion(logits, targets)
                scaled_loss = raw_loss / accumulation
            if not torch.isfinite(raw_loss):
                raise FloatingPointError(f"Non-finite loss at batch {step}")

            if training:
                scaler.scale(scaled_loss).backward()
                update_now = (step + 1) % accumulation == 0 or step + 1 == len(loader)
                if update_now:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

            metrics.update(logits, targets)
            loss_sum += raw_loss.item() * images.size(0)
            samples_seen += images.size(0)

    result = metrics.compute()
    result["loss"] = loss_sum / samples_seen
    return result


def make_checkpoint(model, optimizer, scheduler, scaler, epoch, best, stale,
                    config, history, elapsed):
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_validation_dice": best,
        "stale_epochs": stale,
        "training_configuration": config,
        "history": history,
        "elapsed_seconds": elapsed,
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }


def restore_checkpoint(path, model, optimizer, scheduler, scaler, device, state=None):
    state = state or torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])
    scaler_state = state.get("scaler_state_dict", {})
    if scaler_state:
        scaler.load_state_dict(scaler_state)
    rng = state.get("rng_state")
    if rng:
        # map_location may move this CPU RNG tensor to MPS/CUDA, but the
        # default PyTorch generator only accepts a CPU ByteTensor.
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
    return state


def train_full_model(args, config, device):
    loaders, metadata = make_loaders(config)
    model = build_model(config).to(device)
    class_weights = torch.tensor(metadata["class_weights"], dtype=torch.float32, device=device)
    criterion = CombinedSegmentationLoss(config["num_classes"], class_weights, config["ignore_index"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )
    scaler = torch.cuda.amp.GradScaler(enabled=config["amp"] and device.type == "cuda")

    run_dir = Path(
        args.run_dir or Path(config["output_dir"]) / "checkpoints" / config["model_name"]
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    resume = Path(args.resume) if args.resume else run_dir / "last.pt"
    start_epoch, best, stale, history, prior_elapsed = 0, -float("inf"), 0, [], 0.0

    if resume.is_file():
        state = torch.load(resume, map_location=device, weights_only=False)
        old_config = state.get("training_configuration")
        if old_config is None and config_path.is_file():
            old_config = json.loads(config_path.read_text())
        if old_config is None:
            raise ValueError("Checkpoint has no training configuration to validate")
        validate_resume_config(old_config, config)
        state = restore_checkpoint(
            resume, model, optimizer, scheduler, scaler, device, state=state
        )
        start_epoch = state["epoch"] + 1
        best = state["best_validation_dice"]
        history = state.get("history", [])
        stale = state.get("stale_epochs", stale_epochs_from_history(history))
        prior_elapsed = state.get("elapsed_seconds", 0.0)
        print(f"Resuming from {resume} at epoch {start_epoch + 1}")

    if stale >= config["patience"]:
        print(f"Checkpoint already reached early stopping after {stale} stale epochs")
        return

    save_json(config, config_path)
    print(f"device={device} train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)}")
    print(f"{config['model_name']} parameters={parameter_count(model):,}")
    started = time.perf_counter()

    for epoch in range(start_epoch, config["epochs"]):
        train_result = run_epoch(model, loaders["train"], criterion, device, config, optimizer, scaler)
        val_result = run_epoch(model, loaders["val"], criterion, device, config)
        score = val_result["macro_foreground_dice"]
        scheduler.step(score)
        history.append({
            "epoch": epoch,
            "train": train_result,
            "val": val_result,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        improved = score > best
        if improved:
            best, stale = score, 0
        else:
            stale += 1
        elapsed = prior_elapsed + time.perf_counter() - started
        state = make_checkpoint(
            model, optimizer, scheduler, scaler, epoch, best, stale, config, history, elapsed
        )
        save_checkpoint(state, run_dir / "last.pt")
        if improved:
            save_checkpoint(state, run_dir / "best.pt")
        save_json(history, run_dir / "history.json")
        print(f"epoch={epoch + 1}/{config['epochs']} train_loss={train_result['loss']:.4f} "
              f"val_dice={score:.4f} best={best:.4f}")
        if stale >= config["patience"]:
            print(f"Early stopping after {stale} epochs without improvement")
            break


def overfit_tiny_subset(args, config, device):

    samples, split, metadata = load_prepared_data(config["output_dir"])
    normalization = metadata["normalization"]
    transform = SegmentationTransform(config["image_size"], normalization["mean"],
                                      normalization["std"], training=False)
    training_data = CholecSegDataset(samples, split["train"], transform)
    fixed_data = Subset(training_data, range(min(args.overfit_samples, len(training_data))))
    loader = DataLoader(fixed_data, batch_size=min(4, len(fixed_data)), shuffle=True)
    model = build_model(config).to(device)
    weights = torch.tensor(metadata["class_weights"], dtype=torch.float32, device=device)
    criterion = CombinedSegmentationLoss(config["num_classes"], weights, config["ignore_index"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    iterator = iter(loader)

    for step in range(args.overfit_steps):
        try:
            images, targets, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, targets, _ = next(iterator)
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 25 == 0:
            print(f"step={step + 1}/{args.overfit_steps} loss={loss.item():.4f}")

    metrics = SegmentationMetrics(config["num_classes"], config["ignore_index"])
    model.eval()
    with torch.inference_mode():
        for images, targets, _ in DataLoader(fixed_data, batch_size=min(4, len(fixed_data))):
            metrics.update(model(images.to(device)), targets)
    score = metrics.compute()["macro_foreground_dice"]
    print(f"tiny-subset foreground Dice={score:.4f}")
    if score < 0.90:
        raise SystemExit("OVERFIT CHECK FAILED: investigate the pipeline before full training")
    print("OVERFIT CHECK PASSED")


def main():
    args = parse_args()
    config = make_config(args)
    seed_everything(config["seed"])
    device = choose_device()
    if args.overfit_samples:
        overfit_tiny_subset(args, config, device)
    else:
        train_full_model(args, config, device)


if __name__ == "__main__":
    main()
