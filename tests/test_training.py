import random

import numpy as np
import pytest
import torch

from scripts.train import (make_checkpoint, restore_checkpoint, save_checkpoint,
                           stale_epochs_from_history, validate_resume_config)


def training_config(**changes):
    config = {
        "model_name": "class_interaction_unet",
        "num_classes": 13,
        "image_size": 256,
        "ignore_index": 255,
        "seed": 615,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 40,
        "patience": 7,
        "relation_dim": 32,
        "batch_size": 8,
        "gradient_accumulation": 1,
    }
    config.update(changes)
    return config


def test_resume_config_allows_equivalent_hardware_batch():
    previous = training_config(workers=0, amp=True, data_root="local", output_dir="local-output")
    current = training_config(
        batch_size=4,
        gradient_accumulation=2,
        workers=2,
        amp=True,
        data_root="colab",
        output_dir="drive-output",
    )
    validate_resume_config(previous, current)

    with pytest.raises(ValueError, match="effective batch size"):
        validate_resume_config(previous, training_config(batch_size=4, gradient_accumulation=4))
    with pytest.raises(ValueError, match="model_name"):
        validate_resume_config(previous, training_config(model_name="unet"))


def test_legacy_history_recovers_early_stopping_state():
    history = [
        {"val": {"macro_foreground_dice": 0.2}},
        {"val": {"macro_foreground_dice": 0.3}},
        {"val": {"macro_foreground_dice": 0.29}},
        {"val": {"macro_foreground_dice": 0.28}},
    ]
    assert stale_epochs_from_history(history) == 2


def test_checkpoint_round_trip_restores_training_and_rng_state(tmp_path):
    torch.manual_seed(615)
    np.random.seed(615)
    random.seed(615)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    history = [{"epoch": 0, "val": {"macro_foreground_dice": 0.25}}]
    state = make_checkpoint(
        model, optimizer, scheduler, scaler, 0, 0.25, 3,
        training_config(), history, 12.5,
    )
    path = tmp_path / "last.pt"
    save_checkpoint(state, path)

    expected_torch = torch.rand(2)
    expected_numpy = np.random.rand(2)
    expected_python = random.random()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    torch.manual_seed(1)
    np.random.seed(1)
    random.seed(1)

    restored = restore_checkpoint(path, model, optimizer, scheduler, scaler, torch.device("cpu"))
    assert restored["epoch"] == 0
    assert restored["best_validation_dice"] == 0.25
    assert restored["stale_epochs"] == 3
    assert restored["history"] == history
    assert all(torch.equal(value, restored["model_state_dict"][name])
               for name, value in model.state_dict().items())
    assert torch.equal(torch.rand(2), expected_torch)
    assert np.array_equal(np.random.rand(2), expected_numpy)
    assert random.random() == expected_python


def test_restore_skips_empty_scaler_state(tmp_path):
    class ScalerThatMustNotLoad:
        def load_state_dict(self, state):
            raise AssertionError("empty scaler state should not be loaded")

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": {},
    }
    path = tmp_path / "mps.pt"
    torch.save(state, path)
    restore_checkpoint(
        path, model, optimizer, scheduler, ScalerThatMustNotLoad(), torch.device("cpu")
    )
