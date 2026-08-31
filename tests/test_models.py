import pytest
import torch

from surgical_seg.losses import CombinedSegmentationLoss
from surgical_seg.model import (ClassInteractionHead, ClassInteractionUNet,
                                UNet, build_model)


def test_model_shapes_and_finite_backward():
    image = torch.randn(1, 3, 256, 256)
    target = torch.randint(0, 13, (1, 256, 256))
    criterion = CombinedSegmentationLoss(13)
    model = UNet(13)
    logits = model(image)
    assert logits.shape == (1, 13, 256, 256)
    loss = criterion(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_class_interaction_head_shape_and_finite_gradients():
    head = ClassInteractionHead(channels=8, num_classes=4, relation_dim=6)
    features = torch.randn(2, 8, 7, 5)
    output = head(features)
    assert output.shape == (2, 4, 7, 5)
    output.square().mean().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in head.parameters()
    )


def test_class_interaction_unet_shape_finite_backward_and_interaction_gradients():
    image = torch.randn(1, 3, 64, 64)
    target = torch.randint(0, 13, (1, 64, 64))
    model = ClassInteractionUNet(13)
    logits = model(image)
    assert logits.shape == (1, 13, 64, 64)
    loss = CombinedSegmentationLoss(13)(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.interaction.parameters()
    )


def test_seeded_class_interaction_models_are_identical():
    torch.manual_seed(615)
    first = ClassInteractionUNet(13)
    torch.manual_seed(615)
    second = ClassInteractionUNet(13)
    assert all(
        torch.equal(first.state_dict()[name], second.state_dict()[name])
        for name in first.state_dict()
    )


def test_model_factory_supports_class_interaction_and_legacy_unet_configs():
    assert isinstance(build_model({"num_classes": 13}), UNet)
    interaction = build_model({
        "model_name": "class_interaction_unet",
        "num_classes": 13,
        "relation_dim": 32,
    })
    assert isinstance(interaction, ClassInteractionUNet)
    with pytest.raises(ValueError, match="Unknown model_name"):
        build_model({"model_name": "unknown", "num_classes": 13})
