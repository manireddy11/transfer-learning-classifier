import torch

from src.model import build_model, trainable_parameters, unfreeze_last_block


def test_model_output_shape_and_frozen_backbone():
    model = build_model(num_classes=3, pretrained=False, freeze_backbone=True)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 3)
    frozen = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    assert all(not p.requires_grad for p in frozen)
    assert all(p.requires_grad for p in model.fc.parameters())


def test_unfreeze_last_block_increases_trainable_parameters():
    model = build_model(num_classes=3, pretrained=False, freeze_backbone=True)
    before = trainable_parameters(model)
    unfreeze_last_block(model)
    after = trainable_parameters(model)
    assert after > before
