import torch.nn as nn
from torchvision import models


def build_model(num_classes, pretrained=True, freeze_backbone=True):
    """Build a ResNet-18 with a fresh classification head."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False
    return model


def unfreeze_all(model):
    """Unfreeze every parameter for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    return model


def unfreeze_last_block(model):
    """Unfreeze layer4 and the classifier head for fine-tuning."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.") or name.startswith("layer4.")
    return model


def trainable_parameters(model):
    """Count parameters that require gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
