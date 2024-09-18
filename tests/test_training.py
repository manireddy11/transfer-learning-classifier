import torch
from torch import nn

from src.model import build_model
from src.train import train_one_epoch


def test_train_step_updates_head():
    torch.manual_seed(0)
    model = build_model(num_classes=3, pretrained=False, freeze_backbone=True)
    before = model.fc[1].weight.detach().clone()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 1])
    loss, accuracy = train_one_epoch(model, [(x, y)], optimizer, criterion, torch.device("cpu"))
    assert loss > 0
    assert 0.0 <= accuracy <= 1.0
    assert not torch.equal(before, model.fc[1].weight.detach())
