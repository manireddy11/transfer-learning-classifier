import torch

from src.utils import AverageMeter


def train_one_epoch(model, loader, optimizer, criterion, device):
    """Run one training epoch and return (avg_loss, accuracy)."""
    model.train()
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        loss_meter.update(loss.item(), images.size(0))
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return loss_meter.avg, correct / max(total, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Evaluate the model and return (avg_loss, accuracy)."""
    model.eval()
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        loss_meter.update(loss.item(), images.size(0))
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return loss_meter.avg, correct / max(total, 1)
