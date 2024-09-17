import argparse
import json
import os

import torch
import torch.nn as nn
import yaml

from src.dataset import make_dataloaders
from src.model import build_model, trainable_parameters, unfreeze_last_block
from src.utils import AverageMeter, get_device, set_seed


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


def build_optimizer(model, lr, weight_decay=1e-4):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, epochs):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(epochs // 2, 1), gamma=0.5)


def train_model(config):
    """Run the full training loop and save checkpoints/history."""
    device = get_device(config["train"].get("device", "auto"))
    set_seed(config.get("seed", 42))
    train_loader, val_loader, class_names = make_dataloaders(
        root=config["data"]["root"],
        image_size=config["data"]["image_size"],
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        val_ratio=config["data"]["val_ratio"],
        seed=config.get("seed", 42),
        device=device,
    )
    model = build_model(
        num_classes=len(class_names),
        pretrained=config["model"].get("pretrained", True),
        freeze_backbone=config["model"].get("freeze_backbone", True),
    ).to(device)
    print(f"trainable parameters at start: {trainable_parameters(model):,}")
    criterion = nn.CrossEntropyLoss(label_smoothing=config["train"].get("label_smoothing", 0.0))
    optimizer = build_optimizer(model, lr=config["train"]["lr_head"],
                                weight_decay=config["train"]["weight_decay"])
    scheduler = build_scheduler(optimizer, config["train"]["epochs"])
    checkpoint_dir = config["train"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)
    unfreeze_at = config["train"].get("unfreeze_at_epoch")

    history = []
    best_acc = 0.0
    last_epoch = 0
    for epoch in range(1, config["train"]["epochs"] + 1):
        last_epoch = epoch
        if unfreeze_at is not None and epoch == unfreeze_at:
            unfreeze_last_block(model)
            optimizer = build_optimizer(
                model,
                lr=config["train"].get("lr_finetune", config["train"]["lr_head"] * 0.1),
                weight_decay=config["train"]["weight_decay"],
            )
            scheduler = build_scheduler(optimizer, config["train"]["epochs"] - epoch + 1)
            print(f"epoch {epoch}: unfroze layer4 + head, trainable params: {trainable_parameters(model):,}")
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"epoch {epoch}/{config['train']['epochs']} | train_loss {train_loss:.4f} train_acc {train_acc:.3f} | val_loss {val_loss:.4f} val_acc {val_acc:.3f}")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({"model_state": model.state_dict(), "classes": class_names,
                        "epoch": epoch, "best_acc": best_acc},
                       os.path.join(checkpoint_dir, "best.pt"))
    torch.save({"model_state": model.state_dict(), "classes": class_names,
                "epoch": last_epoch, "best_acc": best_acc},
               os.path.join(checkpoint_dir, "last.pt"))
    with open(os.path.join(checkpoint_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return model, history, class_names


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a ResNet-18 image classifier")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def load_config(args):
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size
    if args.data_root is not None:
        config["data"]["root"] = args.data_root
    if args.output_dir is not None:
        config["train"]["checkpoint_dir"] = args.output_dir
    if args.no_pretrained:
        config["model"]["pretrained"] = False
    return config


def main():
    args = parse_args()
    config = load_config(args)
    model, history, class_names = train_model(config)
    print("classes:", class_names)
    print(f"finished {len(history)} epochs; best val acc={max(h['val_acc'] for h in history):.4f}")


if __name__ == "__main__":
    main()
