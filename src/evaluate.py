import argparse
import json
import os

import numpy as np
import torch
import yaml

from src.dataset import make_dataloaders
from src.model import build_model
from src.utils import get_device


@torch.no_grad()
def predict_loader(model, loader, device):
    """Return all predictions and targets from a loader."""
    model.eval()
    preds, targets_all = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        preds.append(logits.argmax(dim=1).cpu())
        targets_all.append(targets.cpu())
    return torch.cat(preds), torch.cat(targets_all)


def confusion_matrix(targets, preds, num_classes):
    """Confusion matrix with targets on rows, predictions on columns."""
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(targets.numpy(), preds.numpy()):
        matrix[int(t), int(p)] += 1
    return matrix


def per_class_report(targets, preds, class_names):
    """Compute precision/recall/F1 per class."""
    targets = targets.numpy()
    preds = preds.numpy()
    rows = []
    for idx, name in enumerate(class_names):
        tp = int(((preds == idx) & (targets == idx)).sum())
        fp = int(((preds == idx) & (targets != idx)).sum())
        fn = int(((preds != idx) & (targets == idx)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({"class": name, "precision": precision, "recall": recall,
                     "f1": f1, "support": tp + fn})
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned classifier checkpoint")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    device = get_device(config["train"].get("device", "auto"))
    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    class_names = checkpoint["classes"]
    model = build_model(num_classes=len(class_names), pretrained=False, freeze_backbone=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    _, val_loader, _ = make_dataloaders(
        root=config["data"]["root"],
        image_size=config["data"]["image_size"],
        batch_size=config["data"]["batch_size"],
        num_workers=0,
        val_ratio=config["data"]["val_ratio"],
        seed=config.get("seed", 42),
        device=device,
    )
    preds, targets = predict_loader(model, val_loader, device)
    accuracy = (preds == targets).float().mean().item()
    matrix = confusion_matrix(targets, preds, len(class_names))
    report = per_class_report(targets, preds, class_names)
    print(f"checkpoint epoch: {checkpoint.get('epoch')}")
    print(f"validation accuracy: {accuracy:.4f}")
    print("confusion matrix:")
    print(matrix)
    print(f"{'class':<12}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for row in report:
        print(f"{row['class']:<12}{row['precision']:>10.3f}{row['recall']:>10.3f}{row['f1']:>10.3f}{row['support']:>10}")
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"accuracy": accuracy, "confusion_matrix": matrix.tolist(), "report": report}, f, indent=2)
    print("saved metrics to", os.path.join(args.output_dir, "metrics.json"))


if __name__ == "__main__":
    main()
