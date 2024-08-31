# Transfer Learning Classifier

Fine-tune a pretrained ResNet-18 on a custom image folder dataset using PyTorch.
Supports progressive unfreezing, validation metrics, confusion matrix analysis and
single-image prediction.

## Planned features

- ImageFolder dataset loading with train/val split
- Augmentation and evaluation transforms
- Frozen-backbone training followed by layer4 fine-tuning
- Training CLI and evaluation report
- Synthetic sample dataset generator for a quick smoke run
