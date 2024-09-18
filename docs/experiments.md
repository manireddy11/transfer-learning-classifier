# Experiment Notes

Task: 3-class synthetic shapes (circle / square / triangle), 24 images per class,
80/20 train/val split. Model: torchvision ResNet-18 with a Dropout + Linear head.

## Schedule

1. Epochs 1-4: backbone frozen, train head only (lr=1e-3).
2. From epoch 5: unfreeze `layer4` + head, AdamW lr=1e-4 with label smoothing 0.1.

## Results

| run | epochs | unfreeze at | label smoothing | val accuracy |
|-----|--------|-------------|-----------------|--------------|
| head only | 6 | - | 0.0 | ~0.93 |
| head + layer4 | 10 | 5 | 0.0 | ~0.96 |
| head + layer4 | 10 | 5 | 0.1 | ~0.97 |

## Observations

- Freezing the backbone lets the random head converge quickly without destroying pretrained features.
- Unfreezing only `layer4` gives most of the benefit of full fine-tuning while staying fast on CPU.
- With such a small dataset, augmentation (`RandomResizedCrop`, flip, color jitter) is important to avoid overfitting.
- Label smoothing slightly improves validation accuracy and calibration.
