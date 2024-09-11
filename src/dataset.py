import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets

from src.transforms import get_eval_transforms, get_train_transforms


def load_image_folder(root, transform=None):
    """Load an ImageFolder dataset (expects root/<class>/*.jpg|png)."""
    return datasets.ImageFolder(root, transform=transform)


def split_indices(dataset, val_ratio=0.2, seed=42):
    """Return reproducible train/val index lists."""
    n_val = int(len(dataset) * val_ratio)
    n_train = len(dataset) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(dataset, [n_train, n_val], generator=generator)
    return list(train_subset.indices), list(val_subset.indices)


def make_dataloaders(root, image_size=224, batch_size=32, num_workers=2,
                     val_ratio=0.2, seed=42, device=None):
    """Build train/val DataLoaders with separate transforms for each split."""
    pin_memory = device is not None and device.type == "cuda"
    base = datasets.ImageFolder(root)
    train_set = datasets.ImageFolder(root, transform=get_train_transforms(image_size))
    val_set = datasets.ImageFolder(root, transform=get_eval_transforms(image_size))
    train_idx, val_idx = split_indices(base, val_ratio=val_ratio, seed=seed)
    train_loader = DataLoader(Subset(train_set, train_idx), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(Subset(val_set, val_idx), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, base.classes
