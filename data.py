"""Transforms and DataLoaders (torchvision ImageFolder)."""
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as T

from config import IMAGENET_MEAN, IMAGENET_STD


def train_tfms(img_size: int):
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


def eval_tfms(img_size: int):
    return T.Compose([
        T.Resize(int(round(img_size / 0.875))),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def make_loaders(data_dir, img_size=224, batch_size=32, workers=2, pin_memory=False):
    data_dir = Path(data_dir)
    ds = {
        "train": datasets.ImageFolder(data_dir / "train", train_tfms(img_size)),
        "val": datasets.ImageFolder(data_dir / "val", eval_tfms(img_size)),
        "test": datasets.ImageFolder(data_dir / "test", eval_tfms(img_size)),
    }
    assert ds["train"].classes == ds["val"].classes == ds["test"].classes, "class mismatch across splits"
    kw = dict(num_workers=workers, pin_memory=pin_memory, persistent_workers=workers > 0)
    loaders = {
        "train": DataLoader(ds["train"], batch_size=batch_size, shuffle=True, drop_last=False, **kw),
        "val": DataLoader(ds["val"], batch_size=batch_size, shuffle=False, **kw),
        "test": DataLoader(ds["test"], batch_size=batch_size, shuffle=False, **kw),
    }
    return ds, loaders, ds["train"].classes
