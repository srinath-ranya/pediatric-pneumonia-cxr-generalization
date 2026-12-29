"""Kaggle Chest CT loading with the LCRP preprocessing (mean filter) and augmentation (crop + flip)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES_4 = ("adenocarcinoma", "large_cell", "normal", "squamous_cell")
CLASSES_2 = ("normal", "cancer")
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Folder-name prefixes for the original Kaggle layout (TNM suffixes) and the cleaned layout.
_PREFIX = {
    "adenocarcinoma": "adenocarcinoma",
    "large.cell.carcinoma": "large_cell",
    "large_cell": "large_cell",
    "squamous.cell.carcinoma": "squamous_cell",
    "squamous_cell": "squamous_cell",
    "normal": "normal",
}


def canonical_label(folder: str) -> str:
    for prefix, label in _PREFIX.items():
        if folder.startswith(prefix):
            return label
    raise ValueError(f"Unknown class folder: {folder}")


class MeanFilter:
    """Arithmetic mean filter (LCRP Algorithm 1). size=3 -> 3x3 box filter."""

    def __init__(self, size: int = 3):
        self.radius = size // 2

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.filter(ImageFilter.BoxBlur(self.radius)) if self.radius > 0 else img

    def __repr__(self):
        return f"MeanFilter(size={2 * self.radius + 1})"


def build_transforms(crop: int, train: bool, mean_filter: int = 3, resize: int = 256):
    steps = [MeanFilter(mean_filter), transforms.Resize((resize, resize))]
    if train:
        steps += [transforms.RandomCrop(crop), transforms.RandomHorizontalFlip()]
    else:
        steps += [transforms.CenterCrop(crop)]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class CTFolder(Dataset):
    """Images under <root>/<split>/<class folder>/. task='multiclass' (4 classes) or 'binary' (normal vs cancer)."""

    def __init__(self, root: Path | str, split: str, task: str = "multiclass", transform=None):
        self.root = Path(root)
        self.classes = CLASSES_4 if task == "multiclass" else CLASSES_2
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        split_dir = self.root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(split_dir)
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label = canonical_label(class_dir.name)
            if task == "binary":
                label = "normal" if label == "normal" else "cancer"
            idx = self.classes.index(label)
            for f in sorted(class_dir.iterdir()):
                if f.suffix.lower() in IMG_EXT:
                    self.samples.append((f, idx))
        if not self.samples:
            raise RuntimeError(f"No images found in {split_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y

    def counts(self) -> dict[str, int]:
        out = {c: 0 for c in self.classes}
        for _, y in self.samples:
            out[self.classes[y]] += 1
        return out


class CTList(Dataset):
    """Images from an explicit list of (path, label name), e.g. one cross-validation fold.

    With `pre` given (a deterministic transform such as mean filter + resize), each image is loaded and passed through
    `pre` once and kept in memory; `transform` (augmentation, tensor conversion) is then applied on every access.
    """

    def __init__(self, items: list[tuple[Path, str]], task: str = "multiclass", transform=None, pre=None):
        self.classes = CLASSES_4 if task == "multiclass" else CLASSES_2
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        for path, label in items:
            if task == "binary":
                label = "normal" if label == "normal" else "cancer"
            self.samples.append((Path(path), self.classes.index(label)))
        self.cache = None
        if pre is not None:
            self.cache = []
            for path, _ in self.samples:
                with Image.open(path) as im:
                    self.cache.append(pre(im.convert("RGB")))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        if self.cache is not None:
            img = self.cache[i]
        else:
            with Image.open(path) as im:
                img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y

    def counts(self) -> dict[str, int]:
        out = {c: 0 for c in self.classes}
        for _, y in self.samples:
            out[self.classes[y]] += 1
        return out


def split_transforms(crop: int, train: bool, mean_filter: int = 3, resize: int = 256):
    """build_transforms() split into a deterministic part (cacheable) and the per-access part. Same result."""
    pre = transforms.Compose([MeanFilter(mean_filter), transforms.Resize((resize, resize))])
    rest = [transforms.RandomCrop(crop), transforms.RandomHorizontalFlip()] if train else [transforms.CenterCrop(crop)]
    rest += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return pre, transforms.Compose(rest)
