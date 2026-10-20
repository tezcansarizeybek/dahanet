from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.io
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset
from torchvision import datasets

IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

DATASETS = {
    "mnist": dict(num_classes=10, img_size=32, stem_stride=1, in_chans=1, flip=False,
                  stats=((0.1307,), (0.3081,))),
    "cifar10": dict(num_classes=10, img_size=32, stem_stride=1,
                    stats=((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))),
    "cifar100": dict(num_classes=100, img_size=32, stem_stride=1,
                     stats=((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))),
    "tiny_imagenet": dict(num_classes=200, img_size=64, stem_stride=1,
                          stats=((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821))),
    "flowers102": dict(num_classes=102, img_size=224, stem_stride=4, stats=IMAGENET_STATS),
    "brain_mri": dict(num_classes=4, img_size=224, stem_stride=4, stats=IMAGENET_STATS),
    "chest_ct": dict(num_classes=4, img_size=224, stem_stride=4, stats=IMAGENET_STATS),
}


class ImageList(Dataset):
    def __init__(self, samples, transform=None, mode="RGB"):
        self.samples = samples
        self.transform = transform
        self.mode = mode

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        image, label = self.samples[i]
        image = Image.fromarray(image) if isinstance(image, np.ndarray) else Image.open(image)
        image = image.convert(self.mode)
        return (self.transform(image) if self.transform else image), label

    @property
    def targets(self):
        return [label for _, label in self.samples]


def build_transforms(name, train):
    spec = DATASETS[name]
    size, (mean, std) = spec["img_size"], spec["stats"]
    if train and size <= 64:
        ops = [T.RandomCrop(size, padding=size // 8)]
    elif train:
        ops = [T.RandomResizedCrop(size, scale=(0.35, 1.0))]
    elif size <= 64:
        ops = [T.Resize(size)]
    else:
        ops = [T.Resize(int(size * 1.14)), T.CenterCrop(size)]
    if train:
        ops += [T.RandomHorizontalFlip()] if spec.get("flip", True) else []
        ops += [T.RandAugment(num_ops=2, magnitude=9)] if name != "mnist" else []
    ops += [T.ToTensor(), T.Normalize(mean, std)]
    if train:
        ops += [T.RandomErasing(p=0.25, value="random")]
    return T.Compose(ops)


def stratified_split(samples, fraction, seed=0):
    labels = [label for _, label in samples]
    keep, held = train_test_split(np.arange(len(samples)), test_size=fraction, stratify=labels, random_state=seed)
    return [samples[i] for i in keep], [samples[i] for i in held]


def folder_samples(root, classes=None):
    root = Path(root)
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    classes = classes or sorted({class_name(p.name) for p in folders})
    samples = []
    for folder in folders:
        label = classes.index(class_name(folder.name))
        samples += [(str(f), label) for f in sorted(folder.rglob("*")) if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    return samples, classes


def class_name(folder_name):
    return folder_name.split("_")[0]


def torchvision_samples(dataset):
    data = dataset.data.numpy() if hasattr(dataset.data, "numpy") else dataset.data
    return [(x, int(y)) for x, y in zip(data, dataset.targets)]


def load_samples(name, root):
    root = Path(root)
    if name in {"cifar10", "cifar100", "mnist"}:
        cls = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100, "mnist": datasets.MNIST}[name]
        folder = root / ("mnist" if name == "mnist" else "cifar")
        train = torchvision_samples(cls(folder, train=True, download=True))
        test = torchvision_samples(cls(folder, train=False, download=True))
        train, val = stratified_split(train, 0.1)
        return train, val, test

    if name == "tiny_imagenet":
        base = root / "tiny-imagenet-200"
        classes = (base / "wnids.txt").read_text().split()
        train, _ = folder_samples(base / "train", classes)
        annotations = (base / "val" / "val_annotations.txt").read_text().splitlines()
        test = [(str(base / "val" / "images" / line.split("\t")[0]), classes.index(line.split("\t")[1]))
                for line in annotations]
        train, val = stratified_split(train, 0.1)
        return train, val, test

    if name == "flowers102":
        base = root / "flowers" / "flowers-102"
        labels = scipy.io.loadmat(base / "imagelabels.mat")["labels"][0] - 1
        samples = [(str(base / "jpg" / f"image_{i + 1:05d}.jpg"), int(y)) for i, y in enumerate(labels)]
        train, rest = stratified_split(samples, 0.5)
        val, test = stratified_split(rest, 0.5)
        return train, val, test

    if name == "brain_mri":
        train, classes = folder_samples(root / "brain_mri" / "Training")
        test, _ = folder_samples(root / "brain_mri" / "Testing", classes)
        train = remove_duplicates(train, test)
        train, val = grouped_split(train, 0.1)
        return train, val, test

    if name == "chest_ct":
        train, classes = folder_samples(root / "chest_ct" / "train")
        val, _ = folder_samples(root / "chest_ct" / "valid", classes)
        test, _ = folder_samples(root / "chest_ct" / "test", classes)
        val = remove_duplicates(val, test)
        train = remove_label_conflicts(remove_duplicates(train, val + test))
        return train, val, test

    raise ValueError(f"unknown dataset: {name}")


@lru_cache(maxsize=None)
def image_hash(path, size=16):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes()


def remove_duplicates(samples, reference):
    reference_hashes = {image_hash(path) for path, _ in reference}
    return [(path, label) for path, label in samples if image_hash(path) not in reference_hashes]


def remove_label_conflicts(samples):
    labels = defaultdict(set)
    for path, label in samples:
        labels[Path(path).read_bytes()].add(label)
    return [(path, label) for path, label in samples if len(labels[Path(path).read_bytes()]) == 1]


def grouped_split(samples, fraction):
    labels = np.array([label for _, label in samples])
    groups = np.array([image_hash(path) for path, _ in samples])
    splitter = StratifiedGroupKFold(n_splits=round(1 / fraction), shuffle=True, random_state=0)
    keep, held_out = next(splitter.split(np.zeros(len(samples)), labels, groups))
    return [samples[i] for i in keep], [samples[i] for i in held_out]


def build_datasets(name, root):
    train, val, test = load_samples(name, root)
    mode = "L" if DATASETS[name].get("in_chans", 3) == 1 else "RGB"
    return (
        ImageList(train, build_transforms(name, True), mode),
        ImageList(val, build_transforms(name, False), mode),
        ImageList(test, build_transforms(name, False), mode),
    )
