"""MNIST and CIFAR-10 loaded whole into memory as uint8 tensors (N, C, 32, 32); MNIST zero-padded 28 -> 32.

Files (D-033): datasets/MNIST/raw/*.gz (idx format) and datasets/CIFAR-10/cifar-10-batches-py/ (python pickles from
the official, MD5-verified archive). Fixed splits: the training set is permuted with seed 0; the last 5,000 images are
the validation split used for recipe selection ('val'); final models train on all training images and are scored on
the official test set ('test'). Low-data subsets take the first k images per class of the permuted training set.
"""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path

import numpy as np
import torch

ROOT = Path("datasets")
MD5 = {"train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
       "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
       "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
       "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
       "cifar-10-python.tar.gz": "c58f30108f718f92721af3b95e74349a"}
STATS = {"mnist": ([0.1000], [0.2752]), "cifar10": ([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616])}
# MNIST stats are of the 32 x 32 zero-padded images (computed on the training set; 0.1307/0.3081 at 28 x 28)
CLASSES = {"mnist": [str(i) for i in range(10)],
           "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]}


def _idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist():
    r = ROOT / "MNIST" / "raw"
    out = {}
    for split, pre in (("train", "train"), ("test", "t10k")):
        x = _idx(r / f"{pre}-images-idx3-ubyte.gz")
        y = _idx(r / f"{pre}-labels-idx1-ubyte.gz")
        x = np.pad(x, ((0, 0), (2, 2), (2, 2)))[:, None]  # (N, 1, 32, 32)
        out[split] = (torch.from_numpy(x.copy()), torch.from_numpy(y.astype(np.int64)))
    return out


def load_cifar10():
    r = ROOT / "CIFAR-10" / "cifar-10-batches-py"

    def batch(name):
        with open(r / name, "rb") as f:
            d = pickle.load(f, encoding="bytes")  # official archive, MD5-checked before extraction (D-033)
        return d[b"data"].reshape(-1, 3, 32, 32), np.asarray(d[b"labels"], np.int64)

    tr = [batch(f"data_batch_{i}") for i in range(1, 6)]
    xt, yt = batch("test_batch")
    return {"train": (torch.from_numpy(np.concatenate([a for a, _ in tr])), torch.from_numpy(np.concatenate([b for _, b in tr]))),
            "test": (torch.from_numpy(xt.copy()), torch.from_numpy(yt))}


def load(dataset: str, split: str, frac: float = 1.0):
    """Return (x_train, y_train, x_eval, y_eval) uint8/int64 tensors. split: 'val' or 'test'."""
    d = load_mnist() if dataset == "mnist" else load_cifar10()
    x, y = d["train"]
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(y), generator=g)
    x, y = x[perm], y[perm]
    if split == "val":
        xe, ye = x[-5000:], y[-5000:]
        x, y = x[:-5000], y[:-5000]
    else:
        xe, ye = d["test"]
    if frac < 1.0:
        k = int(round(frac * len(y) / 10))
        keep = torch.cat([torch.nonzero(y == c).flatten()[:k] for c in range(10)]).sort().values
        x, y = x[keep], y[keep]
    return x, y, xe, ye
