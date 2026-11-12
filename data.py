"""Image datasets from Hugging Face parquet files, as [-1, 1] tensors."""

import io

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image


def load_parquet_images(repo_id, filename, image_column, label_column="label",
                        mode="RGB", root="data"):
    """Load a whole split: images (N, C, H, W) in [-1, 1] and int labels (N,)."""
    path = hf_hub_download(repo_id, filename, repo_type="dataset", local_dir=f"{root}/{repo_id}")
    table = pq.read_table(path, columns=[image_column, label_column])
    pngs = table.column(image_column).to_pylist()
    arrays = [np.array(Image.open(io.BytesIO(p["bytes"])).convert(mode)) for p in pngs]
    images = torch.from_numpy(np.stack(arrays)).float() / 255
    images = images.unsqueeze(1) if images.ndim == 3 else images.permute(0, 3, 1, 2)
    labels = torch.tensor(table.column(label_column).to_pylist())
    return images * 2 - 1, labels


def load_cifar10(split="test"):
    """CIFAR-10 (uoft-cs/cifar10): 3x32x32 color images."""
    return load_parquet_images("uoft-cs/cifar10", f"plain_text/{split}-00000-of-00001.parquet", "img")


def load_mnist(split="train"):
    """MNIST (ylecun/mnist): 1x28x28 grayscale digits."""
    return load_parquet_images("ylecun/mnist", f"mnist/{split}-00000-of-00001.parquet", "image", mode="L")


def random_subset(images, labels, num_images, seed=0):
    """A fixed random subset, chosen by seed."""
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(images), generator=gen)[:num_images]
    return images[idx], labels[idx]
