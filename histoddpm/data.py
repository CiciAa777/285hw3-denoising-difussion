"""Frozen image splits, RGB transforms, and resumable deterministic minibatches."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from .common import file_hash, read_json, write_json


def load_splits(path):
    result = read_json(path)
    groups = [result[key] for key in ("train", "validation", "test")]
    flattened = [name for group in groups for name in group]
    if len(flattened) != len(set(flattened)) or any(not group for group in groups):
        raise ValueError("Splits must be nonempty and disjoint, without repeated files")
    for name in flattened:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe path in split manifest")
    return result


def prepare_splits(root, output, manifest, seed=42, expected_count=5179, verify=False):
    root, output = Path(root), Path(output)
    names = sorted(path.relative_to(root).as_posix() for path in root.rglob("*.png"))
    if len(names) != expected_count:
        raise ValueError(f"Expected {expected_count} PNGs under {root}; found {len(names)}")
    records = read_json(manifest)
    expected = {Path(item["path"]).name: item["sha256"] for item in records}
    if set(names) != set(expected) or len(expected) != len(records):
        raise ValueError("Image files do not match the inspected flat Histopathology collection")
    if verify:
        for name in names:
            if file_hash(root / name) != expected[name]:
                raise ValueError(f"Image hash mismatch: {name}")
    random.Random(seed).shuffle(names)
    n_train = int(len(names) * 0.8)
    n_val = (len(names) - n_train) // 2
    result = {"version": 1, "seed": seed, "manifest_sha256": file_hash(manifest),
              "train": names[:n_train], "validation": names[n_train:n_train+n_val],
              "test": names[n_train+n_val:]}
    if output.exists() and read_json(output) != result:
        raise FileExistsError("Existing split file differs; refusing to change experiment membership")
    write_json(output, result)
    load_splits(output)
    return result


class HistopathologyDataset(Dataset):
    def __init__(self, root, splits, split, image_size, augment=False):
        if split not in ("train", "validation", "test"):
            raise ValueError("Unknown split")
        if augment and split != "train":
            raise ValueError("Only training images may be augmented")
        self.root = Path(root)
        self.names = load_splits(splits)[split]
        self.image_size, self.augment = image_size, augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, key):
        index, draw_seed = key if isinstance(key, tuple) else (key, key)
        with Image.open(self.root / self.names[index]) as source:
            image = source.convert("RGB").resize((self.image_size, self.image_size),
                                                Image.Resampling.BILINEAR)
            if self.augment:
                rng = random.Random(draw_seed)
                if rng.random() < 0.5:
                    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if rng.random() < 0.5:
                    image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            array = np.asarray(image, dtype=np.float32).copy()
        return torch.from_numpy(array).permute(2, 0, 1) / 127.5 - 1


class TrainingBatches(Sampler):
    """Reconstruct batches by consumed index; worker prefetch cannot alter resume order."""
    def __init__(self, size, batch_size, seed, start_batch=0):
        self.size, self.batch_size, self.seed, self.start_batch = size, batch_size, seed, start_batch
        self.per_epoch = size // batch_size
        if self.per_epoch < 1:
            raise ValueError("Training split is smaller than one microbatch")

    def __iter__(self):
        batch_index, cached_epoch, permutation = self.start_batch, -1, None
        while True:
            epoch, offset = divmod(batch_index, self.per_epoch)
            if epoch != cached_epoch:
                generator = torch.Generator().manual_seed(self.seed + epoch)
                permutation = torch.randperm(self.size, generator=generator).tolist()
                cached_epoch = epoch
            start = offset * self.batch_size
            yield [(permutation[position], self.seed + epoch*self.size + position)
                   for position in range(start, start+self.batch_size)]
            batch_index += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/histopathology")
    parser.add_argument("--manifest", default="data/inspection/dataset_manifest.json")
    parser.add_argument("--output", default="data/splits.json")
    parser.add_argument("--verify", action="store_true", help="Verify all original file hashes")
    args = parser.parse_args()
    splits = prepare_splits(args.root, args.output, args.manifest, verify=args.verify)
    print({key: len(splits[key]) for key in ("train", "validation", "test")})


if __name__ == "__main__":
    main()
