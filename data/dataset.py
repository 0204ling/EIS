"""Read paired magnitude slices prepared by python -m data.prepare."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from models.mri import A


SPLIT_COUNTS = {"train": 128, "val": 30, "test": 25}
SLICES_PER_SUBJECT = 18
IMAGE_SHAPE = (256, 256)
PAIR_SHAPE = (2, SLICES_PER_SUBJECT, 1, *IMAGE_SHAPE)


def read_splits():
    splits = {name: [] for name in SPLIT_COUNTS}
    seen = set()
    with Path(__file__).with_name("splits.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sid, split = row["subject_id"], row["split"]
            if not sid.isascii() or not sid.isdecimal() or len(sid) != 10:
                raise ValueError(f"Invalid M4Raw subject ID {sid!r}")
            if sid in seen or split not in splits:
                raise ValueError(f"Invalid or duplicate split entry for {sid}")
            splits[split].append(sid)
            seen.add(sid)
    if {name: len(ids) for name, ids in splits.items()} != SPLIT_COUNTS:
        raise ValueError("Expected 128 train, 30 validation, and 25 test subjects")
    return splits


def normalize(image, epsilon=1e-6):
    """Normalize one magnitude slice and return its inverse scaling parameters."""
    offset = image.min()
    scale = image.max() - offset + epsilon
    if not bool(torch.isfinite(scale) & (offset >= 0) & (scale > epsilon)):
        raise ValueError("Expected a finite, nonnegative, nonconstant magnitude image")
    return (image - offset) / scale, scale, offset


class M4RawDataset(Dataset):
    """Return a paired slice or simulate undersampled measurements with batch()."""

    def __init__(self, root, split):
        self.subjects = read_splits()[split]
        self.paths = [Path(root) / split / f"{sid}.npy" for sid in self.subjects]
        missing = [path for path in self.paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} prepared subjects in {split}. "
                f"First missing file: {missing[0]}. Run python -m data.prepare."
            )

    def __len__(self):
        return len(self.subjects) * SLICES_PER_SUBJECT

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        subject, slice_index = divmod(index, SLICES_PER_SUBJECT)
        path = self.paths[subject]
        volume = np.load(path, mmap_mode="r", allow_pickle=False)
        if volume.shape != PAIR_SHAPE or volume.dtype != np.float32:
            raise ValueError(f"Invalid ESPIRiT magnitude file {path}")
        target, reference = torch.from_numpy(volume[:, slice_index].copy())
        try:
            flair, scale, offset = normalize(target)
            reference, _, _ = normalize(reference)
        except ValueError as error:
            raise ValueError(f"{path}, slice {slice_index}: {error}") from error

        return dict(
            flair=flair,
            reference=reference,
            target=target,
            scale=scale,
            offset=offset,
            subject=self.subjects[subject],
            slice=slice_index,
        )

    def batch(self, indices, device, mask):
        if np.isscalar(indices):
            indices = [indices]
        samples = [self[index] for index in indices]
        flair = torch.stack([sample["flair"] for sample in samples]).to(device)
        reference = torch.stack([sample["reference"] for sample in samples]).to(device)
        return A(flair, mask.to(device)), reference
