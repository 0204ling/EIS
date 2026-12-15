"""Combine the four M4Raw coils into paired FLAIR and T1 magnitude images.

Run from the repository root with the original multicoil_* directories in place.

    python -m data.prepare --data-root /path/to/M4Raw_Brain --out prepared_m4raw --splits test

Omit --splits to prepare the training, validation and test sets. Each subject
file contains the two contrasts in FLAIR, T1 order with shape (2, 18, 1, 256, 256).
"""

import argparse
import csv
from hashlib import sha256 as sha256_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from deepinv.utils import MRIMixin
import h5py
import numpy as np
import sigpy as sp
from sigpy.mri.app import EspiritCalib
import torch

from .dataset import IMAGE_SHAPE, PAIR_SHAPE, SLICES_PER_SUBJECT, SPLIT_COUNTS, read_splits


ESPIRIT_SETTINGS = dict(calib_width=24, kernel_width=6, thresh=0.02, crop=0.95, max_iter=100)
CONTRASTS = ("FLAIR01", "T101")


def coil_combined_magnitude(raw_slice):
    kspace = torch.as_tensor(raw_slice).to(torch.complex64).contiguous()
    if not bool(torch.isfinite(kspace).all()):
        raise ValueError("Nonfinite native k-space")
    calibration = ESPIRIT_SETTINGS["calib_width"]
    top, left = (size // 2 - calibration // 2 for size in IMAGE_SHAPE)
    if not bool(kspace[:, top:top + calibration, left:left + calibration].abs().any()):
        raise ValueError("Empty central ESPIRiT calibration region")

    maps, eigenvalues = EspiritCalib(
        kspace.numpy(), **ESPIRIT_SETTINGS, device=sp.cpu_device,
        output_eigenvalue=True, show_pbar=False,
    ).run()
    maps = torch.from_numpy(np.ascontiguousarray(maps, dtype=np.complex64))
    coil_images = MRIMixin.ifft(kspace)
    power = maps.abs().square().sum(0)
    support = power > torch.finfo(power.dtype).eps
    if not bool(support.any()) or not np.isfinite(eigenvalues).all() or not bool(torch.isfinite(maps).all()):
        raise ValueError("Invalid ESPIRiT maps")

    numerator = (maps.conj() * coil_images).sum(0)
    combined = numerator / torch.where(support, power, torch.ones_like(power))
    magnitude = torch.where(support, combined, torch.zeros_like(combined)).abs()
    if not bool(torch.isfinite(magnitude).all()) or not bool(magnitude.max() > magnitude.min()):
        raise ValueError("Invalid coil-combined magnitude")
    return magnitude.numpy()


def read_slices(path, indices):
    """Stream selected zero-based slices without loading the entire acquisition."""
    with h5py.File(path, "r") as handle:
        kspace = handle["kspace"]
        if kspace.shape != (SLICES_PER_SUBJECT, 4, *IMAGE_SHAPE) or kspace.dtype.kind != "c":
            raise ValueError(f"Invalid native M4Raw k-space in {path}")
        for index in indices:
            if not 0 <= index < SLICES_PER_SUBJECT:
                raise IndexError(f"Invalid slice index {index} for {path}")
            try:
                yield coil_combined_magnitude(kspace[index])
            except ValueError as error:
                raise ValueError(f"{path}, slice {index}: {error}") from error


def prepare_pair(flair_path, reference_path):
    paired = np.empty(PAIR_SHAPE, dtype=np.float32)
    for contrast_index, path in enumerate((flair_path, reference_path)):
        for index, image in enumerate(read_slices(path, range(SLICES_PER_SUBJECT))):
            paired[contrast_index, index, 0] = image
    return paired


def sha256(path):
    digest = sha256_digest()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, write):
    handle = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            write(handle)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def prepare_split(raw_root, output, split, jobs, inventory):
    folder = output / split
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    protocol = dict(dataset="M4Raw Brain v1.6.0", contrasts=list(CONTRASTS),
                    espirit=ESPIRIT_SETTINGS, sigpy_version=sp.__version__)
    manifest = dict(protocol=protocol, subjects={})
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["protocol"] != protocol:
            raise ValueError(f"The ESPIRiT protocol in {manifest_path} differs. Use a fresh output folder.")

    for count, (subject, relative_paths) in enumerate(jobs, start=1):
        sources = {path.as_posix(): sha256(raw_root / path) for path in relative_paths}
        if inventory is not None:
            for relative, digest in sources.items():
                if inventory.get(relative) != digest:
                    raise ValueError(f"M4Raw inventory checksum mismatch for {relative}")
        path = folder / f"{subject}.npy"
        previous = manifest["subjects"].get(subject)
        if previous and previous["source_sha256"] == sources and path.is_file() and sha256(path) == previous["sha256"]:
            print(f"[{split} {count}/{len(jobs)}] Reused {subject}", flush=True)
            continue

        pair = prepare_pair(*(raw_root / relative for relative in relative_paths))
        atomic_write(path, lambda handle: np.save(handle, pair, allow_pickle=False))
        manifest["subjects"][subject] = dict(source_sha256=sources, sha256=sha256(path))
        content = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        atomic_write(manifest_path, lambda handle: handle.write(content))
        print(f"[{split} {count}/{len(jobs)}] Prepared {subject}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Download H5 files from https://huggingface.co/datasets/mylyu/M4Raw_brain/tree/v1.6.0 "
               "and keep their multicoil_train, multicoil_val and multicoil_test directories.",
    )
    parser.add_argument("--data-root", required=True, type=Path, help="M4Raw root containing the multicoil folders")
    parser.add_argument("--out", required=True, type=Path, help="destination for the prepared magnitude pairs")
    parser.add_argument("--splits", nargs="+", choices=SPLIT_COUNTS, default=list(SPLIT_COUNTS),
                        help="splits to prepare (default: train val test)")
    args = parser.parse_args()

    subjects = read_splits()
    jobs = {split: [(sid, [Path(f"multicoil_{split}") / f"{sid}_{contrast}.h5" for contrast in CONTRASTS])
                    for sid in subjects[split]] for split in dict.fromkeys(args.splits)}
    missing = [relative for group in jobs.values() for _, paths in group
               for relative in paths if not (args.data_root / relative).is_file()]
    if missing:
        examples = ", ".join(path.as_posix() for path in missing[:4])
        raise FileNotFoundError(f"Missing {len(missing)} M4Raw H5 files under {args.data_root}. Examples: {examples}")

    inventory = None
    inventory_path = args.data_root / "metadata" / "file_inventory.tsv"
    if inventory_path.is_file():
        with inventory_path.open(encoding="utf-8", newline="") as handle:
            inventory = {row["relative_path"]: row["sha256"] for row in csv.DictReader(handle, delimiter="\t")}
    torch.set_num_threads(2)
    for split, split_jobs in jobs.items():
        prepare_split(args.data_root, args.out, split, split_jobs, inventory)


if __name__ == "__main__":
    main()
