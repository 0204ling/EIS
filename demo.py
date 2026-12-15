"""Reconstruct M4Raw FLAIR slices with the trained MGNet weights.

From the repository root, install the dependencies (tested with Python 3.12).

    python -m pip install -r requirements.txt

Download the FLAIR01 and T101 acquisitions for the desired subjects from
https://huggingface.co/datasets/mylyu/M4Raw_brain/tree/v1.6.0/multicoil_test
and preserve the multicoil_test directory. For Fig. 3(a) the two files are

    M4Raw_Brain/multicoil_test/2022101301_FLAIR01.h5
    M4Raw_Brain/multicoil_test/2022101301_T101.h5

Run one example (default) or all four EIS reconstructions in Fig. 3.

    python demo.py --data-root /path/to/M4Raw_Brain
    python demo.py --data-root /path/to/M4Raw_Brain --paper-examples

To choose another subject and zero-based slice, use --subject and --slice.
The demo combines native coils with ESPIRiT, then simulates 5x single-coil
undersampling on the FLAIR magnitude image using the fixed 51-line mask.
It saves the reconstruction in the original magnitude scale (.npy) and a
display image (.png). PSNR and SSIM are computed before PNG quantization.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

from data.dataset import IMAGE_SHAPE, SLICES_PER_SUBJECT, normalize, read_splits
from data.prepare import CONTRASTS, read_slices
from models.mgnet import MGNet
from models.mri import A, initialize


# Each tuple is a subject ID and zero-based slice index, in Fig. 3(a-d) order.
PAPER_EXAMPLES = (
    ("2022101301", 7),
    ("2022121701", 1),
    ("2022101204", 7),
    ("2022112702", 5),
)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = MGNet(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    sampling = checkpoint["sampling"]
    if tuple(sampling["shape"]) != IMAGE_SHAPE:
        raise ValueError(f"Expected a mask for {IMAGE_SHAPE}")
    mask = torch.zeros((1, 1, *IMAGE_SHAPE), dtype=torch.bool, device=device)
    mask[..., sampling["acquired_columns"]] = True
    return model, mask, checkpoint["protocol"]


@torch.inference_mode()
def reconstruct(model, mask, protocol, target, t1):
    """Simulate an undersampled acquisition and predict FLAIR from it and T1."""
    epsilon = protocol["normalization_epsilon"]
    flair, scale, offset = normalize(target, epsilon)
    reference, _, _ = normalize(t1, epsilon)
    y = A(flair[None, None].to(mask.device), mask)
    prediction = model(initialize(y), mask, reference[None, None].to(mask.device))
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite MGNet reconstruction")
    normalized = prediction[0, 0].clamp(*protocol["clip"]).cpu()
    restored = (normalized * scale + offset).abs()
    return restored.numpy(), normalized.numpy()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="M4Raw root containing multicoil_*")
    parser.add_argument("--subject", help="M4Raw subject ID from data/splits.csv")
    parser.add_argument("--slice", type=int, choices=range(SLICES_PER_SUBJECT), metavar="0-17")
    parser.add_argument("--paper-examples", action="store_true", help="run all four Fig. 3 examples")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).with_name("mgnet_eis.pt"))
    parser.add_argument("--out", type=Path, default=Path("demo_output"), help="output directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="defaults to CUDA when available")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    if args.paper_examples and (args.subject is not None or args.slice is not None):
        parser.error("Use --paper-examples alone or select a single --subject and --slice.")
    if not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint {args.checkpoint}")

    subject, index = PAPER_EXAMPLES[0]
    cases = PAPER_EXAMPLES if args.paper_examples else [
        (args.subject or subject, args.slice if args.slice is not None else index)
    ]
    splits = {sid: split for split, ids in read_splits().items() for sid in ids}
    jobs = []
    for subject, index in cases:
        if subject not in splits:
            parser.error(f"Unknown M4Raw subject {subject!r}. See data/splits.csv.")
        folder = args.data_root / f"multicoil_{splits[subject]}"
        paths = [folder / f"{subject}_{contrast}.h5" for contrast in CONTRASTS]
        jobs.append((subject, index, paths))
    missing = [str(path) for _, _, paths in jobs for path in paths if not path.is_file()]
    if missing:
        parser.error("Missing M4Raw files\n" + "\n".join(missing))
    return args, jobs


def main():
    args, jobs = parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    model, mask, protocol = load_model(args.checkpoint, device)
    for subject, index, paths in jobs:
        target, t1 = (torch.from_numpy(image) for path in paths for image in read_slices(path, [index]))
        restored, normalized = reconstruct(model, mask, protocol, target, t1)
        truth = target.numpy().astype(np.float64)
        pred = restored.astype(np.float64)
        psnr = peak_signal_noise_ratio(truth, pred, data_range=truth.max())
        ssim = structural_similarity(truth, pred, data_range=truth.max())

        out = args.out / f"{subject}_slice{index:02d}" if args.paper_examples else args.out
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "reconstruction.npy", restored, allow_pickle=False)
        Image.fromarray(np.rint(normalized * 255).astype(np.uint8)).save(out / "reconstruction.png")
        print(f"{subject} slice {index} | PSNR {psnr:.2f} dB | SSIM {ssim:.4f} | {out}", flush=True)


if __name__ == "__main__":
    main()
