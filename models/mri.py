"""Single-coil Fourier encoding, Cartesian mask, and real-image data consistency."""
import numpy as np
import torch
from deepinv.utils import MRIMixin
from torch import nn


def fft(x: torch.Tensor) -> torch.Tensor:
    return MRIMixin.fft(torch.fft.fftshift(x, dim=(-2, -1)))


def ifft(y: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifftshift(MRIMixin.ifft(y), dim=(-2, -1))


def initialize(y: torch.Tensor) -> torch.Tensor:
    return ifft(y).real


def A(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return fft(x) * mask


def canonical_mask(mask: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    mask = torch.as_tensor(mask, device=image.device)
    if mask.ndim == 1:
        mask = mask[None, None, None, :]
    elif mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("mask must broadcast to [batch, 1, height, width]")
    if mask.is_complex() or not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("mask must contain only 0 and 1")
    try:
        mask = torch.broadcast_to(mask, image.shape)
    except RuntimeError as error:
        raise ValueError("mask shape does not match the image") from error
    if not bool(mask.reshape(mask.shape[0], -1).any(1).all()):
        raise ValueError("every sample must contain acquired measurements")
    return mask.to(torch.bool)


def _image_shape(x: torch.Tensor, name: str) -> None:
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"{name} must have shape [batch, 1, height, width]")
    if min(x.shape[-2:]) < 4 or any(size % 2 for size in x.shape[-2:]):
        raise ValueError("expected even spatial dimensions of at least 4")


def validate_batch(y: torch.Tensor, mask: torch.Tensor,
                   reference: torch.Tensor) -> torch.Tensor:
    _image_shape(y, "y")
    if not y.is_complex():
        raise ValueError("y must be complex, zero-filled single-image k-space")
    if reference.shape != y.shape or not reference.is_floating_point():
        raise ValueError("reference must be a real image with the same BCHW shape as y")
    if reference.device != y.device or reference.dtype != y.real.dtype:
        raise ValueError("y and reference must use the same device and precision")
    if not bool(torch.isfinite(y).all() & torch.isfinite(reference).all()):
        raise ValueError("y and reference must be finite")
    mask = canonical_mask(mask, y)
    if bool((y.masked_select(~mask).abs() > 0).any()):
        raise ValueError("y must be zero outside mask; data are not partitioned internally")
    return mask


class DataConsistency(nn.Module):

    def forward(self, z, x0, mask):
        return initialize(fft(x0) + fft(z) * (1 - mask.to(z.dtype)))


def cartesian_equispaced_mask(height, width, acceleration=5, acs=24, seed=42):
    if height < 1 or width < 2 or not np.isfinite(acceleration) or acceleration <= 1:
        raise ValueError("invalid dimensions or acceleration")
    if not 0 < acs < width / acceleration:
        raise ValueError("ACS must leave room for acquired outer lines")
    spacing = (width - acs) / (width / acceleration - acs)
    offset = int(np.random.default_rng(seed).integers(0, round(spacing)))
    positions = np.rint(np.arange(offset, width - 1, spacing)).astype(int)
    start = (width - acs + 1) // 2
    lines = np.union1d(positions, np.arange(start, start + acs))
    mask = torch.zeros(1, 1, height, width, dtype=torch.bool)
    mask[..., lines] = True
    return mask, lines.tolist()
