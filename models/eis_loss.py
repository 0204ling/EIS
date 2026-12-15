"""Paired equivariant self-supervision using four rotations and one scale."""
import kornia
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .mri import A, initialize, validate_batch


def draw_views(rotation_rng, scale_rng, batch_size, scale_bounds=(0.9, 1.1)):
    """Draw angles and per-slice scales using two random.Random instances."""
    # The original sampler drew five angles and replaced its last view with scaling.
    angles = rotation_rng.sample(range(1, 359), 5)[:4]
    scales = []
    for _ in range(batch_size):
        scales.append(scale_rng.uniform(*scale_bounds))
        # Skip the two center-coordinate draws (x, y) to preserve the scale sampling sequence used in our experiments.
        scale_rng.random()
        scale_rng.random()
    return angles, scales


def scale_at_center(images, scales):
    height, width = images.shape[-2:]
    factors = images.new_tensor(scales).reshape(len(images), 1, 1, 1)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=images.device, dtype=images.dtype),
        torch.arange(width, device=images.device, dtype=images.dtype),
        indexing="ij",
    )
    size = images.new_tensor((width, height))
    center = 0.5 * (size - 1)
    source = (torch.stack((xx, yy), -1) - center) / factors + center
    grid = (2 * source + 1) / size - 1
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def eis_loss(model, y, reference, mask, angles, scales, mc_weight=1.0, eq_weight=2.0):
    """Compute the EIS objective from masked FLAIR k-space and a paired T1 image.

    Pass angles and scales from draw_views() and backpropagate the total loss.
    Both losses propagate gradients through the first reconstruction.
    """
    if len(angles) != 4 or len(scales) != len(y):
        raise ValueError("expected four rotation angles and one scale factor per image")
    mask = validate_batch(y, mask, reference)

    def reconstruct(measurements, guide):
        return checkpoint(model, initialize(measurements), mask, guide, use_reentrant=False)

    prediction = reconstruct(y, reference)
    mc_loss = (A(prediction, mask) - y).abs().square().mean()

    pair = torch.cat((prediction, reference), dim=1)

    def eq_loss_for_view(view):
        target, transformed_reference = view.chunk(2, dim=1)
        transformed_y = A(target, mask)
        estimate = reconstruct(transformed_y, transformed_reference.contiguous())
        return (estimate - target).square().mean()

    view_losses = []
    for angle in angles:
        rotated = kornia.rotate(pair, pair.new_tensor([float(angle)]),
                                mode="bilinear", align_corners=False)
        view_losses.append(eq_loss_for_view(rotated))
    view_losses.append(eq_loss_for_view(scale_at_center(pair, scales)))

    eq_loss = torch.stack(view_losses).mean()
    total_loss = mc_weight * mc_loss + eq_weight * eq_loss
    return dict(total=total_loss, mc=mc_loss, eq=eq_loss)
