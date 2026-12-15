"""Paired equivariant self-supervision using four rotations and one scale."""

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


def rotate_at_center(images, degrees):
    """Rotate a batch of paired images counterclockwise about the pixel center."""
    batch, _, height, width = images.shape
    cx, cy = (width - 1) / 2, (height - 1) / 2
    angle = images.new_tensor(float(degrees)) * torch.pi / 180
    c, s = angle.cos(), angle.sin()
    rotation = torch.eye(3, dtype=images.dtype, device=images.device)
    rotation[0] = torch.stack((c, s, (1 - c) * cx - s * cy))
    rotation[1] = torch.stack((-s, c, s * cx + (1 - c) * cy))

    # Match the pixel-to-grid convention used during training with Kornia 0.4.
    # affine_grid needs the inverse map from output coordinates to input samples.
    to_grid = images.new_tensor([[1 / cx, 0, -1], [0, 1 / cy, -1], [0, 0, 1]])[None]
    forward = to_grid @ (rotation.expand(batch, -1, -1) @ torch.linalg.inv(to_grid))
    theta = torch.linalg.inv(forward)[:, :2]
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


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
        rotated = rotate_at_center(pair, angle)
        view_losses.append(eq_loss_for_view(rotated))
    view_losses.append(eq_loss_for_view(scale_at_center(pair, scales)))

    eq_loss = torch.stack(view_losses).mean()
    total_loss = mc_weight * mc_loss + eq_weight * eq_loss
    return dict(total=total_loss, mc=mc_loss, eq=eq_loss)
