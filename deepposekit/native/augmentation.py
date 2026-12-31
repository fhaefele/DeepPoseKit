"""Joint image and keypoint augmentation for native PyTorch training."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from torch.nn import functional as F


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class Augmentation:
    """Sample horizontal flips, then counterclockwise degrees and isotropic zoom."""

    flip_probability: float = 0.0
    rotations: tuple[float, ...] = (0.0,)
    scales: tuple[float, ...] = (1.0,)

    def __post_init__(self):
        if not _finite(self.flip_probability) or not 0 <= self.flip_probability <= 1:
            raise ValueError("flip_probability must be between 0 and 1")
        for name in ("rotations", "scales"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or not values or not all(map(_finite, values)):
                raise ValueError(f"{name} must be a nonempty sequence of finite numbers")
            object.__setattr__(self, name, tuple(map(float, values)))
        if min(self.scales) <= 0:
            raise ValueError("scales must be positive")

    @property
    def is_identity(self):
        return (
            not self.flip_probability
            and all(angle % 360 == 0 for angle in self.rotations)
            and all(scale == 1 for scale in self.scales)
        )


def swap_indices(swaps, count):
    """Expand -1 into identity indices and require reciprocal skeleton links."""
    swaps = np.asarray(swaps)
    if (
        swaps.shape != (count,) or swaps.dtype.kind not in "iu"
        or np.any(swaps < -1) or np.any(swaps >= count)
    ):
        raise ValueError("Invalid skeleton swap indices")
    indices = np.arange(count)
    permutation = np.where(swaps == -1, indices, swaps.astype(np.intp))
    if not np.array_equal(permutation[permutation], indices):
        raise ValueError("Skeleton swap indices must be reciprocal")
    return permutation


def _warp(images, inverse):
    # affine_grid maps output to input in normalized coordinates. With
    # align_corners=False, one pixel spans 2/width or 2/height on each axis.
    _, height, width, _ = images.shape
    size = np.array([width, height])
    theta = np.zeros((len(images), 2, 3), dtype=np.float32)
    theta[:, :, :2] = inverse * size[None, :] / size[:, None]
    theta = torch.as_tensor(theta, device=images.device)
    source = images.permute(0, 3, 1, 2).float()
    grid = F.affine_grid(theta, source.shape, align_corners=False)
    warped = F.grid_sample(
        source, grid, mode="bilinear", padding_mode="reflection", align_corners=False
    )
    return warped.round_().byte().permute(0, 2, 3, 1)


def augment(images, points, swaps, options, *, seed, device):
    """Return NHWC uint8 tensors on device and (x, y) annotations on CPU."""
    if images.ndim != 4 or images.dtype != np.uint8 or min(images.shape[1:]) < 1:
        raise ValueError("Expected uint8 NHWC images")
    batch, height, width, _ = images.shape
    if points.ndim != 3 or points.shape[0] != batch or points.shape[2] != 2:
        raise ValueError("Expected keypoints of shape (batch, keypoints, 2)")
    permutation = swap_indices(swaps, points.shape[1]) if options.flip_probability else None
    rng = np.random.default_rng(seed)
    flip = rng.random(batch) < options.flip_probability
    degrees = rng.choice(options.rotations, batch) % 360
    scale = rng.choice(options.scales, batch)
    resample = (degrees != 0) | (scale != 1)
    active = flip | resample
    pixels = torch.as_tensor(np.ascontiguousarray(images), device=device)
    if not active.any():
        return pixels, points

    # In image coordinates y increases downwards. Compose the flip by
    # negating the first column of the rotation matrix before scaling.
    radians = np.deg2rad(degrees)
    cos, sin = np.cos(radians), np.sin(radians)
    # Keep quarter-turns exact, especially for points on the image boundary.
    cos[degrees % 180 == 90] = 0
    sin[degrees % 180 == 0] = 0
    rotation = np.array([[cos, sin], [-sin, cos]]).transpose(2, 0, 1)
    rotation[flip, :, 0] *= -1
    forward = rotation * scale[:, None, None]

    center = np.array([width - 1, height - 1]) / 2
    result = points.astype(np.result_type(points.dtype, np.float32))
    if permutation is not None:
        result[flip] = result[flip][:, permutation]
    # Cropping can leave legitimate landmarks just outside the image.
    missing = (
        ~np.isfinite(result).all(-1)
        | (result == -1).all(-1)
        | (result == -99999).any(-1)
    )
    rows, cols = np.nonzero(active[:, None] & ~missing)
    result[rows, cols] = center + np.einsum(
        "bij,bj->bi", forward[rows], result[rows, cols] - center
    )

    # Only resample rows that need interpolation. Copying exact flips and
    # identities also keeps their values independent of the other samples.
    inverse = rotation.transpose(0, 2, 1) / scale[:, None, None]
    if resample.all():
        return _warp(pixels, inverse), result
    flip_only = flip & ~resample
    if flip_only.all():
        return pixels.flip(2), result
    warped = pixels.clone()
    if flip_only.any():
        indices = torch.as_tensor(np.flatnonzero(flip_only), device=device)
        warped.index_copy_(0, indices, pixels.index_select(0, indices).flip(2))
    if resample.any():
        indices = torch.as_tensor(np.flatnonzero(resample), device=device)
        warped.index_copy_(0, indices, _warp(pixels.index_select(0, indices), inverse[resample]))
    return warped, result
