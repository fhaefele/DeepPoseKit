"""Decode NHWC heatmaps with DeepPoseKit's integer or subpixel peak finder."""

import math

import torch
from torch import nn
from torch.nn.functional import pad

from deepposekit._geometry import checkpoint_geometry
from deepposekit.utils.image import largest_factor


def _maxima(images):
    # Independent reductions preserve the original tie-breaking on plateaus.
    rows = images.amax(-1).argmax(-1)
    cols = images.amax(-2).argmax(-1)
    return torch.stack((rows, cols), dim=-1).float()


class _Registration:
    """Gaussian spectrum and local DFT grids shared across batches."""

    factor = 100
    region = math.ceil(factor * 1.5)
    midpoint = region // 2

    def __init__(self, shape, sigma, device):
        self.shape = torch.tensor(shape, dtype=torch.float32, device=device)
        self.center = self.shape // 2
        rows, cols = shape
        size = min(shape)
        radius = (size // largest_factor(size) + 1) // 2
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        norm = torch.tensor(2 * math.pi, dtype=torch.float32, device=device).sqrt()
        gaussian = (1 / (sigma * norm)) * torch.exp(-0.5 * (x / sigma) ** 2)
        top, left = rows // 2 - radius, cols // 2 - radius
        kernel = pad(torch.outer(gaussian, gaussian), (left, left - 1, top, top - 1))
        self.spectrum = torch.fft.fft2(kernel.to(torch.complex64))
        self.samples = torch.arange(self.region, dtype=torch.float32, device=device)
        self.normalization = rows * cols * self.factor**2
        self.row_grid = self._grid(rows, device)
        self.col_grid = self._grid(cols, device)

    def _grid(self, length, device):
        frequency = torch.arange(length, dtype=torch.float32, device=device)
        frequency = torch.fft.fftshift(frequency) - length // 2
        scale = torch.tensor(length * self.factor, dtype=torch.complex64, device=device)
        return frequency, -2j * math.pi / scale

    def _kernel(self, grid, offsets):
        frequency, scale = grid
        phase = (self.samples - offsets[:, None])[:, :, None] * frequency
        return torch.exp(scale * phase)

    def coordinates(self, images):
        product = self.spectrum * torch.fft.fft2(images.to(torch.complex64)).conj()
        shifts = _maxima(torch.fft.ifft2(product).abs())
        shifts = torch.where(shifts > self.center, shifts - self.shape, shifts)

        # Refine only a 1.5-pixel window around each whole-pixel correlation peak.
        offsets = self.midpoint - shifts * self.factor
        row_kernel = self._kernel(self.row_grid, offsets[:, 0])
        col_kernel = self._kernel(self.col_grid, offsets[:, 1])
        dft = row_kernel @ product.conj() @ col_kernel.transpose(1, 2)
        correction = _maxima((dft.conj() / self.normalization).abs()) - self.midpoint
        return self.center - (shifts + correction / self.factor)


class Decoder(nn.Module):
    """Map the last heatmap head to (x, y, confidence) per keypoint."""

    def __init__(self, metadata: dict):
        super().__init__()
        config = checkpoint_geometry(metadata)
        self.shape = tuple(config["output_shape"])
        self.channels = config["n_output_channels"]
        self.keypoints = config["keypoints_shape"][0]
        self.scale = 2 ** config["downsample_factor"]
        self.subpixel = metadata["pose_model_config"]["config"]["subpixel"]
        self.sigma = config["output_sigma"]
        if self.subpixel and any(size < 4 or size % 2 for size in self.shape):
            raise ValueError("Subpixel heatmaps require even dimensions of at least 4")
        self._reference = None

    def forward(self, heatmaps: torch.Tensor) -> torch.Tensor:
        if heatmaps.shape[1:] != (*self.shape, self.channels):
            raise ValueError("Heatmap shape disagrees with DeepPoseKit checkpoint")
        images = heatmaps[..., : self.keypoints].permute(0, 3, 1, 2).float()
        confidence = images.amax((-2, -1)) / 255.0
        if self.subpixel:
            reference = self._reference
            if reference is None or reference.spectrum.device != images.device:
                # The first prediction may run in inference mode. Keep the cached
                # constants usable by autograd and out of the saved state dict.
                with torch.inference_mode(False):
                    reference = _Registration(self.shape, self.sigma, images.device)
                self._reference = reference
            coords = reference.coordinates(images.flatten(0, 1))
            coords = coords.reshape(images.shape[0], self.keypoints, 2)
        else:
            coords = _maxima(images)
        return torch.cat((coords.flip(-1) * self.scale, confidence[..., None]), dim=-1)
