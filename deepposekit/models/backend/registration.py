# -*- coding: utf-8 -*-
# Copyright 2018-2019 Jacob M. Graving <jgraving@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#    http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

from keras import ops

from deepposekit.models.backend.utils import fft2d, fftshift1d, find_maxima, ifft2d

__all__ = ["_upsampled_registration"]


def _dft_grid(length, upsample_factor):
    frequency = fftshift1d(ops.arange(length, dtype="float32")) - ops.cast(
        length // 2, "float32"
    )
    scale = ops.cast(length * upsample_factor, "complex64")
    return frequency, -2j * math.pi / scale


def _dft_kernel(grid, samples, offsets):
    frequency, scale = grid
    phase = (samples - offsets[:, None])[:, :, None] * frequency
    return ops.exp(scale * ops.cast(phase, "complex64"))


class _Registration:
    """Reference spectrum and sampling grids shared by a batch of heatmaps."""

    def __init__(self, src_image, upsample_factor):
        _, rows, cols = ops.shape(src_image)
        self.spectrum = fft2d(src_image)
        self.shape = ops.stack((ops.cast(rows, "float32"), ops.cast(cols, "float32")))
        self.center = ops.floor(self.shape / 2.0)
        self.upsample_factor = upsample_factor
        region = math.ceil(upsample_factor * 1.5)
        self.dftshift = region // 2
        self.normalization = ops.cast(rows * cols * upsample_factor**2, "complex64")
        self.samples = ops.arange(region, dtype="float32")
        self.row_grid = _dft_grid(rows, upsample_factor)
        self.col_grid = _dft_grid(cols, upsample_factor)

    def _upsampled_dft(self, data, offsets):
        """Sample a small upsampled Fourier region without a zero-padded FFT."""
        row_kernel = _dft_kernel(self.row_grid, self.samples, offsets[:, 0])
        col_kernel = _dft_kernel(self.col_grid, self.samples, offsets[:, 1])
        return ops.matmul(
            ops.matmul(row_kernel, data), ops.transpose(col_kernel, (0, 2, 1))
        )

    def shifts(self, target_image):
        image_product = self.spectrum * ops.conj(fft2d(target_image))
        shifts = find_maxima(ops.abs(ifft2d(image_product)))
        shifts = ops.where(shifts > self.center, shifts - self.shape, shifts)
        factor = self.upsample_factor
        shifts = ops.round(shifts * factor) / factor

        offsets = self.dftshift - shifts * factor
        upsampled_dft = self._upsampled_dft(ops.conj(image_product), offsets)
        cross_correlation = ops.abs(ops.conj(upsampled_dft) / self.normalization)
        maxima = find_maxima(cross_correlation) - self.dftshift
        return shifts + maxima / factor


def _upsampled_registration(target_image, src_image, upsample_factor):
    return _Registration(src_image, upsample_factor).shifts(target_image)
