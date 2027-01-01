import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from deepposekit.models.backend.backend import find_subpixel_maxima
from deepposekit.models.layers import subpixel

import keras


class SubpixelCacheTests(unittest.TestCase):
    def test_inference_warmup_allows_later_gradients(self):
        layer = subpixel.SubpixelMaxima2D(3, 1.3, 10)
        images = keras.ops.ones((1, 12, 16, 2)).requires_grad_()
        with torch.inference_mode():
            layer(images)
        layer(images)[..., 2].sum().backward()
        self.assertTrue(torch.isfinite(images.grad).all())

    def test_reference_is_reused_across_batches_only_with_matching_geometry(self):
        for data_format in ("channels_first", "channels_last"):
            with self.subTest(data_format=data_format):
                layer = subpixel.SubpixelMaxima2D(
                    3, 1.3, 10, index=2, data_format=data_format
                )
                images = torch.zeros(3, 3, 12, 16)
                images[0, 0, 5, 6] = 2
                images[1, 0, 4, 7] = 3
                images[2, 0, 7, 3] = 4
                spatial_axes = (2, 3)
                if data_format == "channels_last":
                    images = images.permute(0, 2, 3, 1)
                    spatial_axes = (1, 2)
                with patch.object(
                    subpixel, "_subpixel_reference", wraps=subpixel._subpixel_reference
                ) as prepare:
                    result = torch.cat([layer(images[:2]), layer(images[2:])])
                    self.assertEqual(prepare.call_count, 1)
                    torch.testing.assert_close(
                        result[:, 0], result.new_tensor([[6, 5, 2], [7, 4, 3], [3, 7, 4]])
                    )
                    layer(images.transpose(*spatial_axes))
                    layer(images)
                    self.assertEqual(prepare.call_count, 3)

    def test_dtype_and_device_changes_replace_the_reference(self):
        layer = subpixel.SubpixelMaxima2D(
            3, 1.3, 10, data_format="channels_first", autocast=False
        )
        images = torch.randn(2, 3, 12, 16)
        with patch.object(
            subpixel, "_subpixel_reference", wraps=subpixel._subpixel_reference
        ) as prepare:
            layer(images.half())
            expected = layer(images)
            self.assertEqual(prepare.call_count, 2)
            with keras.device("meta"):
                self.assertTrue(layer(images).is_meta)
            torch.testing.assert_close(layer(images), expected)
            self.assertEqual(prepare.call_count, 4)

    def test_reload_rebuilds_reference_without_checkpoint_weights(self):
        inputs = keras.Input((12, 16, 3))
        layer = subpixel.SubpixelMaxima2D(3, 1.3, 10)
        model = keras.Model(inputs, layer(inputs))
        images = torch.randn(2, 12, 16, 3)
        expected = find_subpixel_maxima(images, 3, 1.3, 10, data_format="channels_last")
        torch.testing.assert_close(model(images), expected)
        self.assertEqual(model.weights, [])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.keras"
            model.save(path)
            restored = keras.models.load_model(path)
        self.assertIsNone(restored.layers[-1]._reference_cache)
        torch.testing.assert_close(restored(images), expected)
