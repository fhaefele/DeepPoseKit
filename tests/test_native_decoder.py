import unittest

import torch

from deepposekit.models.layers.convolutional import Maxima2D
from deepposekit.models.layers.subpixel import SubpixelMaxima2D
from deepposekit.native.decoder import Decoder

import keras


def metadata(subpixel):
    geometry = {
        "image_shape": [48, 64, 1],
        "output_shape": [12, 16],
        "n_output_channels": 3,
        "downsample_factor": 2,
        "output_sigma": 1.25,
        "keypoints_shape": [2, 2],
    }
    return {
        "pose_model_config": {"config": dict(geometry, subpixel=subpixel)},
        "train_generator_config": {"config": geometry},
    }


class NativeDecoderTests(unittest.TestCase):
    def test_integer_ties_and_graph_channel(self):
        heatmaps = torch.zeros(1, 12, 16, 3)
        heatmaps[0, 3, 8, 0] = 255
        heatmaps[0, 5, 6, 0] = 255
        heatmaps[0, 11, 0, 1] = 127.5
        heatmaps[..., 2] = 500
        decoded = Decoder(metadata(False))(heatmaps)
        reference = Maxima2D(index=2, coordinate_scale=4, confidence_scale=255)
        with keras.device("cpu"):
            torch.testing.assert_close(decoded, reference(heatmaps))
        torch.testing.assert_close(
            decoded, torch.tensor([[[24.0, 12.0, 1.0], [0.0, 44.0, 0.5]]])
        )

    def test_subpixel_matches_keras_for_partial_batch_and_inference_warmup(self):
        # The smaller dimension is 12, so the reference kernel is 5 pixels.
        reference = SubpixelMaxima2D(
            5, 1.25, 100, index=2, coordinate_scale=4, confidence_scale=255
        )
        decoder = Decoder(metadata(True))
        heatmaps = torch.randn(3, 12, 16, 3, generator=torch.Generator().manual_seed(7))
        heatmaps[0, :, :, 0] = 0
        heatmaps[0, 4, 13, 0] = 255
        with torch.inference_mode():
            first = decoder(heatmaps[:2])
        cached = decoder._reference
        tail = heatmaps[2:].requires_grad_()
        last = decoder(tail)
        self.assertIs(decoder._reference, cached)
        self.assertEqual(decoder.state_dict(), {})
        last[..., 2].sum().backward()
        self.assertTrue(torch.isfinite(tail.grad).all())
        actual = torch.cat((first, last))
        with keras.device("cpu"):
            torch.testing.assert_close(actual, reference(heatmaps))
        torch.testing.assert_close(actual[0, 0], torch.tensor([52.0, 16.0, 1.0]))

    def test_mismatched_heatmaps(self):
        decoder = Decoder(metadata(True))
        for shape in ((1, 16, 12, 3), (2, 12, 16, 2)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "shape"):
                decoder(torch.zeros(shape))

    def test_bad_checkpoint_geometry(self):
        for key, value in (("subpixel", "false"), ("output_sigma", 0), ("output_sigma", 4)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                invalid = metadata(True)
                invalid["pose_model_config"]["config"][key] = value
                Decoder(invalid)
