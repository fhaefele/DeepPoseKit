import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import torch

from deepposekit.models import StackedDenseNet
from deepposekit.native.model import build_model, load_weights

import keras


class _Geometry:
    height = width = 64
    downsample_factor = 2
    n_output_channels = 3

    def get_config(self):
        return {
            "image_shape": (64, 64, 1),
            "output_shape": (16, 16),
            "keypoints_shape": (3, 2),
            "downsample_factor": 2,
            "output_sigma": 1.25,
        }


def _reference(pretrained):
    keras.utils.set_random_seed(113)
    return StackedDenseNet(
        _Geometry(),
        n_stacks=2,
        n_transitions=3,
        growth_rate=8,
        pretrained=pretrained,
        pretrained_weights=None,
    ).train_model


class NativeModelTests(unittest.TestCase):
    def test_intermediate_outputs_gradients_and_moving_stats(self):
        for pretrained in (False, True):
            with self.subTest(pretrained=pretrained), keras.device("cpu"):
                reference = _reference(pretrained)
                graph = json.loads(reference.to_json())
                model = build_model(graph)
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "model.weights.h5"
                    reference.save_weights(path)
                    with h5py.File(path) as weights:
                        load_weights(model, weights)

                images = torch.randint(256, (2, 64, 64, 1), dtype=torch.uint8)
                for training in (False, True, False):
                    # The last evaluation also checks running statistics.
                    model.train(training)
                    outputs = model(images)
                    expected = reference(images, training=training)
                    self.assertEqual(len(outputs), 3)
                    torch.testing.assert_close(outputs, expected, atol=2e-5, rtol=2e-5)
                    if training:
                        sum(y.square().mean() for y in outputs).backward()
                        sum(y.square().mean() for y in expected).backward()
                        for parameter in model.parameters():
                            self.assertIsNotNone(parameter.grad)
                            self.assertTrue(torch.isfinite(parameter.grad).all())
                        head = next(
                            module for module in model.modules()
                            if getattr(module, "keras_name", None) == "output_0"
                        )
                        kernel = reference.get_layer("output_0").kernel.value
                        torch.testing.assert_close(
                            head.weight.grad, kernel.grad.permute(3, 2, 0, 1),
                            atol=2e-5, rtol=2e-5,
                        )
                restored = build_model(graph).eval()
                restored.load_state_dict(model.state_dict())
                torch.testing.assert_close(restored(images[:1]), model(images[:1]))

    def test_rejects_unrecognized_layers_and_missing_weights(self):
        reference = _reference(False)
        graph = json.loads(reference.to_json())
        model = build_model(graph)
        graph["config"]["layers"][1]["class_name"] = "Lambda"
        with self.assertRaisesRegex(ValueError, "Unsupported.*Lambda"):
            build_model(graph)
        with h5py.File("missing.h5", "w", driver="core", backing_store=False) as weights:
            weights.create_group("layers")
            with self.assertRaisesRegex(ValueError, "Missing.*weights"):
                load_weights(model, weights)

    def test_float32_import_ignores_ambient_default_dtype(self):
        graph = json.loads(_reference(True).to_json())
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        model = build_model(graph).eval()
        outputs = model(torch.zeros((1, 64, 64, 1), dtype=torch.uint8))
        self.assertTrue(all(y.dtype == torch.float32 for y in outputs))
