import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import torch

from deepposekit.models import StackedDenseNet
from deepposekit.native.model import _BatchNorm, build_model, fast_batch_norm, load_weights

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


class FastBatchNormTests(unittest.TestCase):
    def test_scoped_to_network_and_restored_after_exception(self):
        config = {"momentum": 0.9, "epsilon": 1e-3}
        layer = _BatchNorm(3, config)
        other = _BatchNorm(3, config)
        network = torch.nn.Sequential(layer)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with fast_batch_norm(network):
                with fast_batch_norm(network):
                    self.assertFalse(other._fast)
                    self.assertEqual(layer.state_dict().keys(), other.state_dict().keys())
                self.assertTrue(layer._fast)
                raise RuntimeError("interrupted")
        self.assertFalse(layer._fast)

    def test_outputs_gradients_and_population_statistics(self):
        generator = torch.Generator().manual_seed(74)
        config = {"momentum": 0.7, "epsilon": 1e-3}
        reference = _BatchNorm(3, config)
        with torch.no_grad():
            reference.weight.copy_(torch.tensor([0.3, -1.5, 0.8]))
            reference.bias.fill_(0.25)
        layer = _BatchNorm(3, config)
        layer.load_state_dict(reference.state_dict())
        with fast_batch_norm(layer):
            for dtype in (torch.float32, torch.bfloat16):
                for shape in ((2, 3, 5, 4), (2, 3, 1, 1), (1, 3, 1, 1)):
                    with self.subTest(dtype=dtype, shape=shape):
                        x = torch.randn(shape, generator=generator).to(dtype)
                        x[:, 0] = 1.25
                        x = x.contiguous(memory_format=torch.channels_last).requires_grad_()
                        source = x.detach().float().requires_grad_()
                        expected = reference.train()(source)
                        with torch.autocast("cpu", enabled=dtype == torch.bfloat16):
                            output = layer.train()(x)
                        torch.testing.assert_close(output, expected.to(dtype))
                        torch.testing.assert_close(layer.state_dict(), reference.state_dict())

                        grad = torch.randn(shape, generator=generator).to(dtype)
                        actual = torch.autograd.grad(output, (x, layer.weight, layer.bias), grad)
                        target = torch.autograd.grad(
                            expected, (source, reference.weight, reference.bias), grad.float()
                        )
                        # The CPU kernel rounds some backward intermediates to bfloat16.
                        tolerance = 0.02 if dtype == torch.bfloat16 else 2e-5
                        torch.testing.assert_close(
                            actual, (target[0].to(dtype), *target[1:]),
                            atol=tolerance, rtol=tolerance,
                        )
                        torch.testing.assert_close(
                            layer.eval()(x), reference.eval()(source).to(dtype)
                        )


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
