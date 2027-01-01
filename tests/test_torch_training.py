import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from fixtures.backbone_reference import create_annotations

from deepposekit._runtime import torch_runtime
from deepposekit.cli.training import _training_runtime, read_training_config
from deepposekit.io import DataGenerator, TrainingGenerator
from deepposekit.models import LEAP
from deepposekit.utils.keypoints import draw_confidence_maps

import keras


class TorchPrefetchTests(unittest.TestCase):
    def test_prefetch_trains_on_every_example_once_per_shuffled_epoch(self):
        keras.utils.set_random_seed(17)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "annotations.h5"
            frames = create_annotations(path)
            training = TrainingGenerator(
                DataGenerator(str(path)), downsample_factor=0, use_graph=False,
                shuffle=True, random_seed=17,
            )
            model = LEAP(training, filters=4)
            model.compile("adam", "mse")
            seen = []
            train_step = model.train_model.train_step

            def record_step(data):
                # Count only batches consumed by the optimizer, not queue reads.
                seen[-1].append(int(data[0][0, 0, 0, 0]))
                return train_step(data)

            epochs = keras.callbacks.LambdaCallback(
                on_epoch_begin=lambda epoch, logs: seen.append([])
            )
            with patch.object(model.train_model, "train_step", record_step):
                model.fit(
                    batch_size=1, n_workers=2, epochs=3, shuffle=False,
                    callbacks=[epochs], verbose=0,
                )

        # The fixture has a unique first pixel for each frame.
        self.assertEqual(len(seen), 3)
        for samples in seen:
            self.assertCountEqual(samples, frames[:, 0, 0, 0].tolist())


class TrainingRuntimeTests(unittest.TestCase):
    def test_cpu_and_mps_do_not_query_cuda(self):
        with patch("torch.cuda", spec_set=[]), patch("torch.backends", spec_set=[]):
            for name in ("cpu", "mps:0"):
                runtime = torch_runtime(torch.device(name))
                self.assertIs(type(runtime["pytorch"]), str)
                self.assertEqual(
                    runtime,
                    {
                        "python": sys.version.split()[0],
                        "pytorch": str(torch.__version__),
                        "device": name,
                    },
                )

    def test_cuda_uses_training_device_and_per_operation_precision(self):
        device = torch.device("cuda:2")
        with (
            patch("torch.cuda.get_device_name", return_value="GPU") as name,
            patch(
                "torch.cuda.get_per_process_memory_fraction", return_value=0.4
            ) as fraction,
            patch("torch.version.cuda", "12.8"),
            patch("torch.backends") as backends,
        ):
            for conv, matmul, flags in (
                ("tf32", "none", {"cudnn": True, "matmul": False}),
                ("none", "ieee", {"cudnn": False, "matmul": False}),
                ("ieee", "tf32", {"cudnn": False, "matmul": True}),
            ):
                backends.cudnn.conv.fp32_precision = conv
                backends.cuda.matmul.fp32_precision = matmul
                runtime = torch_runtime(device)
                self.assertEqual(runtime["tf32"], flags)
        name.assert_called_with(device)
        fraction.assert_called_with(device)
        self.assertEqual(runtime["device"], "cuda:2")
        self.assertEqual(runtime["gpu_name"], "GPU")
        self.assertEqual(runtime["cuda_build_version"], "12.8")
        self.assertEqual(runtime["per_process_memory_fraction"], 0.4)
        self.assertEqual(json.loads(json.dumps(runtime)), runtime)

    @patch("keras.config.backend", return_value="tensorflow")
    def test_other_keras_backends_do_not_require_torch_parameters(self, _):
        # The default CPU job runs without the optional TensorFlow distribution.
        tf = Mock(__version__="2.21.0")
        tf.config.experimental.tensor_float_32_execution_enabled.return_value = True
        with (
            patch.dict(sys.modules, tensorflow=tf),
            patch("keras.ops.zeros", return_value=Mock(device="/GPU:0")),
        ):
            runtime = _training_runtime(object())
        self.assertEqual(runtime["keras_backend"], "tensorflow")
        self.assertEqual(runtime["tensorflow"], "2.21.0")
        self.assertEqual(runtime["device"], "/GPU:0")
        self.assertIs(runtime["tf32"], True)
        self.assertNotIn("pytorch", runtime)


class TorchTrainingConfigTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.config = Path(scratch.name) / "training.toml"

    def read(self, *, steps="1", callbacks="[]", for_weights=False):
        self.config.write_text(
            '[data]\nannotations = "annotations.h5"\n'
            f"[compile]\nsteps_per_execution = {steps}\n"
            f"[training]\nbatch_size = 2\ncallbacks = {callbacks}\n"
            '[output]\ncheckpoint = "model.keras"\n'
        )
        return read_training_config(self.config, for_weights=for_weights)

    def test_only_one_step_per_execution_is_supported(self):
        for value in ("2", "0", "true", "1.0"):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "PyTorch.*steps_per_execution = 1"
            ):
                self.read(steps=value)
        self.assertEqual(self.read().compile_options["steps_per_execution"], 1)

    @patch("deepposekit.cli.training.find_spec", return_value=None)
    def test_tensorboard_needs_tensorflow_even_without_graph_logging(self, _):
        for spec in ('"TensorBoard"', '{name = "TensorBoard", write_graph = false}'):
            with self.subTest(spec=spec), self.assertRaisesRegex(
                ValueError, "TensorBoard.*requires TensorFlow.*CSVLogger"
            ):
                self.read(callbacks=f'["TerminateOnNaN", {spec}]')

    @patch("deepposekit.cli.training.find_spec")
    def test_tensorboard_with_tensorflow_disallows_only_profiling(self, find_spec):
        self.read(callbacks='["TensorBoard"]')
        find_spec.assert_called_once_with("tensorflow")
        with self.assertRaisesRegex(ValueError, "profile_batch = 0"):
            self.read(callbacks='[{name = "TensorBoard", profile_batch = 1}]')

    def test_conversion_can_reuse_a_tensorflow_recipe(self):
        self.read(steps="2", callbacks='["TensorBoard"]', for_weights=True)

    def test_confidence_targets_are_cast_after_scaling_before_replication(self):
        path = self.config.with_suffix(".h5")
        create_annotations(path)
        annotations = DataGenerator(str(path))
        for use_graph in (False, True):
            with self.subTest(use_graph=use_graph):
                training = TrainingGenerator(
                    annotations, use_graph=use_graph, shuffle=False, graph_scale=0.3
                )
                images, points = annotations[[0, 1]]
                expected = draw_confidence_maps(
                    images, points, training.graph, training.output_shape,
                    use_graph, training.output_sigma,
                ) * 255
                if use_graph:
                    expected[..., training.n_keypoints:] *= training.graph_scale
                _, (first, second) = training(n_outputs=2, batch_size=2)[0]
                self.assertIs(first, second)
                self.assertEqual(first.dtype, np.float32)
                np.testing.assert_array_equal(first, expected.astype(np.float32))
