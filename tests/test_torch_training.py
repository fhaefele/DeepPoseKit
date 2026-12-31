from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from fixtures.backbone_reference import create_annotations

from deepposekit.cli.training import read_training_config
from deepposekit.io import DataGenerator, TrainingGenerator
from deepposekit.utils.keypoints import draw_confidence_maps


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
