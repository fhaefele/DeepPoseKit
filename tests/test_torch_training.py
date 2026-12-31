from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deepposekit.cli.training import read_training_config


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
