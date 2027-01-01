"""CLI runtime resolution must happen before Keras or the CUDA launcher."""
from argparse import Namespace
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from deepposekit.cli import runtime


def options(**kwargs):
    return Namespace(**(dict(command="evaluate", backend=None, device=None,
                             precision=None, augmentation_engine=None) | kwargs))


class RuntimeTests(unittest.TestCase):
    def test_command_overrides_recipe_and_preserves_input(self):
        with TemporaryDirectory() as folder:
            config = Path(folder) / "train.toml"
            config.write_text('[runtime]\nbackend="torch"\ndevice="cuda"\nprecision="tf32"\n'
                              '[augmentation]\nengine="native"\n')
            args = options(command="train", config=config)
            runtime.resolve(args)
            self.assertEqual((args.backend, args.device, args.precision, args.augmentation_engine),
                             ("torch", "cuda", "tf32", "native"))
            args = options(command="train", config=config, device="cpu", backend="keras-torch",
                           precision="fp32", augmentation_engine="none")
            runtime.resolve(args)
            self.assertEqual((args.backend, args.device, args.precision, args.augmentation_engine),
                             ("keras-torch", "cpu", "fp32", "none"))
            self.assertEqual(args.config_toml, config.read_bytes())
            with patch.dict(os.environ, DPK_BENCHMARK_CONFIG_SHA256="changed"):
                with self.assertRaisesRegex(ValueError, "changed during benchmark"):
                    runtime.resolve(args)
            for section in ('[runtime]\nfoo=0', '[runtime]\nprecision="fp16"',
                            '[augmentation]\nengine="unknown"'):
                config.write_text(section)
                with self.assertRaises(ValueError):
                    runtime.resolve(args)

    def test_tensorflow_archive_hint_survives_cuda_restart(self):
        with (TemporaryDirectory() as folder, patch.dict(sys.modules),
              patch.dict(os.environ, KERAS_BACKEND="torch"),
              patch.object(runtime, "_KERAS_BACKEND_DEFAULTED", True),
              patch.object(runtime, "find_spec", return_value=True),
              patch.object(runtime, "_tensorflow_options")):
            sys.modules.pop("keras", None)
            path = Path(folder) / "checkpoint.keras"
            with ZipFile(path, "w") as archive:
                archive.writestr("training-run.json", '{"runtime":{"keras_backend":"tensorflow"}}')

            def launch():
                self.assertEqual(os.environ["KERAS_BACKEND"], "tensorflow")
                with patch.object(runtime, "_KERAS_BACKEND_DEFAULTED", False):
                    new = options(checkpoint=path)
                    runtime.resolve(new)
                    self.assertEqual(new.backend, "keras-tensorflow")

            launcher = Mock(side_effect=launch)
            with runtime.execution(options(checkpoint=path), launcher):
                launcher.assert_called_once()
            self.assertEqual(os.environ["KERAS_BACKEND"], "torch")
            with patch.object(runtime, "find_spec", return_value=None):
                args = options(checkpoint=path)
                runtime.resolve(args)
                self.assertEqual(args.backend, "keras-torch")
                with self.assertRaisesRegex(ValueError, "tensorflow-gpu extra"):
                    with runtime.execution(options(backend="keras-tensorflow")):
                        self.fail()
                self.assertEqual(os.environ["KERAS_BACKEND"], "torch")

    def test_reject_incompatible_checkpoint_and_precision(self):
        with self.assertRaisesRegex(ValueError, "requires --backend torch"):
            runtime.resolve(options(backend="keras-torch", checkpoint=Path("test.pt")))
        with self.assertRaisesRegex(ValueError, "native torch training"):
            runtime.resolve(options(backend="torch", precision="bf16"))
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            with runtime.execution(options(backend="torch", device="cpu", precision="tf32")):
                self.fail()

    def test_tf32_checks_selected_device_and_capability(self):
        import keras
        import torch

        args = options(backend="keras-torch", device="auto", precision="tf32")
        with (ExitStack() as stack, keras.device("cpu"),
              patch.object(torch.cuda, "is_available", return_value=True)):
            with self.assertRaisesRegex(ValueError, "requires CUDA"):
                runtime._torch_options(args, stack)
        tf = Mock()
        tf.config.get_visible_devices.return_value = ["GPU"]
        details = tf.config.experimental.get_device_details
        with ExitStack() as stack, patch.dict(sys.modules, tensorflow=tf):
            args.device = "cuda"
            for capability, override in (((7, 5), "1"), ((8, 0), "0")):
                details.return_value = {"compute_capability": capability}
                with (patch.dict(os.environ, NVIDIA_TF32_OVERRIDE=override),
                      self.assertRaisesRegex(ValueError, "Ampere")):
                    runtime._tensorflow_options(args, stack)
