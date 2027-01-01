"""Exercise the optional TensorFlow runtime in fresh CLI processes."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from fixtures.backbone_reference import create_annotations


@unittest.skipUnless(find_spec("tensorflow"), "requires --extra tensorflow")
class TensorFlowBackendTest(unittest.TestCase):
    def cli(self, *args, with_stderr=False):
        env = os.environ.copy()
        env.pop("KERAS_BACKEND", None)
        env.update(CUDA_VISIBLE_DEVICES="-1", KERAS_TORCH_DEVICE="cpu")
        result = subprocess.run(
            [sys.executable, "-m", "deepposekit", *args],
            env=env,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result if with_stderr else result.stdout

    def test_benchmark_all_backends(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("train.h5", "holdout.h5"):
                frames = create_annotations(root / name)
                with h5py.File(root / name, "r+") as data:
                    data.move("images", "frames")
            config = root / "training.toml"
            config.write_text(
                '[data]\nannotations = "train.h5"\ndataset = "frames"\n'
                "[generator]\nuse_graph = false\nshuffle = false\nvalidation_split = 0.25\n"
                '[model]\nname = "StackedDenseNet"\ngrowth_rate = 8\nn_transitions = 3\n'
                "[compile]\njit_compile = false\n"
                "[training]\nbatch_size = 2\nepochs = 2\nsteps_per_epoch = 1\n"
                "random_seed = 23\nverbose = 0\n"
                "[augmentation]\nrotations = [90]\nflip_probability = 0.5\n"
            )
            output = root / "results"
            result = self.cli(
                "benchmark", config, "--backends", "all", "--validation",
                root / "holdout.h5", "--device", "cpu", "--output-dir", output,
                "--verbose", "2", with_stderr=True,
            )
            report = json.loads(result.stdout)
            self.assertGreaterEqual(result.stderr.count("Epoch 1/2"), 3)
            self.assertGreaterEqual(result.stderr.count("val_loss"), 6)
            self.assertEqual(report, json.loads((output / "report.json").read_text()))
            self.assertEqual(
                [run["backend"] for run in report["runs"]],
                ["keras-torch", "torch", "keras-tensorflow"],
            )
            for run in report["runs"]:
                with self.subTest(backend=run["backend"]):
                    log = Path(run["train"]["log"]).read_text()
                    self.assertIn("Epoch 2/2", log)
                    self.assertIn("val_loss", log)
                    self.assertTrue(Path(run["train"]["output"]).is_file())
                    self.assertIn("cpu", run["runtime"]["device"].lower())
                    self.assertEqual(run["runtime"]["precision"], "fp32")
                    settings = json.loads(self.cli(
                        "inspect", run["train"]["output"], "--training-settings"
                    ))
                    if run["backend"] == "torch":
                        self.assertEqual(settings["settings"]["random_seed"], 23)
                    else:
                        self.assertEqual(settings["random_seeds"]["generator"], 23)
                        self.assertFalse(settings["training"]["shuffle"])
                        self.assertEqual(settings["training"]["verbose"], 2)
                    metrics = run["evaluate"]["metrics"]
                    self.assertEqual(metrics["frames"], len(frames))
                    self.assertTrue(np.isfinite(metrics["per_keypoint_mean_px"]).all())

    def test_train_and_evaluate_on_both_keras_backends(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations = root / "annotations.h5"
            frames = create_annotations(annotations)
            checkpoint = root / "leap.keras"
            config = root / "training.toml"
            config.write_text(
                '[data]\nannotations = "annotations.h5"\n'
                "[generator]\ndownsample_factor = 0\nuse_graph = false\nshuffle = false\n"
                '[model]\nname = "LEAP"\nfilters = 8\nupsampling = true\n'
                "[compile]\njit_compile = false\n"
                "[training]\nbatch_size = 2\nepochs = 1\nsteps_per_epoch = 1\n"
                "random_seed = 23\nverbose = 0\n"
                '[output]\ncheckpoint = "leap.keras"\n'
            )
            self.cli("train", config, "--backend", "keras-tensorflow")
            settings = json.loads(self.cli("inspect", checkpoint, "--training-settings"))
            self.assertEqual(settings["runtime"]["keras_backend"], "tensorflow")
            self.assertEqual(settings["checkpoint"]["optimizer_iterations"], 1)

            # Use a short final batch to exercise prediction after reloading.
            command = ("evaluate", checkpoint, annotations, "--batch-size", "3")
            tensorflow = json.loads(self.cli(*command, "--backend", "keras-tensorflow"))
            torch = json.loads(self.cli(*command, "--backend", "keras-torch"))
            for report in (tensorflow, torch):
                self.assertEqual(report["frames"], len(frames))
                self.assertTrue(np.isfinite(report["per_keypoint_mean_px"]).all())
            np.testing.assert_allclose(
                tensorflow["per_keypoint_mean_px"], torch["per_keypoint_mean_px"]
            )
