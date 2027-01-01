from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

import torch

from deepposekit.cli import main
from deepposekit.native import NativePose, data, train
from deepposekit.native.training import Recipe

if __package__:
    from . import test_native_checkpoint
else:
    import test_native_checkpoint


class NativeScheduleTests(unittest.TestCase):
    # Reuse the same tiny StackedDenseNet and annotated images as resume tests.
    setUp = test_native_checkpoint.NativeCheckpointTests.setUp

    def test_partial_shuffled_resume_restores_best_and_continues_last(self):
        recipe = self.recipe.read_text() + """
shuffle = true
steps_per_epoch = 1
learning_rate = 0.001
[augmentation]
flip_probability = 0.5
rotations = [-12, 0, 12]
[reduce_lr_on_plateau]
factor = 0.2
patience = 2
min_delta = 1e15
min_lr = 0.0001
[early_stopping]
patience = 5
min_delta = 1e15
restore_best_weights = true
"""

        def fit(epochs, filename, source=None, **kwargs):
            self.recipe.write_text(f"epochs = {epochs}\n" + recipe)
            return train(
                source or self.source, self.recipe, self.root / filename,
                resume=source is not None, **kwargs,
            )

        with redirect_stderr(StringIO()) as quiet:
            best = fit(1, "best.pt")
        self.assertNotIn("Epoch ", quiet.getvalue())
        with patch.object(data, "augment", wraps=data.augment) as augment:
            first = fit(2, "first.pt")
            self.assertIn("continuation", first.runs[-1])
            with redirect_stdout(StringIO()) as output:
                status = main(["inspect", str(self.root / "first.pt"), "--training-settings"])
            self.assertEqual(status, 0)
            report = json.loads(output.getvalue())
            self.assertNotIn("continuation", report)
            self.assertEqual(report["best_epoch"], 1)
            fit(2, "second.pt", self.root / "first.pt")
            with redirect_stderr(StringIO()) as progress:
                fit(8, "resumed.pt", self.root / "second.pt", verbose=2)
            lines = progress.getvalue().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn("Epoch 5/12", lines[0])
            self.assertIn("lr: 0.0002", lines[0])
            self.assertIn("Epoch 6/12", lines[1])
            self.assertIn("best_epoch: 1 - early stopping", lines[1])
        self.assertEqual([call.kwargs["seed"] for call in augment.call_args_list], list(range(1, 7)))
        resumed = NativePose.load(self.root / "resumed.pt")
        full = fit(8, "full.pt")
        history = [epoch for run in resumed.runs for epoch in run["history"]]
        self.assertEqual(history, full.runs[-1]["history"])
        self.assertEqual([epoch["lr"] for epoch in history], [0.001] * 3 + [0.0002] * 2 + [0.0001])
        run = resumed.runs[-1]
        self.assertEqual((run["steps"], run["epochs"], run["best_epoch"]), (6, 6, 1))
        self.assertTrue(run["stopped_early"])
        self.assertEqual(run["schedule"], full.runs[-1]["schedule"])
        for pose in (resumed, full):
            torch.testing.assert_close(pose.network.state_dict(), best.network.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(pose.optimizer_state, best.optimizer_state, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "after early stopping"):
            fit(1, "invalid.pt", self.root / "resumed.pt")

    def test_auto_progress_throttles_and_counts_partial_epochs(self):
        self.recipe.write_text(self.recipe.read_text() + "steps_per_epoch = 2\nepochs = 2\n")
        with redirect_stderr(StringIO()) as progress:
            progress.isatty = lambda: True
            with patch("deepposekit.native.training.monotonic", return_value=1):
                train(self.source, self.recipe, self.root / "live.pt", verbose="auto")
        lines = progress.getvalue().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertIn("Epoch 1/2 - 1/2 - loss:", lines[0])
        self.assertIn("Epoch 1/2 - 2/2 - loss:", lines[1])
        self.assertIn("Epoch 2/2 - 1/1 - loss:", lines[3])
        self.assertIn(" - 0.00s", lines[3])

    def test_unaccelerated_resume_checks_runtime_tf32(self):
        first = self.root / "first.pt"
        output = self.root / "resumed.pt"
        with patch("deepposekit.native.training.torch_runtime") as runtime:
            runtime.return_value = {"tf32": {"cudnn": True, "matmul": False}}
            train(self.source, self.recipe, first)
            runtime.return_value = {"tf32": {"cudnn": False, "matmul": False}}
            with self.assertRaisesRegex(ValueError, "TF32"):
                train(first, self.recipe, output, resume=True)
        self.assertFalse(output.exists())

    def test_validation_required_only_for_validation_monitor(self):
        raw = 'annotations = "labels.h5"\nvalidation_split = 0\n[early_stopping]\n'
        self.recipe.write_text(raw)
        output = self.root / "result.pt"
        with self.assertRaisesRegex(ValueError, "requires validation"):
            train(self.source, self.recipe, output)
        self.recipe.write_text(raw + 'monitor = "loss"\nmode = "min"\n')
        pose = train(self.source, self.recipe, output)
        self.assertEqual(pose.runs[-1]["best_epoch"], 1)
        self.assertFalse(pose.runs[-1]["stopped_early"])

    def test_overwrite_protects_inputs_and_existing_output_on_failure(self):
        output = self.root / "result.pt"
        output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            train(self.source, self.recipe, output)
        with patch("torch.save", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                train(self.source, self.recipe, output, overwrite=True)
        self.assertEqual(output.read_bytes(), b"existing")
        train(self.source, self.recipe, output, overwrite=True)
        for source in (output, self.recipe, self.labels):
            alias = self.root / (source.name + ".pt")
            alias.hardlink_to(source)
            with self.assertRaisesRegex(ValueError, "distinct"):
                train(output, self.recipe, alias, overwrite=True)


class RecipeTests(unittest.TestCase):
    def test_strict_options(self):
        for config in (
            {"shuffle": 1},
            {"reduce_lr_on_plateau": False},
            {"reduce_lr_on_plateau": {"factor": 1}},
            {"reduce_lr_on_plateau": {"min_lr": -1}},
            {"reduce_lr_on_plateau": {"min_delta": float("nan")}},
            {"early_stopping": {"mode": "max"}},
            {"early_stopping": {"monitor": "accuracy"}},
            {"early_stopping": {"patience": True}},
            {"early_stopping": {"restore_best_weights": 1}},
            {"early_stopping": {"unknown": True}},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                Recipe("images.h5", **config)
