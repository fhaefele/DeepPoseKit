import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from deepposekit.io import DataGenerator, TrainingGenerator
from deepposekit.models import StackedDenseNet
from deepposekit.native import NativePose, data, train, training
from deepposekit.native.augmentation import Augmentation

import keras


class NativeCheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source.keras"
        self.labels = self.root / "labels.h5"
        self.recipe = self.root / "recipe.toml"
        self.recipe.write_text('annotations = "labels.h5"\nvalidation_split = 0.25\n')
        self.frames = np.random.default_rng(42).integers(
            0, 256, (8, 32, 32, 1), dtype=np.uint8
        )
        with h5py.File(self.labels, "w") as f:
            f["images"] = self.frames
            f["annotations"] = np.tile([[[6., 7.], [9., 10.]]], (8, 1, 1))
            f["annotated"] = np.ones((8, 2), dtype=bool)
            f["skeleton"] = [[-1, 1], [0, 0]]
            f["skeleton_names"] = [b"a", b"b"]
        with keras.device("cpu"):
            generator = TrainingGenerator(
                DataGenerator(str(self.labels)), use_graph=False, shuffle=False,
                random_seed=1, validation_split=0.25, downsample_factor=2,
            )
            self.ref = StackedDenseNet(generator, growth_rate=8, n_transitions=3)
            self.ref._training_files = {
                "training.toml": b"# original TOML\n",
                "training-run.json": b'{"a": 1}',
                "train.py": b"raise AssertionError()",
            }
            self.ref.save(self.source)

    def test_import_and_prediction_without_keras(self):
        pose = NativePose.load(self.source)
        pose.network.train()
        actual = pose.predict(self.frames[:2])
        self.assertTrue(pose.network.training)
        with keras.device("cpu"):
            expected = self.ref.predict_on_batch(self.frames[:2])
        np.testing.assert_allclose(actual.numpy(), expected, atol=0.041)
        out = self.root / "saved.pt"
        pose.save(out)
        with self.assertRaises(FileExistsError):
            pose.save(out)
        self.recipe.write_bytes(
            self.recipe.read_bytes() + b"steps_per_epoch = 1\n[augmentation]\nflip_probability = 1\n"
        )
        subprocess.run(
            [sys.executable, "-c", """
import sys
sys.modules['keras'] = None
from deepposekit.native import NativePose, train
import torch
pose = NativePose.load(sys.argv[1])
restored = NativePose.load(sys.argv[2])
images = torch.zeros(1, 32, 32, 1)
torch.testing.assert_close(pose.predict(images), restored.predict(images))
train(sys.argv[2], sys.argv[3], sys.argv[4])
""", str(self.source), str(out), str(self.recipe), str(self.root / "train.pt")],
            env=os.environ | {"OMP_NUM_THREADS": "1"}, check=True,
        )

    def test_resume_equals_uninterrupted_and_preserves_history(self):
        first = self.root / "first.pt"
        second = self.root / "second.pt"
        original = self.recipe.read_bytes()
        pose = train(self.source, self.recipe, first)
        restored = NativePose.load(first)
        self.assertEqual(restored.original_sha256, restored.runs[0]["source_sha256"])
        self.assertEqual(restored.source_files["train.py"], b"raise AssertionError()")
        self.assertEqual(restored.source_files["training.toml"], b"# original TOML\n")
        self.assertEqual(restored.runs[0]["training.toml"], original)
        self.assertEqual(restored.runs[0]["settings"]["skeleton_names"], ["a", "b"])
        runtime = restored.runs[0]["runtime"]
        self.assertEqual(runtime["device"], "cpu")
        self.assertEqual(runtime["pytorch"], str(torch.__version__))
        self.assertNotIn("keras", runtime)
        self.assertIs(restored.runs[0]["settings"]["augmentation"], False)
        self.assertIn("val_loss", restored.runs[0]["history"][0])
        self.assertTrue(restored.optimizer_state["state"])
        torch.testing.assert_close(pose.predict(self.frames), restored.predict(self.frames))
        train(first, self.recipe, second, resume=True)
        self.recipe.write_bytes(original + b"epochs = 2\n")
        full = train(self.source, self.recipe, self.root / "full.pt")
        resumed = NativePose.load(second)
        self.assertEqual([r["steps"] for r in resumed.runs], [3, 6])
        torch.testing.assert_close(full.network.state_dict(), resumed.network.state_dict())
        self.recipe.write_bytes(original + b"random_seed = 3\n")
        with self.assertRaisesRegex(ValueError, "same data"):
            train(first, self.recipe, self.root / "wrong.pt", resume=True)

    def test_augmented_resume_continues_across_partial_epochs(self):
        recipe = self.recipe.read_bytes() + b"""steps_per_epoch = 2
random_seed = 19
[augmentation]
flip_probability = 0.5
rotations = [-20, 20]
scales = [0.8, 1.1]
"""
        first = self.root / "first.pt"
        self.recipe.write_bytes(recipe)
        with patch.object(data, "augment", wraps=data.augment) as augment:
            train(self.source, self.recipe, first)
            self.recipe.write_bytes(b"epochs = 2\n" + recipe)
            resumed = train(first, self.recipe, self.root / "second.pt", resume=True)
        self.assertEqual([c.kwargs["seed"] for c in augment.call_args_list], list(range(19, 24)))
        self.assertEqual(resumed.runs[0]["settings"]["augmentation"], {
            "flip_probability": 0.5, "rotations": (-20, 20), "scales": (0.8, 1.1),
            "algorithm_version": 1, "seed_policy": "random_seed + zero-based optimizer step",
        })
        self.recipe.write_bytes(b"epochs = 3\n" + recipe)
        full = train(self.source, self.recipe, self.root / "full.pt")
        history = [epoch for run in resumed.runs for epoch in run["history"]]
        self.assertEqual(history, full.runs[0]["history"])
        torch.testing.assert_close(
            full.network.state_dict(), resumed.network.state_dict(), rtol=0, atol=0,
        )
        torch.testing.assert_close(full.optimizer_state, resumed.optimizer_state, rtol=0, atol=0)
        self.recipe.write_bytes(recipe.replace(b"0.8", b"0.9"))
        with self.assertRaisesRegex(ValueError, "same data"):
            train(first, self.recipe, self.root / "rejected.pt", resume=True)

    def test_flip_transforms_images_and_targets_only_during_training(self):
        with h5py.File(self.labels, "r+") as file:
            file["annotations"][:, 0] = [-1, -1]
        metadata = NativePose.load(self.source).metadata
        options = dict(validation_split=0.25, random_seed=1, shuffle=False)
        flip = Augmentation(flip_probability=1)
        plain = data.PoseData(self.labels, metadata, **options)
        flipped = data.PoseData(self.labels, metadata, augmentation=flip, **options)
        torch.testing.assert_close(
            list(plain.batches(2, validation=True)), list(flipped.batches(2, validation=True))
        )
        for options_for_batch in (plain, flipped, data.PoseData(
            self.labels, metadata, augmentation=Augmentation(), **options
        )):
            _, validation = next(options_for_batch.batches(2, validation=True))
            self.assertEqual(validation[..., 0].count_nonzero(), 0)
        images, targets = next(flipped.batches(2))
        expected = torch.from_numpy(self.frames[plain.train_index[:2]]).flip(2)
        torch.testing.assert_close(images, expected)
        self.assertEqual(targets[..., 1].count_nonzero(), 0)
        # Right keypoint at (9,10) moves to channel 0 at (22,10).
        expected_maps = data.training_confidence_maps(
            expected, np.tile([[[22., 10.], [-99999., -99999.]]], (2, 1, 1)),
            plain.graph, plain.output_shape, False, plain.output_sigma, plain.graph_scale,
            dtype=np.float32,
        )
        np.testing.assert_array_equal(targets.numpy(), expected_maps)
        metadata["train_generator_config"]["config"]["use_graph"] = True
        with self.assertRaisesRegex(ValueError, "use_graph=False"):
            data.PoseData(self.labels, metadata, augmentation=flip, **options)

    def test_acceleration_is_opt_in_and_requires_cuda(self):
        raw = self.recipe.read_bytes()
        self.assertEqual(training.Recipe.from_toml(raw).acceleration, "none")
        for value in (b'true', b'"fp16"', b'1', b'[]'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "acceleration"):
                training.Recipe.from_toml(raw + b"acceleration = " + value)
        for mode in ("tf32", "bf16"):
            self.recipe.write_bytes(raw + f'acceleration = "{mode}"'.encode())
            output = self.root / "no_cuda.pt"
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "NVIDIA CUDA"):
                train(self.source, self.recipe, output)
            self.assertFalse(output.exists())

    def test_bf16_recasts_updated_weights_inside_disabled_autocast(self):
        layer = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(1)
        pose = SimpleNamespace(network=layer, device=torch.device("cpu"))
        observed = []
        layer.register_forward_hook(lambda m, args, y: observed.append(y.item()))
        optimizer = torch.optim.Adam(layer.parameters(), lr=0.1)
        # Exercise the same autocast cache on CPU without a CUDA requirement.
        autocast = torch.autocast

        def cpu_forward(device, **options):
            return autocast("cpu", **options)

        batches = [(torch.ones(1, 1, 1), torch.zeros(1, 1))] * 3
        with autocast("cpu", enabled=False), patch.object(torch, "autocast", cpu_forward):
            training._epoch(pose, batches, 3, optimizer, bf16=True)
        self.assertEqual(len(observed), 3)
        self.assertGreater(observed[0], observed[1])
        self.assertGreater(observed[1], observed[2])

    def test_unaccelerated_resume_preserves_legacy_settings(self):
        first = self.root / "first.pt"
        standard = train(self.source, self.recipe, first)
        self.assertNotIn("acceleration", standard.runs[-1]["settings"])
        self.recipe.write_bytes(self.recipe.read_bytes() + b'acceleration = "none"')
        resumed = train(first, self.recipe, self.root / "resumed.pt", resume=True)
        self.assertEqual(resumed.runs[-1]["settings"], standard.runs[-1]["settings"])
        standard.runs[-1]["settings"]["acceleration"] = "tf32"
        modified = self.root / "modified.pt"
        standard.save(modified)
        with self.assertRaisesRegex(ValueError, "same data and training settings"):
            train(modified, self.recipe, self.root / "rejected.pt", resume=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_tf32_checkpoint_and_resume(self):
        if (
            torch.version.hip is not None
            or torch.cuda.get_device_capability(0)[0] < 8
            or not torch.backends.cudnn.enabled
            or torch.backends.cudnn.conv.fp32_precision != "tf32"
            or os.environ.get("NVIDIA_TF32_OVERRIDE") == "0"
        ):
            self.skipTest("cuDNN TF32 required")
        self._check_cuda_resume("tf32")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_bf16_checkpoint_and_resume(self):
        with torch.cuda.device(0):
            if torch.version.hip is not None or not torch.cuda.is_bf16_supported(
                including_emulation=False
            ):
                self.skipTest("NVIDIA BF16 required")
        self._check_cuda_resume("bf16")

    def _check_cuda_resume(self, mode):
        raw = self.recipe.read_bytes()
        self.recipe.write_bytes(raw + f'acceleration = "{mode}"'.encode())
        first = self.root / f"{mode}.pt"
        original = training.torch_runtime("cuda:0")["tf32"]
        trained = train(self.source, self.recipe, first, device="cuda:0")
        settings = trained.runs[-1]["settings"]
        self.assertEqual(settings["acceleration"], mode)
        self.assertTrue(trained.optimizer_state["param_groups"][0]["fused"])
        self.assertEqual(settings["tf32"], original)
        restored = NativePose.load(first, device="cuda:0")
        torch.testing.assert_close(
            trained.predict(self.frames[:2]), restored.predict(self.frames[:2])
        )
        cpu = NativePose.load(first)
        self.assertTrue(torch.isfinite(cpu.predict(self.frames[:2])).all())
        original_epoch = training._epoch

        def check_start(pose, batches, count, optimizer=None, start=0, bf16=False, progress=None):
            if optimizer is not None:
                self.assertEqual(start, 3)
                # Compare the actual optimizer handed to the first resumed step,
                # including both Adam moments, before it mutates any slots.
                torch.testing.assert_close(
                    optimizer.state_dict(), trained.optimizer_state, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    pose.network.state_dict(), trained.network.state_dict(), rtol=0, atol=0
                )
            return original_epoch(pose, batches, count, optimizer, start, bf16, progress)

        with patch.object(training, "_epoch", side_effect=check_start):
            resumed = train(
                first, self.recipe, self.root / f"{mode}-resumed.pt",
                device="cuda:0", resume=True,
            )
        self.assertEqual(resumed.runs[-1]["steps"], 6)
        self.assertTrue(all(
            int(slot["step"]) == 6 for slot in resumed.optimizer_state["state"].values()
        ))
        self.assertEqual(training.torch_runtime("cuda:0")["tf32"], original)

    def test_bad_augmentation_recipe_is_rejected(self):
        base = self.recipe.read_bytes()
        for bad in (b"augmentation = true", b"[augmentation]\nunknown = 1",
                    b"[augmentation]\nrotations = 10", b"[augmentation]\nscales = [0]"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                training.Recipe.from_toml(base + bad)

    def test_partial_epochs_continue_at_next_batch_across_resume(self):
        full = train(self.source, self.recipe, self.root / "full.pt")
        self.recipe.write_bytes(self.recipe.read_bytes() + b"steps_per_epoch = 2\n")
        part = self.root / "part.pt"
        train(self.source, self.recipe, part)
        copy = self.root / "copy.h5"
        copy.write_bytes(self.labels.read_bytes())
        self.recipe.write_bytes(self.recipe.read_bytes().replace(b"labels.h5", b"copy.h5"))
        resumed = train(part, self.recipe, self.root / "resumed.pt", resume=True)
        self.assertEqual([r["steps"] for r in resumed.runs], [2, 3])
        torch.testing.assert_close(full.network.state_dict(), resumed.network.state_dict())

    def test_replacing_annotations_during_initialization_or_training_prevents_save(self):
        for stage in ("PoseData", "_epoch"):
            with self.subTest(stage=stage):
                replacement = self.root / "replacement.h5"
                replacement.write_bytes(self.labels.read_bytes())
                with h5py.File(replacement, "r+") as data:
                    data["images"][0] = 0

                original = getattr(training, stage)

                def replace_after_read(*args, **kwargs):
                    result = original(*args, **kwargs)
                    if replacement.exists():
                        replacement.replace(self.labels)
                    return result

                output = self.root / "rejected.pt"
                with patch.object(training, stage, side_effect=replace_after_read):
                    with self.assertRaisesRegex(ValueError, "Annotations changed"):
                        train(self.source, self.recipe, output)
                self.assertFalse(output.exists())

    def test_failed_step_closes_the_suspended_hdf5_reader(self):
        failed = []

        def interrupt(pose, batches, *args, **kwargs):
            next(batches)
            failed.append(batches)
            raise RuntimeError("interrupted")

        with patch.object(training, "_epoch", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                train(self.source, self.recipe, self.root / "failed.pt")
        self.assertIsNone(failed[0].gi_frame)
        self.assertFalse((self.root / "failed.pt").exists())

    def test_resume_rejects_relabeling_at_same_path(self):
        first = self.root / "first.pt"
        train(self.source, self.recipe, first)
        with h5py.File(self.labels, "r+") as data:
            data["annotations"][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, "same data"):
            train(first, self.recipe, self.root / "rejected.pt", resume=True)

    def test_native_training_retains_missing_names_for_future_fine_tuning(self):
        pose = NativePose.load(self.source)
        for group in pose.metadata.values():
            group["config"].pop("skeleton_names", None)
        legacy = self.root / "no_names.pt"
        pose.save(legacy)
        self.recipe.write_text('annotations = "labels.h5"\n')
        trained = self.root / "trained.pt"
        with self.assertWarnsRegex(UserWarning, "No validation rows"):
            result = train(legacy, self.recipe, trained)
        self.assertNotIn("val_loss", result.runs[-1]["history"][0])
        with h5py.File(self.labels, "r+") as data:
            data["skeleton_names"][:] = [b"b", b"a"]
        with self.assertRaisesRegex(ValueError, "skeleton_names"):
            train(trained, self.recipe, self.root / "rejected.pt")
