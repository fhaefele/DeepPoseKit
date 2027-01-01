from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from deepposekit.cli import main
from deepposekit.native import NativePose


SHARED = b"""# preserve this comment
[runtime]
backend = "torch"
device = "cpu"
precision = "fp32"

[augmentation]
engine = "native"

[data]
annotations = "labels.h5"

[generator]
use_graph = false
random_seed = 3
validation_split = 0.25
shuffle = true
augmenter = [
    {name = "FlipAxis", axis = 1, p = 0.5},
    {name = "Affine", rotate = [-12, 6], scale = [0.9, 1.1], mode = "reflect"},
]

[model]
name = "StackedDenseNet"
growth_rate = 8
n_transitions = 3

[compile]
optimizer = {name = "Adam", learning_rate = 0.002}
loss = "mse"
jit_compile = false

[training]
random_seed = 17
shuffle = false
batch_size = 2
steps_per_epoch = 1
callbacks = [
    "TerminateOnNaN",
    {name = "ReduceLROnPlateau", patience = 2},
    {name = "EarlyStopping", patience = 4, restore_best_weights = true},
]

[output]
checkpoint = "result.pt"
"""


class NativeTrainingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "train.toml"
        self.config.write_bytes(SHARED)
        self.output = self.root / "result.pt"
        with h5py.File(self.root / "labels.h5", "w") as file:
            file["images"] = np.random.default_rng(42).integers(
                0, 256, (8, 32, 32, 1), dtype=np.uint8
            )
            file["annotations"] = np.tile([[[6., 7.], [9., 10.]]], (8, 1, 1))
            file["annotated"] = np.ones((8, 2), dtype=bool)
            file["skeleton"] = [[-1, 1], [0, 0]]
            file["skeleton_names"] = [b"a", b"b"]

    def invoke(self, *args, error=None):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            status = main(["train", str(self.config), *map(str, args)])
        self.stderr = err.getvalue()
        if error is not None:
            self.assertEqual(status, 1)
            self.assertIn(error, err.getvalue())
        else:
            self.assertEqual(status, 0, err.getvalue())
        return out.getvalue().strip()

    def initial_checkpoint(self):
        from deepposekit.cli.training import build_model, open_data, read_training_config
        import keras

        initial = self.root / "initial.keras"
        config = read_training_config(self.config, for_weights=True, augmentation_engine="none")
        with keras.device("cpu"), open_data(config.data) as data:
            model = build_model(config, data)
            model.save(initial)
        return initial, model.train_generator

    def test_inherit_generator_split_and_order(self):
        self.config.write_bytes(SHARED.replace(b"shuffle = true", b"shuffle = false"))
        initial, generator = self.initial_checkpoint()
        shared = b"""[data]
annotations = "labels.h5"

[training]
batch_size = 2
random_seed = 17
shuffle = false

[output]
checkpoint = "result.pt"
"""
        self.config.write_bytes(shared)
        args = ("--backend", "torch", "--device", "cpu", "--init-from")
        self.invoke(*args, initial)
        run, = NativePose.load(self.output).runs
        settings = run["settings"]
        self.assertEqual(settings["validation_split"], 0.25)
        self.assertEqual(settings["random_seed"], 3)
        self.assertFalse(settings["shuffle"])
        self.assertEqual(settings["train_index"], generator.train_index.tolist())
        self.assertEqual(settings["validation_index"], generator.val_index.tolist())
        self.assertEqual(run["steps"], generator.n_train // 2)
        self.assertEqual(settings["validation_steps"], generator.n_validation)

        # A native fine-tune can override the original Keras split and order.
        changed = self.root / "changed.pt"
        self.config.write_bytes(shared + b"""
[generator]
validation_split = 0.5
random_seed = 5
shuffle = true
""")
        self.invoke(*args, self.output, "--output", changed)
        latest = NativePose.load(changed).runs[-1]["settings"]
        self.assertEqual(latest["validation_split"], 0.5)
        self.assertEqual(latest["random_seed"], 5)
        self.assertTrue(latest["shuffle"])
        self.assertEqual(latest["steps_per_epoch"], 2)

        self.config.write_bytes(shared)
        resumed = self.root / "resumed.pt"
        self.invoke(*args, changed, "--output", resumed, "--resume")
        self.assertEqual(NativePose.load(resumed).runs[-1]["settings"], latest)

    def test_scratch_and_resume(self):
        self.assertEqual(self.invoke(), str(self.output))
        run, = NativePose.load(self.output).runs
        self.assertEqual(run["training.toml"], SHARED)
        self.assertEqual(self.stderr.count("Epoch "), 1)
        metrics = run["history"][0]
        self.assertIn(f"Epoch 1/1 - 1/1 - loss: {metrics['loss']:.6g}", self.stderr)
        self.assertIn(f"val_loss: {metrics['val_loss']:.6g} - lr: 0.002", self.stderr)
        self.assertNotIn("verbose", run["settings"])
        self.assertEqual(run["provenance"]["initialization_seed"], 17)
        settings = run["settings"]
        self.assertEqual(settings["learning_rate"], 0.002)
        self.assertEqual(settings["random_seed"], 3)
        self.assertTrue(settings["shuffle"])
        self.assertEqual(settings["early_stopping"]["patience"], 4)
        self.assertEqual(settings["reduce_lr_on_plateau"]["patience"], 2)
        self.assertEqual(settings["augmentation"]["rotations"], (12, -6))
        self.assertEqual(settings["augmentation"]["scales"], (0.9, 1.1))
        self.assertEqual(settings["augmentation"]["flip_probability"], 0.5)
        self.assertIn("val_loss", run["history"][0])

        checkpoint = self.root / "resumed.pt"
        quiet = SHARED.replace(b"[training]", b"[training]\nverbose = 0")
        self.config.write_bytes(quiet)
        self.invoke("--init-from", self.output, "--resume", "--output", checkpoint)
        self.assertNotIn("Epoch ", self.stderr)
        self.invoke("--init-from", self.output, "--resume", "--output", self.root / "loud.pt",
                    "--verbose", "2")
        self.assertIn("Epoch 2/2", self.stderr)
        self.assertEqual(self.stderr.count("Epoch "), 1)
        resumed = NativePose.load(checkpoint)
        self.assertEqual([run["steps"] for run in resumed.runs], [1, 2])
        self.assertTrue(resumed.runs[-1]["resume"])
        self.invoke("--init-from", self.output, "--overwrite", error="replace an input")
        self.config.write_bytes(SHARED.replace(b"growth_rate = 8", b"growth_rate = 9"))
        self.invoke("--init-from", self.output, "--output", self.root / "fine.pt",
                    error="growth_rate must match")
        self.assertFalse((self.root / "fine.pt").exists())

    def test_flat_recipe_and_checkpoint_without_keras(self):
        self.invoke("--augmentation-engine", "none")
        run, = NativePose.load(self.output).runs
        self.assertIs(run["settings"]["augmentation"], False)
        initial, _ = self.initial_checkpoint()
        destination = self.root / "fine.pt"
        flat = b"""annotations = "labels.h5"
steps_per_epoch = 1
validation_split = 0
verbose = 1
[augmentation]
engine = "native"
rotations = [10]
"""
        self.config.write_bytes(flat)
        process = subprocess.run(
            [sys.executable, "-c", """
import sys
sys.modules["keras"] = None
from deepposekit.cli import main
recipe, source, native, output = sys.argv[1:]
for path in (source, native):
    status = main([
        "train", recipe, "--backend", "torch", "--device", "cpu",
        "--init-from", path, "--output", output, "--overwrite",
    ])
    if status:
        sys.exit(status)
""", str(self.config), str(initial), str(self.output), str(destination)],
            check=True, capture_output=True,
        )
        self.assertEqual(process.stderr.count(b"Epoch 1/1"), 4)
        self.assertNotIn(b"val_loss", process.stderr)
        self.assertNotIn(b"Epoch ", process.stdout)
        run = NativePose.load(destination).runs[-1]
        self.assertEqual(run["training.toml"], flat)
        self.assertEqual(run["settings"]["augmentation"]["rotations"], (10,))
        self.assertEqual(run["initial_step"], 0)

    def test_unsupported_options_do_not_publish(self):
        for before, after, message in (
            (b"StackedDenseNet", b"LEAP", "StackedDenseNet"),
            (b"Adam", b"SGD", "Adam"),
            (b"[training]", b"[training]\nverbose = true", "verbose"),
            (b"mse", b"mae", "MSE"),
            (b"shuffle = false", b"shuffle = true", "[training].shuffle"),
            (b"axis = 1", b"axis = 0", "horizontal"),
            (b"reflect", b"constant", "reflect"),
            (b"FlipAxis", b"Blur", "Blur"),
            (b"TerminateOnNaN", b"BackupAndRestore", "BackupAndRestore"),
            (b"result.pt", b"result.keras", "end in .pt"),
        ):
            with self.subTest(message=message):
                self.config.write_bytes(SHARED.replace(before, after))
                self.invoke(error=message)
                self.assertFalse(self.output.exists())

        self.invoke("--resume", error="--init-from")
