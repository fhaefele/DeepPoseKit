"""CLI inference and inspection with CPU StackedDenseNet checkpoints."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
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

from deepposekit.cli import main
from deepposekit.io import DataGenerator, TrainingGenerator, VideoWriter
from deepposekit.models import StackedDenseNet
from deepposekit.native import NativePose


class NativeInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import keras

        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.labels = cls.root / "annotations.h5"
        cls.frames = create_annotations(cls.labels)
        cls.source = cls.root / "model.keras"
        cls.native = cls.root / "model.pt"
        with keras.device("cpu"):
            data = TrainingGenerator(
                DataGenerator(str(cls.labels)), use_graph=False, downsample_factor=2,
                validation_split=0.25,
            )
            model = StackedDenseNet(data, growth_rate=8, n_transitions=3)
            model.save(cls.source)
        pose = NativePose.load(cls.source)
        cls.expected = pose.predict(cls.frames).numpy()
        pose.runs.append({
            "training.toml": b"# latest recipe\n",
            "settings": {"batch_size": 2},
            "runtime": {"device": "cpu"},
        })
        pose.save(cls.native)
        cls.reader = cls.root / "reader.py"
        cls.reader.write_text(
            "import h5py\n"
            "def create_reader(path, *, batch_size, argv):\n"
            "    with h5py.File(path) as f:\n"
            "        for i in range(0, len(f['images']), batch_size):\n"
            "            yield f['images'][i:i+batch_size]\n"
        )

    def invoke(self, *args, status=0):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(map(str, args)))
        self.assertEqual(code, status, err.getvalue())
        return (err if code else out).getvalue()

    def test_native_commands_without_keras(self):
        output = self.root / "predictions.npy"
        video = self.root / "recording.avi"
        video_output = self.root / "video.npy"
        writer = VideoWriter(str(video), self.frames.shape[1:3][::-1])
        try:
            writer.write_batch(np.repeat(self.frames, 3, axis=-1))
        finally:
            writer.close()
        proposals = self.root / "proposals.h5"
        partial = self.root / "partial.h5"
        partial.write_bytes(self.labels.read_bytes())
        with h5py.File(partial, "r+") as file:
            file["annotated"][0, 0] = False
        options = ["--backend", "torch", "--device", "cpu"]
        commands = [
            ["doctor", *options],
            ["predict", self.source, self.labels, output, "--custom-reader",
             self.reader, "--batch-size", "3", *options],
            ["predict", self.native, video, video_output, "--gray", "--batch-size", "3",
             "--device", "cpu"],
            ["dataset", "prelabel", partial, "--model", self.native,
             "--output", proposals, *options],
            ["evaluate", self.native, partial, "--batch-size", "2", *options],
        ]
        result = subprocess.run(
            [sys.executable, "-c", """
from contextlib import redirect_stdout
from io import StringIO
import json, sys
sys.modules["keras"] = None
sys.modules["tensorflow"] = None
from deepposekit.cli import main
for command in json.loads(sys.argv[1]):
    output = StringIO()
    with redirect_stdout(output):
        code = main(command)
    if code:
        sys.exit(code)
    print(json.dumps(output.getvalue()))
""", json.dumps(commands, default=str)],
            env=os.environ | {"OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        doctor, _, _, _, metrics = map(json.loads, result.stdout.splitlines())
        self.assertEqual(json.loads(doctor)["backend"], "torch")
        predictions = np.load(output)
        self.assertEqual(predictions.dtype, np.float32)
        np.testing.assert_allclose(predictions, self.expected, atol=0.041)
        np.testing.assert_array_equal(np.load(video_output), predictions)
        with h5py.File(proposals) as file, h5py.File(partial) as original:
            np.testing.assert_array_equal(file["annotated"], original["annotated"])
            expected = original["annotations"][:]
            actual = file["annotations"][:]
            expected[0, 0] = self.expected[0, 0, :2]
            np.testing.assert_allclose(actual, expected, atol=0.041)
        report = json.loads(metrics)
        self.assertEqual(report["frames"], 3)
        errors = np.linalg.norm(self.expected[1:, :, :2] - expected[1:], axis=-1)
        np.testing.assert_allclose(report["per_keypoint_mean_px"], errors.mean(0), atol=0.041)

    def test_inspect_latest_native_run(self):
        info = json.loads(self.invoke("inspect", self.native))
        self.assertEqual(info["model"], "StackedDenseNet")
        self.assertEqual(info["image_shape"], list(self.frames.shape[1:]))
        self.assertEqual(
            self.invoke("inspect", self.native, "--training-config"), "# latest recipe\n"
        )
        settings = json.loads(self.invoke("inspect", self.native, "--training-settings"))
        self.assertEqual(settings["settings"]["batch_size"], 2)
        self.assertEqual(settings["runtime"]["device"], "cpu")

    def test_inference_checks_names_learned_after_import(self):
        pose = NativePose.load(self.native)
        config = pose.metadata["train_generator_config"]["config"]
        config.pop("skeleton_names", None)
        pose.runs[-1]["settings"]["skeleton_names"] = ["right", "left"]
        checkpoint = self.root / "learned-names.pt"
        pose.save(checkpoint)
        output = self.root / "mismatched.h5"
        for command in (
            ["evaluate", checkpoint, self.labels],
            ["dataset", "prelabel", self.labels, "--model", checkpoint, "--output", output],
        ):
            with self.subTest(command=command):
                error = self.invoke(*command, "--device", "cpu", status=1)
                self.assertIn("skeleton_names", error)
        self.assertFalse(output.exists())

    def test_rejects_unsupported_model(self):
        import keras
        from deepposekit.models import LEAP

        checkpoint = self.root / "leap.keras"
        with keras.device("cpu"):
            data = TrainingGenerator(
                DataGenerator(str(self.labels)), use_graph=False, downsample_factor=0,
                validation_split=0.25,
            )
            LEAP(data, filters=4).save(checkpoint)
        error = self.invoke(
            "evaluate", checkpoint, self.labels, "--backend", "torch", "--device", "cpu",
            status=1,
        )
        self.assertIn("StackedDenseNet", error)

    def test_backend_errors_preserve_existing_output(self):
        output = self.root / "existing.json"
        output.write_text("unchanged")
        wrong = self.root / "wrong.h5"
        wrong.write_bytes(self.labels.read_bytes())
        with h5py.File(wrong, "r+") as file:
            file["skeleton"][1, 0] = -1
        for model, backend, extra, message in (
            (self.native, "keras-torch", [], "--backend torch"),
            (self.native, "torch", ["--compile"], "--compile"),
            (self.labels, "torch", [], ".keras"),
            (self.native, "torch", [], "skeleton"),
        ):
            with self.subTest(message=message):
                error = self.invoke(
                    "evaluate", model, wrong, "--backend", backend, "--device", "cpu",
                    "--output", output, "--overwrite", *extra, status=1,
                )
                self.assertIn(message, error)
                self.assertEqual(output.read_text(), "unchanged")
