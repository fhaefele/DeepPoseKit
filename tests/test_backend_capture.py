"""Regression tests for the GPU benchmark's timing and output contracts."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from fixtures import capture_keras_backend as capture

import keras


class BackendCaptureTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.args = SimpleNamespace(
            batch_size=2,
            frames=None,
            output=Path(directory.name),
            mode="predict",
            profile=False,
        )
        self.images = np.arange(15, dtype="float32").reshape(5, 1, 3)

    def test_partial_batch_is_saved_but_excluded_from_warm_statistics(self):
        pose = SimpleNamespace(predict_on_batch=lambda frames: frames.copy())
        with patch.object(
            capture, "perf_counter", side_effect=[0, 10, 10, 11, 11, 14, 14, 30]
        ):
            summary = capture._measure(pose, self.images, self.args)
        self.assertEqual(summary["first_batch_ms"], 10000)
        self.assertEqual(summary["median_full_batch_ms"], 2000)
        self.assertEqual(summary["full_batch_fps"], 1)
        self.assertEqual(summary["total_inference_seconds"], 20)
        self.assertEqual(summary["frame_sha256"], hashlib.sha256(self.images).hexdigest())
        np.testing.assert_array_equal(
            np.load(self.args.output / "predictions.npy"), self.images
        )
        self.assertFalse((self.args.output / "heatmaps.npy").exists())

    def test_heatmap_capture_saves_last_stage_and_same_coordinates_as_predict(self):
        inputs = keras.Input(shape=(1, 3))
        last = keras.layers.Rescaling(2)(inputs)
        train = keras.Model(inputs, [inputs, last])
        predict = keras.Model(inputs, keras.layers.Rescaling(3)(last))
        pose = SimpleNamespace(inputs=inputs, train_model=train, predict_model=predict)
        self.args.mode = "heatmaps"
        capture._measure(pose, self.images, self.args)
        np.testing.assert_array_equal(
            np.load(self.args.output / "heatmaps.npy"), self.images * 2
        )
        np.testing.assert_array_equal(
            np.load(self.args.output / "predictions.npy"),
            predict.predict_on_batch(self.images),
        )

    def test_partial_run_does_not_read_past_frame_limit_or_claim_full_batches(self):
        self.args.frames = 1
        batches = []

        def predict(frames):
            batches.append(len(frames))
            return frames

        pose = SimpleNamespace(predict_on_batch=predict)
        summary = capture._measure(pose, self.images, self.args)
        self.assertEqual(batches, [1, 1])
        self.assertIsNone(summary["median_full_batch_ms"])
        self.assertIsNone(summary["full_batch_fps"])

    def test_short_run_cannot_report_compiled_full_batch_throughput(self):
        self.args.frames = 1
        self.args.mode = "compiled"
        with self.assertRaisesRegex(ValueError, "full batch"):
            capture._measure(None, self.images, self.args)
