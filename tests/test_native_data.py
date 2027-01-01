from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import torch

from deepposekit.io import DataGenerator, TrainingGenerator
from deepposekit.native.data import PoseData, _local_targets
from deepposekit.utils.keypoints import MISSING_KEYPOINT, training_confidence_maps


class NativeDataTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.path = Path(directory.name) / "labels.h5"
        with h5py.File(self.path, "w") as file:
            rows = np.arange(10, dtype=np.uint8)
            file["camera"] = np.broadcast_to(rows[:, None, None, None], (10, 32, 32, 1))
            file["annotations"] = np.tile([[[8.0, 9.0], [16.0, 17.0]]], (10, 1, 1))
            file["annotations"][2, 1] = np.nan
            file["annotations"][4, 0] = [-1., -1.]
            file["annotated"] = np.ones((10, 2), dtype=bool)
            file["annotated"][1, 0] = False
            file["skeleton"] = [[-1, 1], [0, 0]]
            file["skeleton_names"] = [b"left", b"right"]
        self.options = dict(random_seed=17, validation_split=0.25, shuffle=False)

    def generator(self, use_graph=False):
        return TrainingGenerator(
            DataGenerator(str(self.path), dataset="camera"),
            graph_scale=0.3,
            use_graph=use_graph,
            **self.options,
        )

    def native(self, config, **kwargs):
        metadata = {"train_generator_config": {"config": config}}
        return PoseData(self.path, metadata, dataset="camera", **self.options, **kwargs)

    def test_local_targets_match_full_float32_maps_including_tails(self):
        images = np.zeros((2, 128, 288, 1), dtype=np.uint8)
        shape = (64, 96)
        for dtype in (np.float32, np.float64):
            points = np.array([
                [[96, 64], [287.7, 127.9], [MISSING_KEYPOINT] * 2],
                [[-1, -1], [298.1, 21.3], [-1000, 1000]],
            ], dtype=dtype)
            for sigma in (0.25, 1.25, 2.7):
                with self.subTest(dtype=dtype, sigma=sigma):
                    expected = training_confidence_maps(
                        images, points, None, shape, False, sigma, 1, dtype=np.float32,
                    )
                    actual = _local_targets(images, points, shape, sigma)
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_array_equal(actual, expected)

    def test_fast_targets_preserve_batches_and_fall_back_for_graphs(self):
        for graph in (False, True):
            config = self.generator(graph).get_config() | {"output_sigma": 0.25}
            expected = self.native(config)
            actual = self.native(config, fast_targets=True)
            for validation in (False, True):
                for (_, y), (_, fast_y) in zip(
                    expected.batches(2, validation=validation),
                    actual.batches(2, validation=validation),
                ):
                    self.assertTrue(torch.equal(y, fast_y))

    def test_local_targets_decline_extreme_sigmas(self):
        for sigma in (0, 1e-200, 1e200, np.nan, np.inf):
            with self.subTest(sigma=sigma):
                self.assertIsNone(_local_targets(None, None, (64, 64), sigma))

    def test_seeded_split_and_full_batches_match_training_generator(self):
        for graph in (False, True):
            for shuffle in (False, True):
                with self.subTest(graph=graph, shuffle=shuffle):
                    self.options["shuffle"] = shuffle
                    generator = self.generator(graph)
                    data = self.native(generator.get_config())
                    self.assertEqual((data.n_train, data.n_validation), (7, 2))
                    self.assertEqual(data.skeleton, [[-1, 1], [0, 0]])
                    self.assertEqual(data.skeleton_names, ["left", "right"])
                    np.testing.assert_array_equal(data.train_index, generator.train_index)
                    np.testing.assert_array_equal(data.val_index, generator.val_index)
                    # Freeze the original row order independently of shared helpers.
                    orders = (
                        ([9, 0, 7, 3, 8, 2], [4, 5], [9, 6, 0, 8, 2, 7])
                        if shuffle
                        else ([0, 2, 3, 6, 7, 8], [5, 4], [0, 2, 3, 6, 7, 8])
                    )
                    for validation, rows in zip((False, True, False), orders):
                        expected = generator(batch_size=2, validation=validation)
                        actual = list(data.batches(2, validation=validation))
                        observed = torch.cat([x[:, 0, 0, 0] for x, _ in actual])
                        self.assertEqual(observed.tolist(), rows)
                        for i, (images, targets) in enumerate(actual):
                            x, y = expected[i]
                            self.assertEqual(images.dtype, torch.uint8)
                            self.assertEqual(targets.dtype, torch.float32)
                            np.testing.assert_array_equal(images.numpy(), x)
                            np.testing.assert_array_equal(targets.numpy(), y)
                            for frame, target in zip(images, targets):
                                if frame[0, 0, 0] == 4:
                                    self.assertEqual(target[..., 0].count_nonzero(), 0)
                                if frame[0, 0, 0] == 2:
                                    self.assertEqual(target[..., 1].count_nonzero(), 0)

    def test_incompatible_annotations_are_rejected_before_training(self):
        config = self.generator().get_config()
        for field, value, reason in (
            ("image_shape", (16, 16, 1), "geometry"),
            ("keypoints_shape", (3, 2), "geometry"),
            ("n_output_channels", 3, "channels"),
            ("skeleton", [[-1, -1], [0, -1]], "skeleton"),
            ("skeleton_names", ["right", "left"], "skeleton_names"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                self.native(config | {field: value})
        with h5py.File(self.path, "r+") as file:
            file["annotated"][:] = False
        with self.assertRaisesRegex(ValueError, "fully annotated"):
            self.native(config)
