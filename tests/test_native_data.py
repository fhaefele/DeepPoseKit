from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import torch

from deepposekit.io import DataGenerator, TrainingGenerator
from deepposekit.native.data import PoseData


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

    def native(self, config):
        metadata = {"train_generator_config": {"config": config}}
        return PoseData(self.path, metadata, dataset="camera", **self.options)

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
