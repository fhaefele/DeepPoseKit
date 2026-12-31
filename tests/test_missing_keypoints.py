import unittest

import imgaug.augmenters as iaa
import numpy as np

from deepposekit.augment import FlipAxis
from deepposekit.io import BaseGenerator, TrainingGenerator
from deepposekit.utils.keypoints import normalize_missing_keypoints


class _Annotations(BaseGenerator):
    image_shape = (16, 16, 1)
    keypoints_shape = (3, 2)
    graph = np.array([-1, 0, 0])
    swap_index = np.array([-1, 2, 1])

    def __len__(self):
        return 2

    def get_images(self, indexes):
        return np.zeros((len(indexes), *self.image_shape), dtype=np.uint8)

    def get_keypoints(self, indexes):
        return np.tile([[0.0, 8.0], [-1, -1], [1, 1]], (len(indexes), 1, 1))


class MissingKeypointTests(unittest.TestCase):
    def test_normalize_missing_pairs_without_mutating_cropped_points(self):
        points = np.array([
            [-1, -1], [np.nan, 2], [4, np.inf], [-99999, 2], [-1, 2], [-2, -3]
        ])
        original = points.copy()
        result = normalize_missing_keypoints(points)
        np.testing.assert_array_equal(points, original)
        np.testing.assert_array_equal(result[:4], -99999)
        np.testing.assert_array_equal(result[4:], points[4:])

    def test_missing_targets_and_edges_stay_empty_in_training_and_validation(self):
        training = TrainingGenerator(
            _Annotations(), validation_split=0.5, downsample_factor=0,
            augmenter=[
                FlipAxis(_Annotations.swap_index, axis=1, p=1.0),
                iaa.Affine(translate_px={"x": -15, "y": -2}),
            ],
        )
        for validation in (True, False):
            with self.subTest(validation=validation):
                _, targets = training(batch_size=1, validation=validation)[0]
                missing, visible = (1, 2) if validation else (2, 1)
                np.testing.assert_array_equal(targets[..., missing], 0)
                np.testing.assert_array_equal(targets[..., 3 + missing], 0)
                # The visible point becomes (-1, -1) after augmentation.
                self.assertGreater(targets[0, 0, 0, visible], 0)
                self.assertGreater(targets[..., 3 + visible].max(), 0)
        _, raw = training(batch_size=1, validation=True, confidence=False)[0]
        np.testing.assert_array_equal(raw[0, 1], [-1, -1])
