from dataclasses import asdict
import json
import unittest

import numpy as np
import torch

from deepposekit.native.augmentation import Augmentation, augment, swap_indices


class NativeAugmentationTests(unittest.TestCase):
    def test_flip_swaps_landmarks_and_preserves_missing_pairs(self):
        images = np.arange(60, dtype=np.uint8).reshape(1, 4, 5, 3)
        points = np.array([[[0, 3], [4, 0], [1, 0], [np.nan, 2], [-1, -1], [-99999, -99999]]])
        x, y = augment(
            images, points, [1, 0, 3, 2, -1, -1], Augmentation(flip_probability=1),
            seed=0, device="cpu",
        )
        self.assertEqual(x.dtype, torch.uint8)
        np.testing.assert_array_equal(x.numpy(), images[:, :, ::-1])
        np.testing.assert_array_equal(
            y, [[[0, 0], [4, 3], [np.nan, 2], [3, 0], [-1, -1], [-99999, -99999]]],
        )
        np.testing.assert_array_equal(points[0, 2], [1, 0])

    def test_flip_then_rotate_and_zoom_about_non_square_image_center(self):
        images = np.zeros((1, 6, 10, 1), dtype=np.uint8)
        images[0, 2, 5] = 240
        points = np.array([[[5, 2], [0, 0], [-1, 1]]])
        x, y = augment(
            images, points, [-1] * 3, Augmentation(1, [90], [2]),
            seed=1, device="cpu",
        )
        # Relative to (4.5, 2.5), (+.5, -.5) becomes (-1, +1).
        np.testing.assert_array_equal(y, [[[3.5, 3.5], [-0.5, -6.5], [1.5, -8.5]]])
        np.testing.assert_array_equal(x[0, 3:5, 3:5, 0].numpy(), np.full((2, 2), 135))
        self.assertEqual(x.max().item(), 135)

    def test_cropped_landmarks_and_partial_missing_annotations(self):
        images = np.zeros((1, 16, 20, 1), dtype=np.uint8)
        points = np.array([[[-0.5, 10], [-99999, 2], [4, -99999], [1, np.inf]]])
        _, y = augment(
            images, points, [-1] * 4, Augmentation(1), seed=0, device="cpu"
        )
        np.testing.assert_array_equal(y, [[[19.5, 10], [-99999, 2], [4, -99999], [1, np.inf]]])

    def test_mixed_flip_identity_and_quarter_turn_at_training_resolution(self):
        images = np.zeros((3, 1024, 1024, 1), dtype=np.uint8)
        images[:, 95, 800] = 255
        points = np.tile([[[800, 95]]], (3, 1, 1))
        x, y = augment(
            images, points, [-1], Augmentation(0.5, [0, 90]), seed=33, device="cpu"
        )
        np.testing.assert_array_equal(x[0].numpy(), images[0, :, ::-1])
        np.testing.assert_array_equal(x[1].numpy(), images[1])
        np.testing.assert_array_equal(x[2].numpy(), np.rot90(images[2]))
        np.testing.assert_allclose(y, [[[223, 95]], [[800, 95]], [[95, 223]]], rtol=0, atol=1e-6)

    def test_reflection_and_singleton_height(self):
        images = np.arange(5, dtype=np.uint8).reshape(1, 1, 5, 1)
        x, y = augment(
            images, np.array([[[1, 0]]]), None, Augmentation(scales=[0.5]),
            seed=0, device="cpu",
        )
        self.assertEqual(x.flatten().tolist(), [1, 0, 2, 4, 3])
        np.testing.assert_array_equal(y, [[[1.5, 0]]])

    def test_per_example_choices_are_reproducible_and_local(self):
        images = np.tile(np.arange(7, dtype=np.uint8)[None, None, :, None], (32, 3, 1, 1))
        points = np.tile([[[1.25, 0.0]]], (32, 1, 1))

        def run(seed):
            return augment(
                images, points, [-1], Augmentation(0.5), seed=seed, device="cpu"
            )

        state = np.random.get_state()
        torch_state = torch.get_rng_state()
        x, y = run(2**32)
        again, repeated = run(2**32)
        self.assertTrue(torch.equal(x, again))
        np.testing.assert_array_equal(y, repeated)
        self.assertFalse(torch.equal(x, run(1)[0]))
        np.testing.assert_equal(state, np.random.get_state())
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        flipped = x[:, 0, 0, 0].numpy() == 6
        self.assertTrue(flipped.any() and not flipped.all())
        np.testing.assert_array_equal(x.numpy()[~flipped], images[~flipped])
        np.testing.assert_array_equal(y[:, 0, 0], np.where(flipped, 4.75, 1.25))

    def test_full_turns_preserve_the_original_batch(self):
        options = Augmentation(rotations=[0, -360, 720])
        self.assertTrue(options.is_identity)
        self.assertFalse(Augmentation(rotations=[0, 90]).is_identity)
        images = np.arange(60, dtype=np.uint8).reshape(1, 4, 5, 3)
        points = np.array([[[0.125, 3.0]]])
        x, y = augment(images, points, [-1], options, seed=3, device="cpu")
        np.testing.assert_array_equal(x.numpy(), images)
        np.testing.assert_array_equal(y, points)

    def test_invalid_swap_links(self):
        for swaps in ([0], [1, -1], [-2, 0], [2, 0], [0.5, 0]):
            with self.subTest(swaps=swaps), self.assertRaisesRegex(ValueError, "swap"):
                swap_indices(swaps, 2)

    def test_settings_round_trip_and_validation(self):
        options = Augmentation(0.3, [-45, 45], [0.5, 1.5])
        self.assertEqual(Augmentation(**json.loads(json.dumps(asdict(options)))), options)
        for field, values in (
            ("flip_probability", [-0.1, 1.1, float("nan"), True, "0.5"]),
            ("rotations", [[], "90", 0, [float("inf")], [True]]),
            ("scales", [[], [0], [-1], [float("nan")], ["1"]]),
        ):
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    Augmentation(**{field: value})
