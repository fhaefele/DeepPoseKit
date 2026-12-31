import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from backbone_test_utils import BackboneWorkflowMixin
from fixtures.backbone_reference import create_annotations

from deepposekit.io import DataGenerator, TrainingGenerator
from deepposekit.models import LEAP, load_model

import keras


class LEAPWorkflowTest(BackboneWorkflowMixin, unittest.TestCase):
    backbone_name = "LEAP"

    def _check_bicubic(self, model):
        layers = [
            layer
            for layer in model.train_model.layers
            if isinstance(layer, keras.layers.UpSampling2D)
        ]
        self.assertEqual(len(layers), 2)
        ramp = np.arange(16, dtype="float32").reshape(1, 4, 4, 1)
        # tf.image.resize(ramp, (8, 8), method="bicubic"), TensorFlow 2.2.3.
        diagonal = [
            -0.44117653, 0.8394161, 3.5496187, 6.25, 8.75, 11.450382, 14.160584, 15.441179
        ]
        for layer in layers:
            actual = keras.ops.convert_to_numpy(layer(ramp))[0, :, :, 0]
            np.testing.assert_allclose(actual.diagonal(), diagonal, rtol=0, atol=5e-6)

    def test_bicubic_upsampling_and_stock_checkpoint_migration(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations = root / "annotations.h5"
            frames = create_annotations(annotations)
            training = TrainingGenerator(
                DataGenerator(str(annotations)), downsample_factor=0, use_graph=False
            )
            options = dict(filters=4, upsampling=True, interpolation="bicubic")
            model = LEAP(training, **options)
            self._check_bicubic(model)
            path = root / "bicubic.keras"
            model.save(path)
            self._check_bicubic(load_model(path, compile=False))

            # Recreate the stock Keras graph written before the backend switch.
            with patch(
                "deepposekit.models.LEAP.BicubicUpSampling2D", keras.layers.UpSampling2D
            ):
                stock = LEAP(training, **options)
            stock.compile(optimizer="adam", loss="mse")
            stock.fit(batch_size=2, epochs=1, steps_per_epoch=1, verbose=0)
            stock.save(root / "stock.keras")
            stock.save(root / "stock.h5")
            restored = load_model(root / "stock.keras", generator=training)
            model.train_model.set_weights(stock.train_model.get_weights())
            expected = model.predict_on_batch(frames)
            for loaded in (restored, load_model(root / "stock.h5", compile=False)):
                self._check_bicubic(loaded)
                np.testing.assert_allclose(loaded.predict_on_batch(frames), expected)
            for original, loaded in zip(
                stock.train_model.optimizer.variables,
                restored.train_model.optimizer.variables,
                strict=True,
            ):
                np.testing.assert_array_equal(original.numpy(), loaded.numpy())
            restored.fit(batch_size=2, epochs=1, steps_per_epoch=1, verbose=0)
            self.assertEqual(int(restored.train_model.optimizer.iterations.numpy()), 2)

    def test_transposed_convolution_and_callable_activation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            annotations = root / "annotations.h5"
            frames = create_annotations(annotations)
            training = TrainingGenerator(
                DataGenerator(str(annotations)), downsample_factor=0, use_graph=False
            )
            model = LEAP(
                training, filters=8, activation=keras.activations.selu, batchnorm=True
            )
            layers = model.train_model.layers
            self.assertEqual(
                sum(
                    isinstance(layer, keras.layers.Conv2DTranspose) for layer in layers
                ),
                2,
            )
            self.assertFalse(
                any(
                    isinstance(layer, keras.layers.BatchNormalization)
                    for layer in layers
                )
            )
            outputs = model.predict(frames, batch_size=1, verbose=0)
            self.assertEqual(outputs.shape, (4, 2, 3))
            self.assertTrue(np.isfinite(outputs).all())
            checkpoint = root / "transposed.keras"
            model.save(checkpoint)
            np.testing.assert_allclose(
                load_model(checkpoint, compile=False).predict(
                    frames, batch_size=1, verbose=0
                ),
                outputs,
            )
