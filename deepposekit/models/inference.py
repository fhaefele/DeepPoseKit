"""Fixed-batch PyTorch inference for long recordings."""

import keras
import numpy as np


def compile_prediction(pose, batch_size):
    """Compile the heatmap network once, leaving the FFT decoder on device."""
    if keras.config.backend() != "torch":
        raise ValueError("--compile requires the Keras PyTorch backend")
    import torch

    network = pose.train_model
    decoder = pose.predict_model.layers[-1]
    compiled = None

    @torch.no_grad()
    def predict(frames):
        nonlocal compiled
        # Readers can yield partial batches anywhere. Avoid recompiling for
        # each length or padding inputs to the shape of the compiled graph.
        if len(frames) != batch_size:
            return pose.predict_on_batch(frames)

        inputs = keras.ops.convert_to_tensor(
            np.ascontiguousarray(frames), dtype=pose.inputs.dtype
        )
        if compiled is None:
            # Export removes Keras Python dispatch from the compiled region.
            # Inductor can then optimize across adjacent layout conversions.
            graph = torch.export.export(
                network, (inputs,), kwargs={"training": False}, strict=False
            )
            compiled = torch.compile(graph.module(), fullgraph=True)
        heatmaps = compiled(inputs, training=False)
        if isinstance(heatmaps, (list, tuple)):
            heatmaps = heatmaps[-1]
        return keras.ops.convert_to_numpy(decoder(heatmaps))

    return predict
