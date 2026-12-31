"""Fixed-batch PyTorch inference for long recordings."""

import keras
import numpy as np


def compile_prediction(pose, batch_size):
    """Compile the heatmap network once, leaving the FFT decoder on device."""
    if keras.config.backend() != "torch":
        raise ValueError("--compile requires the Keras PyTorch backend")
    import torch

    class HeatmapHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = pose.train_model

        def forward(self, images):
            outputs = self.network(images, training=False)
            if isinstance(outputs, (list, tuple)):
                outputs = outputs[-1]
            return (outputs,)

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
            # Export already produced a complete FX graph. Compiling it
            # directly avoids tracing large generated Python functions a
            # second time through Dynamo, which can crash for deep stacks.
            graph = torch.export.export(HeatmapHead(), (inputs,), strict=False)
            # Functionalize Keras's in-place operations (e.g. BatchNorm's
            # rsqrt_) while retaining the original high-level operators.
            functional = graph.run_decompositions({})
            compiled = torch._inductor.compile(functional.module(), [inputs])
        (heatmaps,) = compiled(inputs)
        return keras.ops.convert_to_numpy(decoder(heatmaps))

    return predict
