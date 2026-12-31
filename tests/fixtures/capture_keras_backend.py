"""Measure GPU inference, saving predictions for cross-backend parity checks.

The default captures eager heatmaps and predictions together. Use --mode predict
for the CLI's predict_on_batch path, or compiled for its PyTorch --compile path.
Use tf-eager and tf-xla to force TensorFlow's prediction execution mode.
Batch timings include host transfers but exclude HDF5 reads and output writes.
"""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from deepposekit.models import load_model

import keras


def gpu(precision):
    if keras.config.backend() == "torch":
        import torch

        device = keras.ops.zeros(()).device
        if device.type != "cuda":
            raise RuntimeError(f"PyTorch CUDA is required, got {device}")
        if precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        tf32 = {
            "matmul": torch.backends.cuda.matmul.allow_tf32,
            "cudnn": torch.backends.cudnn.allow_tf32,
        }
        return torch.no_grad(), torch.cuda.get_device_name(device), "cuda", tf32

    import tensorflow as tf

    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("A TensorFlow GPU is required for this experiment")
    if precision == "fp32":
        tf.config.experimental.enable_tensor_float_32_execution(False)
    tf32 = tf.config.experimental.tensor_float_32_execution_enabled()
    name = tf.config.experimental.get_device_details(devices[0]).get("device_name")
    return tf.device("/GPU:0"), name, "GPU", tf32


def _outputs(pose, inputs):
    maps = pose.train_model(inputs, training=False)
    if isinstance(maps, (list, tuple)):
        maps = maps[-1]
    return maps, pose.predict_model.layers[-1](maps)


def _predictor(pose, mode, batch_size):
    if mode == "heatmaps":
        model = keras.Model(pose.inputs, _outputs(pose, pose.inputs))

        def predict(frames):
            maps, points = model(frames, training=False)
            return {
                "heatmaps": keras.ops.convert_to_numpy(maps),
                "predictions": keras.ops.convert_to_numpy(points),
            }

        return predict

    if mode == "compiled":
        from deepposekit.models.inference import compile_prediction

        predict_batch = compile_prediction(pose, batch_size)
    else:
        if mode in {"tf-eager", "tf-xla"}:
            pose.predict_model.run_eagerly = mode == "tf-eager"
            pose.predict_model.jit_compile = mode == "tf-xla"
            if mode == "tf-xla" and not pose.predict_model.jit_compile:
                raise RuntimeError("Keras disabled XLA for this model")
        predict_batch = pose.predict_on_batch
    return lambda frames: {"predictions": predict_batch(frames)}


def _measure(pose, images, args):
    count = min(args.frames or len(images), len(images))
    if not count:
        raise ValueError("The annotation file contains no images")
    if count < args.batch_size and args.mode == "compiled":
        raise ValueError("Compiled timing requires at least one full batch")
    first = images[: min(count, args.batch_size)]
    started = perf_counter()
    predict = _predictor(pose, args.mode, args.batch_size)
    warmup = predict(first)
    cold = perf_counter() - started
    destinations = {
        name: np.lib.format.open_memmap(
            args.output / f"{name}.npy",
            mode="w+",
            dtype=value.dtype,
            shape=(count, *value.shape[1:]),
        )
        for name, value in warmup.items()
    }
    latencies = []
    frame_digest = hashlib.sha256()
    for start in range(0, count, args.batch_size):
        stop = min(start + args.batch_size, count)
        frames = images[start:stop]
        started = perf_counter()
        values = predict(frames)
        latencies.append(perf_counter() - started)
        frame_digest.update(frames)
        for name, output in values.items():
            target = destinations[name][start:stop]
            if output.shape != target.shape or not np.isfinite(output).all():
                raise RuntimeError(f"Invalid {name} at frames {start}:{stop}")
            target[:] = output

    for destination in destinations.values():
        destination.flush()
    if args.profile:
        import torch

        with torch.profiler.profile(record_shapes=True) as profile:
            predict(first)
        profile.export_chrome_trace(str(args.output / "trace.json"))

    full = latencies[: count // args.batch_size]
    return {
        "frames": count,
        "frame_sha256": frame_digest.hexdigest(),
        "image_shape": images.shape[1:],
        "image_dtype": str(images.dtype),
        "batch_size": args.batch_size,
        "mode": args.mode,
        "first_batch_ms": 1000 * cold,
        "median_full_batch_ms": 1000 * float(np.median(full)) if full else None,
        "full_batch_fps": len(full) * args.batch_size / sum(full) if full else None,
        "total_inference_seconds": sum(latencies),
    }


def capture(args):
    backend = keras.config.backend()
    context, device, device_token, tf32 = gpu(args.precision)
    with args.checkpoint.open("rb") as file:
        checkpoint_digest = hashlib.file_digest(file, "sha256").hexdigest()
    args.output.mkdir()
    with context, h5py.File(args.annotations, "r") as annotations:
        images = annotations["images"]
        pose = load_model(args.checkpoint, compile=False)
        summary = _measure(pose, images, args)
        # predict_on_batch returns NumPy, so inspect device placement separately.
        probe = images[: min(summary["frames"], args.batch_size)]
        devices = [str(value.device) for value in _outputs(pose, probe)]
        if any(device_token not in placement for placement in devices):
            raise RuntimeError(f"Model outputs did not stay on the GPU: {devices}")

    summary.update(
        checkpoint_sha256=checkpoint_digest,
        backend=backend,
        backend_version=version(backend),
        keras=keras.__version__,
        gpu=device,
        eager_probe_devices=devices,
        precision=args.precision,
        tf32=tf32,
        tensorflow_loaded="tensorflow" in sys.modules,
    )
    if backend == "tensorflow":
        summary["xla"] = args.mode != "heatmaps" and pose.predict_model.jit_compile
    (args.output / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--frames", type=int)
    parser.add_argument(
        "--precision", choices=("fp32", "default"), default="fp32",
        help="Disable TF32 for parity (fp32) or use the CLI runtime defaults.",
    )
    parser.add_argument(
        "--mode",
        choices=("heatmaps", "predict", "compiled", "tf-eager", "tf-xla"),
        default="heatmaps",
    )
    parser.add_argument(
        "--profile", action="store_true", help="Trace an extra PyTorch batch after timing."
    )
    args = parser.parse_args()
    if args.batch_size < 1 or (args.frames is not None and args.frames < 1):
        parser.error("batch size and frame limit must be positive")
    backend = keras.config.backend()
    if backend not in {"torch", "tensorflow"}:
        parser.error("Use KERAS_BACKEND=torch or tensorflow")
    if args.mode.startswith("tf-") and backend != "tensorflow":
        parser.error(f"{args.mode} requires KERAS_BACKEND=tensorflow")
    if (args.mode == "compiled" or args.profile) and backend != "torch":
        parser.error("--mode compiled and --profile require KERAS_BACKEND=torch")
    capture(args)


if __name__ == "__main__":
    main()
