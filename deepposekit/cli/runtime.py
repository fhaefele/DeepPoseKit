"""Resolve the CLI execution backend before importing either ML framework."""

from contextlib import contextmanager, ExitStack
from hashlib import sha256
from importlib.util import find_spec
import json
import os
import sys
import tomllib
from zipfile import BadZipFile, ZipFile

from deepposekit import _KERAS_BACKEND_DEFAULTED


BACKENDS = ("keras-torch", "torch", "keras-tensorflow")
DEVICES = ("auto", "cpu", "cuda")
PRECISIONS = ("default", "fp32", "tf32", "bf16")
ENGINES = ("imaug", "native", "none")


def _recipe(args):
    if not args.config.is_file():
        raise FileNotFoundError(f"Input file not found: {args.config}")
    args.config_toml = args.config.read_bytes()
    expected = os.environ.get("DPK_BENCHMARK_CONFIG_SHA256")
    if expected is not None and sha256(args.config_toml).hexdigest() != expected:
        raise ValueError("Training config changed during benchmark")
    source = tomllib.loads(args.config_toml.decode("utf-8"))
    runtime = source.get("runtime", {})
    fields = {"backend": BACKENDS, "device": DEVICES, "precision": PRECISIONS}
    if not isinstance(runtime, dict) or set(runtime) - fields.keys():
        raise ValueError("[runtime] accepts backend, device and precision")
    for key, value in runtime.items():
        if value not in fields[key]:
            raise ValueError(f"[runtime].{key} must be one of {', '.join(fields[key])}")
    augmentation = source.get("augmentation", {})
    if not isinstance(augmentation, dict):
        raise ValueError("[augmentation] must be a table")
    engine = augmentation.get("engine")
    if engine is not None and engine not in ENGINES:
        raise ValueError(f"[augmentation].engine must be one of {', '.join(ENGINES)}")
    args.augmentation_engine = args.augmentation_engine or engine
    return runtime


def _saved_backend(path):
    """Use optional, bounded metadata as a hint for portable Keras archives."""
    if path is None or path.suffix != ".keras" or not path.is_file():
        return None
    try:
        with ZipFile(path) as archive:
            if archive.getinfo("training-run.json").file_size > 1024 * 1024:
                return None
            record = json.loads(archive.read("training-run.json"))
    except (OSError, KeyError, ValueError, BadZipFile, RecursionError):
        return None
    runtime = record.get("runtime") if isinstance(record, dict) else None
    if isinstance(runtime, dict) and runtime.get("keras_backend") == "tensorflow":
        if find_spec("tensorflow") is not None:
            return "keras-tensorflow"
    return None


def resolve(args):
    """Explicit CLI options override TOML. Native files always require torch."""
    recipe = _recipe(args) if args.command == "train" else {}
    path = {
        "train": getattr(args, "init_from", None),
        "inspect": getattr(args, "input", None),
        "dataset": getattr(args, "model", None),
    }.get(args.command, getattr(args, "checkpoint", None))
    selected = args.backend or recipe.get("backend")
    if path is not None and path.suffix == ".pt":
        if selected and selected != "torch":
            raise ValueError("A .pt checkpoint requires --backend torch")
        selected = "torch"
    if not selected and args.command in ("predict", "evaluate", "dataset"):
        if (
            _KERAS_BACKEND_DEFAULTED
            and os.environ.get("KERAS_BACKEND", "torch") == "torch"
            and "keras" not in sys.modules
        ):
            selected = _saved_backend(path)
    if not selected and sys.modules.get("keras") is not None:
        selected = "keras-" + sys.modules["keras"].config.backend()
    if not selected:
        # Keep the existing environment contract for Keras-only callers.
        selected = "keras-" + os.environ.get("KERAS_BACKEND", "torch")
    if selected not in BACKENDS:
        raise ValueError(f"Unsupported backend {selected!r}. Choose one of {', '.join(BACKENDS)}")
    args.backend = selected
    args.device = args.device or recipe.get("device", "auto")
    args.precision = args.precision or recipe.get("precision", "default")
    if getattr(args, "resume", False) and (
        args.backend != "torch" or path is None or path.suffix != ".pt"
    ):
        raise ValueError("--resume requires --init-from with a native .pt checkpoint")
    if args.precision == "bf16" and (selected != "torch" or args.command != "train"):
        raise ValueError("BF16 acceleration is available for native torch training only")
    if args.command == "convert" and selected == "torch":
        raise ValueError("Legacy conversion requires a Keras backend")
    if getattr(args, "compile", False) and selected != "keras-torch":
        raise ValueError("--compile requires --backend keras-torch")


@contextmanager
def _environment(name, value):
    original = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = original


def _torch_options(args, stack):
    import torch

    native = args.backend == "torch"
    cuda = torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        raise ValueError("CUDA requested but unavailable to PyTorch")
    if native and args.device == "auto":
        args.device = "cuda" if cuda else "cpu"
    device = args.device
    if not native and device == "auto" and args.precision == "tf32" and cuda:
        import keras

        device = str(keras.ops.zeros(()).device)
    if args.precision in ("tf32", "bf16") and (not device.startswith("cuda") or not cuda):
        raise ValueError(f"{args.precision} requires CUDA")
    if args.precision in ("tf32", "fp32") and cuda:
        if args.precision == "tf32" and (
            torch.cuda.get_device_capability(device)[0] < 8
            or os.environ.get("NVIDIA_TF32_OVERRIDE") == "0"
        ):
            raise ValueError("TF32 requires an Ampere or newer GPU with TF32 enabled")
        precision = "tf32" if args.precision == "tf32" else "ieee"
        for operation in (torch.backends.cudnn.conv, torch.backends.cuda.matmul):
            stack.callback(setattr, operation, "fp32_precision", operation.fp32_precision)
            operation.fp32_precision = precision


def _tensorflow_options(args, stack):
    import tensorflow as tf

    gpus = tf.config.get_visible_devices("GPU")
    if args.device == "cuda" and not gpus:
        raise ValueError("CUDA requested but unavailable to TensorFlow")
    if args.precision in ("fp32", "tf32"):
        config = tf.config.experimental
        if args.precision == "tf32":
            details = config.get_device_details(gpus[0]) if gpus else {}
            if (
                args.device == "cpu"
                or details.get("compute_capability", (0,))[0] < 8
                or os.environ.get("NVIDIA_TF32_OVERRIDE") == "0"
                or (args.device == "auto" and "GPU:" not in tf.zeros(()).device)
            ):
                raise ValueError("TF32 requires an Ampere or newer GPU with TF32 enabled")
        stack.callback(
            config.enable_tensor_float_32_execution,
            config.tensor_float_32_execution_enabled(),
        )
        config.enable_tensor_float_32_execution(args.precision == "tf32")


@contextmanager
def execution(args, prepare_cuda=None):
    """Scope device and precision, and never switch a live Keras runtime."""
    resolve(args)
    tensorflow = args.backend == "keras-tensorflow"
    backend = "tensorflow" if tensorflow else "torch"
    keras = sys.modules.get("keras")
    with ExitStack() as stack:
        if args.backend != "torch" and keras is not None and keras.config.backend() != backend:
            raise ValueError(
                f"Keras already uses {keras.config.backend()}. "
                f"Run --backend {args.backend} in a fresh process."
            )
        if keras is None:
            stack.enter_context(_environment("KERAS_BACKEND", backend))
        if args.command == "inspect":
            yield
            return
        if tensorflow:
            if prepare_cuda is not None and args.device != "cpu":
                # A CUDA re-exec inherits this resolved KERAS_BACKEND.
                prepare_cuda()
            if find_spec("tensorflow") is None:
                raise ValueError("Install the tensorflow or tensorflow-gpu extra for keras-tensorflow")
            _tensorflow_options(args, stack)
        else:
            _torch_options(args, stack)
        if args.backend != "torch" and args.device != "auto":
            import keras

            device = args.device
            if tensorflow:
                device = "/GPU:0" if device == "cuda" else "/CPU:0"
            stack.enter_context(keras.device(device))
        yield
