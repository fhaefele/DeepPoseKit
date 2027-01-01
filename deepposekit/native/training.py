"""Ordered StackedDenseNet training from a shared checkpoint."""

from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass
import hashlib
from itertools import islice
from math import isfinite, sqrt
import os
from pathlib import Path
import tomllib
import warnings

import torch

from deepposekit._runtime import torch_runtime

from .augmentation import Augmentation
from .checkpoint import NativePose
from .data import PoseData
from .model import fast_batch_norm


@dataclass(frozen=True)
class Recipe:
    """Native TOML recipe. Model and heatmap settings come from the checkpoint."""

    annotations: str
    dataset: str = "images"
    validation_split: float = 0.1
    random_seed: int = 1
    batch_size: int = 2
    validation_batch_size: int = 2
    epochs: int = 1
    steps_per_epoch: int | None = None
    learning_rate: float = 0.0001
    augmentation: Augmentation | None = None
    acceleration: str = "none"

    @classmethod
    def from_toml(cls, raw):
        config = tomllib.loads(raw.decode("utf-8"))
        if "augmentation" in config:
            if not isinstance(config["augmentation"], dict):
                raise ValueError("augmentation must be a TOML table")
            try:
                config["augmentation"] = Augmentation(**config["augmentation"])
            except TypeError as error:
                raise ValueError(f"Invalid augmentation settings: {error}") from error
        return cls(**config)

    def __post_init__(self):
        if self.acceleration not in ("none", "tf32", "bf16"):
            raise ValueError("acceleration must be 'none', 'tf32' or 'bf16'")
        for name in ("annotations", "dataset"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("batch_size", "validation_batch_size", "epochs", "steps_per_epoch"):
            value = getattr(self, name)
            if name == "steps_per_epoch" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.random_seed) is not int or not 0 <= self.random_seed < 2**32:
            raise ValueError("Invalid random_seed")
        for value in (self.learning_rate, self.validation_split):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("Expected a finite learning rate and validation split")
        if self.learning_rate <= 0 or not 0 <= self.validation_split < 1:
            raise ValueError("Invalid learning rate or validation split")


def _check_acceleration(mode, device):
    if mode == "none":
        return
    if device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("Native acceleration requires NVIDIA CUDA")
    if torch.is_autocast_enabled("cuda"):
        raise ValueError("Start accelerated training outside an autocast context")
    with torch.cuda.device(device):
        if mode == "bf16":
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("GPU lacks hardware support for BF16")
        elif (
            torch.cuda.get_device_capability()[0] < 8
            or torch.backends.cudnn.conv.fp32_precision != "tf32"
            or not torch.backends.cudnn.enabled
            or os.environ.get("NVIDIA_TF32_OVERRIDE") == "0"
        ):
            # Precision flags affect other threads. Leave them to the application.
            raise ValueError("TF32 requires an Ampere or newer GPU and cuDNN TF32 enabled")


def _epoch(pose, batches, count, optimizer=None, start=0, bf16=False):
    training = optimizer is not None
    pose.network.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for step, (images, targets) in enumerate(islice(batches, count), start + 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            targets = targets.to(pose.device)
            # An outer (even disabled) autocast scope can keep cached weights
            # alive across Adam updates. Never reuse those casts in training.
            precision = (
                torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
                if bf16 else nullcontext()
            )
            with precision:
                outputs = pose.network(images.to(pose.device))
            if any(y.shape != targets.shape for y in outputs):
                raise ValueError("Model outputs and confidence map shapes disagree")
            loss = sum(torch.nn.functional.mse_loss(y.float(), targets) for y in outputs)
            value = loss.item()
            if not isfinite(value):
                raise ValueError("Nonfinite StackedDenseNet loss")
            if training:
                loss.backward()
                # Keras adds epsilon before Adam's second-moment bias correction.
                group = optimizer.param_groups[0]
                group["eps"] = 1e-7 / sqrt(1 - group["betas"][1] ** step)
                optimizer.step()
            total += value
    return total / count


def train(checkpoint, recipe, output, *, device="cpu", resume=False):
    """Fine-tune a .keras or .pt file. Resume continues Adam at an epoch boundary.

    The optional TOML field acceleration selects BF16 autocast ("bf16") or
    uses the caller's enabled cuDNN TF32 mode ("tf32") on NVIDIA CUDA.
    The default ("none") preserves the original implementation and precision.
    """
    recipe = Path(recipe)
    output = Path(output)
    if output.suffix != ".pt" or not output.parent.is_dir():
        raise ValueError("Expected a .pt output in an existing directory")
    if output.exists():
        raise FileExistsError(output)
    raw = recipe.read_bytes()
    options = Recipe.from_toml(raw)
    path = (recipe.parent / options.annotations).resolve()
    pose = NativePose.load(checkpoint, device=device)
    _check_acceleration(options.acceleration, pose.device)
    accelerated = options.acceleration != "none"
    # An older .keras file can lack names learned on the first native run.
    # Retain those constraints even for a fresh optimizer on new annotations.
    generator = pose.metadata["train_generator_config"]
    config = generator["config"].copy()
    for previous in pose.runs:
        for key in ("skeleton", "skeleton_names"):
            value = previous["settings"][key]
            if value is not None:
                config.setdefault(key, value)
    metadata = pose.metadata | {"train_generator_config": generator | {"config": config}}
    # Pin the same file for the digest, split, and every training and validation
    # pass. Reopening its pathname could silently switch datasets between epochs.
    with path.open("rb") as stream:
        initial = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        data = PoseData(
            stream, metadata, dataset=options.dataset, shuffle=False,
            random_seed=options.random_seed, validation_split=options.validation_split,
            augmentation=options.augmentation, device=pose.device, fast_targets=accelerated,
        )
        _check_annotations(path, initial)
        with fast_batch_norm(pose.network) if accelerated else nullcontext():
            _fit(pose, data, path, digest, options, raw, resume)
        _check_annotations(path, initial)
    pose.save(output)
    return pose


def _check_annotations(path, initial):
    current = path.stat()
    if (
        not os.path.samestat(initial, current)
        or initial.st_size != current.st_size
        or initial.st_mtime_ns != current.st_mtime_ns
        or initial.st_ctime_ns != current.st_ctime_ns
    ):
        raise ValueError("Annotations changed during training")


def _fit(pose, data, path, digest, options, raw, resume):
    available = data.n_train // options.batch_size
    steps = options.steps_per_epoch or available
    validation = data.n_validation // options.validation_batch_size
    if not 0 < steps <= available:
        raise ValueError("Requested training steps exceed the available full batches")
    if data.n_validation and not validation:
        raise ValueError("Validation split has no complete validation batch")
    if options.validation_split and not data.n_validation:
        warnings.warn("No validation rows, skipping validation", stacklevel=3)
    settings = asdict(options) | {
        "annotations_sha256": digest,
        "annotations": str(path), "steps_per_epoch": steps, "validation_steps": validation,
        "optimizer": "Adam", "betas": [0.9, 0.999], "epsilon": 1e-7,
        "loss": "sum_of_head_mse", "shuffle": False,
        "train_index": data.train_index.tolist(), "validation_index": data.val_index.tolist(),
        "skeleton": data.skeleton, "skeleton_names": data.skeleton_names,
    }
    if options.augmentation is None:
        # Keep the original settings format for unaugmented native checkpoints.
        settings["augmentation"] = False
    else:
        settings["augmentation"]["algorithm_version"] = 1
        settings["augmentation"]["seed_policy"] = "random_seed + zero-based optimizer step"
    runtime = torch_runtime(pose.device)
    accelerated = options.acceleration != "none"
    bf16 = options.acceleration == "bf16"
    if accelerated:
        settings["tf32"] = runtime["tf32"]
        settings["fused_adam"] = True
    else:
        # Keep settings compatible with checkpoints created before acceleration.
        settings.pop("acceleration")
    optimizer = torch.optim.Adam(
        pose.network.parameters(), lr=options.learning_rate, fused=True if accelerated else None
    )
    step = 0
    if resume:
        if not pose.runs or pose.optimizer_state is None:
            raise ValueError("Resume requires a previously trained native checkpoint")
        previous = pose.runs[-1]
        # A relocated, byte-identical HDF5 is the same training input.
        relocated = {"epochs": options.epochs, "annotations": str(path)}
        if previous["settings"] | relocated != settings:
            raise ValueError("Resume requires the same data and training settings")
        optimizer.load_state_dict(pose.optimizer_state)
        step = previous["steps"]
    run = {
        "training.toml": raw, "settings": settings, "source_sha256": pose.source_sha256,
        "resume": resume, "initial_step": step, "history": [],
        "runtime": runtime,
        "missing_keypoints": "nonfinite, -99999 or (-1, -1) before transforms",
    }
    for _ in range(options.epochs):
        # Keras retains the ordered iterator across partial epochs and ends
        # the last epoch early when the input is exhausted.
        cursor = step % available
        count = min(steps, available - cursor)
        # Close HDF5 before its backing stream, even if a failed step leaves
        # the suspended generator referenced by a traceback.
        with closing(
            data.batches(options.batch_size, start_batch=cursor, start_step=step)
        ) as batches:
            loss = _epoch(pose, batches, count, optimizer, step, bf16)
            metrics = {"loss": loss, "steps": count}
        step += count
        if validation:
            with closing(data.batches(options.validation_batch_size, validation=True)) as batches:
                metrics["val_loss"] = _epoch(pose, batches, validation, None, 0, bf16)
        run["history"].append(metrics)
    # A finite last loss does not guarantee a finite final update, particularly
    # without validation. Check the model and all Adam slots before publishing.
    tensors = list(pose.network.state_dict().values())
    for slots in optimizer.state.values():
        tensors.extend((slots["exp_avg"], slots["exp_avg_sq"]))
    if not torch.stack([torch.isfinite(t).all() for t in tensors]).all():
        raise ValueError("Nonfinite native model or optimizer state")
    run["steps"] = step
    pose.runs.append(run)
    pose.optimizer_state = optimizer.state_dict()
    pose.network.eval()
