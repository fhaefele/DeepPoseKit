"""StackedDenseNet training from a shared checkpoint."""

from contextlib import ExitStack, closing, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
from itertools import islice
from math import isfinite, sqrt
import os
from pathlib import Path
import sys
from time import monotonic
import tomllib
import warnings

import torch

from deepposekit._runtime import torch_runtime

from .augmentation import Augmentation
from .checkpoint import NativePose
from .data import PoseData
from .model import fast_batch_norm


def _schedule_options(name, values):
    reduce = name == "reduce_lr_on_plateau"
    defaults = {"monitor": "val_loss", "mode": "auto"}
    if reduce:
        defaults.update(factor=0.1, patience=10, min_delta=1e-4, min_lr=0.0)
    else:
        defaults.update(patience=0, min_delta=0.0, restore_best_weights=False)
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be a TOML table")
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown {name} settings: {sorted(unknown)}")
    options = defaults | values
    if options["monitor"] not in ("loss", "val_loss") or options["mode"] not in ("min", "auto"):
        raise ValueError(f"{name} supports loss or val_loss in min or auto mode")
    if type(options["patience"]) is not int or options["patience"] < 0:
        raise ValueError(f"{name}.patience must be a nonnegative integer")
    for key in ("min_delta", "min_lr", "factor"):
        if key in options:
            value = options[key]
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{name}.{key} must be finite and nonnegative")
    if reduce and not 0 < options["factor"] < 1:
        raise ValueError(f"{name}.factor must be between 0 and 1 (exclusive)")
    if not reduce and type(options["restore_best_weights"]) is not bool:
        raise ValueError(f"{name}.restore_best_weights must be a boolean")
    return options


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

    shuffle: bool = False
    reduce_lr_on_plateau: dict | None = None
    early_stopping: dict | None = None

    @classmethod
    def from_toml(cls, raw):
        return cls.from_dict(tomllib.loads(raw.decode("utf-8")))

    @classmethod
    def from_dict(cls, config):
        config = config.copy()
        if "augmentation" in config:
            if not isinstance(config["augmentation"], dict):
                raise ValueError("augmentation must be a TOML table")
            try:
                config["augmentation"] = Augmentation(**config["augmentation"])
            except TypeError as error:
                raise ValueError(f"Invalid augmentation settings: {error}") from error
        return cls(**config)

    def __post_init__(self):
        if type(self.shuffle) is not bool:
            raise ValueError("shuffle must be a boolean")
        for name in ("reduce_lr_on_plateau", "early_stopping"):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, _schedule_options(name, values))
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


class _Progress:
    """Report running and final epoch metrics without touching device tensors."""

    def __init__(self, verbose):
        self.stream = sys.stderr
        if verbose == "auto":
            verbose = 1 if self.stream.isatty() else 2
        if type(verbose) is not int or verbose not in (0, 1, 2):
            raise ValueError("verbose must be 0, 1, 2 or 'auto'")
        self.verbose = verbose

    def begin(self, epoch, epochs, steps, lr):
        self.label = f"Epoch {epoch}/{epochs}"
        self.steps = steps
        self.lr = lr
        self.started = monotonic()
        self.last = None

    def batch(self, step, loss):
        now = monotonic()
        if self.last is not None and now - self.last < 0.2:
            return
        self.last = now
        print(
            f"{self.label} - {step}/{self.steps} - loss: {loss:.6g}",
            end="\r" if self.stream.isatty() else "\n", file=self.stream, flush=True,
        )

    def finish(self, metrics, stopped):
        message = f"{self.label} - {self.steps}/{self.steps} - loss: {metrics['loss']:.6g}"
        if "val_loss" in metrics:
            message += f" - val_loss: {metrics['val_loss']:.6g}"
        message += f" - lr: {self.lr:.6g} - {monotonic() - self.started:.2f}s"
        if "best_epoch" in metrics:
            message += f" - best_epoch: {metrics['best_epoch']}"
        if stopped:
            message += " - early stopping"
        print(message, file=self.stream, flush=True)


def _epoch(pose, batches, count, optimizer=None, start=0, bf16=False, progress=None):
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
            if progress is not None:
                progress.batch(step - start, total / (step - start))
    return total / count


def _check_output(output, inputs, overwrite):
    if output.exists() or output.is_symlink():
        if not overwrite:
            raise FileExistsError(output)
        if not output.is_file() or any(output.samefile(path) for path in inputs):
            raise ValueError(f"Output must be a file distinct from training inputs: {output}")


def train(
    checkpoint, recipe, output, *, device="cpu", resume=False, overwrite=False,
    pose=None, options=None, provenance=None, verbose=0,
):
    """Fine-tune a .keras or .pt file. Resume continues Adam at an epoch boundary.

    Each invocation requests additional epochs. With restore_best_weights,
    the published model and Adam slots come from the best epoch. Resume uses
    the final epoch instead and cannot continue after early stopping.
    The CLI can pass a loaded pose and options=(raw_recipe_bytes, Recipe).

    Progress goes to stderr. Set verbose to 0 for silence, 1 for live batches,
    2 for epoch summaries, or "auto" for live batches only on a terminal.

    The optional TOML field acceleration selects BF16 autocast ("bf16") or
    uses the caller's enabled cuDNN TF32 mode ("tf32") on NVIDIA CUDA.
    The default ("none") preserves the original implementation and precision.
    """
    progress = _Progress(verbose)
    recipe = Path(recipe)
    output = Path(output)
    if output.suffix != ".pt" or not output.parent.is_dir():
        raise ValueError("Expected a .pt output in an existing directory")
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be a boolean")
    if options is None:
        raw = recipe.read_bytes()
        options = Recipe.from_toml(raw)
    else:
        raw, options = options
    path = (recipe.parent / options.annotations).resolve()
    inputs = [item for item in (checkpoint, recipe, path) if item is not None]
    _check_output(output, inputs, overwrite)
    if pose is None:
        pose = NativePose.load(checkpoint, device=device)
    _check_acceleration(options.acceleration, pose.device)
    accelerated = options.acceleration != "none"
    generator = pose.metadata["train_generator_config"] | {"config": pose.generator_config()}
    metadata = pose.metadata | {"train_generator_config": generator}
    # Pin the same file for the digest, split, and every training and validation
    # pass. Reopening its pathname could silently switch datasets between epochs.
    with path.open("rb") as stream:
        initial = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        data = PoseData(
            stream, metadata, dataset=options.dataset, shuffle=options.shuffle,
            random_seed=options.random_seed, validation_split=options.validation_split,
            augmentation=options.augmentation, device=pose.device, fast_targets=accelerated,
        )
        _check_annotations(path, initial)
        with fast_batch_norm(pose.network) if accelerated else nullcontext():
            _fit(pose, data, path, digest, options, raw, resume, progress)
        _check_annotations(path, initial)
    _check_output(output, inputs, overwrite)
    if provenance is not None:
        pose.runs[-1]["provenance"] = provenance
    pose.save(output, overwrite=overwrite)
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


def _snapshot(pose, optimizer):
    """Keep the saved model and matching optimizer independent of later updates."""
    return deepcopy((pose.network.state_dict(), optimizer.state_dict()))


def _check_finite(pose, optimizer):
    # A finite last loss does not guarantee a finite final update.
    tensors = list(pose.network.state_dict().values())
    for slots in optimizer.state.values():
        tensors.extend((slots["exp_avg"], slots["exp_avg_sq"]))
    if not torch.stack([torch.isfinite(t).all() for t in tensors]).all():
        raise ValueError("Nonfinite native model or optimizer state")


class _Schedule:
    def __init__(self, options):
        self.reduce = options.reduce_lr_on_plateau
        self.stop = options.early_stopping
        self.restore = self.stop and self.stop["restore_best_weights"]
        self.best = None
        self.state = {}

    def resume(self, previous, pose, optimizer):
        if previous.get("stopped_early"):
            raise ValueError("Cannot resume after early stopping. Start a new training run.")
        if self.reduce or self.stop:
            self.state = deepcopy(previous["schedule"])
        if self.restore:
            self.best = _snapshot(pose, optimizer)
            if previous["best_epoch"] != previous["epochs"]:
                # Keep only the latest continuation in the checkpoint.
                weights, slots = previous.pop("continuation")
                pose.network.load_state_dict(weights)
                optimizer.load_state_dict(slots)

    def _improved(self, name, config, metrics, epoch):
        state = self.state.setdefault(name, {"best": float("inf"), "wait": 0})
        value = metrics[config["monitor"]]
        if value < state["best"] - config["min_delta"]:
            state.update(best=value, best_epoch=epoch, wait=0)
            return True
        state["wait"] += 1
        return False

    def update(self, run, metrics, pose, optimizer):
        if not (self.reduce or self.stop):
            return
        group = optimizer.param_groups[0]
        lr = group["lr"]
        epoch = run["epochs"]
        if self.reduce and not self._improved("reduce_lr_on_plateau", self.reduce, metrics, epoch):
            state = self.state["reduce_lr_on_plateau"]
            floor = self.reduce["min_lr"]
            if state["wait"] >= self.reduce["patience"] and lr > floor:
                group["lr"] = max(floor, lr * self.reduce["factor"])
                state["wait"] = 0
        metrics.update(lr=lr, next_lr=group["lr"])
        if self.stop:
            improved = self._improved("early_stopping", self.stop, metrics, epoch)
            state = self.state["early_stopping"]
            if improved and self.restore:
                _check_finite(pose, optimizer)
                self.best = _snapshot(pose, optimizer)
            run["best_epoch"] = state["best_epoch"]
            run["stopped_early"] = not improved and state["wait"] >= self.stop["patience"]
            metrics.update(best_epoch=state["best_epoch"], wait=state["wait"])

    def finish(self, run, pose, optimizer):
        if self.state:
            run["schedule"] = self.state
        if self.restore and run["best_epoch"] != run["epochs"]:
            if not run["stopped_early"]:
                run["continuation"] = _snapshot(pose, optimizer)
            weights, slots = self.best
            pose.network.load_state_dict(weights)
            optimizer.load_state_dict(slots)


def _fit(pose, data, path, digest, options, raw, resume, progress):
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
        "loss": "sum_of_head_mse",
        "train_index": data.train_index.tolist(), "validation_index": data.val_index.tolist(),
        "skeleton": data.skeleton, "skeleton_names": data.skeleton_names,
    }
    for key in ("reduce_lr_on_plateau", "early_stopping"):
        if settings[key] is None:
            del settings[key]  # Match legacy checkpoint settings.
        elif settings[key]["monitor"] == "val_loss" and not validation:
            raise ValueError(f"{key} requires validation data to monitor val_loss")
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
    schedule = _Schedule(options)
    step = 0
    if resume:
        if not pose.runs or pose.optimizer_state is None:
            raise ValueError("Resume requires a previously trained native checkpoint")
        previous = pose.runs[-1]
        # A relocated, byte-identical HDF5 is the same training input.
        relocated = {"epochs": options.epochs, "annotations": str(path)}
        # Unaccelerated runs still inherit the runtime's TF32 policy.
        if previous["runtime"].get("tf32") != runtime.get("tf32"):
            raise ValueError("Resume requires the same TF32 settings")
        if previous["settings"] | relocated != settings:
            raise ValueError("Resume requires the same data and training settings")
        optimizer.load_state_dict(pose.optimizer_state)
        schedule.resume(previous, pose, optimizer)
        step = previous["steps"]
    run = {
        "training.toml": raw, "settings": settings, "source_sha256": pose.source_sha256,
        "resume": resume, "initial_step": step, "history": [],
        "runtime": runtime,
        "missing_keypoints": "nonfinite, -99999 or (-1, -1) before transforms",
    }
    # PoseData draws one permutation pair per iterator, including validation.
    # Replay completed passes without rereading images. If resuming midway
    # through a pass, recreate its training order before replaying validation.
    passes, cursor = divmod(step, available)
    epochs_per_pass = (available + steps - 1) // steps
    completed = passes * epochs_per_pass
    partial = (cursor + steps - 1) // steps
    run.update(epochs=completed + partial, stopped_early=False)
    if options.shuffle:
        for _ in range(passes + (completed if validation else 0)):
            data._order()
    with ExitStack() as stack:
        batches = None
        epochs = run["epochs"] + options.epochs
        for epoch in range(run["epochs"] + 1, epochs + 1):
            # Keep the iterator across partial epochs, including shuffled ones.
            if batches is None:
                batches = stack.enter_context(closing(
                    data.batches(options.batch_size, start_batch=cursor, start_step=step)
                ))
            count = min(steps, available - cursor)
            if progress.verbose:
                progress.begin(epoch, epochs, count, optimizer.param_groups[0]["lr"])
            loss = _epoch(
                pose, batches, count, optimizer, step, bf16,
                progress=progress if progress.verbose == 1 else None,
            )
            metrics = {"loss": loss, "steps": count}
            step += count
            cursor += count
            if cursor == available:
                stack.close()
                batches = None
                cursor = 0
            if validation:
                if options.shuffle and partial:
                    for _ in range(partial):
                        data._order()
                    partial = 0
                with closing(data.batches(options.validation_batch_size, validation=True)) as val:
                    metrics["val_loss"] = _epoch(pose, val, validation, None, 0, bf16)
            run["epochs"] = epoch
            schedule.update(run, metrics, pose, optimizer)
            run["history"].append(metrics)
            if progress.verbose:
                progress.finish(metrics, run["stopped_early"])
            if run["stopped_early"]:
                break
    _check_finite(pose, optimizer)
    schedule.finish(run, pose, optimizer)
    run["steps"] = step
    pose.runs.append(run)
    pose.optimizer_state = optimizer.state_dict()
    pose.network.eval()
