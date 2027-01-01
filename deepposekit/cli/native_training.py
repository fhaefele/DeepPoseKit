"""Adapt declarative CLI training configs to the native PyTorch trainer."""

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import warnings

from deepposekit.cli.components import config_path, named_list, named_spec
from deepposekit.cli.operations import input_file, output_file
from deepposekit.native import NativePose, train as native_train
from deepposekit.native.training import Recipe
from deepposekit.utils.image import resolve_n_transitions


def _check(options, allowed, section):
    unknown = options.keys() - set(allowed)
    if unknown:
        raise ValueError(
            f"Native training does not support {section} option(s): "
            f"{', '.join(sorted(unknown))}"
        )


def _table(config, key, allowed):
    options = config.pop(key, {})
    if not isinstance(options, dict):
        raise ValueError(f"[{key}] must be a TOML table")
    _check(options, allowed, f"[{key}]")
    return options


def _choices(value):
    return value if isinstance(value, list) else [value]


def _augmentation(options, engine, pipeline):
    if engine == "none":
        return None
    if engine not in (None, "native"):
        raise ValueError("PyTorch training requires native augmentation or none")
    if options and pipeline:
        raise ValueError("Choose either [generator].augmenter or [augmentation] settings")
    specs = list(named_list(pipeline, "[generator].augmenter"))
    if specs and specs[0][0] == "FlipAxis":
        _, flip = specs.pop(0)
        _check(flip, {"axis", "p"}, "FlipAxis")
        if type(flip.get("axis")) is not int or flip["axis"] != 1:
            raise ValueError("Native FlipAxis requires axis = 1 (horizontal)")
        options["flip_probability"] = flip.get("p", 0.5)
    if specs and specs[0][0] == "Affine":
        _, affine = specs.pop(0)
        _check(affine, {"rotate", "scale", "mode", "order"}, "Affine")
        if affine.get("mode") != "reflect" or affine.get("order", 1) != 1:
            raise ValueError("Native Affine requires mode = 'reflect' and order = 1")
        if "rotate" not in affine and "scale" not in affine:
            raise ValueError("Native Affine needs an explicit rotate or scale")
        angles = _choices(affine.get("rotate", 0))
        if not all(type(angle) in (float, int) for angle in angles):
            raise ValueError("Native Affine rotate requires degrees or a list of degrees")
        # imaug's positive rotation is clockwise in image coordinates.
        options["rotations"] = [-angle for angle in angles]
        options["scales"] = _choices(affine.get("scale", 1))
    if specs:
        raise ValueError(
            f"Unsupported native augmenter {specs[0][0]}. "
            "Use optional horizontal FlipAxis followed by optional Affine."
        )
    return options or None


def _learning_rate(config):
    compile_options = _table(config, "compile", {"optimizer", "loss", "jit_compile"})
    if compile_options.get("jit_compile", False) is not False:
        raise ValueError("Native training requires jit_compile = false")
    loss, loss_options = named_spec(compile_options.get("loss", "mse"), "loss")
    if loss.lower() not in ("mse", "meansquarederror", "mean_squared_error") or loss_options:
        raise ValueError("Native training requires MSE loss")
    optimizer, options = named_spec(compile_options.get("optimizer", "adam"), "optimizer")
    if optimizer.lower() != "adam":
        raise ValueError("Native training requires Adam")
    _check(options, {"learning_rate"}, "Adam")
    return options.get("learning_rate", 0.001)


def _callbacks(callbacks):
    schedule = {}
    keys = {
        "EarlyStopping": "early_stopping",
        "ReduceLROnPlateau": "reduce_lr_on_plateau",
    }
    for name, options in named_list(callbacks, "[training].callbacks"):
        if name == "TerminateOnNaN" and not options:
            # The native trainer always halts on nonfinite losses.
            continue
        if name not in keys or keys[name] in schedule:
            raise ValueError(f"Unsupported or duplicate native callback: {name}")
        schedule[keys[name]] = options
    return schedule


def _shared_options(config, directory, stored):
    data = _table(config, "data", {"annotations", "dataset", "mode", "preprocessing"})
    if data.get("mode", "annotated") != "annotated":
        raise ValueError("Native training requires [data].mode = 'annotated'")
    if not isinstance(data.get("preprocessing", ""), str):
        raise ValueError("[data].preprocessing must be a description string")
    annotations = config_path(data.get("annotations"), directory, "[data].annotations")
    generator = _table(config, "generator", {
        "downsample_factor", "use_graph", "sigma", "graph_scale",
        "shuffle", "random_seed", "validation_split", "augmenter",
    })
    model = _table(config, "model", {
        "name", "n_stacks", "n_transitions", "growth_rate", "bottleneck_factor",
        "compression_factor", "pretrained", "pretrained_weights", "subpixel",
    })
    if model.pop("name", "StackedDenseNet") != "StackedDenseNet":
        raise ValueError("Native training supports StackedDenseNet only")
    for section, options, keys in (
        ("model", model, ("pretrained", "subpixel")),
        ("generator", generator, ("use_graph", "shuffle")),
    ):
        for key in keys:
            if key in options and type(options[key]) is not bool:
                raise ValueError(f"[{section}].{key} must be a boolean")
    fit = _table(config, "training", {
        "random_seed", "batch_size", "validation_batch_size", "epochs",
        "steps_per_epoch", "callbacks", "verbose", "n_workers", "max_queue_size",
        "use_multiprocessing", "shuffle",
    })
    if "batch_size" not in fit:
        raise ValueError("Native training requires [training].batch_size")
    # Keras can shuffle entire batches independently of generator sample order.
    if fit.pop("shuffle", False) is not False:
        raise ValueError("Native training requires [training].shuffle = false or omitted")
    if fit.pop("use_multiprocessing", False) is not False:
        raise ValueError("Native training does not support use_multiprocessing")
    workers = fit.pop("n_workers", 0)
    queue = fit.pop("max_queue_size", 10)
    if type(workers) is not int or workers < 0 or type(queue) is not int or queue < 1:
        raise ValueError("Invalid n_workers or max_queue_size")
    if workers or queue != 10:
        warnings.warn(
            "Native training reads batches synchronously. Keras worker and "
            "queue settings do not apply.", stacklevel=2,
        )
    verbose = fit.pop("verbose", 0)
    if verbose not in (0, 1, 2, "auto"):
        raise ValueError("Invalid [training].verbose")
    if verbose:
        warnings.warn(
            "Native training stores epoch metrics in the .pt checkpoint. "
            "Keras verbose does not apply.", stacklevel=2,
        )
    seed = fit.pop("random_seed", generator.get("random_seed", 1))
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid [training].random_seed")
    # Explicit generator options override checkpoint settings. A Keras checkpoint
    # without a fixed split seed uses the training seed for native reproducibility.
    for key in ("random_seed", "shuffle", "validation_split"):
        if stored.get(key) is not None:
            generator.setdefault(key, stored[key])
    options = {
        "annotations": str(annotations),
        "dataset": data.get("dataset", "images"),
        "learning_rate": _learning_rate(config),
        "validation_batch_size": 1,
        "random_seed": generator.pop("random_seed", seed),
        "shuffle": generator.pop("shuffle", True),
        "validation_split": generator.pop("validation_split", 0.0),
        **_callbacks(fit.pop("callbacks", [])),
        **fit,
    }
    _check(config, set(), "config")
    return options, model, generator, seed


def _validate_geometry(pose, model, generator):
    if "n_transitions" in model:
        model["n_transitions"] = resolve_n_transitions(
            model["n_transitions"], *pose.image_shape[:2]
        )
    for section, options, key in (
        ("model", model, "pose_model_config"),
        ("generator", generator, "train_generator_config"),
    ):
        stored = pose.metadata[key]["config"]
        for name, value in options.items():
            if stored.get(name) != value:
                raise ValueError(f"[{section}].{name} must match the checkpoint or be omitted")


def _bootstrap(source, raw, seed, recipe, checkpoint):
    # Only initialization needs Keras. Use the same architecture and weight
    # initialization as the Keras CLI, without building any imaug transforms.
    import keras
    from deepposekit.cli.training import build_model, open_data, read_training_config

    if keras.config.backend() != "torch":
        raise ValueError("Native initialization requires KERAS_BACKEND=torch")
    config = read_training_config(
        source, toml=raw, for_weights=True, augmentation_engine="none"
    )
    generator = dict(config.generator_options, random_seed=recipe.random_seed)
    keras.utils.set_random_seed(seed)
    with keras.device("cpu"), open_data(config.data) as data:
        model = build_model(replace(config, generator_options=generator), data)
        model.save(checkpoint)
    return keras.__version__


def train(args):
    """Run one native CLI job and print its published checkpoint path."""
    if args.custom_generator is not None or args.custom_generator_args is not None:
        raise ValueError("Native training does not support custom generators")
    source = input_file(args.config).resolve()
    selected = input_file(args.init_from) if args.init_from is not None else None
    raw = args.config_toml
    config = tomllib.loads(raw.decode("utf-8"))
    # The CLI resolves [runtime] and command-line overrides before dispatch.
    config.pop("runtime", None)
    destination = _table(config, "output", {"checkpoint"})
    output = args.output or config_path(
        destination.get("checkpoint"), source.parent, "[output].checkpoint"
    )
    augmentation = _table(config, "augmentation", {
        "engine", "flip_probability", "rotations", "scales",
    })
    augmentation.pop("engine", None)
    pose = NativePose.load(selected, device=args.device) if selected else None
    model, generator, seed = {}, {}, None
    if "annotations" in config:
        if selected is None:
            raise ValueError("Flat native recipes require --init-from")
        options = config
    else:
        stored = pose.generator_config() if pose is not None else {}
        options, model, generator, seed = _shared_options(config, source.parent, stored)
    transforms = _augmentation(
        augmentation, args.augmentation_engine, generator.pop("augmenter", [])
    )
    if transforms is not None:
        options["augmentation"] = transforms
    if args.precision != "default":
        options["acceleration"] = "none" if args.precision == "fp32" else args.precision
    try:
        recipe = Recipe.from_dict(options)
    except TypeError as error:
        raise ValueError(f"Invalid native training recipe: {error}") from error
    protected = [source, source.parent / recipe.annotations]
    weights = model.pop("pretrained_weights", "none")
    if weights not in ("none", "imagenet"):
        protected.append(config_path(weights, source.parent, "[model].pretrained_weights"))
    if selected is not None:
        protected.append(selected)
    output = output_file(output, ".pt", args.overwrite, *protected)
    provenance = {
        "config_path": str(source),
        "working_directory": str(Path.cwd()),
        "backend": "torch",
        "precision": args.precision,
        "augmentation_engine": "native" if transforms else "none",
        "init_from": str(selected.resolve()) if selected else None,
    }
    with ExitStack() as stack:
        if selected is None:
            directory = stack.enter_context(TemporaryDirectory(dir=output.parent))
            selected = Path(directory) / "initial.keras"
            provenance["initialization_seed"] = seed
            provenance["keras"] = _bootstrap(source, raw, seed, recipe, selected)
            pose = NativePose.load(selected, device=args.device)
        _validate_geometry(pose, model, generator)
        native_train(
            selected, source, output, device=args.device, resume=args.resume,
            overwrite=args.overwrite, pose=pose, options=(raw, recipe),
            provenance=provenance,
        )
    print(output)
