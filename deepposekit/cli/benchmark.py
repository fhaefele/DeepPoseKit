"""Measure complete training commands in fresh processes, one backend at a time."""

import json
import os
import subprocess
import sys
import tomllib
from codecs import getincrementaldecoder
from hashlib import sha256
from time import perf_counter

from deepposekit.cli import _path, add_verbosity
from deepposekit.cli.components import config_path, named_list
from deepposekit.cli.runtime import BACKENDS, DEVICES


def configure(parser):
    add_verbosity(parser)
    _path(
        parser,
        "config",
        "toml",
        help="Shared training config without file-writing callbacks.",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("all", *BACKENDS),
        default=["all"],
        help="Run each selected backend once, in order (default: all).",
    )
    _path(
        parser,
        "--output-dir",
        required=True,
        help="New directory for checkpoints, logs and report.json.",
    )
    _path(parser, "--init-from", "keras", help="Shared initial .keras checkpoint.")
    _path(
        parser, "--validation", "h5", help="Evaluate each checkpoint on this holdout."
    )
    parser.add_argument(
        "--device",
        choices=DEVICES,
        help="Device requested for training and evaluation (default: config or auto).",
    )


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _check_inputs(inputs):
    for path, original in inputs.items():
        if _identity(path) != original:
            raise OSError(f"Benchmark input changed: {path}")


def _run_logged(command, *, stdout, env, progress):
    if not progress:
        return subprocess.run(
            command, check=False, stdout=stdout, stderr=subprocess.STDOUT, env=env
        ).returncode

    print(f"Training {progress}", file=sys.stderr, flush=True)
    decoder = getincrementaldecoder("utf-8")(errors="replace")
    # Follow the log with a separate offset. A worker that outlives the
    # trainer may keep stdout open, so pipe EOF cannot signal completion.
    with open(stdout.name, "rb") as reader, subprocess.Popen(
        command, stdout=stdout, stderr=subprocess.STDOUT, env=env
    ) as process:
        try:
            while True:
                try:
                    code = process.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    code = None
                # Bound this pass even if a descendant is still writing.
                end = os.fstat(reader.fileno()).st_size
                while reader.tell() < end:
                    chunk = reader.read(min(end - reader.tell(), 65536))
                    if not chunk:
                        break
                    sys.stderr.write(decoder.decode(chunk))
                    sys.stderr.flush()
                if code is not None:
                    sys.stderr.write(decoder.decode(b"", final=True))
                    sys.stderr.flush()
                    return code
        except KeyboardInterrupt:
            # The foreground child receives Ctrl+C too. Allow it to close
            # data loaders and remove temporary checkpoints before forcing exit.
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            raise
        finally:
            if process.returncode is None:
                process.kill()


def _execute(command, output, log, inputs, *, env=None, progress=None):
    with log.open("xb") as stream:
        start = perf_counter()
        stage = {"log": str(log), "returncode": None}
        try:
            _check_inputs(inputs)
            code = _run_logged(command, stdout=stream, env=env, progress=progress)
            _check_inputs(inputs)
        except OSError as error:
            stage["error"] = str(error)
            return stage
        finally:
            stage["elapsed_seconds"] = perf_counter() - start
    stage["returncode"] = code
    if code:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 2048))
            message = stream.read().decode(errors="replace").strip()
        stage["error"] = message or f"Process exited with code {code}"
    elif not output.is_file():
        stage["error"] = f"Missing output: {output}"
    else:
        stage["output"] = str(output)
        if output.suffix == ".json":
            try:
                metrics = json.loads(output.read_text(encoding="utf-8"))
                json.dumps(metrics, allow_nan=False)
                stage["metrics"] = metrics
            except (OSError, ValueError) as error:
                stage["error"] = f"Invalid evaluation JSON: {error}"
    return stage


def _training_runtime(launch, checkpoint, backend):
    # Inspect outside the timed interval, keeping both ML runtimes out of the parent.
    result = subprocess.run(
        [*launch, "inspect", str(checkpoint), "--backend", backend, "--training-settings"],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr[-2048:].decode(errors="replace").strip())
    record = json.loads(result.stdout)
    runtime = record["runtime"]
    device = runtime["device"]
    tf32 = runtime.get("tf32", False)
    # PyTorch tracks TF32 per operation. TensorFlow exposes one global flag,
    # even when the training device is a CPU.
    flags = tf32.values() if isinstance(tf32, dict) else (tf32,)
    if record.get("settings", {}).get("acceleration") == "bf16":
        precision = "bf16"
    elif "cpu" in device.lower() or not any(flags):
        precision = "fp32"
    else:
        precision = "tf32" if all(flags) else "mixed"
    return {"device": device, "precision": precision, "tf32": tf32}


def run(args):
    backends = BACKENDS if args.backends == ["all"] else args.backends
    if "all" in backends or len(set(backends)) != len(backends):
        raise ValueError("Choose all or a list of distinct backends")
    for path in (args.config, args.init_from, args.validation):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
    if args.init_from is not None and args.init_from.suffix != ".keras":
        raise ValueError("--init-from requires a .keras checkpoint")
    config = args.config.resolve()
    source = config.read_bytes()
    settings = tomllib.loads(source.decode("utf-8"))
    data = settings.get("data", {})
    if not isinstance(data, dict):
        raise TypeError("[data] must be a TOML table")
    dataset = data.get("dataset", settings.get("dataset", "images"))
    if not isinstance(dataset, str) or not dataset:
        raise ValueError("[data].dataset must be a nonempty string")
    training = settings.get("training", {})
    if not isinstance(training, dict):
        raise TypeError("[training] must be a TOML table")
    for name, _ in named_list(training.get("callbacks", []), "[training].callbacks"):
        if name not in {"EarlyStopping", "ReduceLROnPlateau", "TerminateOnNaN"}:
            raise ValueError(
                f"Remove {name} from [training].callbacks to isolate benchmark outputs"
            )

    runtime = settings.get("runtime", {})
    if not isinstance(runtime, dict):
        raise TypeError("[runtime] must be a TOML table")
    device = args.device or runtime.get("device", "auto")
    if device not in DEVICES:
        raise ValueError(f"[runtime].device must be one of {', '.join(DEVICES)}")
    precision = runtime.get("precision", "default")
    # BF16 is a training-only autocast mode. Use FP32 for its holdout.
    evaluation_precision = "fp32" if precision == "bf16" else precision
    inputs = {path: _identity(path) for path in (args.init_from, args.validation) if path}
    annotations = data.get("annotations", settings.get("annotations"))
    if annotations is not None and not data.get("custom_generator"):
        path = config_path(annotations, config.parent, "annotations")
        inputs[path] = _identity(path)
    directory = args.output_dir.absolute()
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "config": str(config),
        "config_sha256": sha256(source).hexdigest(),
        "requested_device": device,
        "init_from": str(args.init_from.absolute()) if args.init_from else None,
        "validation": str(args.validation.absolute()) if args.validation else None,
        "runs": [],
    }
    module = getattr(args, "cuda_module", None) or "deepposekit"
    launch = [sys.executable, "-m", module]
    train_env = dict(os.environ, DPK_BENCHMARK_CONFIG_SHA256=report["config_sha256"])
    verbose = args.verbose
    if verbose is None:
        verbose = training.get("verbose", settings.get("verbose", 1))
    failed = False
    for backend in backends:
        run = {"backend": backend}
        report["runs"].append(run)
        options = ["--backend", backend, "--device", device]
        suffix = ".pt" if backend == "torch" else ".keras"
        checkpoint = directory / (backend + suffix)
        train = [*launch, "train", str(config), *options, "--output", str(checkpoint)]
        if args.init_from:
            train.extend(["--init-from", report["init_from"]])
        if args.verbose is not None:
            train.extend(["--verbose", str(args.verbose)])
        run["train"] = _execute(
            train,
            checkpoint,
            directory / f"{backend}.train.log",
            inputs,
            env=train_env,
            progress=backend if verbose else None,
        )
        if "error" not in run["train"]:
            try:
                run["runtime"] = _training_runtime(launch, checkpoint, backend)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                run["train"]["error"] = f"Cannot inspect training settings: {error}"
        if "error" in run["train"]:
            failed = True
            continue
        if args.validation:
            metrics = directory / f"{backend}.json"
            evaluate = [
                *launch,
                "evaluate",
                str(checkpoint),
                report["validation"],
                f"--dataset={dataset}",
                "--precision",
                evaluation_precision,
                *options,
                "--output",
                str(metrics),
            ]
            stage = _execute(evaluate, metrics, directory / f"{backend}.evaluate.log", inputs)
            stage["requested_precision"] = evaluation_precision
            run["evaluate"] = stage
            failed |= "error" in stage
    text = json.dumps(report, indent=2, allow_nan=False)
    with (directory / "report.json").open("x", encoding="utf-8") as stream:
        print(text, file=stream)
    print(text)
    return int(failed)
