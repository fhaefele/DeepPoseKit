"""Offline checks for process isolation and benchmark output handling."""

import json
import sys
import unittest
from argparse import ArgumentParser
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deepposekit.cli import benchmark


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.config = root / "training.toml"
        self.checkpoint = root / "model.keras"
        self.checkpoint.write_bytes(b"initial")
        self.config.write_text('[output]\ncheckpoint = "model.keras"\n')
        self.output = root / "results"
        self.parser = ArgumentParser()
        benchmark.configure(self.parser)
        self.process = self.enterContext(
            patch.object(benchmark.subprocess, "run", side_effect=self.execute)
        )
        self.enterContext(patch.object(benchmark, "_run_logged", self.logged))

    def logged(self, command, **kwargs):
        return self.process(command, **kwargs).returncode

    @staticmethod
    def execute(command, *, stdout=None, stderr=None, **kwargs):
        if command[3] == "inspect":
            return CompletedProcess(command, 0, stdout=b'{"runtime":{"device":"cpu"}}')
        output = Path(command[command.index("--output") + 1])
        output.write_text(
            '{"mean_error_px": 2.5}' if command[3] == "evaluate" else "ok"
        )
        return CompletedProcess(command, 0)

    def invoke(self, *options, module=None):
        args = self.parser.parse_args(
            [str(self.config), "--output-dir", str(self.output), *options]
        )
        args.cuda_module = module
        with redirect_stdout(StringIO()) as stdout:
            status = benchmark.run(args)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report, json.loads((self.output / "report.json").read_text()))
        return status, report["runs"]

    def test_all_use_shared_inputs_and_distinct_outputs(self):
        holdout = self.output.parent / "holdout.h5"
        holdout.touch()
        self.config.write_text('[data]\ndataset = "frames"\n')
        original = self.config.read_bytes()
        status, runs = self.invoke(
            "--backends",
            "all",
            "--device",
            "cpu",
            "--validation",
            str(holdout),
            "--init-from",
            str(self.checkpoint),
        )
        self.assertEqual(status, 0)
        self.assertEqual(
            {run["backend"] for run in runs},
            {"torch", "keras-torch", "keras-tensorflow"},
        )
        self.assertEqual(self.process.call_count, 9)
        for index, run in enumerate(runs):
            backend = run["backend"]
            suffix = ".pt" if backend == "torch" else ".keras"
            checkpoint = str(self.output / (backend + suffix))
            calls = self.process.call_args_list[index * 3 : index * 3 + 3]
            train, inspect, evaluate = [call.args[0] for call in calls]
            self.assertEqual(inspect[3:5], ["inspect", checkpoint])
            self.assertIn("--training-settings", inspect)
            self.assertEqual(
                calls[0].kwargs["env"]["DPK_BENCHMARK_CONFIG_SHA256"],
                sha256(original).hexdigest(),
            )
            self.assertEqual(calls[0].kwargs["progress"], backend)
            self.assertIsNone(calls[2].kwargs["progress"])
            self.assertIsNone(calls[2].kwargs["env"])
            self.assertIn("--dataset=frames", evaluate)
            self.assertEqual(run["runtime"]["device"], "cpu")
            self.assertEqual(run["runtime"]["precision"], "fp32")
            for command in (train, evaluate):
                self.assertEqual(command[:3], [sys.executable, "-m", "deepposekit"])
                self.assertEqual(command[command.index("--backend") + 1], backend)
                self.assertEqual(command[command.index("--device") + 1], "cpu")
                self.assertNotIn("--overwrite", command)
            self.assertEqual(train[3:5], ["train", str(self.config)])
            self.assertEqual(
                train[train.index("--init-from") + 1], str(self.checkpoint)
            )
            self.assertEqual(evaluate[3:6], ["evaluate", checkpoint, str(holdout)])
            self.assertEqual(run["train"]["output"], checkpoint)
            self.assertGreaterEqual(run["train"]["elapsed_seconds"], 0)
            self.assertEqual(run["evaluate"]["metrics"]["mean_error_px"], 2.5)
        self.assertEqual(self.config.read_bytes(), original)
        self.assertEqual(self.checkpoint.read_bytes(), b"initial")

    def test_verbosity_override_only_affects_training(self):
        self.config.write_text("[training]\nverbose = 0")
        status, _ = self.invoke(
            "--backends", "torch", "--verbose", "2", "--validation", str(self.config)
        )
        self.assertEqual(status, 0)
        train, inspect, evaluate = self.process.call_args_list
        self.assertEqual(train.kwargs["progress"], "torch")
        self.assertEqual(train.args[0][-2:], ["--verbose", "2"])
        for call in (inspect, evaluate):
            self.assertNotIn("--verbose", call.args[0])

    def test_quiet_training(self):
        for index, (config, options) in enumerate((
            ("verbose = 0", []),
            ("[training]\nverbose = 0", []),
            ("[training]\nverbose = 1", ["--verbose", "0"]),
        )):
            with self.subTest(config=config):
                self.output = self.output.parent / str(index)
                self.config.write_text(config)
                status, _ = self.invoke("--backends", "torch", *options)
                self.assertEqual(status, 0)
                self.assertIsNone(self.process.call_args_list[-2].kwargs["progress"])

    def test_failure_is_reported_and_next_backend_still_runs(self):
        def execute(command, *, stdout=None, stderr=None, **kwargs):
            if "keras-tensorflow" in command:
                stdout.write(b"missing backend")
                return CompletedProcess(command, 1)
            return self.execute(command, stdout=stdout, stderr=stderr)

        self.process.side_effect = execute
        status, runs = self.invoke(
            "--backends", "keras-tensorflow", "torch", module="wrapper"
        )
        self.assertEqual(status, 1)
        self.assertEqual(runs[0]["train"]["error"], "missing backend")
        self.assertEqual(runs[1]["train"]["returncode"], 0)
        self.assertEqual(self.process.call_args.args[0][2], "wrapper")

    def test_launch_failure_and_invalid_evaluation_are_reported(self):
        def execute(command, *, stdout=None, stderr=None, **kwargs):
            if "keras-tensorflow" in command:
                raise OSError("launch failed")
            if command[3] != "evaluate":
                return self.execute(command)
            output = Path(command[command.index("--output") + 1])
            output.write_text("invalid")
            return CompletedProcess(command, 0)

        self.process.side_effect = execute
        status, runs = self.invoke(
            "--backends", "keras-tensorflow", "torch", "--validation", str(self.config)
        )
        self.assertEqual(status, 1)
        self.assertEqual(runs[0]["train"]["error"], "launch failed")
        self.assertNotIn("evaluate", runs[0])
        self.assertIn("Invalid evaluation JSON", runs[1]["evaluate"]["error"])

    def test_nonwriting_callbacks_and_runtime_device(self):
        self.config.write_text(
            '[runtime]\ndevice="cpu"\n[training]\n'
            'callbacks=["TerminateOnNaN", {name="EarlyStopping"}, "ReduceLROnPlateau"]'
        )
        status, _ = self.invoke("--backends", "torch")
        self.assertEqual(status, 0)
        command = self.process.call_args_list[0].args[0]
        self.assertEqual(command[command.index("--device") + 1], "cpu")

    def test_changed_training_input_invalidates_comparison(self):
        labels = self.config.parent / "labels.h5"
        labels.write_bytes(b"before")
        self.config.write_text('[data]\nannotations="labels.h5"')

        def change_labels(command, **kwargs):
            labels.write_bytes(b"after")
            return self.execute(command, **kwargs)

        self.process.side_effect = change_labels
        status, runs = self.invoke("--backends", "torch", "keras-torch")
        self.assertEqual(status, 1)
        self.assertEqual(self.process.call_count, 1)
        for run in runs:
            self.assertIn("Benchmark input changed", run["train"]["error"])

    def test_validation_uses_requested_precision(self):
        self.config.write_text('[runtime]\nprecision="fp32"')
        status, runs = self.invoke("--backends", "torch", "--validation", str(self.config))
        self.assertEqual(status, 0)
        command = self.process.call_args_list[-1].args[0]
        self.assertEqual(command[command.index("--precision") + 1], "fp32")
        self.assertEqual(runs[0]["evaluate"]["requested_precision"], "fp32")

    def test_missing_runtime_fails_before_evaluation(self):
        def execute(command, **kwargs):
            if command[3] == "inspect":
                return CompletedProcess(command, 0, stdout=b"{}")
            return self.execute(command, **kwargs)

        self.process.side_effect = execute
        status, runs = self.invoke("--backends", "torch", "--validation", str(self.config))
        self.assertEqual(status, 1)
        self.assertIn("Cannot inspect training settings", runs[0]["train"]["error"])
        self.assertNotIn("evaluate", runs[0])

    def test_effective_precision_from_checkpoint(self):
        for tf32, acceleration, expected in (
            ({"matmul": True, "cudnn": False}, "none", "mixed"),
            ({"matmul": True, "cudnn": True}, "none", "tf32"),
            (True, "none", "tf32"),
            (False, "bf16", "bf16"),
        ):
            with self.subTest(tf32=tf32, acceleration=acceleration):
                record = {
                    "runtime": {"device": "cuda:0", "tf32": tf32},
                    "settings": {"acceleration": acceleration},
                }
                self.process.side_effect = None
                self.process.return_value = CompletedProcess([], 0, json.dumps(record))
                runtime = benchmark._training_runtime([], self.checkpoint, "torch")
                self.assertEqual(runtime["precision"], expected)
                self.assertEqual(runtime["tf32"], tf32)

    def test_preflight_leaves_existing_files_alone(self):
        for choices in (["all", "torch"], ["torch", "torch"]):
            with self.assertRaisesRegex(ValueError, "distinct"):
                self.invoke("--backends", *choices)
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.config.write_text('[training]\ncallbacks = [{name="CSVLogger"}]')
        with self.assertRaisesRegex(ValueError, "callbacks"):
            self.invoke()
        self.process.assert_not_called()


class BenchmarkStreamTests(unittest.TestCase):
    def test_interrupted_training_finishes_cleanup_and_drains_output(self):
        class Interrupt(StringIO):
            def write(self, text):
                if "ready" in text:
                    raise KeyboardInterrupt
                return super().write(text)

        # Simulate both processes receiving Ctrl+C without signalling the test runner.
        script = r"""
import os, sys, time
from pathlib import Path
try:
    os.write(2, b"ready\n")
    raise KeyboardInterrupt
except KeyboardInterrupt:
    sys.exit(130)
finally:
    time.sleep(0.3)
    sys.stderr.write("x" * 131072)
    sys.stderr.flush()
    Path(sys.argv[1]).touch()
"""
        with TemporaryDirectory() as directory:
            cleaned = Path(directory) / "cleaned"
            log = Path(directory) / "torch.train.log"
            with redirect_stderr(Interrupt()), self.assertRaises(KeyboardInterrupt):
                benchmark._execute(
                    [sys.executable, "-B", "-c", script, str(cleaned)],
                    Path(directory) / "torch.pt", log, {}, progress="torch",
                )
            self.assertTrue(cleaned.exists())
            self.assertEqual(log.read_bytes(), b"ready\n" + b"x" * 131072)

    def test_surviving_worker_does_not_hold_trainer_output_open(self):
        # The worker inherits the log and waits for its parent's result to
        # be processed. A pipe reader waiting for EOF would deadlock here.
        worker = """
import sys, time
from pathlib import Path
ack = Path(sys.argv[1])
deadline = time.monotonic() + 5
while ack.parent.exists() and not ack.exists():
    if time.monotonic() >= deadline:
        print("worker timed out", flush=True)
        break
    time.sleep(0.02)
"""
        script = """
import subprocess, sys
subprocess.Popen([sys.executable, "-B", "-c", sys.argv[1], sys.argv[2]])
sys.exit(7)
"""
        with TemporaryDirectory() as directory:
            ack = Path(directory) / "seen"
            log = Path(directory) / "torch.train.log"
            with redirect_stderr(StringIO()):
                stage = benchmark._execute(
                    [sys.executable, "-B", "-c", script, worker, str(ack)],
                    Path(directory) / "torch.pt", log, {}, progress="torch",
                )
            ack.touch()
            self.assertEqual(stage["returncode"], 7)
            self.assertEqual(stage["error"], "Process exited with code 7")

    def test_partial_updates_are_live_and_log_preserves_bytes_on_failure(self):
        with TemporaryDirectory() as directory:
            ack = Path(directory) / "seen"
            log = Path(directory) / "torch.train.log"

            class Progress(StringIO):
                def flush(self):
                    super().flush()
                    if self.getvalue().endswith("batch 1\r"):
                        ack.touch()

            # Wait for the partial update before completing a split UTF-8 character.
            script = r"""
import os, sys, time
os.write(2, b"batch 1\r\xe2")
deadline = time.monotonic() + 5
while not os.path.exists(sys.argv[1]):
    if time.monotonic() >= deadline:
        sys.exit(1)
    time.sleep(0.01)
os.write(1, b"\x9c\x93\n")
sys.exit(7)
"""
            with redirect_stderr(Progress()) as err, redirect_stdout(StringIO()) as out:
                stage = benchmark._execute(
                    [sys.executable, "-B", "-c", script, str(ack)],
                    Path(directory) / "torch.pt",
                    log,
                    {},
                    progress="torch",
                )
            self.assertEqual(stage["returncode"], 7)
            self.assertEqual(stage["error"], "batch 1\r✓")
            self.assertEqual(log.read_bytes(), "batch 1\r✓\n".encode())
            self.assertEqual(err.getvalue(), "Training torch\nbatch 1\r✓\n")
            self.assertEqual(out.getvalue(), "")
