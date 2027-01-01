"""A portable StackedDenseNet checkpoint without pickled model objects."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import torch

from deepposekit.utils.io import atomic_output

from .decoder import Decoder
from .model import build_model, load_weights

_FORMAT = "deepposekit.native.v1"


class NativePose:
    """Load a Keras 3 StackedDenseNet or a self-contained native .pt file.

    A Keras import starts a new optimizer. Native saves include the optimizer,
    training history and original embedded files, including historical recipes.
    Source files are retained as inert bytes, never imported or extracted.
    """

    def __init__(self, graph, metadata):
        self.graph = graph
        self.metadata = metadata
        self.decoder = Decoder(metadata)
        pose = metadata["pose_model_config"]
        if pose["class_name"] != "StackedDenseNet":
            raise ValueError("Native inference supports StackedDenseNet only")
        self.network = build_model(graph).eval()
        config = pose["config"]
        self.image_shape = tuple(config["image_shape"])
        layers = graph["config"]["layers"]
        inputs = [l["config"]["batch_shape"] for l in layers if l["class_name"] == "InputLayer"]
        if inputs != [[None, *self.image_shape]]:
            raise ValueError("Input shape disagrees with DeepPoseKit checkpoint")
        if len(graph["config"]["output_layers"]) != config["n_stacks"] + 1:
            raise ValueError("Unexpected number of StackedDenseNet outputs")
        self.source_files = {}
        self.runs = []
        self.optimizer_state = None

    @classmethod
    def load(cls, path, *, device="cpu"):
        """Convert .keras or restore .pt weights on the requested device."""
        path = Path(path)
        if path.suffix == ".keras":
            with ZipFile(path) as archive:
                graph = json.loads(archive.read("config.json"))
                metadata = json.loads(archive.read("deepposekit.json"))
                pose = cls(graph, metadata)
                with h5py.File(BytesIO(archive.read("model.weights.h5")), "r") as weights:
                    load_weights(pose.network, weights)
                excluded = {"config.json", "model.weights.h5", "deepposekit.json"}
                pose.source_files = {
                    name: archive.read(name)
                    for name in archive.namelist() if name not in excluded
                }
        elif path.suffix == ".pt":
            state = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(state, dict) or state.get("format") != _FORMAT:
                raise ValueError("Expected a DeepPoseKit native v1 checkpoint")
            pose = cls(state["graph"], state["metadata"])
            pose.network.load_state_dict(state["weights"], strict=True)
            pose.source_files = state["source_files"]
            pose.runs = state["runs"]
            pose.original_sha256 = state.get("original_sha256")
            pose.optimizer_state = state["optimizer"]
        else:
            raise ValueError("Expected a .keras or native .pt checkpoint")
        with path.open("rb") as stream:
            pose.source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        pose.network.to(device)
        if path.suffix == ".keras":
            pose.original_sha256 = pose.source_sha256
        return pose

    def generator_config(self):
        """Keep known keypoint order and use the latest native split settings."""
        config = self.metadata["train_generator_config"]["config"].copy()
        for run in self.runs:
            settings = run["settings"]
            # Older archives can lack names learned on the first native run.
            for key in ("skeleton", "skeleton_names"):
                if settings.get(key) is not None:
                    config.setdefault(key, settings[key])
            for key in ("validation_split", "shuffle", "random_seed"):
                if key in settings:
                    config[key] = settings[key]
        return config

    @property
    def device(self):
        return next(self.network.parameters()).device

    @torch.no_grad()
    def predict(self, images):
        """Return (x, y, confidence) tensors on device for one NHWC batch."""
        batch = torch.as_tensor(images, device=self.device)
        if batch.ndim != 4 or batch.shape[1:] != self.image_shape or not len(batch):
            raise ValueError(f"Expected a nonempty NHWC batch with shape {self.image_shape}")
        training = self.network.training
        try:
            return self.decoder(self.network.eval()(batch)[-1])
        finally:
            if training:
                self.network.train()

    def save(self, path, *, overwrite=False):
        """Publish atomically so an interrupted save cannot truncate a checkpoint."""
        path = Path(path)
        if path.suffix != ".pt":
            raise ValueError("Native checkpoints must end in .pt")
        state = {
            "format": _FORMAT,
            "original_sha256": self.original_sha256,
            "graph": self.graph,
            "metadata": self.metadata,
            "weights": self.network.state_dict(),
            "optimizer": self.optimizer_state,
            "source_files": self.source_files,
            "runs": self.runs,
        }
        with atomic_output(path, overwrite) as temporary:
            torch.save(state, temporary)
