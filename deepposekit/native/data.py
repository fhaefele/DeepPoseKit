"""Keras-free batches from DeepPoseKit HDF5 annotations."""

import warnings

import h5py
import numpy as np
import torch

from deepposekit.utils.io import epoch_order, read_skeleton_names, split_indices
from deepposekit.utils.keypoints import (
    graph_to_edges, normalize_missing_keypoints, training_confidence_maps,
)


class PoseData:
    """Match unaugmented TrainingGenerator batches for one checkpoint."""

    def __init__(
        self, annotations, metadata, *, validation_split, random_seed, shuffle,
        dataset="images",
    ):
        if not 0 <= validation_split < 1:
            raise ValueError("validation_split must be >= 0 and < 1")
        self.annotations = annotations
        self.dataset = dataset
        self.shuffle = shuffle
        self._rng = np.random.RandomState(random_seed)
        config = metadata["train_generator_config"]["config"]
        self.output_shape = tuple(config["output_shape"])
        self.output_sigma = config["output_sigma"]
        self.use_graph = config["use_graph"]
        self.graph_scale = config.get("graph_scale", 1.0)

        with h5py.File(annotations, "r") as file:
            images = file[dataset]
            n = len(images)
            count = config["keypoints_shape"][0]
            if (
                images.shape[1:] != tuple(config["image_shape"])
                or file["annotations"].shape != (n, count, 2)
                or file["annotated"].shape != (n, count)
                or file["skeleton"].shape != (count, 2)
            ):
                raise ValueError("Annotations do not match the checkpoint geometry")
            self._rows = np.flatnonzero(file["annotated"][:].all(axis=1))
            skeleton = file["skeleton"][:]
            self.skeleton = skeleton.tolist()
            self.skeleton_names = read_skeleton_names(file, count)
        if not self._rows.size:
            raise ValueError("No fully annotated images")
        for field in ("skeleton", "skeleton_names"):
            if field in config and config[field] != getattr(self, field):
                raise ValueError(f"Annotations do not match the checkpoint {field}")
        if "skeleton" not in config or "skeleton_names" not in config:
            warnings.warn(
                "Checkpoint has incomplete skeleton metadata. Use annotations "
                "with the original keypoint order.",
                stacklevel=2,
            )
        self.graph = skeleton[:, 0]
        if self.use_graph:
            graph_to_edges(self.graph)
            self.graph = self.graph.astype(np.intp, copy=False)
        channels = 2 * count + 2 if self.use_graph else count
        if config["n_output_channels"] != channels:
            raise ValueError("Target channels do not match the checkpoint geometry")

        self.n_validation = int(validation_split * len(self._rows))
        self.n_train = len(self._rows) - self.n_validation
        self.train_index, self.val_index = split_indices(
            np.arange(len(self._rows)), self.n_validation, self._rng
        )
        # TrainingGenerator shuffles once before probing the target channel
        # count and once after initialization, before its first __call__.
        if self.shuffle:
            self._order()
            self._order()

    def _order(self):
        return epoch_order(self.n_train, self.n_validation, self.shuffle, self._rng)

    def batches(self, batch_size, *, validation=False, start_batch=0):
        """Yield complete batches of NHWC images and one NHWC target for all heads."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        train, val = self._order()
        selected = self.val_index[val] if validation else self.train_index[train]
        rows = self._rows[selected]
        with h5py.File(self.annotations, "r") as file:
            images, points = file[self.dataset], file["annotations"]
            for start in range(start_batch * batch_size, len(rows) - batch_size + 1, batch_size):
                # h5py fancy indexing requires strictly increasing indices.
                batch = rows[start:start + batch_size]
                x = np.stack([images[i] for i in batch])
                y = np.stack([points[i] for i in batch])
                y = normalize_missing_keypoints(y)
                targets = training_confidence_maps(
                    x, y, self.graph, self.output_shape, self.use_graph,
                    self.output_sigma, self.graph_scale, dtype=np.float32,
                )
                yield torch.from_numpy(x), torch.from_numpy(targets)
